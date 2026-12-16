"""Vectorized env for R1 / R2 on a physics backend. All task logic lives in task.py; this file only wires the
launcher, DR, control timing (action delay, dropped actions), the tracker, the judge, auto-reset and the ladder metric."""
import numpy as np
from . import task as T
from .spec import RungSpec, run_score
from .scene import build_mjcf

ACTION_ALPHA = 0.25   # first-order low-pass on the policy's target (smoothness, training-loop.md 2.3); not a bound
ACT_SCALE = {"r1": np.array([0.25, 0.40]), "r2": np.array([0.25, 0.30, 0.25])}


class VecEnv:
    def __init__(self, spec: RungSpec, n: int, seed: int, dr_level: float = 0.0, nthread: int = 4, backend="cpu"):
        self.spec, self.n, self.dr_level = spec, n, dr_level
        self.rung = spec.family[:2]
        self.D = T.Draw(seed)
        if backend == "cpu":
            from .backends.cpu import CpuBackend
            self.be = CpuBackend(build_mjcf(spec), n, nthread, self.rung, spec.ball.restitution_table)
        elif backend == "mjx":
            from .backends.mjx_backend import MjxBackend
            self.be = MjxBackend(build_mjcf(spec), n, self.rung, spec.ball.restitution_table)
        else:
            raise ValueError(backend)
        self.nu = self.be.nu
        self.scale = ACT_SCALE[self.rung]
        self.S = spec.nsub
        self.obs_dim = T.obs_dim(spec)
        self.ts = None
        self.R = None
        self.prev_target = np.zeros((n, self.nu))
        self.attempts = [[] for _ in range(n)]
        self.reset_envs(np.ones(n, bool))

    def _fresh(self):
        n = self.n
        L = T.launcher_draw(self.spec, n, self.D)
        R = T.dr_draw(self.spec, T.DR_FULL, n, self.D, self.dr_level)
        phase = self.D.u((n,), 0.0, 1.0) / R["rate_hz"]
        return T.init_state(np, self.spec, n, L, R, phase), R

    def reset_envs(self, mask):
        fresh, R = self._fresh()
        self.ts = fresh if self.ts is None else T.merge_reset(np, self.ts, fresh, mask)
        if self.R is None:
            self.R = R
        else:
            for k in self.R:
                self.R[k] = np.where(mask, R[k], self.R[k])
        idx = np.nonzero(mask)[0]
        self.be.apply_dr(idx, self.R)
        self.be.reset_robot(mask)
        hold, qpos, qvel, _ = T.ball_override(np, self.spec, self.ts, 0.0)
        self.be.set_ball(mask, qpos, np.zeros_like(qvel))
        self.prev_target[mask] = 0.0
        self.tool_p = np.tile(self.be.home, (self.n, 1))
        self.tool_v = np.zeros((self.n, 3))

    def observe(self):
        return T.observe(np, self.spec, self.ts, self.tool_p, self.tool_v, self.ts["t"]).astype(np.float32)

    def step(self, action):
        n, S, spec = self.n, self.S, self.spec
        action = np.asarray(action, dtype=float)
        dtp = 1.0 / spec.policy_hz
        hold, qpos, qvel, rel_now = T.ball_override(np, spec, self.ts, dtp)
        self.be.set_ball(hold, qpos, qvel)
        self.ts = {**self.ts, "released": self.ts["released"] | rel_now}
        target = self.prev_target + ACTION_ALPHA * (action * self.scale - self.prev_target)
        drop = self.D.u((n,)) < self.R["drop_action"]
        target = np.where(drop[:, None], self.prev_target, target)
        dsub = np.round(self.R["act_delay_s"] / spec.phys_dt).astype(int)
        late = np.arange(S)[None, :] < dsub[:, None]
        ctrl = np.where(late[:, :, None], self.prev_target[:, None, :], target[:, None, :])
        self.prev_target = target
        tr = self.be.step(ctrl)
        K = T.n_slots(spec)
        t0 = self.ts["t"]
        self.ts = T.tracker_capture(np, spec, self.ts, tr["bpos"], t0, self.D.n((n, K, 3)), self.D.u((n, K)))
        self.ts, rew, done, credit = T.judge_and_reward(np, spec, self.ts, tr["bpos"], tr["bvel"], tr["tpos"],
                                                        tr["tvel"], action)
        self.tool_p, self.tool_v = tr["tpos"][:, -1], tr["tvel"][:, -1]
        info = {"credits": [], "runs": []}
        if done.any():
            for i in np.nonzero(done)[0]:
                c = float(credit[i])
                info["credits"].append(c)
                self.attempts[i].append(c)
                if len(self.attempts[i]) == spec.K:
                    info["runs"].append(run_score(self.attempts[i]))
                    self.attempts[i] = []
            self.reset_envs(done)
        return self.observe(), rew.astype(np.float32), done, info


def expert_r1(env):
    """Scripted R1-trap expert (privileged: reads the launcher's release point and velocity, as a teacher may; the
    student policy sees only the tracker). Puts the padded blocker across the ball's straight rolling line just
    downstream of the trap band's middle, so the ball dies against the pad inside the band. Returns the policy action
    (the env maps action * ACT_SCALE + low-pass to the stage target offset from home)."""
    ts, home = env.ts, env.be.home
    p0, v0 = ts["p0"], ts["v0"]
    r = env.spec.ball.radius
    front = np.abs(v0[:, 0]) >= np.abs(v0[:, 1])
    vx = np.where(np.abs(v0[:, 0]) < 1e-6, -1e-6, v0[:, 0])
    vy = np.where(np.abs(v0[:, 1]) < 1e-6, 1e-6, v0[:, 1])
    # front balls (moving -x): ball center stops at x_s; blocker (x half 0.012) just beyond it
    x_s = env.spec.r1_stop_x      # 0.45 (1A spec) just inside the band's entry edge (x 0.50): the attempt clock (4 s) is tight for slow balls
    y_at = p0[:, 1] + (x_s - p0[:, 0]) * vy / vx
    tgt_front = np.stack([np.full_like(y_at, x_s - r - 0.012 - 0.002), y_at], -1)
    # side balls (moving +-y): ball center stops just after entering the band; blocker end face (y half 0.05) beyond it
    y_s = -np.sign(vy) * env.spec.r1_stop_y   # 0.20 (1A spec); just inside the entry edge |y| = 0.25
    x_at = p0[:, 0] + (y_s - p0[:, 1]) * vx / vy
    tgt_side = np.stack([x_at, y_s + np.sign(vy) * (r + 0.05 + 0.002)], -1)
    tgt = np.where(front[:, None], tgt_front, tgt_side)
    off = tgt - home[None, :2]
    return off / env.scale[None, :]


def expert_r2(env, z_mouth_below=0.03):
    """Scripted R2-catch expert (privileged: the launcher's release state). Predicts the flight with gravity and
    quadratic drag (the scene's fluid coefficients; Magnus ignored) by explicit integration, puts the cup mouth under
    the point where the descending ball crosses min(apex - 2 cm, home z + 10 cm), and waits there."""
    from .task import CUP_MOUTH
    ts, home, b = env.ts, env.be.home, env.spec.ball
    cache = getattr(env, "_exp2_cache", None)       # depends only on the release state: recompute changed rows only
    P0, V0 = ts["p0"], ts["v0"]
    if cache is not None and cache[0].shape == P0.shape:
        rows = ~(np.all(cache[0] == P0, axis=1) & np.all(cache[1] == V0, axis=1))
        tgt_all = cache[3].copy()
    else:
        rows = np.ones(len(P0), bool)
        tgt_all = np.zeros((len(P0), 3))
    if rows.any():
        p = P0[rows].astype(float).copy(); v = V0[rows].astype(float).copy()
        g = np.array([0.0, 0.0, -9.81])
        k = (0.5 * 1.225 * np.pi * b.radius ** 2 * 0.47 / b.mass) if env.spec.air else 0.0
        z_apex = p[:, 2] + np.maximum(v[:, 2], 0) ** 2 / (2 * 9.81)
        z_c = np.minimum(z_apex - 0.02, home[2] + 0.10)
        hit = np.zeros(len(p), bool); xy = p[:, :2].copy(); dt = 0.005
        for _ in range(800):
            sp = np.linalg.norm(v, axis=1, keepdims=True)
            v_new = v + (g - k * sp * v) * dt
            p_new = p + v_new * dt
            cross = (~hit) & (v_new[:, 2] < 0) & (p_new[:, 2] <= z_c)
            xy[cross] = p_new[cross, :2]; hit |= cross
            p, v = p_new, v_new
            if hit.all():
                break
        tgt_all[rows] = np.concatenate([xy, (z_c - z_mouth_below - CUP_MOUTH)[:, None]], -1)
    tgt = tgt_all
    act = (tgt - home[None, :]) / env.scale[None, :]
    env._exp2_cache = (P0.copy(), V0.copy(), act, tgt_all)
    return act
