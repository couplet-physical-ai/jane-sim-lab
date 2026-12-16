"""The R1 / R2 env fully on the accelerator: launcher, DR, control timing, MJX physics, tracker, judge, reward and
auto-reset in ONE jitted step (task.py's functions with xp = jax.numpy). Only the policy batch (obs in, action out),
reward, done and credit cross to the host. Same interface as VecEnv (observe / step / n / nu / obs_dim / attempts /
spec / scale / be.home / ts['p0'|'v0'] for the expert).

Equivalence with VecEnv (CPU MuJoCo): same task code, same MJCF; random streams differ (jax.random vs numpy), so the
check is statistical (ladder metric of the zero policy and the expert on many attempts), see tools/backend_agree.py.
Air drag: MJX does not apply the ellipsoid fluid model, so with spec.air the scene is built without engine fluid and
drag + Magnus are applied as a body force each sub-step (xfrc_applied) from the same coefficients (named stand-in).
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from . import task as T
from .spec import RungSpec, Z_T, run_score
from .scene import build_mjcf, STAGE_HOME, CONTACTS, solref_direct
from .vecenv import ACTION_ALPHA, ACT_SCALE

RHO, CD_BLUNT, CM = 1.225, 0.235, 0.3   # scene.py fluidcoef: blunt 0.235 (= C_D 0.47 via 1/2 rho A C_D v^2), Magnus 0.3


def _launcher(spec, key, n):
    b = spec.ball
    k = jax.random.split(key, 12)
    U = lambda i, lo, hi, shape=(n,): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)
    if spec.family.startswith("r1"):
        side = jax.random.randint(k[0], (n,), 0, 3)
        y_front = U(1, -0.20, 0.20)
        x_side = U(2, 0.30, 0.50)
        x0 = jnp.where(side == 0, 0.90, x_side)
        y0 = jnp.where(side == 0, y_front, jnp.where(side == 1, 0.60, -0.60))
        tx = U(3, *spec.trap_x)
        ty = U(4, -spec.trap_y, spec.trap_y)
        ang = jnp.arctan2(ty - y0, tx - x0) + jnp.radians(U(5, -15.0, 15.0))
        lo, hi = {"slow": (0.2, 0.5), "mid": (0.5, 1.0), "real": (1.0, 2.0)}[spec.pace]
        sp = U(6, lo, hi)
        v = jnp.stack([sp * jnp.cos(ang), sp * jnp.sin(ang), jnp.zeros(n)], -1)
        p = jnp.stack([x0, y0, jnp.full(n, Z_T + b.radius)], -1)
        w = jnp.stack([-v[:, 1], v[:, 0], jnp.zeros(n)], -1) / b.radius
        t_rel = U(7, 0.0, spec.r1_jitter)
        limit = jnp.full(n, spec.r1_limit, dtype=jnp.float32)
    else:
        p = jnp.stack([U(1, *spec.launch_x), U(2, -spec.launch_y, spec.launch_y), Z_T + U(3, *spec.launch_z)], -1)
        tgt = jnp.stack([U(4, *spec.catch_x), U(5, -spec.catch_y, spec.catch_y), Z_T + U(6, *spec.catch_z)], -1)
        Tf = U(7, *{"slow": (0.6, 0.9), "mid": (0.3, 0.6)}[spec.pace])
        v = (tgt - p) / Tf[:, None] + jnp.stack([jnp.zeros(n), jnp.zeros(n), 0.5 * 9.81 * Tf], -1)
        ax = jax.random.normal(k[8], (n, 3))
        ax = ax / jnp.linalg.norm(ax, axis=-1, keepdims=True)
        w = ax * (2 * math.pi * U(9, *spec.spin_rev_s))[:, None]
        t_rel = U(10, 0.0, spec.r2_jitter)
        limit = Tf + spec.r2_after
    return {"p": p, "v": v, "w": w, "t_rel": t_rel, "limit": limit}


def _dr(spec, key, n, level):
    t = spec.tracker
    nom = {"mass": 1.0, "friction": 1.0, "rolling": 1.0, "restitution_d": 0.0, "sigma_m": t.sigma_m,
           "latency_s": t.latency_s, "dropout": t.dropout, "rate_hz": t.rate_hz, "kp": 1.0, "kv": 1.0,
           "act_delay_s": 0.0, "drop_action": 0.0}
    ks = jax.random.split(key, len(nom))
    out = {}
    for (kname, v0), kk in zip(nom.items(), ks):
        lo, hi = T.DR_FULL[kname]
        lo, hi = v0 + level * (lo - v0), v0 + level * (hi - v0)
        out[kname] = jax.random.uniform(kk, (n,), minval=lo, maxval=hi) if level > 0 else jnp.full((n,), v0, dtype=jnp.float32)
    if spec.act_delay[1] > 0:
        out["act_delay_s"] = jax.random.uniform(jax.random.fold_in(key, 77), (n,), minval=spec.act_delay[0],
                                                maxval=spec.act_delay[1])
    return out


class _Home:
    def __init__(self, home):
        self.home = home


class JaxVecEnv:
    def __init__(self, spec: RungSpec, n: int, seed: int, dr_level: float = 0.0, **_):
        self.spec, self.n, self.dr_level = spec, n, float(dr_level)
        self.rung = spec.family[:2]
        xml = build_mjcf(spec)
        if spec.air:   # engine fluid off; drag + Magnus applied in the step (MJX lacks the ellipsoid model)
            xml = xml.replace('density="1.225" viscosity="1.8e-5"', 'density="0" viscosity="0"')
            if not __import__("os").environ.get("DYN_JAX_EULER"):   # probe switch (23:5xZ): keep the CPU scene's Euler
                xml = xml.replace('integrator="Euler"', 'integrator="implicitfast"')
        m0 = mujoco.MjModel.from_xml_string(xml)
        self.m0 = m0
        self.nu = m0.nu
        self.scale = ACT_SCALE[self.rung]
        self.S = spec.nsub
        self.obs_dim = T.obs_dim(spec)
        self.be = _Home(np.array(STAGE_HOME[self.rung]))
        self.attempts = [[] for _ in range(n)]
        mx = mjx.put_model(m0)
        ball_b = m0.body("ball").id
        pair_t = m0.pair("ball_table").id
        t_c = CONTACTS[self.rung]["table"][0]
        e0 = spec.ball.restitution_table
        home = jnp.asarray(STAGE_HOME[self.rung])
        nu, S, nq = m0.nu, self.S, m0.nq
        dtp = 1.0 / spec.policy_hz
        scale = jnp.asarray(self.scale)
        area = math.pi * spec.ball.radius ** 2
        air = bool(spec.air)
        nom_mass = float(m0.body_mass[ball_b])
        K = T.n_slots(spec)

        def fresh(key):
            k1, k2, k3 = jax.random.split(key, 3)
            L = _launcher(spec, k1, n)
            R = _dr(spec, k2, n, self.dr_level)
            phase = jax.random.uniform(k3, (n,)) / R["rate_hz"]
            ts = T.init_state(jnp, spec, n, L, R, phase)
            ts = {k: (v.astype(jnp.float32) + jnp.zeros((), jnp.float32)) if v.dtype == jnp.float32 else v
                  for k, v in ts.items()}   # strong float32 (weak-typed fills made jit retrace once, 20 s)
            return ts, R

        def fields_of(R):
            f = {}
            f["body_mass"] = jnp.broadcast_to(jnp.asarray(m0.body_mass), (n, m0.nbody)).at[:, ball_b].multiply(R["mass"])
            f["body_inertia"] = jnp.broadcast_to(jnp.asarray(m0.body_inertia), (n, m0.nbody, 3)).at[:, ball_b].multiply(R["mass"][:, None])
            pf = jnp.broadcast_to(jnp.asarray(m0.pair_friction), (n, m0.npair, 5))
            pf = pf.at[:, pair_t, 0:2].multiply(R["friction"][:, None]).at[:, pair_t, 3:5].multiply(R["rolling"][:, None])
            f["pair_friction"] = pf
            # solref for restitution e0 + d: the same direct-mode formula as scene.solref_direct, vectorized
            e = e0 + R["restitution_d"]
            z = -jnp.log(e) / jnp.sqrt(math.pi ** 2 + jnp.log(e) ** 2)
            wn = math.pi / (t_c * jnp.sqrt(1 - z ** 2))
            d = 0.999
            sr = jnp.stack([-wn * wn / d, -2 * z * wn / d], -1)
            f["pair_solref"] = jnp.broadcast_to(jnp.asarray(m0.pair_solref), (n, m0.npair, 2)).at[:, pair_t].set(sr)
            g = jnp.broadcast_to(jnp.asarray(m0.actuator_gainprm), (n,) + m0.actuator_gainprm.shape)
            f["actuator_gainprm"] = g.at[:, :, 0].multiply(R["kp"][:, None])
            bb = jnp.broadcast_to(jnp.asarray(m0.actuator_biasprm), (n,) + m0.actuator_biasprm.shape)
            f["actuator_biasprm"] = bb.at[:, :, 1].multiply(R["kp"][:, None]).at[:, :, 2].multiply(R["kv"][:, None])
            return f

        def physics(fields, d, ctrl):            # one env: ctrl [S, nu]
            m = mx.replace(**fields)

            def body(d, c):
                d = d.replace(ctrl=c)
                if air:
                    v = d.qvel[0:3]
                    # free-joint angular velocity is in the BODY frame: rotate to world (bug until 21:3xZ: the
                    # local w was crossed with the world v, so a spinning ball's Magnus force pointed anywhere)
                    w = d.xmat[ball_b] @ d.qvel[3:6]
                    sp = jnp.sqrt((v ** 2).sum() + 1e-12)
                    f_d = -0.5 * RHO * area * 2 * CD_BLUNT * sp * v
                    f_m = 0.5 * CM * RHO * (4.0 / 3.0 * math.pi * spec.ball.radius ** 3) * jnp.cross(w, v)
                    d = d.replace(xfrc_applied=d.xfrc_applied.at[ball_b, 0:3].set(f_d + f_m))
                d = mjx.step(m, d)
                return d, (d.qpos, d.qvel)
            d, (qs, vs) = jax.lax.scan(body, d, ctrl)
            return d, qs, vs

        vphys = jax.vmap(physics)

        def set_ball(d, mask, qpos7, qvel6):
            mm = mask[:, None]
            return d.replace(qpos=d.qpos.at[:, 0:7].set(jnp.where(mm, qpos7, d.qpos[:, 0:7])),
                             qvel=d.qvel.at[:, 0:6].set(jnp.where(mm, qvel6, d.qvel[:, 0:6])))

        def reset_part(st, mask, key):
            ts, R, d, prev_t, fields = st["ts"], st["R"], st["d"], st["prev_target"], st["fields"]
            fr, Rn = fresh(key)
            ts = T.merge_reset(jnp, ts, fr, mask)
            R = {k: jnp.where(mask, Rn[k], R[k]) for k in R}
            fn = fields_of(R)
            fields = fn
            mm = mask[:, None]
            d = d.replace(qpos=d.qpos.at[:, 7:].set(jnp.where(mm, 0.0, d.qpos[:, 7:])),
                          qvel=d.qvel.at[:, 6:].set(jnp.where(mm, 0.0, d.qvel[:, 6:])))
            _, qpos, qvel, _ = T.ball_override(jnp, spec, ts, 0.0)
            d = set_ball(d, mask, qpos, jnp.zeros_like(qvel))
            prev_t = jnp.where(mm, 0.0, prev_t)
            tool_p = jnp.where(mm, home, st["tool_p"])
            tool_v = jnp.where(mm, 0.0, st["tool_v"])
            return {**st, "ts": ts, "R": R, "d": d, "prev_target": prev_t, "fields": fields,
                    "tool_p": tool_p, "tool_v": tool_v}

        def init(key):
            k1, k2 = jax.random.split(key)
            ts, R = fresh(k1)
            d0 = mjx.make_data(mx)
            d = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), d0)
            st = {"ts": ts, "R": R, "d": d, "prev_target": jnp.zeros((n, nu)), "fields": fields_of(R),
                  "tool_p": jnp.broadcast_to(home, (n, 3)), "tool_v": jnp.zeros((n, 3)), "key": k2}
            return reset_part(st, jnp.ones((n,), bool), k1)

        def observe(st):
            return T.observe(jnp, spec, st["ts"], st["tool_p"], st["tool_v"], st["ts"]["t"]).astype(jnp.float32)

        def step(st, action):
            key, k1, k2, k3, k4 = jax.random.split(st["key"], 5)
            ts, R, d = st["ts"], st["R"], st["d"]
            hold, qpos, qvel, rel_now = T.ball_override(jnp, spec, ts, dtp)
            d = set_ball(d, hold, qpos, qvel)
            ts = {**ts, "released": ts["released"] | rel_now}
            prev = st["prev_target"]
            target = prev + ACTION_ALPHA * (action * scale - prev)
            drop = jax.random.uniform(k1, (n,)) < R["drop_action"]
            target = jnp.where(drop[:, None], prev, target)
            dsub = jnp.round(R["act_delay_s"] / spec.phys_dt).astype(jnp.int32)
            late = jnp.arange(S)[None, :] < dsub[:, None]
            ctrl = jnp.where(late[:, :, None], prev[:, None, :], target[:, None, :])
            d, qs, vs = vphys(st["fields"], d, ctrl)
            tp = jnp.zeros(qs.shape[:2] + (3,)).at[..., :nu].set(qs[..., 7:7 + nu]) + home
            tv = jnp.zeros(qs.shape[:2] + (3,)).at[..., :nu].set(vs[..., 6:6 + nu])
            bpos, bvel = qs[..., :3], vs[..., :3]
            t0 = ts["t"]
            ts = T.tracker_capture(jnp, spec, ts, bpos, t0, jax.random.normal(k2, (n, K, 3)),
                                   jax.random.uniform(k3, (n, K)))
            ts, rew, done, credit = T.judge_and_reward(jnp, spec, ts, bpos, bvel, tp, tv, action)
            st = {**st, "ts": ts, "d": d, "prev_target": target, "tool_p": tp[:, -1], "tool_v": tv[:, -1], "key": key}
            st = reset_part(st, done, k4)
            return st, observe(st), rew.astype(jnp.float32), done, credit

        self._init = jax.jit(init)
        self._step = jax.jit(step)
        self._observe = jax.jit(observe)
        self.st = self._init(jax.random.PRNGKey(seed))

    # ---- VecEnv interface
    @property
    def ts(self):
        return {"p0": np.asarray(self.st["ts"]["p0"]), "v0": np.asarray(self.st["ts"]["v0"])}

    def observe(self):
        return np.asarray(self._observe(self.st))

    def step(self, action):
        self.st, obs, rew, done, credit = self._step(self.st, jnp.asarray(action, dtype=jnp.float32))
        done = np.asarray(done)
        info = {"credits": [], "runs": []}
        if done.any():
            cr = np.asarray(credit)
            for i in np.nonzero(done)[0]:
                c = float(cr[i])
                info["credits"].append(c)
                self.attempts[i].append(c)
                if len(self.attempts[i]) == self.spec.K:
                    info["runs"].append(run_score(self.attempts[i]))
                    self.attempts[i] = []
        return np.asarray(obs), np.asarray(rew), done, info
