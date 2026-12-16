"""The R1 / R2 task definition in ONE place: launcher, tracker observation model (noise, delay, dropout), domain
randomization draws, reward, termination, the judge predicate (attempt credit) and the ladder metric.

Backend-neutral: every function takes `xp` (numpy now, jax.numpy on the GPU trainer) and pure arrays, never mutates its
inputs (only `xp.where`, arithmetic, concatenation, sorting, gathers), and takes its random numbers as arrays drawn by
the caller (`Draw`), so the same code runs under numpy and under jax.jit / vmap. The physics backend hands in the ball
and tool trajectories at physics rate (1 kHz) for each policy step; the judge reads those (the true state), the policy
reads only the tracker samples (ladder.md 1.3: the judge reads the world, the routine reads its sensor).
"""
import math
import numpy as np
from .spec import RungSpec, Z_T, FLOOR_Z
from .scene import STAGE_HOME

TABLE_X = (-0.30, 1.00)
TABLE_Y = 0.80
CUP_R_IN, CUP_H, CUP_MOUTH = 0.075, 0.095, 0.06


class Draw:
    """Random draws for the numpy path. The jax path passes a key-split equivalent with the same methods."""
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def u(self, shape, lo=0.0, hi=1.0):
        return self.g.uniform(lo, hi, size=shape)

    def n(self, shape):
        return self.g.standard_normal(size=shape)

    def i(self, shape, hi):
        return self.g.integers(0, hi, size=shape)


# ---------------------------------------------------------------------------------------------------------------- DR
DR_FULL = {  # public ranges (training-loop.md 2.2); level 0 = nominal point, 1 = these ranges
    "mass": (0.8, 1.2), "friction": (0.5, 2.0), "rolling": (0.5, 2.0), "restitution_d": (-0.1, 0.1),
    "sigma_m": (0.001, 0.005), "latency_s": (0.010, 0.045), "dropout": (0.0, 0.05), "rate_hz": (100.0, 250.0),
    "kp": (0.8, 1.2), "kv": (0.8, 1.2), "act_delay_s": (0.0, 0.030), "drop_action": (0.0, 0.02),
}


def dr_draw(spec: RungSpec, dr: dict, n: int, D: Draw, level: float = 1.0):
    """Per-env DR values. level in [0, 1] widens from the nominal point (the curriculum hook)."""
    t = spec.tracker
    nom = {"mass": 1.0, "friction": 1.0, "rolling": 1.0, "restitution_d": 0.0, "sigma_m": t.sigma_m,
           "latency_s": t.latency_s, "dropout": t.dropout, "rate_hz": t.rate_hz, "kp": 1.0, "kv": 1.0,
           "act_delay_s": 0.0, "drop_action": 0.0}
    out = {}
    for k, v0 in nom.items():
        if k in dr:
            lo, hi = dr[k]
            lo, hi = v0 + level * (lo - v0), v0 + level * (hi - v0)
            out[k] = D.u((n,), lo, hi)
        else:
            out[k] = np.full((n,), v0, dtype=float)
    if spec.act_delay[1] > 0:
        out["act_delay_s"] = D.u((n,), *spec.act_delay)
    return out


# ---------------------------------------------------------------------------------------------------------- launcher
def launcher_draw(spec: RungSpec, n: int, D: Draw):
    """Release state per env (ladder.md 1A). Returns dict of arrays."""
    b = spec.ball
    if spec.family.startswith("r1"):
        side = D.i((n,), 3)
        y_front = D.u((n,), -spec.r1_front_y, spec.r1_front_y)
        x_side = D.u((n,), *spec.r1_side_x)
        x0 = np.where(side == 0, spec.r1_front_x0, x_side)
        y0 = np.where(side == 0, y_front, np.where(side == 1, spec.r1_side_y0, -spec.r1_side_y0))
        tx = D.u((n,), *spec.trap_x)
        ty = D.u((n,), -spec.trap_y, spec.trap_y)
        ang = np.arctan2(ty - y0, tx - x0) + np.radians(D.u((n,), -15.0, 15.0))
        lo, hi = {"slow": (0.2, 0.5), "mid": (0.5, 1.0), "real": (1.0, 2.0)}[spec.pace]
        sp = D.u((n,), lo, hi)
        v = np.stack([sp * np.cos(ang), sp * np.sin(ang), np.zeros(n)], -1)
        p = np.stack([x0, y0, np.full(n, Z_T + b.radius)], -1)
        w = np.stack([-v[:, 1], v[:, 0], np.zeros(n)], -1) / b.radius        # rolling, no slip: w = (z x v) / r
        t_rel = D.u((n,), 0.0, spec.r1_jitter)
        limit = np.full(n, spec.r1_limit)
        aux = np.stack([tx, ty, sp], -1)
    else:
        p = np.stack([D.u((n,), *spec.launch_x), D.u((n,), -spec.launch_y, spec.launch_y),
                      Z_T + D.u((n,), *spec.launch_z)], -1)
        tgt = np.stack([D.u((n,), *spec.catch_x), D.u((n,), -spec.catch_y, spec.catch_y),
                        Z_T + D.u((n,), *spec.catch_z)], -1)
        T = D.u((n,), *{"slow": (0.6, 0.9), "mid": (0.3, 0.6)}[spec.pace])
        v = (tgt - p) / T[:, None] + np.stack([np.zeros(n), np.zeros(n), 0.5 * 9.81 * T], -1)
        ax = D.n((n, 3))
        ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True)
        w = ax * (2 * math.pi * D.u((n,), *spec.spin_rev_s))[:, None]
        t_rel = D.u((n,), 0.0, spec.r2_jitter)
        limit = T + spec.r2_after
        aux = np.concatenate([tgt, T[:, None]], -1)
    return {"p": p, "v": v, "w": w, "t_rel": t_rel, "limit": limit, "aux": aux}


# ---------------------------------------------------------------------------------------------------- task state
def n_slots(spec: RungSpec):
    return int(math.ceil(DR_FULL["rate_hz"][1] / spec.policy_hz)) + 1


def buf_len(spec: RungSpec):
    # enough slots for the history plus the longest latency at the highest rate
    span = max(0.06 + spec.tracker.history / 100.0, spec.tracker.est_window + 0.06)
    return n_slots(spec) * int(math.ceil(span * spec.policy_hz + 2))


def init_state(xp, spec: RungSpec, n: int, L: dict, R: dict, phase):
    B = buf_len(spec)
    nu = 2 if spec.family.startswith("r1") else 3
    z = xp.zeros((n,))
    return {
        "t": z, "released": z > 1, "p0": xp.asarray(L["p"]), "v0": xp.asarray(L["v"]), "w0": xp.asarray(L["w"]),
        "t_rel": xp.asarray(L["t_rel"]), "limit": xp.asarray(L["limit"]),
        "still": z, "off": z, "held": z, "ntable": z, "touched": z > 1, "ntable_at_touch": z,
        "in_table_prev": z > 1, "done": z > 1, "credit": z,
        "phase": xp.asarray(phase), "rate": xp.asarray(R["rate_hz"]), "lat": xp.asarray(R["latency_s"]),
        "sigma": xp.asarray(R["sigma_m"]), "drop": xp.asarray(R["dropout"]),
        "buf_tc": xp.full((n, B), -1e3), "buf_td": xp.full((n, B), 1e3), "buf_xyz": xp.zeros((n, B, 3)),
        "prev_a": xp.zeros((n, nu)),
    }


def merge_reset(xp, ts, fresh, mask):
    """Envs in `mask` take the fresh state (auto-reset), others keep theirs."""
    out = {}
    for k, v in ts.items():
        m = mask.reshape((-1,) + (1,) * (v.ndim - 1))
        out[k] = xp.where(m, fresh[k], v)
    return out


def ball_override(xp, spec: RungSpec, ts, dt_pol):
    """The launcher: before release the ball is held at its release point (a state set on an out-of-contact ball, as a
    real launcher's exit state), at the release step it gets its drawn velocity and spin, after that nothing.
    Returns (mask_set, qpos7, qvel6) for the backend to write before the next physics chunk. Release is quantized
    to the policy step (20 ms at 50 Hz)."""
    n = ts["t"].shape[0]
    hold = ~ts["released"]
    rel_now = hold & (ts["t"] + dt_pol > ts["t_rel"])
    quat = xp.concatenate([xp.ones((n, 1)), xp.zeros((n, 3))], -1)
    qpos = xp.concatenate([ts["p0"], quat], -1)
    vel = xp.where(rel_now[:, None], ts["v0"], 0.0)
    ang = xp.where(rel_now[:, None], ts["w0"], 0.0)
    return hold, qpos, xp.concatenate([vel, ang], -1), rel_now


# ------------------------------------------------------------------------------------------------- tracker + obs
def tracker_capture(xp, spec: RungSpec, ts, bpos, t0, noise, unif):
    """Samples captured during [t0, t0 + dt_pol): fixed slot count, each slot valid if its capture time falls inside.
    bpos: [N, S, 3] ball positions at the end of each physics sub-step. noise [N, K, 3], unif [N, K]."""
    K = n_slots(spec)
    S = bpos.shape[1]
    dtp = 1.0 / spec.policy_hz
    rate = ts["rate"][:, None]
    j0 = xp.ceil((t0[:, None] - ts["phase"][:, None]) * rate)
    tc = ts["phase"][:, None] + (j0 + xp.arange(K)[None, :]) / rate                    # [N, K]
    valid = tc < (t0[:, None] + dtp)
    idx = xp.floor((tc - t0[:, None]) / spec.phys_dt).astype(int)
    idx = xp.where(idx < 0, 0, xp.where(idx > S - 1, S - 1, idx))                   # index safety, not a bound
    xyz = xp.take_along_axis(bpos, idx[:, :, None], axis=1) + noise * ts["sigma"][:, None, None]
    ok = valid & (unif >= ts["drop"][:, None])
    td = xp.where(ok, tc + ts["lat"][:, None], 1e3)
    tc = xp.where(ok, tc, -1e3)
    return {**ts,
            "buf_tc": xp.concatenate([ts["buf_tc"][:, K:], tc], 1),
            "buf_td": xp.concatenate([ts["buf_td"][:, K:], td], 1),
            "buf_xyz": xp.concatenate([ts["buf_xyz"][:, K:], xyz], 1)}


def observe(xp, spec: RungSpec, ts, tool_p, tool_v, t_now):
    """Policy observation: the last H DELIVERED tracker samples (position relative to the stage home, age, valid flag),
    tool position / velocity, previous action, time since the attempt started."""
    H = spec.tracker.history
    rung = spec.family[:2]
    home = xp.asarray(np.array(STAGE_HOME[rung]))
    deliv = ts["buf_td"] <= t_now[:, None]
    score = xp.where(deliv, ts["buf_tc"], -1e3)
    order = xp.argsort(score, axis=1)[:, -H:]
    sc = xp.take_along_axis(score, order, axis=1)
    xyz = xp.take_along_axis(ts["buf_xyz"], order[:, :, None], axis=1) - home
    good = sc > -1e2
    age = xp.where(good, t_now[:, None] - sc, 0.5)
    xyz = xp.where(good[:, :, None], xyz, 0.0)
    trk = xp.concatenate([xyz, (10.0 * age)[:, :, None], good[:, :, None].astype(xyz.dtype)], -1).reshape(xyz.shape[0], -1)
    parts = [trk, tool_p - home, 0.3 * tool_v, ts["prev_a"], t_now[:, None]]
    W = spec.tracker.est_window
    if W > 0:
        # least-squares constant-velocity fit over the samples delivered in the last W s (sensor data only, no
        # privileged state): p_hat(t_now), v_hat, sample count. Weighted normal equations, per axis.
        tau = ts["buf_tc"] - t_now[:, None]
        w = (deliv & (ts["buf_tc"] > -1e2) & (tau > -W)).astype(xyz.dtype)
        S0 = w.sum(1)
        S1 = (w * tau).sum(1)
        S2 = (w * tau * tau).sum(1)
        Y = ts["buf_xyz"] - home
        Sy = (w[:, :, None] * Y).sum(1)
        Sty = (w[:, :, None] * tau[:, :, None] * Y).sum(1)
        det = S0 * S2 - S1 * S1
        ok = (S0 >= 3) & (det > 1e-9)
        dets = xp.where(ok, det, 1.0)
        v = xp.where(ok[:, None], (S0[:, None] * Sty - S1[:, None] * Sy) / dets[:, None], 0.0)
        p = xp.where(ok[:, None], (Sy - v * S1[:, None]) / xp.where(S0 > 0, S0, 1.0)[:, None], 0.0)
        parts += [p, 3.0 * v, (S0 / 20.0)[:, None]]
    return xp.concatenate(parts, -1)


def obs_dim(spec: RungSpec):
    nu = 2 if spec.family.startswith("r1") else 3
    return spec.tracker.history * 5 + 3 + 3 + nu + 1 + (7 if spec.tracker.est_window > 0 else 0)


# ---------------------------------------------------------------------------------------------- judge + reward
def judge_and_reward(xp, spec: RungSpec, ts, bpos, bvel, tpos, tvel, action):
    """Advance the judge over the S physics sub-steps of this policy step (1 kHz, as ladder.md 1.7's judge rate) and
    compute the training reward. Returns (ts, reward, done, credit). Credit is the ladder's attempt credit; it is
    what the metric logs. The reward only shapes training."""
    r = spec.ball.radius
    dt = spec.phys_dt
    S = bpos.shape[1]
    rung = spec.family[:2]
    t0 = ts["t"]
    released = ts["released"]
    still, off, held = ts["still"], ts["off"], ts["held"]
    ntable, touched, n_at = ts["ntable"], ts["touched"], ts["ntable_at_touch"]
    in_prev = ts["in_table_prev"]
    done, credit = ts["done"], ts["credit"]
    fail = done & False
    shaping = xp.zeros_like(t0)
    for k in range(S):                                  # unrolled under jit; S = 20 at 50 Hz / 1 ms
        p, v, tp, tv = bpos[:, k], bvel[:, k], tpos[:, k], tvel[:, k]
        t_since = t0 + (k + 1) * dt - ts["t_rel"]
        over_table = (p[:, 0] > TABLE_X[0]) & (p[:, 0] < TABLE_X[1]) & (xp.abs(p[:, 1]) < TABLE_Y)
        on_table = over_table & (xp.abs(p[:, 2] - (Z_T + r)) < 0.002)
        speed = xp.sqrt((v ** 2).sum(-1))
        floor = p[:, 2] - r < FLOOR_Z + 0.002
        live = released & ~done
        if rung == "r1":
            if spec.family == "r1-zone":
                dz = xp.sqrt((p[:, 0] - spec.zone_c[0]) ** 2 + (p[:, 1] - spec.zone_c[1]) ** 2)
                region = dz <= spec.zone_r[1]
                c_ok = xp.where(dz <= spec.zone_r[0], 1.0, 0.5)
            else:
                region = (p[:, 0] >= spec.trap_x[0]) & (p[:, 0] <= spec.trap_x[1]) & (xp.abs(p[:, 1]) <= spec.trap_y)
                c_ok = xp.ones_like(t0)
            st = live & on_table & (speed < spec.still_speed) & region
            still = xp.where(st, still + dt, 0.0)
            off = xp.where(live & ~on_table, off + dt, 0.0)
            win = live & (still >= spec.still_time) & (t_since <= spec.r1_limit)
            lose = live & ((off > 0.2) | floor | (t_since > spec.r1_limit))
            d_tool = xp.sqrt(((p[:, :2] - tp[:, :2]) ** 2).sum(-1))
            # Reward v3 (19:3xZ). v1 (negative per-step distance / speed terms) taught PPO to END attempts early
            # (return rose -107 -> -24 while credit fell to 0). v2 (positive tool-to-ball proximity, 0.3 / step)
            # taught it to CHASE and push the ball (200 steps x 0.3 = 60 >> the win bonus 10), so the ball never
            # came to rest: credit 0.00 vs the zero policy 0.16. v3: the terminal outcome dominates (win 10 x credit,
            # loss -1); the only dense term rewards what the judge rewards, a slow ball inside the region (<= 0.1
            # per second of attempt), and it cannot be farmed by touching the ball.
            shaping = shaping + xp.where(live & region & on_table, (0.5 / spec.policy_hz) * xp.exp(-speed / 0.03),
                                         0.0) / S
        else:
            rel = p - tp
            rad = xp.sqrt((rel[:, :2] ** 2).sum(-1))
            inside = (rad < CUP_R_IN) & (rel[:, 2] > 0.0) & (rel[:, 2] < CUP_H)
            near = (rad < CUP_R_IN + 0.004 + r + 0.003) & (rel[:, 2] > -r - 0.003) & (rel[:, 2] < CUP_H + r)
            in_tab = over_table & (p[:, 2] - r < Z_T + 0.002)
            onset = in_tab & ~in_prev & live
            in_prev = in_tab
            ntable = ntable + onset
            first_touch = live & near & ~touched
            n_at = xp.where(first_touch, ntable, n_at)
            touched = touched | (live & near)
            allowed = 1 if spec.family == "r2-bounce-catch" else 0
            grammar = live & ~touched & (ntable > allowed)
            rels = xp.sqrt(((v - tv) ** 2).sum(-1))
            hd = live & inside & (rels < spec.held_rel_speed)
            held = xp.where(hd, held + dt, 0.0)
            win = live & (held >= spec.held_time)
            lose = live & (floor | grammar | (t_since > ts["limit"]))
            mouth = tp + xp.asarray(np.array([0.0, 0.0, CUP_MOUTH]))
            d_m = xp.sqrt(((p - mouth) ** 2).sum(-1))
            # v3: dense terms capped at ~1 per second of attempt so the win bonus (10) dominates (no farming)
            shaping = shaping + xp.where(live, (0.5 / spec.policy_hz) * (xp.exp(-d_m / 0.10) + inside), 0.0) / S
        win = win & ~lose
        credit = xp.where(win, c_ok if rung == "r1" else 1.0, credit)
        fail = fail | lose
        done = done | win | lose
    smooth = -0.01 * ((action - ts["prev_a"]) ** 2).sum(-1)
    newly = done & ~ts["done"]
    reward = shaping + smooth + xp.where(newly, 10.0 * credit, 0.0) - xp.where(newly & fail & (credit == 0), 1.0, 0.0)
    ts = {**ts, "still": still, "off": off, "held": held, "ntable": ntable, "touched": touched,
          "ntable_at_touch": n_at, "in_table_prev": in_prev, "done": done, "credit": credit, "prev_a": action,
          "t": t0 + S * dt}
    return ts, reward, newly, credit
