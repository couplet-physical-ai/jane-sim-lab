"""R4-floor, first paddle rung (ladder.md R4: one hit with a mounted paddle onto floor target rings), stand-in robot,
CPU / numpy, batched over N envs. The ball-paddle impact is judged by the CALIBRATED EVENT BOUNCE LAW (P-1 fallback (ii),
prereg Amendment 15: event law for ball-paddle impacts ONLY, labelled on every card; a full-rate second-engine sample
cross-check beside every eval: tools/paddle_xcheck.py).

World (all named stand-ins / working values, unverified unless cited):
- Ball: table-tennis, r 20 mm, m 2.7 g, hollow shell (a = 2/3). Air: quadratic drag Cd 0.5 and the trainer's Magnus
  form +0.15 rho V (w x v) (7.8.5's working value; unverified for this ball), integrated semi-implicitly at 2 kHz.
- Launch (slow tier, ladder 1.5): launcher x 2.0-2.6, |y| <= 0.3, z 0.25-0.50 above the table; aimed at a hit point
  x 0.35-0.55, |y| <= 0.2, z 0.25-0.45 with flight time 0.55-0.80 s (~2.5-4 m/s); spin 0-20 rad/s about a random axis;
  release jitter 0-0.2 s.
- Robot: the Cartesian-stage stand-in (scene.py's, here as its servo law: 1 kg, kp 1600 N/m, critically damped) carrying
  a mounted paddle (H2), a disc face r 75 mm, with pitch / yaw attitude servos (first order, 40 ms). The face is the
  event-law plane; the blade's edge and rim are NOT modelled (a ball outside the face disc passes: named gap). The paddle
  feels no reaction (2.7 g ball on a 1 kg stage: named approximation).
- Impact (event law, dyntrain/event_law.resolve_plane): rigid Coulomb slide-or-roll map, e(v_n) = 0.99 - 0.0306 v_n,
  mu 0.6: the SAME literature targets the judge friction calibration used (calib/friction_fit.py SURF["rubber"]:
  Inaba et al. 2017 line via sim-fidelity 1.1, mu from sim-fidelity 4.1.5). Calibrated against literature values
  only: no measured paddle-rubber curve exists (sim-fidelity 1.4 row: e ~0.75-0.9 on rubber-and-sponge is an
  unverified range). G3 stays OPEN for the paddle.
- Judge: first landing after the hit: the floor (z -0.75) or the table top (x -0.30..1.00, |y| < 0.80, = miss); credit 1
  within 0.15 m of the target centre, 0.5 within 0.30 m, 0 otherwise; 0 for a second paddle touch, a ball that reaches
  the table / floor before any hit, or the time limit (hit point time + 1.5 s). Target centre drawn per attempt on the
  floor, x 1.5-2.0, |y| <= 0.4, given to the policy (goal-conditioned).
- Tracker: the P-4 nominal (200 Hz, 20 ms latency, 2 mm, 1 % dropout); the policy reads only delivered samples.
No limit, clamp or bound anywhere (D103).
"""
import math, os
import numpy as np
from .event_law import resolve_plane, impact_map, e_of_vn
from .spec import Z_T, FLOOR_Z, run_score

R_B, M_B, A_B = 0.020, 0.0027, 2.0 / 3.0
RHO, CD, KM = 1.225, 0.5, 0.15
V_B = 4.0 / 3.0 * math.pi * R_B ** 3
K_DRAG = 0.5 * RHO * CD * math.pi * R_B ** 2 / M_B
K_MAG = KM * RHO * V_B / M_B
E0, E_SLOPE, MU = 0.99, 0.0306, 0.60
FACE_R = 0.075
HOME = np.array([0.30, 0.0, Z_T + 0.30])
PITCH0 = math.radians(30.0)
KP, MS = 1600.0, 1.0
KV = 2.0 * math.sqrt(KP * MS)
TAU_ANG = 0.04
# paddle-table / paddle-floor contact (added 06:3xZ Dec 2 after the plates showed the follow-through passing 0.04-0.35 m
# through the table): a stiff spring-damper on the disc's lowest point against the table top (inside the table's x / y)
# and the floor; a collision, not a limit. The judge fails any attempt in which the paddle touches the table.
K_C, C_C = 2.0e4, 2.0 * math.sqrt(2.0e4 * 1.0)
SCALE = np.array([0.35, 0.35, 0.35, 0.9, 0.9])
PHYS_DT, POL_HZ = 0.0005, 50.0
G_ = np.array([0.0, 0.0, -9.81])
TABLE_X, TABLE_Y = (-0.30, 1.00), 0.80
H_HIST, EST_W = 10, 0.3
TR_RATE, TR_LAT, TR_SIG, TR_DROP = 200.0, 0.020, 0.002, 0.01


class Spec:
    K = 5
    family = "r4-floor"
    pace = "slow"


def normal_of(pitch, yaw):
    return np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], -1)


def air_acc(v, w):
    sp = np.linalg.norm(v, axis=-1, keepdims=True)
    return G_ - K_DRAG * sp * v + K_MAG * np.cross(w, v)


class PaddleEnv:
    PACES = {"slow": ((0.55, 0.80), (0.0, 20.0)), "mid": ((0.35, 0.50), (0.0, 60.0)),
             "fast": ((0.16, 0.24), (0.0, 150.0))}   # flight time s, spin rad/s ("fast" = ladder 1.5 real pace: 7-13 m/s)

    def __init__(self, n, seed, act_delay=(0.0, 0.0), pace=None):
        self.pace = pace or os.environ.get("DYN_PADDLE_PACE", "slow")
        self.n, self.nu = n, 5
        self.spec = Spec()
        self.rng = np.random.default_rng(seed)
        self.act_delay = act_delay
        self.S = int(round(1.0 / POL_HZ / PHYS_DT))
        self.B = 64
        # observation switches (defaults = the 7.10 cards' observation, so old weights load and reproduce):
        # DYN_PADDLE_HIST tracker samples (default 10); DYN_PADDLE_ACCFIT=1 adds a free-acceleration LS fit (p, v, a over
        # the last 0.3 s: drag + Magnus visible to the policy); DYN_PADDLE_SPINOBS=1 adds a SPIN SENSOR (named stand-in for
        # a spin-reading perception front end, e.g. logo tracking: the true spin x (1 + 10 % noise) + 5 rad/s noise per
        # axis, delivered from 0.10 s after release, 20 ms late)
        self.hist = int(os.environ.get("DYN_PADDLE_HIST", H_HIST))
        self.accfit = os.environ.get("DYN_PADDLE_ACCFIT", "0") == "1"
        self.spinobs = os.environ.get("DYN_PADDLE_SPINOBS", "0") == "1"
        self.obs_dim = self.hist * 5 + 7 + 3 + 3 + 2 + 5 + 1 + 2 + 1 + (9 if self.accfit else 0) + (4 if self.spinobs else 0)
        self.attempts = [[] for _ in range(n)]
        self.impacts = []          # (v_rel_in [3], w_in [3], n [3], v_rel_out, w_out) per paddle hit, for the cross-check
        self.log_impacts = False
        self.ptouch_log = []
        self.audit_log = []         # per attempt: deepest paddle-table, paddle-floor, ball-at-landing penetration (m), credit
        self.st = {}
        self.reset_envs(np.ones(n, bool))

    # ------------------------------------------------------------------------------------------------------ attempts
    def _draw(self, k):
        r = self.rng
        p0 = np.stack([r.uniform(2.0, 2.6, k), r.uniform(-0.3, 0.3, k), Z_T + r.uniform(0.25, 0.50, k)], -1)
        aim = np.stack([r.uniform(0.35, 0.55, k), r.uniform(-0.2, 0.2, k), Z_T + r.uniform(0.25, 0.45, k)], -1)
        T = r.uniform(*self.PACES[self.pace][0], k)
        v0 = (aim - p0) / T[:, None] - 0.5 * G_[None] * T[:, None]
        ax = r.normal(size=(k, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        w0 = ax * r.uniform(*self.PACES[self.pace][1], k)[:, None]
        tgt = np.stack([r.uniform(1.5, 2.0, k), r.uniform(-0.4, 0.4, k)], -1)
        return dict(p0=p0, v0=v0, w0=w0, T=T, t_rel=r.uniform(0.0, 0.2, k), tgt=tgt,
                    lat=r.uniform(*self.act_delay, k) if self.act_delay[1] > 0 else np.zeros(k),
                    phase=r.uniform(0, 1.0 / TR_RATE, k))

    def reset_envs(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        D = self._draw(k)
        st = self.st
        n, B = self.n, self.B

        def put(name, val, shape=()):
            if name not in st:
                st[name] = np.zeros((n,) + shape, dtype=val.dtype if hasattr(val, "dtype") else float)
            st[name][mask] = val
        for key in ("p0", "v0", "w0", "tgt"):
            put(key, D[key], D[key].shape[1:])
        for key in ("T", "t_rel", "lat", "phase"):
            put(key, D[key])
        put("bp", D["p0"], (3,)); put("bv", np.zeros((k, 3)), (3,)); put("bw", np.zeros((k, 3)), (3,))
        put("pp", np.tile(HOME, (k, 1)), (3,)); put("pv", np.zeros((k, 3)), (3,))
        put("ang", np.tile([PITCH0, 0.0], (k, 1)), (2,))
        put("cmd", np.zeros((k, 5)), (5,)); put("prev_a", np.zeros((k, 5)), (5,))
        put("t", np.zeros(k)); put("released", np.zeros(k, bool)); put("hits", np.zeros(k, int))
        put("ptouch", np.zeros(k, bool)); put("pen_t", np.zeros(k)); put("pen_f", np.zeros(k)); put("bpen", np.zeros(k))
        put("rim", np.zeros(k, int))
        put("done", np.zeros(k, bool)); put("credit", np.zeros(k)); put("land_d", np.full(k, 9.0))
        put("buf_tc", np.full((k, B), -1e3), (B,)); put("buf_td", np.full((k, B), 1e3), (B,))
        put("buf_xyz", np.zeros((k, B, 3)), (B, 3)); put("cap_next", D["phase"].copy())
        if self.spinobs:   # drawn only with the switch on (keeps the default random stream = the 7.10 cards' attempts)
            put("w_meas", D["w0"] * (1.0 + 0.10 * self.rng.standard_normal((k, 1))) + 5.0 * self.rng.standard_normal((k, 3)), (3,))

    # -------------------------------------------------------------------------------------------------- observation
    def observe(self):
        st, n = self.st, self.n
        t = st["t"]
        deliv = st["buf_td"] <= t[:, None]
        score = np.where(deliv, st["buf_tc"], -1e3)
        order = np.argsort(score, axis=1)[:, -self.hist:]
        sc = np.take_along_axis(score, order, 1)
        xyz = np.take_along_axis(st["buf_xyz"], order[:, :, None], 1) - HOME
        good = sc > -1e2
        age = np.where(good, t[:, None] - sc, 0.5)
        xyz = np.where(good[:, :, None], xyz, 0.0)
        trk = np.concatenate([xyz, (10 * age)[:, :, None], good[:, :, None].astype(float)], -1).reshape(n, -1)
        tau = st["buf_tc"] - t[:, None]
        w = (deliv & (st["buf_tc"] > -1e2) & (tau > -EST_W)).astype(float)
        Y = st["buf_xyz"] - HOME - 0.5 * G_[None, None] * (tau ** 2)[:, :, None]
        S0, S1, S2 = w.sum(1), (w * tau).sum(1), (w * tau * tau).sum(1)
        Sy, Sty = (w[:, :, None] * Y).sum(1), (w[:, :, None] * tau[:, :, None] * Y).sum(1)
        det = S0 * S2 - S1 * S1
        ok = (S0 >= 3) & (det > 1e-9)
        dets = np.where(ok, det, 1.0)
        v = np.where(ok[:, None], (S0[:, None] * Sty - S1[:, None] * Sy) / dets[:, None], 0.0)
        p = np.where(ok[:, None], (Sy - v * S1[:, None]) / np.where(S0 > 0, S0, 1.0)[:, None], 0.0)
        o = [trk, p, 0.3 * v, (S0 / 20.0)[:, None], st["pp"] - HOME, 0.3 * st["pv"], st["ang"] - [PITCH0, 0.0],
             st["prev_a"], t[:, None], st["tgt"] - [1.75, 0.0], (st["hits"] > 0)[:, None].astype(float)]
        if self.accfit:
            # weighted LS of x(tau) = p + v tau + 0.5 a tau^2 per axis (free a): the 3x3 normal equations solved batched
            Yr = st["buf_xyz"] - HOME
            S3, S4 = (w * tau ** 3).sum(1), (w * tau ** 4).sum(1)
            M = np.stack([np.stack([S0, S1, 0.5 * S2], -1), np.stack([S1, S2, 0.5 * S3], -1),
                          np.stack([0.5 * S2, 0.5 * S3, 0.25 * S4], -1)], -2)           # [n, 3, 3]
            rhs = np.stack([(w[:, :, None] * Yr).sum(1), (w[:, :, None] * tau[:, :, None] * Yr).sum(1),
                            0.5 * (w[:, :, None] * (tau ** 2)[:, :, None] * Yr).sum(1)], 1)   # [n, 3, 3 axes]
            ok3 = (S0 >= 6) & (np.abs(np.linalg.det(M)) > 1e-12)
            Ms = np.where(ok3[:, None, None], M, np.eye(3)[None])
            sol = np.linalg.solve(Ms, rhs)                                                     # [n, 3 (p v a), 3 axes]
            sol = np.where(ok3[:, None, None], sol, 0.0)
            o += [sol[:, 0], 0.3 * sol[:, 1], 0.1 * (sol[:, 2] - G_)]
        if self.spinobs:
            seen = (st["released"] & (t - st["t_rel"] >= 0.10 + TR_LAT))[:, None]
            o += [np.where(seen, st["w_meas"] / 50.0, 0.0), seen.astype(float)]
        return np.concatenate(o, -1).astype(np.float32)

    # --------------------------------------------------------------------------------------------------------- step
    def step(self, action):
        st, n, S, dt = self.st, self.n, self.S, PHYS_DT
        a = np.asarray(action, float)
        new_cmd = a * SCALE
        old_cmd = st["cmd"].copy()
        dsub = np.round(st["lat"] / dt).astype(int)
        rew = np.zeros(n)
        live0 = ~st["done"]
        for k in range(S):
            t = st["t"]
            # release
            rel_now = (~st["released"]) & (t >= st["t_rel"])
            st["bv"] = np.where(rel_now[:, None], st["v0"], st["bv"])
            st["bw"] = np.where(rel_now[:, None], st["w0"], st["bw"])
            st["released"] |= rel_now
            # tracker capture (200 Hz with a per-env phase): one sample per due slot
            due = st["cap_next"] <= t
            if due.any():
                idx = np.nonzero(due)[0]
                meas = st["bp"][idx] + TR_SIG * self.rng.standard_normal((len(idx), 3))
                keep = self.rng.random(len(idx)) >= TR_DROP
                for name, val in (("buf_tc", np.where(keep, t[idx], -1e3)), ("buf_td", np.where(keep, t[idx] + TR_LAT, 1e3))):
                    st[name][idx] = np.concatenate([st[name][idx, 1:], val[:, None]], 1)
                st["buf_xyz"][idx] = np.concatenate([st["buf_xyz"][idx, 1:], meas[:, None]], 1)
                st["cap_next"][idx] += 1.0 / TR_RATE
            # command: ramp from the old to the new setpoint over the decision, starting when it lands (latency)
            f = np.clip((k + 1 - dsub) / np.maximum(S - dsub, 1), 0.0, 1.0)
            c = old_cmd + f[:, None] * (new_cmd - old_cmd)
            tgt_p = HOME + c[:, :3]
            tgt_a = np.array([PITCH0, 0.0]) + c[:, 3:]
            # paddle servo (semi-implicit), attitude first order
            acc = (KP * (tgt_p - st["pp"]) - KV * st["pv"]) / MS
            nrm0 = normal_of(st["ang"][:, 0], st["ang"][:, 1])
            low = st["pp"][:, 2] - FACE_R * np.sqrt(np.maximum(1.0 - nrm0[:, 2] ** 2, 0.0)) - 0.004   # disc's lowest point
            over_tab = (st["pp"][:, 0] > TABLE_X[0] - FACE_R) & (st["pp"][:, 0] < TABLE_X[1] + FACE_R) & \
                       (np.abs(st["pp"][:, 1]) < TABLE_Y + FACE_R)
            pen_t = np.where(over_tab, np.maximum(Z_T - low, 0.0), 0.0)
            pen_f = np.maximum(FLOOR_Z - low, 0.0)
            pen = pen_t + pen_f
            fc = np.where(pen > 0, K_C * pen - C_C * np.minimum(st["pv"][:, 2], 0.0), 0.0)
            acc[:, 2] += fc / MS
            touch_t = (pen_t > 0) & ~st["done"]
            st["ptouch"] = st["ptouch"] | touch_t
            live_a = ~st["done"]
            st["pen_t"] = np.where(live_a, np.maximum(st["pen_t"], pen_t), st["pen_t"])   # contact audit (Amendment 16)
            st["pen_f"] = np.where(live_a, np.maximum(st["pen_f"], pen_f), st["pen_f"])
            st["pv"] = st["pv"] + acc * dt
            pp_prev = st["pp"].copy()
            st["pp"] = st["pp"] + st["pv"] * dt
            st["ang"] = st["ang"] + (tgt_a - st["ang"]) * (dt / TAU_ANG)
            # ball flight (semi-implicit), held before release
            rel = st["released"][:, None]
            bp_prev, bv_prev = st["bp"].copy(), st["bv"].copy()
            bv = st["bv"] + air_acc(st["bv"], st["bw"]) * dt
            bp = st["bp"] + bv * dt
            bv = np.where(rel, bv, 0.0); bp = np.where(rel, bp, st["p0"])
            # paddle face event (event law): face centre, normal, face velocity
            nrm = normal_of(st["ang"][:, 0], st["ang"][:, 1])
            live = ~st["done"] & st["released"]
            p_o, v_o, w_o, hit, J = resolve_plane(np, bp_prev, bv_prev, bp, bv, st["bw"], dt, pp_prev, nrm, st["pv"],
                                                  R_B, E0, E_SLOPE, MU, A_B, active=live)
            # only inside the face disc (the contact point's in-plane distance from the centre)
            cp = p_o - R_B * nrm
            off = cp - st["pp"] - ((cp - st["pp"]) * nrm).sum(-1, keepdims=True) * nrm
            offn = np.linalg.norm(off, axis=1)
            rimx = hit & (offn > FACE_R) & (offn <= FACE_R + R_B)      # over the unmodelled rim: a FAULT (09:4xZ Dec 2)
            st["rim"] = st["rim"] + rimx
            hit = hit & (offn <= FACE_R)
            if self.log_impacts and hit.any():
                for i in np.nonzero(hit)[0]:
                    vin = bv_prev[i] - st["pv"][i]
                    self.impacts.append((vin, st["bw"][i].copy(), nrm[i], v_o[i] - st["pv"][i], w_o[i].copy()))
            h_ = hit[:, None]
            st["bp"] = np.where(h_, p_o, bp); st["bv"] = np.where(h_, v_o, bv); st["bw"] = np.where(h_, w_o, st["bw"])
            first = hit & (st["hits"] == 0)
            rew += np.where(first, 1.0, 0.0)
            st["hits"] = st["hits"] + hit
            # judge
            z = st["bp"][:, 2] - R_B
            over_t = (st["bp"][:, 0] > TABLE_X[0]) & (st["bp"][:, 0] < TABLE_X[1]) & (np.abs(st["bp"][:, 1]) < TABLE_Y)
            land_t = live & over_t & (z <= Z_T)
            land_f = live & (z <= FLOOR_Z)
            two = live & (st["hits"] >= 2)
            t_since = t - st["t_rel"]
            late = live & (t_since > st["T"] + 1.5)
            d = np.linalg.norm(st["bp"][:, :2] - st["tgt"], axis=1)
            cr = np.where(land_f & (st["hits"] == 1), np.where(d <= 0.15, 1.0, np.where(d <= 0.30, 0.5, 0.0)), 0.0)
            bpen_now = np.where(land_f, FLOOR_Z - z, np.where(land_t, Z_T - z, 0.0))
            st["bpen"] = np.where(live, np.maximum(st["bpen"], bpen_now), st["bpen"])
            ptab = live & st["ptouch"]                          # judge check (labelled): paddle touched the table -> fail
            cr = np.where(ptab, 0.0, cr)
            rimf = live & (st["rim"] > 0)
            cr = np.where(rimf, 0.0, cr)
            end = land_t | land_f | two | late | ptab | rimf
            newly = end & ~st["done"]
            st["credit"] = np.where(newly, cr, st["credit"])
            st["land_d"] = np.where(newly & land_f & (st["hits"] == 1), d, st["land_d"])
            rew += np.where(newly, 10.0 * cr + np.where((st["hits"] == 1) & land_f, 2.0 * np.exp(-d / 0.3), 0.0)
                            - np.where(cr == 0, 1.0, 0.0), 0.0)
            st["done"] = st["done"] | end
            st["t"] = t + dt
            if getattr(self, "rec_fn", None) is not None:   # plates: the recorder picks its frames (every 2 ms + the end)
                self.rec_fn(self, k, bp_prev)
        st["cmd"] = new_cmd
        rew -= 0.01 * ((a - st["prev_a"]) ** 2).sum(-1)
        st["prev_a"] = a
        done = st["done"] & live0
        info = {"credits": [], "ptouch": []}
        for i in np.nonzero(done)[0]:
            c = float(st["credit"][i])
            info["credits"].append(c)
            info["ptouch"].append(bool(st["ptouch"][i]))
            self.ptouch_log.append(bool(st["ptouch"][i]))
            self.audit_log.append((float(st["pen_t"][i]), float(st["pen_f"][i]), float(st["bpen"][i]), c, int(st["rim"][i])))
            self.attempts[i].append(c)
            if len(self.attempts[i]) == self.spec.K:
                self.attempts[i] = []
        self.steps_done = getattr(self, "steps_done", 0) + n
        if done.any():
            self.reset_envs(done)
        return self.observe(), rew.astype(np.float32), done, info


# ------------------------------------------------------------------------------------------------------- expert
def _predict(p, v, w, t_end, dt=0.002):
    """Privileged flight prediction (true drag / Magnus / spin) -> times, positions, velocities [N, K, 3]."""
    K = int(t_end / dt)
    P, V = np.zeros(p.shape[:1] + (K, 3)), np.zeros(p.shape[:1] + (K, 3))
    for k in range(K):
        v = v + air_acc(v, w) * dt
        p = p + v * dt
        P[:, k], V[:, k] = p, v
    return (np.arange(K) + 1) * dt, P, V


def expert_paddle(env, x_hit=0.50, T_out=0.65, iters=6, z_min=0.15):
    """Scripted R4-floor expert (privileged: the launch state, the true air model and the event law's parameters).
    Hit point = where the ball crosses x = x_hit; desired outgoing velocity = the drag-free ballistic arc to the target in
    T_out; paddle normal and normal speed solved through the event law's impact map by fixed-point correction (exact
    for a frictionless face, a few iterations with friction and spin); then a moving setpoint that passes the contact
    point at the hit time with the face's required velocity (the servo's ramp lag kv / kp compensated)."""
    st = env.st
    cache = getattr(env, "_xp_cache", None)
    key = st["p0"].copy(), st["v0"].copy(), st["tgt"].copy()
    if cache is not None and cache[0][0].shape == key[0].shape:
        rows = ~(np.all(cache[0][0] == key[0], 1) & np.all(cache[0][2] == key[2], 1))
        plan = {k: v.copy() for k, v in cache[1].items()}
    else:
        rows = np.ones(env.n, bool)
        plan = {"th": np.zeros(env.n), "pc": np.tile(HOME, (env.n, 1)), "nrm": np.tile([1.0, 0, 0], (env.n, 1)), "u": np.zeros(env.n)}
    if rows.any():
        idx = np.nonzero(rows)[0]
        ts, P, V = _predict(st["p0"][idx], st["v0"][idx], st["w0"][idx], 1.2)
        cond = (P[:, :, 0] <= x_hit) | (P[:, :, 2] <= Z_T + z_min)     # the hit zone: reached x_hit, or low over the table
        j = np.argmax(cond, axis=1)
        j = np.where(cond[np.arange(len(idx)), j], j, len(ts) - 1)
        ph, vh = P[np.arange(len(idx)), j], V[np.arange(len(idx)), j]
        th = ts[j]
        goal = np.concatenate([st["tgt"][idx], np.full((len(idx), 1), FLOOR_Z + R_B)], 1)
        vdes = (goal - ph) / T_out - 0.5 * G_[None] * T_out
        vd = vdes.copy()
        w = st["w0"][idx]
        for _ in range(iters):
            nrm = (vd - vh); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            e = e_of_vn(np, np.abs((vh * nrm).sum(1)), E0, E_SLOPE)
            u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)      # face speed along n (frictionless solve)
            for _ in range(3):                                                # e depends on the relative normal speed
                e = e_of_vn(np, np.abs(((vh - u[:, None] * nrm) * nrm).sum(1)), E0, E_SLOPE)
                u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)
            fv = u[:, None] * nrm
            vo, _, _ = impact_map(np, vh - fv, w, nrm, R_B, e, np.full(len(idx), MU), A_B)
            vd = vd + (vdes - (vo + fv))
        plan["th"][idx] = th + st["t_rel"][idx]
        plan["pc"][idx] = ph - R_B * nrm
        plan["nrm"][idx] = nrm
        plan["u"][idx] = u
    env._xp_cache = (key, plan)
    t_cmd = st["t"] + 1.0 / POL_HZ                       # the setpoint this decision ramps to (end of the period)
    dtau = t_cmd - plan["th"] + KV / KP
    lead = np.clip(dtau, -0.25, 0.06)                    # plan shape: pre-position 0.25 s before, stop 60 ms after the hit
    tgt = plan["pc"] + (plan["u"] * lead)[:, None] * plan["nrm"]
    nrm = plan["nrm"]
    # the expert's follow-through must not drive the paddle into the table: keep its setpoint's disc 3 cm above it
    # (a plan choice of the scripted controller; the world has the paddle-table contact, nothing is limited)
    low = tgt[:, 2] - FACE_R * np.sqrt(np.maximum(1 - nrm[:, 2] ** 2, 0)) - 0.004
    tgt[:, 2] = tgt[:, 2] + np.maximum(Z_T + 0.03 - low, 0.0)
    pitch = np.arcsin(np.clip(nrm[:, 2], -1, 1))
    yaw = np.arctan2(nrm[:, 1], nrm[:, 0])
    a = np.concatenate([(tgt - HOME) / SCALE[:3], ((pitch - PITCH0) / SCALE[3])[:, None], (yaw / SCALE[4])[:, None]], 1)
    return a
