"""R5 keep-up (ladder.md R5-keepup: bounce the ball on the paddle, each apex inside a height band, the ball staying over
the paddle zone), stand-in robot, CPU / numpy, batched over N envs. Built on the FIXED paddle world of paddleenv.py
(dyn 6fbe9bf: paddle-table and paddle-floor contact on, a paddle-table touch fails the attempt). Ball-paddle impacts by
the CALIBRATED EVENT BOUNCE LAW (prereg Amendment 15, labelled on every card; second-engine full-rate sample cross-check
of the impacts: tools/paddle_xcheck3d.py).

World (named stand-ins / working values, unverified unless cited):
- Ball: table-tennis, r 20 mm, 2.7 g, hollow shell; air: quadratic drag Cd 0.5 + the trainer's Magnus working value
  (paddleenv constants, 2 kHz semi-implicit).
- Robot: the Cartesian-stage stand-in (1 kg, kp 1600 N/m, critically damped) carrying the mounted paddle (H2), a disc
  face r 75 mm, face up at rest (HOME 0.30 m above the table top), two tilt servos (first order, 40 ms). The blade's
  edge and rim are NOT modelled (a ball outside the face disc passes the face plane: counted per attempt as `rim_pass`,
  a named gap; the attempt then ends by the ball reaching the table / floor). No reaction on the paddle (named).
- Impact: event_law.resolve_plane on the face plane inside the disc, e(v_n) = 0.99 - 0.0306 v_n, mu 0.6 (the same
  literature targets as paddleenv: G3 stays OPEN for the paddle).
- Serve (slow tier): the ball released from a holder (no geometry) 0.30-0.50 m above the face, +-40 mm off its centre,
  horizontal speed up to 0.3 m/s, spin 0-20 rad/s about a random axis, release at 0-0.2 s.
- Judge (ladder.md R5-keepup, reads the world only): a LEGAL BOUNCE = a paddle contact followed by an apex (vz turns
  negative) with apex height inside the band (0.30-0.50 m above the face's rest height) and the apex within 0.20 m (xy)
  of the paddle zone's centre (the rest position). Faults end the attempt: apex out of band or zone, a second paddle
  contact before the apex (double touch), a crossing of the face plane over the unmodelled rim (rim crossing, from dyn
  commit of 09:5xZ Dec 2), the ball reaching the table top or the floor, the time limit
  (N x 0.65 s x 1.5 + 1 s). L = legal bounces before the fault, cap N = 20 (the attempt ends at L = N).
  c = log(1 + min(L, N)) / log(1 + N) (ladder 1.4 log form). A paddle-table touch at any time: credit 0 (failed attempt).
- Tracker: the P-4 nominal (200 Hz, 20 ms, 2 mm, 1 % dropout); the policy reads only delivered samples.
No limit, clamp or bound anywhere in the world (D103); the expert's setpoint choice is its plan.
Env switches: DYN_KEEPUP_N (cap, default 20), DYN_KEEPUP_PACE (slow | mid: serve height 0.30-0.50 / 0.50-0.90 m and
spin 0-20 / 0-60 rad/s), DYN_KEEPUP_HIST (tracker samples in the observation, default 16).
"""
import math, os
import numpy as np
from .event_law import resolve_plane, impact_map, e_of_vn
from .spec import Z_T, FLOOR_Z
from .paddleenv import (R_B, A_B, E0, E_SLOPE, MU, FACE_R, KP, MS, KV, TAU_ANG, K_C, C_C, PHYS_DT, POL_HZ, G_,
                        TABLE_X, TABLE_Y, EST_W, TR_RATE, TR_LAT, TR_SIG, TR_DROP, air_acc)

HOME = np.array([0.30, 0.0, Z_T + 0.30])
BAND = (0.30, 0.50)          # apex height above the face's rest height
ZONE_R = 0.20
SCALE = np.array([0.15, 0.15, 0.15, 0.5, 0.5])


class Spec:
    K = 3
    family = "r5-keepup"


def normal_k(ax, ay):
    return np.stack([np.sin(ax) * np.cos(ay), np.sin(ay), np.cos(ax) * np.cos(ay)], -1)


def credit_of(L, N):
    return np.log1p(np.minimum(L, N)) / math.log1p(N)


class KeepUpEnv:
    PACES = {"slow": ((0.30, 0.50), (0.0, 20.0)), "mid": ((0.50, 0.90), (0.0, 60.0))}

    def __init__(self, n, seed, act_delay=(0.0, 0.0), pace=None, N=None):
        self.pace = pace or os.environ.get("DYN_KEEPUP_PACE", "slow")
        self.N = int(N or os.environ.get("DYN_KEEPUP_N", 20))
        self.H = int(os.environ.get("DYN_KEEPUP_HIST", 16))
        self.n, self.nu = n, 5
        self.spec = Spec()
        self.rng = np.random.default_rng(seed)
        self.act_delay = act_delay
        self.S = int(round(1.0 / POL_HZ / PHYS_DT))
        self.B = 64
        self.T_LIM = self.N * 0.65 * 1.5 + 1.0
        self.obs_dim = self.H * 5 + 3 + 3 + 1 + 3 + 3 + 2 + 5 + 2
        self.attempts = [[] for _ in range(n)]
        self.impacts = []
        self.log_impacts = False
        self.ptouch_log, self.L_log, self.fault_log, self.audit_log = [], [], [], []
        self.st = {}
        self.reset_envs(np.ones(n, bool))

    def _draw(self, k):
        r = self.rng
        hz, wr = self.PACES[self.pace]
        p0 = np.stack([HOME[0] + r.uniform(-0.04, 0.04, k), HOME[1] + r.uniform(-0.04, 0.04, k),
                       HOME[2] + R_B + r.uniform(*hz, k)], -1)
        ang = r.uniform(0, 2 * np.pi, k); sp = r.uniform(0, 0.3, k)
        v0 = np.stack([sp * np.cos(ang), sp * np.sin(ang), np.zeros(k)], -1)
        ax = r.normal(size=(k, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        w0 = ax * r.uniform(*wr, k)[:, None]
        return dict(p0=p0, v0=v0, w0=w0, t_rel=r.uniform(0.0, 0.2, k),
                    lat=r.uniform(*self.act_delay, k) if self.act_delay[1] > 0 else np.zeros(k),
                    phase=r.uniform(0, 1.0 / TR_RATE, k))

    def reset_envs(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        D = self._draw(k)
        st, n, B = self.st, self.n, self.B

        def put(name, val, shape=()):
            if name not in st:
                st[name] = np.zeros((n,) + shape, dtype=val.dtype if hasattr(val, "dtype") else float)
            st[name][mask] = val
        for key in ("p0", "v0", "w0"):
            put(key, D[key], (3,))
        for key in ("t_rel", "lat", "phase"):
            put(key, D[key])
        put("bp", D["p0"], (3,)); put("bv", np.zeros((k, 3)), (3,)); put("bw", np.zeros((k, 3)), (3,))
        put("pp", np.tile(HOME, (k, 1)), (3,)); put("pv", np.zeros((k, 3)), (3,))
        put("ang", np.zeros((k, 2)), (2,))
        put("cmd", np.zeros((k, 5)), (5,)); put("prev_a", np.zeros((k, 5)), (5,))
        put("t", np.zeros(k)); put("released", np.zeros(k, bool)); put("hits", np.zeros(k, int))
        put("L", np.zeros(k, int)); put("need_apex", np.zeros(k, bool)); put("fault", np.zeros(k, int))
        put("ptouch", np.zeros(k, bool)); put("pen_t", np.zeros(k)); put("pen_f", np.zeros(k)); put("bpen", np.zeros(k))
        put("rim", np.zeros(k, int)); put("apex_err", np.zeros(k))
        put("done", np.zeros(k, bool)); put("credit", np.zeros(k))
        put("buf_tc", np.full((k, B), -1e3), (B,)); put("buf_td", np.full((k, B), 1e3), (B,))
        put("buf_xyz", np.zeros((k, B, 3)), (B, 3)); put("cap_next", D["phase"].copy())

    def observe(self):
        st, n, H = self.st, self.n, self.H
        t = st["t"]
        deliv = st["buf_td"] <= t[:, None]
        score = np.where(deliv, st["buf_tc"], -1e3)
        order = np.argsort(score, axis=1)[:, -H:]
        sc = np.take_along_axis(score, order, 1)
        xyz = np.take_along_axis(st["buf_xyz"], order[:, :, None], 1) - HOME
        good = sc > -1e2
        age = np.where(good, t[:, None] - sc, 0.5)
        xyz = np.where(good[:, :, None], xyz, 0.0)
        trk = np.concatenate([xyz, (10 * age)[:, :, None], good[:, :, None].astype(float)], -1).reshape(n, -1)
        # LS fit with known gravity over the last EST_W s of delivered samples, but only since the last paddle-face
        # crossing seen in the samples (a bounce breaks the fit): samples older than the newest local z-minimum dropped
        tau = st["buf_tc"] - t[:, None]
        w = (deliv & (st["buf_tc"] > -1e2) & (tau > -EST_W))
        z = st["buf_xyz"][:, :, 2]
        zl = np.where(w, z, 1e3)
        # newest index whose z is a local minimum among valid samples (bounce) -> keep only samples after it
        valid_prev = np.concatenate([np.zeros((n, 1), bool), w[:, :-1]], 1)
        valid_next = np.concatenate([w[:, 1:], np.zeros((n, 1), bool)], 1)
        zp = np.concatenate([np.full((n, 1), 1e3), zl[:, :-1]], 1)
        zn = np.concatenate([zl[:, 1:], np.full((n, 1), 1e3)], 1)
        is_min = w & valid_prev & valid_next & (zl < zp) & (zl <= zn) & (z < HOME[2] + 0.12)
        idx = np.arange(self.B)[None]
        last_min = np.where(is_min, idx, -1).max(1)
        w = (w & (idx >= last_min[:, None])).astype(float)
        Y = st["buf_xyz"] - HOME - 0.5 * G_[None, None] * (tau ** 2)[:, :, None]
        S0, S1, S2 = w.sum(1), (w * tau).sum(1), (w * tau * tau).sum(1)
        Sy, Sty = (w[:, :, None] * Y).sum(1), (w[:, :, None] * tau[:, :, None] * Y).sum(1)
        det = S0 * S2 - S1 * S1
        ok = (S0 >= 3) & (det > 1e-9)
        dets = np.where(ok, det, 1.0)
        v = np.where(ok[:, None], (S0[:, None] * Sty - S1[:, None] * Sy) / dets[:, None], 0.0)
        p = np.where(ok[:, None], (Sy - v * S1[:, None]) / np.where(S0 > 0, S0, 1.0)[:, None], 0.0)
        o = [trk, p, 0.3 * v, (S0 / 20.0)[:, None], st["pp"] - HOME, 0.3 * st["pv"], st["ang"], st["prev_a"],
             st["need_apex"][:, None].astype(float), (st["L"] / self.N)[:, None]]
        return np.concatenate(o, -1).astype(np.float32)

    def step(self, action):
        st, n, S, dt = self.st, self.n, self.S, PHYS_DT
        a = np.asarray(action, float)
        new_cmd = a * SCALE
        old_cmd = st["cmd"].copy()
        dsub = np.round(st["lat"] / dt).astype(int)
        rew = np.zeros(n)
        live0 = ~st["done"]
        zc = HOME[2] + 0.5 * (BAND[0] + BAND[1])
        for k in range(S):
            t = st["t"]
            rel_now = (~st["released"]) & (t >= st["t_rel"])
            st["bv"] = np.where(rel_now[:, None], st["v0"], st["bv"])
            st["bw"] = np.where(rel_now[:, None], st["w0"], st["bw"])
            st["released"] |= rel_now
            due = st["cap_next"] <= t
            if due.any():
                idx = np.nonzero(due)[0]
                meas = st["bp"][idx] + TR_SIG * self.rng.standard_normal((len(idx), 3))
                keep = self.rng.random(len(idx)) >= TR_DROP
                for name, val in (("buf_tc", np.where(keep, t[idx], -1e3)), ("buf_td", np.where(keep, t[idx] + TR_LAT, 1e3))):
                    st[name][idx] = np.concatenate([st[name][idx, 1:], val[:, None]], 1)
                st["buf_xyz"][idx] = np.concatenate([st["buf_xyz"][idx, 1:], meas[:, None]], 1)
                st["cap_next"][idx] += 1.0 / TR_RATE
            f = np.clip((k + 1 - dsub) / np.maximum(S - dsub, 1), 0.0, 1.0)
            c = old_cmd + f[:, None] * (new_cmd - old_cmd)
            tgt_p = HOME + c[:, :3]
            tgt_a = c[:, 3:]
            acc = (KP * (tgt_p - st["pp"]) - KV * st["pv"]) / MS
            nrm0 = normal_k(st["ang"][:, 0], st["ang"][:, 1])
            low = st["pp"][:, 2] - FACE_R * np.sqrt(np.maximum(1.0 - nrm0[:, 2] ** 2, 0.0)) - 0.004
            over_tab = (st["pp"][:, 0] > TABLE_X[0] - FACE_R) & (st["pp"][:, 0] < TABLE_X[1] + FACE_R) & \
                       (np.abs(st["pp"][:, 1]) < TABLE_Y + FACE_R)
            pen_t = np.where(over_tab, np.maximum(Z_T - low, 0.0), 0.0)
            pen_f = np.maximum(FLOOR_Z - low, 0.0)
            pen = pen_t + pen_f
            fc = np.where(pen > 0, K_C * pen - C_C * np.minimum(st["pv"][:, 2], 0.0), 0.0)
            acc[:, 2] += fc / MS
            live_a = ~st["done"]
            st["ptouch"] = st["ptouch"] | ((pen_t > 0) & live_a)
            st["pen_t"] = np.where(live_a, np.maximum(st["pen_t"], pen_t), st["pen_t"])
            st["pen_f"] = np.where(live_a, np.maximum(st["pen_f"], pen_f), st["pen_f"])
            st["pv"] = st["pv"] + acc * dt
            pp_prev = st["pp"].copy()
            st["pp"] = st["pp"] + st["pv"] * dt
            st["ang"] = st["ang"] + (tgt_a - st["ang"]) * (dt / TAU_ANG)
            rel = st["released"][:, None]
            bp_prev, bv_prev = st["bp"].copy(), st["bv"].copy()
            bv = st["bv"] + air_acc(st["bv"], st["bw"]) * dt
            bp = st["bp"] + bv * dt
            bv = np.where(rel, bv, 0.0); bp = np.where(rel, bp, st["p0"])
            nrm = normal_k(st["ang"][:, 0], st["ang"][:, 1])
            live = ~st["done"] & st["released"]
            p_o, v_o, w_o, hit, J = resolve_plane(np, bp_prev, bv_prev, bp, bv, st["bw"], dt, pp_prev, nrm, st["pv"],
                                                  R_B, E0, E_SLOPE, MU, A_B, active=live)
            cp = p_o - R_B * nrm
            off = cp - st["pp"] - ((cp - st["pp"]) * nrm).sum(-1, keepdims=True) * nrm
            offn = np.linalg.norm(off, axis=1)
            rimx = hit & (offn > FACE_R) & (offn <= FACE_R + R_B)   # ball centre crosses the face plane over the rim
            st["rim"] = st["rim"] + rimx
            hit = hit & (offn <= FACE_R)
            if self.log_impacts and hit.any():
                for i in np.nonzero(hit)[0]:
                    vin = bv_prev[i] - st["pv"][i]
                    self.impacts.append((vin, st["bw"][i].copy(), nrm[i], v_o[i] - st["pv"][i], w_o[i].copy()))
            h_ = hit[:, None]
            st["bp"] = np.where(h_, p_o, bp); st["bv"] = np.where(h_, v_o, bv); st["bw"] = np.where(h_, w_o, st["bw"])
            dbl = hit & st["need_apex"]
            st["need_apex"] = st["need_apex"] | hit
            st["hits"] = st["hits"] + hit
            # apex after a hit: vz turned from > 0 to <= 0 in this step
            apex = live & st["need_apex"] & ~hit & (bv_prev[:, 2] > 0) & (st["bv"][:, 2] <= 0)
            hz = st["bp"][:, 2] - HOME[2]
            dxy = np.linalg.norm(st["bp"][:, :2] - HOME[:2], axis=1)
            legal = apex & (hz >= BAND[0]) & (hz <= BAND[1]) & (dxy <= ZONE_R)
            bad_apex = apex & ~legal
            st["L"] = st["L"] + legal
            st["need_apex"] = st["need_apex"] & ~apex
            st["apex_err"] = np.where(apex, np.abs(st["bp"][:, 2] - zc), st["apex_err"])
            rew += np.where(legal, 1.0 + 0.5 * np.exp(-np.abs(st["bp"][:, 2] - zc) / 0.05) + 0.5 * np.exp(-dxy / 0.05), 0.0)
            z = st["bp"][:, 2] - R_B
            over_t = (st["bp"][:, 0] > TABLE_X[0]) & (st["bp"][:, 0] < TABLE_X[1]) & (np.abs(st["bp"][:, 1]) < TABLE_Y)
            land_t = live & over_t & (z <= Z_T)
            land_f = live & (z <= FLOOR_Z)
            bpen_now = np.where(land_f, FLOOR_Z - z, np.where(land_t, Z_T - z, 0.0))
            st["bpen"] = np.where(live, np.maximum(st["bpen"], bpen_now), st["bpen"])
            late = live & (t - st["t_rel"] > self.T_LIM)
            capN = live & (st["L"] >= self.N)
            ptab = live & st["ptouch"]
            # fault code: 1 out of band / zone, 2 double touch, 3 table / floor, 4 time, 5 paddle-table, 6 rim crossing, 9 reached N
            # 6 rim crossing (Hegemon 09:4xZ Dec 2): the rim is not modelled, so a crossing over it ends the attempt
            # as a FAULT at once (it can never be followed by a counted bounce)
            code = np.where(ptab, 5, np.where(rimx & live, 6, np.where(dbl & live, 2, np.where(bad_apex, 1, np.where(land_t | land_f, 3,
                            np.where(late, 4, np.where(capN, 9, 0)))))))
            end = live & (code > 0)
            newly = end & ~st["done"]
            cr = np.where(ptab, 0.0, credit_of(st["L"], self.N))
            st["credit"] = np.where(newly, cr, st["credit"])
            st["fault"] = np.where(newly, code, st["fault"])
            rew += np.where(newly, 10.0 * cr - np.where(code != 9, 1.0, 0.0) - np.where(ptab, 5.0, 0.0), 0.0)
            st["done"] = st["done"] | end
            st["t"] = t + dt
            if getattr(self, "rec_fn", None) is not None:
                self.rec_fn(self, k, bp_prev)
        st["cmd"] = new_cmd
        rew -= 0.01 * ((a - st["prev_a"]) ** 2).sum(-1)
        st["prev_a"] = a
        done = st["done"] & live0
        info = {"credits": [], "L": [], "fault": []}
        for i in np.nonzero(done)[0]:
            c = float(st["credit"][i])
            info["credits"].append(c); info["L"].append(int(st["L"][i])); info["fault"].append(int(st["fault"][i]))
            self.ptouch_log.append(bool(st["ptouch"][i]))
            self.L_log.append(int(st["L"][i]) if not st["ptouch"][i] else 0)
            self.fault_log.append(int(st["fault"][i]))
            self.audit_log.append((float(st["pen_t"][i]), float(st["pen_f"][i]), float(st["bpen"][i]), int(st["rim"][i]), c))
            self.attempts[i].append(c)
            if len(self.attempts[i]) == self.spec.K:
                self.attempts[i] = []
        self.steps_done = getattr(self, "steps_done", 0) + n
        if done.any():
            self.reset_envs(done)
        return self.observe(), rew.astype(np.float32), done, info


# --------------------------------------------------------------------------------------------------------- expert
def _flight(p, v, w, T, dt=0.004):
    K = int(T / dt)
    P, V = np.zeros(p.shape[:1] + (K, 3)), np.zeros(p.shape[:1] + (K, 3))
    for k in range(K):
        v = v + air_acc(v, w) * dt
        p = p + v * dt
        P[:, k], V[:, k] = p, v
    return (np.arange(K) + 1) * dt, P, V


def expert_keepup(env, z_hit_off=0.0, iters=5, apex=None):
    """Scripted R5 keep-up expert (privileged: the TRUE ball state each decision, the true air model, the event law's
    parameters). Plans the next contact where the ball, descending, crosses the face's rest plane (+ z_hit_off); the
    outgoing velocity sends the apex to the band centre over the zone centre (vertical speed by shooting through the
    true air model, horizontal back toward the centre over the predicted flight); paddle normal and normal face speed
    solved through the impact map by fixed-point correction (as expert_paddle); setpoint passes the contact point at
    the hit time with that face velocity (servo lag kv / kp compensated), pre-positioned 0.25 s before, held 60 ms after.
    """
    st, n = env.st, env.n
    apex = 0.5 * (BAND[0] + BAND[1]) if apex is None else apex
    rel = st["released"]
    p = st["bp"].copy()
    v = np.where(rel[:, None], st["bv"], st["v0"])
    w = st["bw"].copy(); w = np.where(rel[:, None], w, st["w0"])
    t_off = np.where(rel, 0.0, np.maximum(st["t_rel"] - st["t"], 0.0))
    ts, P, V = _flight(p, v, w, 1.4)
    zh = HOME[2] + z_hit_off + R_B
    cond = (P[:, :, 2] <= zh) & (V[:, :, 2] < 0)
    j = np.argmax(cond, axis=1)
    found = cond[np.arange(n), j]
    j = np.where(found, j, len(ts) - 1)
    ph, vh = P[np.arange(n), j], V[np.arange(n), j]
    th = st["t"] + t_off + ts[j]
    # desired outgoing velocity: apex height by shooting through the true air (spin after impact approximated by w)
    dh = HOME[2] + apex - ph[:, 2]
    vz = np.sqrt(2 * 9.81 * np.maximum(dh, 0.05)) * 1.05
    T_f = 2 * vz / 9.81
    for _ in range(2):
        vxy = (HOME[:2] - ph[:, :2]) / T_f[:, None]
        _, P2, V2 = _flight(ph, np.concatenate([vxy, vz[:, None]], 1), w, 0.9, dt=0.008)
        top = P2[:, :, 2].max(1)
        vz = vz * np.sqrt(np.maximum(dh, 0.05) / np.maximum(top - ph[:, 2], 0.02))
        T_f = 2 * vz / 9.81 * 0.97
    vdes = np.concatenate([(HOME[:2] - ph[:, :2]) / T_f[:, None], vz[:, None]], 1)
    vd = vdes.copy()
    for _ in range(iters):
        nrm = vd - vh; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        e = e_of_vn(np, np.abs((vh * nrm).sum(1)), E0, E_SLOPE)
        u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)
        for _ in range(3):
            e = e_of_vn(np, np.abs(((vh - u[:, None] * nrm) * nrm).sum(1)), E0, E_SLOPE)
            u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)
        fv = u[:, None] * nrm
        vo, _, _ = impact_map(np, vh - fv, w, nrm, R_B, e, np.full(n, MU), A_B)
        vd = vd + (vdes - (vo + fv))
    pc = ph - R_B * nrm
    t_cmd = st["t"] + 1.0 / POL_HZ
    dtau = t_cmd - th + KV / KP
    lead = np.clip(dtau, -0.25, 0.06)
    tgt = pc + (u * lead)[:, None] * nrm
    tgt = np.where(found[:, None], tgt, HOME)
    ay = np.arcsin(np.clip(nrm[:, 1], -1, 1))
    ax = np.arctan2(nrm[:, 0], nrm[:, 2])
    ax = np.where(found, ax, 0.0); ay = np.where(found, ay, 0.0)
    return np.concatenate([(tgt - HOME) / SCALE[:3], (ax / SCALE[3])[:, None], (ay / SCALE[4])[:, None]], 1)
