"""R6a-volley WALL RALLY (ladder.md R6, the top rung), stand-in robot, CPU / numpy, batched over N envs. Built from the
keep-up / paddle worlds (keepupenv.py, paddleenv.py: the same Cartesian-stage stand-in, the same mounted paddle, the
same paddle-table / paddle-floor spring-damper contact, the same ball, air and tracker). SLOW pace tier.

World (named stand-ins / working values, unverified unless cited):
- Ball: table-tennis, r 20 mm, 2.7 g, hollow shell; air: quadratic drag Cd 0.5 + the trainer's Magnus working value
  (paddleenv constants), 2 kHz semi-implicit.
- Robot: the Cartesian-stage stand-in (1 kg, kp 1600 N/m, critically damped) carrying the mounted paddle (H2), a disc
  face r 75 mm; rest centre HOME (0.30, 0, 0.35 above the table top), rest face normal pitched 30 deg up toward the
  wall (+x), pitch / yaw servos (first order, 40 ms). The blade's edge and rim are NOT modelled (a crossing of the face
  plane over the rim ends the attempt as a fault). No reaction on the paddle (named). The stage has NO recorded force
  capacity (the peak paddle-table / -floor / -wall contact force is reported; those touches fail the attempt anyway).
- Table: the stage's mount, top at Z_T, x -0.30..1.00, |y| < 0.80 (paddleenv). Floor at FLOOR_Z.
- WALL: a vertical plane x = HOME_x + D facing -x, D drawn per attempt 1.5-2.0 m (slow tier); physical extent |y| <= 1.5 m,
  floor to Z_T + 2.2 m (a ball crossing the plane outside it is a miss). LEGAL AREA (judge-only, no geometry):
  |y| <= 0.60 m, Z_T + 0.25 .. Z_T + 1.60 m.
- Ball-paddle impact: event_law.resolve_plane on the face inside the disc, e(v_n) = 0.99 - 0.0306 v_n, mu 0.6 (Amendment
  15's calibrated event law, literature targets; G3 open for the paddle).
- Ball-WALL bounce: the SAME event law on the wall plane with WALL coefficients = WORKING VALUES: the table-tennis TABLE
  line (calib/friction_fit.py SURF["table"]: e(v_n) = 0.99 - 0.0306 v_n, mu 0.25), i.e. the wall is modelled as a
  table-top board. NO wall-bounce calibration exists (gate G-WALL OPEN: no measured ball-on-wall data; stated on every
  card). Second-engine 3-D cross-check of the wall bounces: tools/wall_xcheck3d.py (MuJoCo native, the table pair).
- Serve (slow tier): a feeder AT the wall: the ball leaves the wall plane at |y| <= 0.3, z Z_T + 0.6..1.1, aimed (drag-free
  ballistic) at a point within +-0.08 m of the paddle's rest centre with horizontal speed 3.0-4.5 m/s, spin 0-20 rad/s
  about a random axis, release at 0-0.2 s.
- PACE (slow tier, stated): serves 3.0-4.5 m/s horizontal; a return is LEGAL only if the ball leaves the paddle at >= 3.0
  m/s (the slow tier's floor; real pace >= 7 m/s is a later tier).
- Judge (ladder.md R6a-volley; reads the world only): grammar serve -> paddle -> wall (legal area) -> paddle -> ...;
  no table / floor contact. L = legal returns = wall contacts inside the legal area, each after exactly one paddle hit
  that left at >= 3.0 m/s. Faults end the attempt: 1 wall contact outside the legal area (or a wall contact without a
  paddle hit before it), 2 a second paddle contact before the wall (double touch), 3 the ball on the table top or the
  floor, 4 the time limit (N x 1.3 s x 1.5 + 1.5 s), 5 a paddle-table / paddle-floor / paddle-wall touch (FAILED attempt,
  credit 0), 6 a rim crossing, 7 a return below the pace floor, 8 the ball passing the wall plane outside the wall.
  Cap N = 20 (the attempt ends at L = N); c = log(1 + min(L, N)) / log(1 + N); K = 3 attempts per episode.
- Stage reach (reported, never enforced): TRAVEL = the drawn stage's working travel box around HOME: x +-0.35 m, y +-0.45 m,
  z Z_T + 0.10 .. Z_T + 0.85 m. Per attempt: max excursion and whether the paddle centre ever left it; per paddle hit:
  inside or not.
- Tracker: the P-4 nominal (200 Hz, 20 ms, 2 mm, 1 % dropout); the policy reads only delivered samples.
No limit, clamp or bound anywhere in the world (D103); the expert's setpoint choice is its plan.
Env switches: DYN_WALL_N (cap, default 20), DYN_WALL_PACE (slow | mid), DYN_WALL_HIST (tracker samples, default 24).

MID tier (train7; ladder.md 1.5: incoming 3.5-7 m/s, spin up to ~60 rad/s): wall 1.2-2.0 m, serves 3.5-7.0 m/s horizontal
from the feeder, serve spin 0-60 rad/s about a random axis, a return is legal only if it leaves the paddle at >= 5.0 m/s
(the expert's planned horizontal speed toward the wall 8.0 m/s), so the rally ball reaches the paddle inside the mid band.
Everything else as the slow tier.

Stage travel JUDGED (train7, Hegemon's ruling; consistent with the joint-range rule): per attempt the paddle carriage's
largest excess beyond TRAVEL (m) is logged; the judge's "travel judged" credit column fails an attempt whose excess is
> 5 mm at any time. Never a bound in the world. Controls-layer option DYN_WALL_TRAVEL_ACT=<margin m>: the ACTION
INTERFACE clips the commanded stage offset into TRAVEL shrunk by the margin (the command, not the model).
Wall-coefficient sensitivity (G-WALL): DYN_WALL_DE (added to the wall's e0), DYN_WALL_DMU (added to the wall's mu);
the privileged expert sees the same (true) values.
"""
import math, os
import numpy as np
from .event_law import resolve_plane, impact_map, e_of_vn
from .spec import Z_T, FLOOR_Z
from .paddleenv import (R_B, A_B, E0, E_SLOPE, MU, FACE_R, KP, MS, KV, TAU_ANG, K_C, C_C, PHYS_DT, POL_HZ, G_,
                        TABLE_X, TABLE_Y, EST_W, TR_RATE, TR_LAT, TR_SIG, TR_DROP, air_acc, normal_of)

HOME = np.array([0.30, 0.0, Z_T + 0.35])
PITCH0 = math.radians(30.0)
SCALE = np.array([0.35, 0.35, 0.35, 0.9, 0.9])
WALL_E0, WALL_SLOPE, WALL_MU = 0.99, 0.0306, 0.25        # WORKING VALUES (table line); G-WALL open
WALL_E0 = WALL_E0 + float(os.environ.get("DYN_WALL_DE", 0.0))     # sensitivity switches (default 0: unchanged)
WALL_MU = WALL_MU + float(os.environ.get("DYN_WALL_DMU", 0.0))
TRAVEL_TOL = 0.005                                     # judge: carriage excess beyond TRAVEL that fails an attempt
WALL_Y, WALL_ZTOP = 1.5, Z_T + 2.2
LEGAL_Y, LEGAL_Z = 0.60, (Z_T + 0.25, Z_T + 1.60)
PACE_MIN = 3.0
TRAVEL = (np.array([-0.35, -0.45, Z_T + 0.10 - HOME[2]]), np.array([0.35, 0.45, Z_T + 0.85 - HOME[2]]))
FAULTS = {0: "none", 1: "wall contact outside the legal area", 2: "double touch", 3: "ball on table / floor",
          4: "time limit", 5: "paddle-table / -floor / -wall touch (failed attempt)", 6: "rim crossing",
          7: "return below the pace floor", 8: "ball past the wall's extent", 9: "reached N"}


class Spec:
    K = 3
    family = "r6a-volley"


def credit_of(L, N):
    return np.log1p(np.minimum(L, N)) / math.log1p(N)


class WallEnv:
    PACES = {"slow": dict(D=(1.5, 2.0), vh=(3.0, 4.5), w=(0.0, 20.0), pace_min=3.0, vx_out=6.0),
             "mid": dict(D=(1.2, 2.0), vh=(3.5, 7.0), w=(0.0, 60.0), pace_min=5.0, vx_out=8.0),
             # REAL pace (train7, PRELIMINARY): serves >= 7 m/s, spin 25-150 rad/s, wall 1.5-2.5 m, returns legal at
             # >= 12 m/s off the paddle (the expert plans 16 m/s toward the wall) so the rally ball comes back near 7 m/s
             # MIDX (train7): the mid tier + the WALL MATERIAL axis (ladder R6 axes): the wall's e0 drawn per attempt
             # within +-0.05 of the working line (unobserved by the learner; the privileged expert knows it)
             "midx": dict(D=(1.2, 2.0), vh=(3.5, 7.0), w=(0.0, 60.0), pace_min=5.0, vx_out=8.0, we0_dr=0.05),
             "real": dict(D=(1.5, 2.5), vh=(7.0, 10.0), w=(25.0, 150.0), pace_min=12.0, vx_out=16.0)}
    # train8: VARIATION INSIDE THE RALLY (candidates for one new tier; the 30-min audit picks one). Each is a base pace +
    # var: "zones" = the legal wall area is ONE zone of a 3 x 2 set, drawn per return (never the same twice in a row) and
    # shown to the policy as the next target; "alt" = the required height band alternates low / high per return (full
    # width); "bad" = every 3rd wall bounce the world perturbs the rebound (speed x U(0.75, 1.25), direction turned by up
    # to +-12 deg in yaw and pitch, +U(0, 60) rad/s spin about a random axis), drawn AT the bounce (nobody knows it ahead).
    for _b in ("slow", "mid"):
        for _v in ("zones", "alt", "bad"):
            PACES[f"{_b}{_v}"] = dict(PACES[_b], var=_v, base=_b)
    del _b, _v
    # train9: R6b's SPIN axis on the R6a wall world (the playback grammar, table bounces, is NOT built): the slow tier with
    # the serve's spin replaced by topspin or backspin (about the y axis, sign drawn) of U(30, 150) rad/s, drawn from the
    # variation stream (the slow serves' own draws are unchanged)
    PACES["slowspin"] = dict(PACES["slow"], spin_tb=(30.0, 150.0))
    # the zone set (y centre, z band above the table top); half width in y 0.20 m: a zone is 0.40 m wide, 0.45-0.55 m tall
    ZONES = [(yc, zb) for zb in ((0.30, 0.75), (0.95, 1.50)) for yc in (-0.40, 0.0, 0.40)]
    ZONE_HW = 0.20
    BAD_K, BAD_SP, BAD_ANG, BAD_W = 3, (0.75, 1.25), math.radians(12.0), 60.0

    def __init__(self, n, seed, act_delay=(0.0, 0.0), pace=None, N=None):
        self.pace = pace or os.environ.get("DYN_WALL_PACE", "slow")
        self.N = int(N or os.environ.get("DYN_WALL_N", 20))
        self.H = int(os.environ.get("DYN_WALL_HIST", 24))
        self.n, self.nu = n, 5
        self.spec = Spec()
        self.rng = np.random.default_rng(seed)
        self.act_delay = act_delay
        self.S = int(round(1.0 / POL_HZ / PHYS_DT))
        self.B = 64
        self.T_LIM = self.N * 1.3 * 1.5 + 1.5
        self.var = self.PACES[self.pace].get("var")
        self.vrng = np.random.default_rng(seed + 7919)      # train8: the variation's own stream (serves unchanged)
        self.obs_dim = self.H * 5 + 3 + 3 + 1 + 3 + 3 + 2 + 5 + 1 + 2 + (5 if self.var else 0)
        self.attempts = [[] for _ in range(n)]
        self.impacts, self.wall_impacts = [], []
        self.log_impacts = False
        self.ptouch_log, self.L_log, self.fault_log, self.audit_log = [], [], [], []
        self.hit_reach_log = []          # per paddle hit: (inside TRAVEL, stage offset xyz)
        self.pace_min = self.PACES[self.pace]["pace_min"]
        self.vx_out = self.PACES[self.pace]["vx_out"]
        ta = os.environ.get("DYN_WALL_TRAVEL_ACT", "")
        self.travel_act = float(ta) if ta else None
        self.pace_log = {"serve": [], "paddle_in_abs": [], "paddle_in_rel": [], "paddle_out": [], "wall_in": [],
                         "spin_at_hit": []}
        self.texc_log = []
        self.zone_log = []               # train8: per legal return of a zones / alt tier: (zone index, wall y, wall z)
        self.st = {}
        self.reset_envs(np.ones(n, bool))

    def _draw(self, k):
        r, P = self.rng, self.PACES[self.pace]
        D = r.uniform(*P["D"], k)
        xw = HOME[0] + D
        p0 = np.stack([xw - R_B - 1e-4, r.uniform(-0.3, 0.3, k), Z_T + r.uniform(0.6, 1.1, k)], -1)
        aim = HOME + np.stack([np.zeros(k), r.uniform(-0.08, 0.08, k), r.uniform(-0.08, 0.08, k)], -1)
        vh = r.uniform(*P["vh"], k)
        T = (p0[:, 0] - aim[:, 0]) / vh
        v0 = (aim - p0) / T[:, None] - 0.5 * G_[None] * T[:, None]
        ax = r.normal(size=(k, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        w0 = ax * r.uniform(*P["w"], k)[:, None]
        if "spin_tb" in P:      # train9: topspin / backspin drawn wide (variation stream)
            sg = np.where(self.vrng.uniform(0, 1, k) < 0.5, -1.0, 1.0)
            w0 = np.stack([np.zeros(k), sg * self.vrng.uniform(*P["spin_tb"], k), np.zeros(k)], -1)
        for _ in range(3):      # the feeder aims through the true air (drag + Magnus): 3 shooting corrections
            p, v = p0.copy(), v0.copy()
            for _s in range(int(T.max() / 0.002) + 1):
                go = (p[:, 0] > aim[:, 0])[:, None]
                v = np.where(go, v + air_acc(v, w0) * 0.002, v)
                p = np.where(go, p + v * 0.002, p)
            v0 = v0 + (aim - p) * np.array([0.0, 1.0, 1.0]) / T[:, None]
        out = dict(p0=p0, v0=v0, w0=w0, xw=xw, t_rel=r.uniform(0.0, 0.2, k),
                   lat=r.uniform(*self.act_delay, k) if self.act_delay[1] > 0 else np.zeros(k),
                   phase=r.uniform(0, 1.0 / TR_RATE, k))
        dr = P.get("we0_dr", 0.0)
        out["we0"] = WALL_E0 + (r.uniform(-dr, dr, k) if dr > 0 else np.zeros(k))   # no extra draw unless the axis is on
        return out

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
        for key in ("t_rel", "lat", "phase", "xw", "we0"):
            put(key, D[key])
        put("bp", D["p0"], (3,)); put("bv", np.zeros((k, 3)), (3,)); put("bw", np.zeros((k, 3)), (3,))
        put("pp", np.tile(HOME, (k, 1)), (3,)); put("pv", np.zeros((k, 3)), (3,))
        put("ang", np.tile([PITCH0, 0.0], (k, 1)), (2,))
        put("cmd", np.zeros((k, 5)), (5,)); put("prev_a", np.zeros((k, 5)), (5,))
        put("t", np.zeros(k)); put("released", np.zeros(k, bool)); put("hits", np.zeros(k, int)); put("walls", np.zeros(k, int))
        put("L", np.zeros(k, int)); put("to_wall", np.zeros(k, bool)); put("fault", np.zeros(k, int))
        put("ptouch", np.zeros(k, bool)); put("pen_t", np.zeros(k)); put("pen_f", np.zeros(k)); put("pen_w", np.zeros(k))
        put("fpk", np.zeros(k)); put("bpen", np.zeros(k)); put("rim", np.zeros(k, int))
        put("exc", np.zeros((k, 3)), (3,)); put("outside", np.zeros(k, bool)); put("vout_min", np.full(k, 99.0))
        put("texc", np.zeros(k))
        put("done", np.zeros(k, bool)); put("credit", np.zeros(k))
        # train8: the CURRENT legal box per env (y lo, y hi, z lo, z hi), the target of the next return; constant (the
        # tier's fixed legal area) unless the tier varies it per return
        put("leg", np.tile([-LEGAL_Y, LEGAL_Y, LEGAL_Z[0], LEGAL_Z[1]], (k, 1)), (4,)); put("zi", np.full(k, -1))
        put("nbad", np.zeros(k, int))
        if self.var in ("zones", "alt"):
            self._new_target(mask)
        put("buf_tc", np.full((k, B), -1e3), (B,)); put("buf_td", np.full((k, B), 1e3), (B,))
        put("buf_xyz", np.zeros((k, B, 3)), (B, 3)); put("cap_next", D["phase"].copy())

    def _new_target(self, mask):
        """train8: draw the next return's legal box for the envs in mask (zones: one of the 6, never the current one; alt:
        the other height band, the first one drawn)."""
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return
        st = self.st
        if self.var == "zones":
            cur = st["zi"][idx]
            z = self.vrng.integers(0, 5, len(idx))
            new = np.where(cur < 0, self.vrng.integers(0, 6, len(idx)), np.where(z >= cur, z + 1, z))
            yc = np.array([self.ZONES[j][0] for j in new]); zb = np.array([self.ZONES[j][1] for j in new])
            st["leg"][idx] = np.stack([yc - self.ZONE_HW, yc + self.ZONE_HW, Z_T + zb[:, 0], Z_T + zb[:, 1]], -1)
        else:
            cur = st["zi"][idx]
            new = np.where(cur < 0, self.vrng.integers(0, 2, len(idx)), 1 - cur)
            zb = np.array([self.ZONES[3 * j][1] for j in new])
            st["leg"][idx] = np.stack([np.full(len(idx), -LEGAL_Y), np.full(len(idx), LEGAL_Y), Z_T + zb[:, 0], Z_T + zb[:, 1]], -1)
        st["zi"][idx] = new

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
        # LS fit with known gravity over the last EST_W s of delivered samples since the newest reversal of x motion
        # (a paddle hit or a wall bounce breaks the fit)
        tau = st["buf_tc"] - t[:, None]
        w = (deliv & (st["buf_tc"] > -1e2) & (tau > -EST_W))
        x = st["buf_xyz"][:, :, 0]
        dx = np.diff(x, axis=1)
        vp = w[:, 1:] & w[:, :-1]
        sgn = np.where(vp, np.sign(dx), 0.0)
        # newest index i (sample) where the step into it has the opposite sign to the step out of it
        flip = np.zeros_like(w)
        flip[:, 1:-1] = (sgn[:, :-1] * sgn[:, 1:] < 0)
        idx = np.arange(self.B)[None]
        last = np.where(flip, idx, -1).max(1)
        w = (w & (idx >= last[:, None])).astype(float)
        Y = st["buf_xyz"] - HOME - 0.5 * G_[None, None] * (tau ** 2)[:, :, None]
        S0, S1, S2 = w.sum(1), (w * tau).sum(1), (w * tau * tau).sum(1)
        Sy, Sty = (w[:, :, None] * Y).sum(1), (w[:, :, None] * tau[:, :, None] * Y).sum(1)
        det = S0 * S2 - S1 * S1
        ok = (S0 >= 3) & (det > 1e-9)
        dets = np.where(ok, det, 1.0)
        v = np.where(ok[:, None], (S0[:, None] * Sty - S1[:, None] * Sy) / dets[:, None], 0.0)
        p = np.where(ok[:, None], (Sy - v * S1[:, None]) / np.where(S0 > 0, S0, 1.0)[:, None], 0.0)
        o = [trk, p, 0.3 * v, (S0 / 20.0)[:, None], st["pp"] - HOME, 0.3 * st["pv"], st["ang"] - [PITCH0, 0.0],
             st["prev_a"], (st["xw"] - HOME[0] - 1.75)[:, None],
             st["to_wall"][:, None].astype(float), (st["L"] / self.N)[:, None]]
        if self.var:    # train8: the next return's target (centre y, centre z above HOME, half sizes) + the bad-ball phase
            lg = st["leg"]
            o += [np.stack([0.5 * (lg[:, 0] + lg[:, 1]), 0.5 * (lg[:, 2] + lg[:, 3]) - HOME[2], 0.5 * (lg[:, 1] - lg[:, 0]),
                            0.5 * (lg[:, 3] - lg[:, 2]), (st["walls"] % self.BAD_K) / self.BAD_K], -1)]
        return np.concatenate(o, -1).astype(np.float32)

    def step(self, action):
        st, n, S, dt = self.st, self.n, self.S, PHYS_DT
        a = np.asarray(action, float)
        new_cmd = a * SCALE
        if self.travel_act is not None:      # CONTROLS LAYER: the command is kept inside the stage's travel box
            m_ = self.travel_act
            new_cmd = new_cmd.copy()
            new_cmd[:, :3] = np.minimum(np.maximum(new_cmd[:, :3], TRAVEL[0] + m_), TRAVEL[1] - m_)
        old_cmd = st["cmd"].copy()
        dsub = np.round(st["lat"] / dt).astype(int)
        rew = np.zeros(n)
        live0 = ~st["done"]
        wn = np.tile([-1.0, 0.0, 0.0], (n, 1))
        zero3 = np.zeros((n, 3))
        for k in range(S):
            t = st["t"]
            rel_now = (~st["released"]) & (t >= st["t_rel"])
            st["bv"] = np.where(rel_now[:, None], st["v0"], st["bv"])
            st["bw"] = np.where(rel_now[:, None], st["w0"], st["bw"])
            st["released"] |= rel_now
            if rel_now.any():
                self.pace_log["serve"] += np.linalg.norm(st["v0"][rel_now], axis=1).tolist()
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
            tgt_a = np.array([PITCH0, 0.0]) + c[:, 3:]
            acc = (KP * (tgt_p - st["pp"]) - KV * st["pv"]) / MS
            nrm0 = normal_of(st["ang"][:, 0], st["ang"][:, 1])
            # paddle-table / -floor / -wall contact (stiff spring-damper on the disc's extreme point; a collision, not a
            # limit; any touch fails the attempt)
            low = st["pp"][:, 2] - FACE_R * np.sqrt(np.maximum(1.0 - nrm0[:, 2] ** 2, 0.0)) - 0.004
            front = st["pp"][:, 0] + FACE_R * np.sqrt(np.maximum(1.0 - nrm0[:, 0] ** 2, 0.0)) + 0.004
            over_tab = (st["pp"][:, 0] > TABLE_X[0] - FACE_R) & (st["pp"][:, 0] < TABLE_X[1] + FACE_R) & \
                       (np.abs(st["pp"][:, 1]) < TABLE_Y + FACE_R)
            pen_t = np.where(over_tab, np.maximum(Z_T - low, 0.0), 0.0)
            pen_f = np.maximum(FLOOR_Z - low, 0.0)
            pen_w = np.maximum(front - st["xw"], 0.0)
            pen = pen_t + pen_f
            fz = np.where(pen > 0, np.maximum(K_C * pen - C_C * np.minimum(st["pv"][:, 2], 0.0), 0.0), 0.0)
            fx = np.where(pen_w > 0, np.maximum(K_C * pen_w + C_C * np.maximum(st["pv"][:, 0], 0.0), 0.0), 0.0)
            acc[:, 2] += fz / MS
            acc[:, 0] -= fx / MS
            live_a = ~st["done"]
            touch = (pen_t > 0) | (pen_f > 0) | (pen_w > 0)
            st["ptouch"] = st["ptouch"] | (touch & live_a)
            st["pen_t"] = np.where(live_a, np.maximum(st["pen_t"], pen_t), st["pen_t"])
            st["pen_f"] = np.where(live_a, np.maximum(st["pen_f"], pen_f), st["pen_f"])
            st["pen_w"] = np.where(live_a, np.maximum(st["pen_w"], pen_w), st["pen_w"])
            st["fpk"] = np.where(live_a, np.maximum(st["fpk"], fz + fx), st["fpk"])
            st["pv"] = st["pv"] + acc * dt
            pp_prev = st["pp"].copy()
            st["pp"] = st["pp"] + st["pv"] * dt
            off = st["pp"] - HOME
            st["exc"] = np.where(live_a[:, None], np.maximum(st["exc"], np.abs(off)), st["exc"])
            st["outside"] = st["outside"] | (live_a & np.any((off < TRAVEL[0]) | (off > TRAVEL[1]), 1))
            tx_ = np.maximum(np.maximum(TRAVEL[0] - off, off - TRAVEL[1]), 0.0).max(1)
            st["texc"] = np.where(live_a, np.maximum(st["texc"], tx_), st["texc"])
            st["ang"] = st["ang"] + (tgt_a - st["ang"]) * (dt / TAU_ANG)
            rel = st["released"][:, None]
            bp_prev, bv_prev = st["bp"].copy(), st["bv"].copy()
            bv = st["bv"] + air_acc(st["bv"], st["bw"]) * dt
            bp = st["bp"] + bv * dt
            bv = np.where(rel, bv, 0.0); bp = np.where(rel, bp, st["p0"])
            live = ~st["done"] & st["released"]
            # ---- ball-paddle (event law)
            nrm = normal_of(st["ang"][:, 0], st["ang"][:, 1])
            p_o, v_o, w_o, hit, J = resolve_plane(np, bp_prev, bv_prev, bp, bv, st["bw"], dt, pp_prev, nrm, st["pv"],
                                                  R_B, E0, E_SLOPE, MU, A_B, active=live)
            cp = p_o - R_B * nrm
            offp = cp - st["pp"] - ((cp - st["pp"]) * nrm).sum(-1, keepdims=True) * nrm
            offn = np.linalg.norm(offp, axis=1)
            rimx = hit & (offn > FACE_R) & (offn <= FACE_R + R_B)
            st["rim"] = st["rim"] + rimx
            hit = hit & (offn <= FACE_R)
            if hit.any():
                for i in np.nonzero(hit)[0]:
                    o_ = st["pp"][i] - HOME
                    self.pace_log["paddle_in_abs"].append(float(np.linalg.norm(bv_prev[i])))
                    self.pace_log["paddle_in_rel"].append(float(np.linalg.norm(bv_prev[i] - st["pv"][i])))
                    self.pace_log["paddle_out"].append(float(np.linalg.norm(v_o[i])))
                    self.pace_log["spin_at_hit"].append(float(np.linalg.norm(st["bw"][i])))
                    self.hit_reach_log.append((bool(np.all((o_ >= TRAVEL[0]) & (o_ <= TRAVEL[1]))), o_.copy()))
                    if self.log_impacts:
                        self.impacts.append((bv_prev[i] - st["pv"][i], st["bw"][i].copy(), nrm[i], v_o[i] - st["pv"][i], w_o[i].copy()))
            h_ = hit[:, None]
            bp = np.where(h_, p_o, bp); bv = np.where(h_, v_o, bv); bw = np.where(h_, w_o, st["bw"])
            vout = np.linalg.norm(v_o, axis=1)
            slow = hit & (vout < self.pace_min)
            st["vout_min"] = np.where(hit, np.minimum(st["vout_min"], vout), st["vout_min"])
            dbl = hit & st["to_wall"]
            st["to_wall"] = st["to_wall"] | hit
            st["hits"] = st["hits"] + hit
            # ---- ball-wall (event law, WORKING wall coefficients; G-WALL open)
            wp = np.stack([st["xw"], np.zeros(n), np.zeros(n)], -1)
            q_o, u_o, ww_o, whit, _ = resolve_plane(np, np.where(h_, bp, bp_prev), np.where(h_, bv, bv_prev), bp, bv, bw,
                                                    dt, wp, wn, zero3, R_B, st["we0"], WALL_SLOPE, WALL_MU, A_B,
                                                    active=live & ~hit)
            on_wall = (np.abs(q_o[:, 1]) <= WALL_Y) & (q_o[:, 2] <= WALL_ZTOP)
            miss_wall = whit & ~on_wall
            whit = whit & on_wall
            if whit.any():
                self.pace_log["wall_in"] += np.linalg.norm(bv[whit], axis=1).tolist()
            if self.log_impacts and whit.any():
                for i in np.nonzero(whit)[0]:
                    self.wall_impacts.append((bv[i].copy(), bw[i].copy(), wn[i].copy(), u_o[i].copy(), ww_o[i].copy(), q_o[i].copy()))
            if self.var == "bad" and whit.any():     # train8: every BAD_K-th wall bounce the world perturbs the rebound (after the impact log: the log keeps the event law's own rebound for the second-engine check)
                bb = whit & ((st["walls"] + 1) % self.BAD_K == 0)
                if bb.any():
                    ib = np.nonzero(bb)[0]; m_ = len(ib); r_ = self.vrng
                    u = u_o[ib]; sp = np.linalg.norm(u, axis=1)
                    yaw = np.arctan2(u[:, 1], u[:, 0]) + r_.uniform(-self.BAD_ANG, self.BAD_ANG, m_)
                    hz = np.hypot(u[:, 0], u[:, 1])
                    pit = np.arctan2(u[:, 2], hz) + r_.uniform(-self.BAD_ANG, self.BAD_ANG, m_)
                    sp = sp * r_.uniform(*self.BAD_SP, m_)
                    u_o = u_o.copy(); ww_o = ww_o.copy()
                    u_o[ib] = sp[:, None] * np.stack([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), np.sin(pit)], -1)
                    ax = r_.normal(size=(m_, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
                    dw_ = r_.uniform(0, self.BAD_W, m_)
                    ww_o[ib] = ww_o[ib] + ax * dw_[:, None]
                    st["nbad"][ib] += 1
                    if getattr(self, "bad_log", None) is not None:   # train9 diagnosis hook (logging only): env, the draws
                        for t_, i_ in enumerate(ib):
                            self.bad_log.append((int(i_), float(sp[t_] / max(np.linalg.norm(u[t_]), 1e-12)),
                                                 float(yaw[t_] - np.arctan2(u[t_, 1], u[t_, 0])),
                                                 float(pit[t_] - np.arctan2(u[t_, 2], hz[t_])), float(dw_[t_]),
                                                 float(np.linalg.norm(u_o[i_])), float(u_o[i_, 2])))
            wh_ = whit[:, None]
            st["bp"] = np.where(wh_, q_o, bp); st["bv"] = np.where(wh_, u_o, bv); st["bw"] = np.where(wh_, ww_o, bw)
            if self.var:    # train8: the current target box (zones / alt) or the fixed area (bad)
                lg = st["leg"]
                inleg = (q_o[:, 1] >= lg[:, 0]) & (q_o[:, 1] <= lg[:, 1]) & (q_o[:, 2] >= lg[:, 2]) & (q_o[:, 2] <= lg[:, 3])
            else:
                inleg = (np.abs(q_o[:, 1]) <= LEGAL_Y) & (q_o[:, 2] >= LEGAL_Z[0]) & (q_o[:, 2] <= LEGAL_Z[1])
            legal = whit & st["to_wall"] & inleg
            if self.var in ("zones", "alt") and legal.any():
                self.zone_log += [(int(st["zi"][i]), float(q_o[i, 1]), float(q_o[i, 2])) for i in np.nonzero(legal)[0]]
                self._new_target(legal & live)
            bad_wall = whit & ~legal
            st["walls"] = st["walls"] + whit
            st["L"] = st["L"] + legal
            st["to_wall"] = st["to_wall"] & ~whit
            rew += np.where(legal, 1.0 + 0.5 * np.exp(-np.abs(q_o[:, 2] - 0.9) / 0.3), 0.0)
            # ---- landings
            z = st["bp"][:, 2] - R_B
            over_t = (st["bp"][:, 0] > TABLE_X[0]) & (st["bp"][:, 0] < TABLE_X[1]) & (np.abs(st["bp"][:, 1]) < TABLE_Y)
            land_t = live & over_t & (z <= Z_T)
            land_f = live & (z <= FLOOR_Z)
            bpen_now = np.where(land_f, FLOOR_Z - z, np.where(land_t, Z_T - z, 0.0))
            st["bpen"] = np.where(live, np.maximum(st["bpen"], bpen_now), st["bpen"])
            late = live & (t - st["t_rel"] > self.T_LIM)
            capN = live & (st["L"] >= self.N)
            ptab = live & st["ptouch"]
            code = np.where(ptab, 5, np.where(rimx & live, 6, np.where(dbl & live, 2, np.where(slow & live, 7,
                   np.where(bad_wall & live, 1, np.where(miss_wall & live, 8, np.where(land_t | land_f, 3,
                   np.where(late, 4, np.where(capN, 9, 0)))))))))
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
        info = {"credits": [], "L": [], "fault": [], "credits_tj": [], "texc": []}
        for i in np.nonzero(done)[0]:
            c = float(st["credit"][i])
            info["credits"].append(c); info["L"].append(int(st["L"][i])); info["fault"].append(int(st["fault"][i]))
            tx = float(st["texc"][i])
            info["texc"].append(tx); info["credits_tj"].append(c if tx <= TRAVEL_TOL else 0.0)
            self.texc_log.append(tx)
            self.ptouch_log.append(bool(st["ptouch"][i]))
            self.L_log.append(int(st["L"][i]) if not st["ptouch"][i] else 0)
            self.fault_log.append(int(st["fault"][i]))
            self.audit_log.append((float(st["pen_t"][i]), float(st["pen_f"][i]), float(st["pen_w"][i]), float(st["bpen"][i]),
                                   int(st["rim"][i]), float(st["fpk"][i]), bool(st["outside"][i]), *st["exc"][i].tolist(),
                                   int(st["walls"][i]), int(st["hits"][i]), float(st["vout_min"][i]), c))
            self.attempts[i].append(c)
            if len(self.attempts[i]) == self.spec.K:
                self.attempts[i] = []
        self.steps_done = getattr(self, "steps_done", 0) + n
        if done.any():
            self.reset_envs(done)
        return self.observe(), rew.astype(np.float32), done, info


# --------------------------------------------------------------------------------------------------------- expert
def _fly(p, v, w, xw, T, dt=0.005, stop=None, e0=None):
    """Privileged flight (true air) with the wall bounce (event law, working wall values) -> P, V, Wn [N, K, 3], and the
    index of the wall bounce per env (-1 if none)."""
    K = int(T / dt)
    n = p.shape[0]
    P, V = np.zeros((n, K, 3)), np.zeros((n, K, 3))
    wb = np.full(n, -1)
    wn = np.tile([-1.0, 0.0, 0.0], (n, 1))
    wp = np.stack([xw, np.zeros(n), np.zeros(n)], -1)
    W = w.copy()
    for k in range(K):
        v1 = v + air_acc(v, W) * dt
        p1 = p + v1 * dt
        p2, v2, w2, h, _ = resolve_plane(np, p, v, p1, v1, W, dt, wp, wn, np.zeros((n, 3)), R_B,
                                         WALL_E0 if e0 is None else e0, WALL_SLOPE,
                                         WALL_MU, A_B)
        wb = np.where(h & (wb < 0), k, wb)
        p, v, W = p2, v2, np.where(h[:, None], w2, W)
        P[:, k], V[:, k] = p, v
    return (np.arange(K) + 1) * dt, P, V, wb, W


def _return_cross(ts, P, V, wb, x_hit, z_min):
    """First point AFTER the wall bounce where the ball reaches x <= x_hit or gets low (z <= z_min)."""
    n, K = P.shape[:2]
    after = np.arange(K)[None] > wb[:, None]
    cond = after & (wb[:, None] >= 0) & ((P[:, :, 0] <= x_hit) | ((P[:, :, 2] <= z_min) & (V[:, :, 2] < 0)))
    j = np.argmax(cond, axis=1)
    found = cond[np.arange(n), j]
    return np.where(found, j, K - 1), found


def expert_wall(env, x_hit=None, vx_out=None, z_ret=None, iters=4):
    """Scripted R6a expert (privileged: the TRUE ball state, the true air model, the event law's and the wall's
    coefficients). Next contact: where the ball, after its next wall bounce, comes back to x = x_hit (HOME_x + 0.05; or
    low, z <= Z_T + 0.15). Outgoing velocity: horizontal speed vx_out toward the wall, (vy, vz) solved by Newton shooting
    through the true air + wall law so that the NEXT return comes back through (x_hit, 0, z_ret) (z_ret = HOME z + 0.05):
    a rally that converges to the paddle's rest. Paddle normal and normal face speed by the impact map (fixed point, as
    expert_paddle / expert_keepup); a setpoint that passes the contact point at the hit time with that face velocity
    (servo lag kv / kp compensated), pre-positioned 0.20 s before, held 60 ms after. Plans are cached per env and
    redone after every ball event (release, paddle hit, wall bounce)."""
    st, n = env.st, env.n
    x_hit = HOME[0] + 0.05 if x_hit is None else x_hit
    vx_out = float(os.environ.get("DYN_WALL_VXOUT", env.vx_out)) if vx_out is None else vx_out
    z_ret = HOME[2] + 0.05 if z_ret is None else z_ret
    ev = st["hits"] * 1000 + st["walls"] * 3 + st["released"].astype(int)
    cache = getattr(env, "_xw_cache", None)
    if cache is None or cache[0].shape[0] != n:
        rows = np.ones(n, bool)
        plan = {"th": np.full(n, -1.0), "pc": np.tile(HOME, (n, 1)), "nrm": np.tile(normal_of(np.array([PITCH0]), np.array([0.0]))[0], (n, 1)),
                "u": np.zeros(n), "ok": np.zeros(n, bool), "key": np.full(n, -1.0)}
    else:
        plan = {k: v.copy() for k, v in cache[1].items()}
        rows = (plan["key"] != ev) | (st["t"] < 1e-9)
    # also redo rows that just reset (t == 0)
    if rows.any():
        idx = np.nonzero(rows)[0]
        m = len(idx)
        rel = st["released"][idx]
        p = st["bp"][idx].copy()
        v = np.where(rel[:, None], st["bv"][idx], st["v0"][idx])
        w = np.where(rel[:, None], st["bw"][idx], st["w0"][idx])
        t_off = np.where(rel, 0.0, np.maximum(st["t_rel"][idx] - st["t"][idx], 0.0))
        xw = st["xw"][idx]
        to_wall = st["to_wall"][idx]
        # serve leg / return leg: the ball is coming toward the paddle (no wall bounce ahead) unless it is outbound
        we0 = st["we0"][idx]
        ts, P, V, wb, Wend = _fly(p, v, w, xw, 1.6, e0=we0)
        wb_eff = np.where(to_wall, wb, -1)        # coming in: the "after the wall" condition is from now
        n_, K = P.shape[:2]
        after = np.arange(K)[None] > wb_eff[:, None]
        okw = np.where(to_wall, wb >= 0, True)
        cond = after & okw[:, None] & ((P[:, :, 0] <= x_hit) | ((P[:, :, 2] <= Z_T + 0.15) & (V[:, :, 2] < 0)))
        cond &= (V[:, :, 0] < 0)
        j = np.argmax(cond, axis=1)
        found = cond[np.arange(m), j]
        j = np.where(found, j, K - 1)
        ph, vh = P[np.arange(m), j], V[np.arange(m), j]
        # spin at the hit: in flight it changes only at the wall (outbound balls: the spin after the predicted bounce)
        wh = np.where(to_wall[:, None], Wend, w)
        th = st["t"][idx] + t_off + ts[j]
        zmode = getattr(env, "var", None) in ("zones", "alt")
        if zmode:   # train8: aim the WALL contact at the current target's centre (the return then goes where it goes)
            lg = st["leg"][idx]
            tgt_wall = np.stack([0.5 * (lg[:, 0] + lg[:, 1]), 0.5 * (lg[:, 2] + lg[:, 3])], -1)

        def solve(vx_c):
            """Newton shooting for the outgoing (vy, vz) at fixed horizontal speed vx_c: the next return through
            (x_hit, 0, z_ret) (the base expert) or, on a zones / alt tier, the wall contact at the target's centre.
            Returns vy, vz, the face normal, the face speed u, the predicted return point (y, z) and wall point (y, z)."""
            vy = (0.0 - ph[:, 1]) / (2 * (xw - ph[:, 0]) / vx_c)
            vz = 9.81 * (2.0 * (xw - ph[:, 0]) / vx_c) * 0.55 + (z_ret - ph[:, 2]) / (2.0 * (xw - ph[:, 0]) / vx_c)
            if zmode:
                Tw = (xw - ph[:, 0]) / vx_c
                vy = (tgt_wall[:, 0] - ph[:, 1]) / Tw
                vz = (tgt_wall[:, 1] - ph[:, 2]) / Tw + 0.5 * 9.81 * Tw
            wo = wh.copy()
            tgt = tgt_wall if zmode else np.stack([np.zeros(m), np.full(m, z_ret)], -1)

            def pts(vys, vzs):
                q = len(vys)
                v_ = np.concatenate([np.stack([np.full(m, vx_c), vy_, vz_], -1) for vy_, vz_ in zip(vys, vzs)], 0)
                ts2, P2, V2, wb2, _ = _fly(np.tile(ph, (q, 1)), v_, np.tile(wo, (q, 1)), np.tile(xw, q), 1.3, dt=0.01, e0=np.tile(we0, q))
                j2, f2 = _return_cross(ts2, P2, V2, wb2, x_hit, Z_T + 0.15)
                pr = P2[np.arange(q * m), j2]
                zr = np.where(pr[:, 0] <= x_hit + 1e-6, pr[:, 2], pr[:, 2] - (pr[:, 0] - x_hit))
                ret = np.stack([pr[:, 1], zr], -1)
                pw = P2[np.arange(q * m), np.maximum(wb2, 0)]
                wal = np.where((wb2 >= 0)[:, None], pw[:, 1:3], np.array([9.0, 9.0]))
                out = wal if zmode else ret
                return [out[i * m:(i + 1) * m] for i in range(q)], ret[:m], wal[:m]
            for _ in range(iters):
                (r0, ry, rz), _r, _w = pts([vy, vy + 0.05, vy], [vz, vz, vz + 0.05])
                Jm = np.stack([(ry - r0) / 0.05, (rz - r0) / 0.05], -1)          # [m, 2 (y, z), 2 (vy, vz)]
                err = tgt - r0
                det = Jm[:, 0, 0] * Jm[:, 1, 1] - Jm[:, 0, 1] * Jm[:, 1, 0]
                dets = np.where(np.abs(det) > 1e-6, det, 1e-6)
                dvy = (Jm[:, 1, 1] * err[:, 0] - Jm[:, 0, 1] * err[:, 1]) / dets
                dvz = (-Jm[:, 1, 0] * err[:, 0] + Jm[:, 0, 0] * err[:, 1]) / dets
                vy = vy + np.clip(dvy, -1.5, 1.5)
                vz = vz + np.clip(dvz, -1.5, 1.5)
                vdes = np.stack([np.full(m, vx_c), vy, vz], -1)
                vd = vdes.copy()
                for _ in range(3):
                    nrm = vd - vh; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
                    e = e_of_vn(np, np.abs((vh * nrm).sum(1)), E0, E_SLOPE)
                    u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)
                    for _ in range(3):
                        e = e_of_vn(np, np.abs(((vh - u[:, None] * nrm) * nrm).sum(1)), E0, E_SLOPE)
                        u = (vh * nrm).sum(1) + ((vd - vh) * nrm).sum(1) / (1 + e)
                    fv = u[:, None] * nrm
                    vo, wo_, _ = impact_map(np, vh - fv, wh, nrm, R_B, e, np.full(m, MU), A_B)
                    vd = vd + (vdes - (vo + fv))
                wo = wo_
            if zmode:
                _o, rp, wp_ = pts([vy], [vz])
            else:
                rp = wp_ = None
            return vy, vz, nrm, u, rp, wp_
        if not zmode:
            vy, vz, nrm, u, _rp, _wp = solve(vx_out)
        else:
            # the hand-written choice: three horizontal speeds; keep the one whose wall point lands inside the target and
            # whose predicted return comes back nearest the paddle's rest (y 0, z z_ret), inside the stage's reach
            best = None
            for vx_c in (vx_out - 1.5, vx_out, vx_out + 1.5):
                r_ = solve(vx_c)
                rp, wp_ = r_[4], r_[5]
                inz = (wp_[:, 0] >= lg[:, 0] + 0.03) & (wp_[:, 0] <= lg[:, 1] - 0.03) & (wp_[:, 1] >= lg[:, 2] + 0.03) & \
                      (wp_[:, 1] <= lg[:, 3] - 0.03)
                cost = np.hypot(rp[:, 0], rp[:, 1] - z_ret) + np.where(inz, 0.0, 10.0) + np.abs(wp_[:, 0] - tgt_wall[:, 0]) + np.abs(wp_[:, 1] - tgt_wall[:, 1])
                if best is None:
                    best = (cost, r_)
                else:
                    pick = cost < best[0]
                    best = (np.where(pick, cost, best[0]), tuple(np.where(pick[:, None] if np.ndim(x) == 2 else pick, x, y)
                                                                  for x, y in zip(r_, best[1])))
            vy, vz, nrm, u, _rp, _wp = best[1]
        plan["th"][idx] = th
        plan["pc"][idx] = ph - R_B * nrm
        plan["nrm"][idx] = nrm
        plan["u"][idx] = u
        plan["ok"][idx] = found
        plan["key"][idx] = ev[idx]
    env._xw_cache = (st["t"].copy(), plan)
    t_cmd = st["t"] + 1.0 / POL_HZ
    dtau = t_cmd - plan["th"] + KV / KP
    lead = np.clip(dtau, -0.20, 0.06)
    tgt = plan["pc"] + (plan["u"] * lead)[:, None] * plan["nrm"]
    nrm = plan["nrm"]
    ok = plan["ok"]
    # plan choice (as expert_paddle): keep the setpoint's disc 3 cm above the table top (the world has the contact)
    low = tgt[:, 2] - FACE_R * np.sqrt(np.maximum(1 - nrm[:, 2] ** 2, 0)) - 0.004
    tgt[:, 2] = tgt[:, 2] + np.maximum(Z_T + 0.03 - low, 0.0)
    tgt = np.where(ok[:, None], tgt, HOME)
    pitch = np.where(ok, np.arcsin(np.clip(nrm[:, 2], -1, 1)), PITCH0)
    yaw = np.where(ok, np.arctan2(nrm[:, 1], nrm[:, 0]), 0.0)
    act = np.concatenate([(tgt - HOME) / SCALE[:3], ((pitch - PITCH0) / SCALE[3])[:, None], (yaw / SCALE[4])[:, None]], 1)
    if os.environ.get("DYN_EXPERT_EXACT", "0") == "1":
        # train8: the expert's numpy plan differs in its last bits across CPUs (Xeon AVX512 vs EPYC AVX2), which a 20-return
        # rally amplifies (wallta-s0's stream: 0.868 on jh-l13-dyn-5, 0.857 on actuator-1); rounded as DYN_POLICY_EXACT does
        act = np.round(act, 9)
    return act
