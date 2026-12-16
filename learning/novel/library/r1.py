"""Round 1 library (P4a), built by the L3 agent from the r0 train-pool L2 log (runs/robo-novel/l3/r0).

monitor / hold: HandJudge (frozen ResNet-18 on the top frame + logistic head fit to Jev's hand Noul on the r0 log,
models/hand_r1.json); band 0.05-0.5 escalates to L2. accept / decide: see the L3 agent's sections below.

Inputs used by the reflexes: the routine's own failure reason / notes (stask.events), the arm encoders (FK -> TCP yaw),
the pole camera's RGB-D frame through the routine's own perception (lab_autonomy.perception) and the routine's own
planners (ik / place_plan). Never simulator ground truth, never an LLM. Reflexes change the routine INSTANCE's
parameters / candidate filters for the next attempt (like supervisor._vary); the robot model is never touched.

Failure clusters (r0 train pool, 182 decisions; Jev's answers recovered 23):
  approach  pick planning failed after the pre-grasp ("no straight-line path (descend to hover)", "pre-grasp
            unreachable", ...): the same arm + nearby yaw fails again (seed 940000: 3 x 135-165 deg, every condition).
            Reflex: next attempt with the OTHER arm when it reaches both the ball and a free spot; else / then exclude a
            wide (+-50 deg) yaw window round every failed approach yaw.
  no_ball   "no densetone found at the pick station": the ball is not where the routine looks or not the size it
            looks for (different_ball: a 19 mm ball, the routine fits 25 mm spheres; a hand / a drop moved it onto
            the bench). Reflex: re-perceive the pole camera over the dish AND the bench round it with a free-radius
            sphere fit; adopt the measured radius (and mass ~ r^3) when it differs, widen the pick search to where it
            is, keep pick-station detections only in the dish or at the located ball.
  slip      "nothing between the fingers after the lift" / "grasp missed": the ball fell back; REGRASP + the same
            search (it may have rolled out of the dish).
  no_arm    "no arm reaches both the pick and a free place spot": the planning-time arm choice tries ONE grasp IK per
            arm (the first yaw that solves) and only that seed for the place plan; reflex: enumerate grasp yaws as
            place-plan seeds (planning only, no motion) + re-perceive.
  place / verify  the ball was dropped by the back-off or missed the spot: RETRY + the search.
  walls     "no collision-free grasp with both fingers clear of the fixture walls" (ball against the dish wall):
            nothing better than a re-look; not confident (L2 asked when on).
"""
from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path

import numpy as np

from learning.novel.crystal import Library

log = logging.getLogger("novel.r1")

HAND = str(Path(__file__).resolve().parents[1] / "models" / "hand_r1.json")
_JUDGE = None


def _judge():
    global _JUDGE
    if _JUDGE is None:
        from learning.novel.judges import HandJudge

        _JUDGE = HandJudge(HAND)
    return _JUDGE


# ---------------------------------------------------------------------------------------------------- clusters
def cluster(reason: str) -> str:
    """The routine's own failure reason -> failure cluster id."""
    r = str(reason or "").lower()
    if "no densetone found at the pick station" in r:
        return "no_ball"
    if "no arm reaches both the pick" in r:
        return "no_arm"
    if "recentre_iterate" in r:
        return "recentre"
    if "retry_after_verify_fail" in r or "placement not verified" in r:
        return "verify"
    if "put_back_bad_spot" in r:
        return "place"
    if "no free spot" in r:
        return "no_spot"
    if "nothing between the fingers" in r or "grasp missed" in r:
        return "slip"
    if "fixture walls" in r:
        return "walls"
    if "retry_after_pick_fail" in r or "pregrasp_next_yaw" in r or "pre-grasp" in r or "no straight-line path" in r \
            or "no collision-free path" in r:
        return "approach"
    return "other"


ACCEPT_GO_MM = 4.0     # r0: Jev GO_ON 65/65 at 1.0-2.6 mm (rows ok 55/64); 12 mm: GO_ON -> row failed, STOP -> retry ok
ACCEPT_STOP_MM = 6.0
YAW_WINDOW = np.radians(50.0)
CLEAR_ROOMY = 0.012    # m: preferred pre-grasp clearance to the lab map (margin 8 mm + the sag's 3-4 mm)
SEARCH_EXTRA = 0.13    # m round the dish square searched for a moved / dropped ball
RADII = np.arange(0.007, 0.0171, 0.001)


LOW_PRE = 0.035        # m: pre-grasp height above the grasp after a blocked descent (the routine's own: 7 cm)
_LOWPRE = {}


def low_pre_pose(pose, h: float = LOW_PRE):
    """The same grasp pose, whose pre-grasp (the routine asks pose.translated(dz=0.07)) sits ``h`` above it."""
    base = type(pose)
    if getattr(base, "_r1_low_pre", None) is not None:
        base = base.__mro__[1]
    key = (base, round(float(h), 4))
    cls = _LOWPRE.get(key)
    if cls is None:
        def translated(self, dx=0.0, dy=0.0, dz=0.0, *, local=False, _h=float(h), _b=base):
            if not local and dx == 0.0 and dy == 0.0 and abs(float(dz) - 0.07) < 1e-9:
                dz = _h
            return _b.translated(self, dx, dy, dz, local=local)

        cls = type(f"LowPre{base.__name__}", (base,), {"translated": translated, "_r1_low_pre": float(h)})
        _LOWPRE[key] = cls
    return cls(pose.position, pose.quat)


def _ang(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def fit_sphere_free(pts: np.ndarray, c0, r0: float, iters: int = 20):
    """Least-squares sphere (centre + radius) from points near an initial guess -> (c, r, rms) or None."""
    c = np.asarray(c0, float).copy()
    r = float(r0)
    P = np.asarray(pts, float)
    if len(P) < 20:
        return None
    for _ in range(iters):
        v = P - c
        d = np.linalg.norm(v, axis=1)
        d = np.where(d < 1e-9, 1e-9, d)
        J = np.hstack([-v / d[:, None], -np.ones((len(P), 1))])
        res = d - r
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        c = c + step[:3]
        r = r + float(step[3])
        if not np.isfinite(r) or r <= 0.002 or r > 0.05:
            return None
        if np.linalg.norm(step) < 1e-7:
            break
    res = np.linalg.norm(P - c, axis=1) - r
    return c, float(r), float(np.sqrt(np.mean(res ** 2)))


def find_balls(pts: np.ndarray, plane, center_xy, half: float, *, exclude=None, radii=RADII, rng_seed: int = 0,
               max_pts: int = 20000) -> list[dict]:
    """Balls of unknown radius resting on (or above) ``plane`` inside the square ``center_xy +- half`` (pole-camera
    points, world frame). Known-radius RANSAC (perception.detect_spheres) over a range of radii proposes centres; a
    free-radius least-squares fit on the points round each proposal measures the radius; proposals that agree with
    their own radius (+-1.5 mm) and fit well are merged by centre. -> [{"center", "r", "n", "rms"}] best first.
    ``exclude``: list of (center_xy, half) squares to ignore (the place fixture)."""
    from lab_autonomy import perception as P

    c = np.asarray(center_xy, float)[:2]
    m = (np.abs(pts[:, 0] - c[0]) < half) & (np.abs(pts[:, 1] - c[1]) < half)
    sp = pts[m]
    if plane is not None and len(sp):
        h = sp @ plane.normal + plane.d
        sp = sp[(h > 0.003) & (h < 0.05)]
    for ec, eh in exclude or ():
        ec = np.asarray(ec, float)[:2]
        sp = sp[~((np.abs(sp[:, 0] - ec[0]) < eh) & (np.abs(sp[:, 1] - ec[1]) < eh))]
    if len(sp) < 30:
        return []
    rng = np.random.default_rng(rng_seed)
    if len(sp) > max_pts:
        sp = sp[rng.choice(len(sp), max_pts, replace=False)]
    props = []
    for r in radii:
        try:
            dets = P.detect_spheres(sp, float(r), support=plane, min_inliers=20, max_spheres=4, iters=200,
                                    rng=np.random.default_rng(rng_seed))
        except Exception:  # noqa: BLE001
            continue
        for d in dets:
            near = sp[np.linalg.norm(sp - d.center, axis=1) < float(r) + 0.004]
            f = fit_sphere_free(near, d.center, float(r))
            if f is None:
                continue
            cf, rf, rms = f
            if abs(rf - float(r)) > 0.0015 or rms > 0.0015 or not (0.005 < rf < 0.02):
                continue
            if plane is not None:  # rests on the table / fixture (or something low on it), never sunk into it
                hz = float(cf @ plane.normal + plane.d)
                if hz < rf - 0.004 or hz > rf + 0.03:
                    continue
            props.append({"center": cf, "r": rf, "n": int(d.inliers), "rms": rms, "rk": float(r)})
    out: list[dict] = []
    for p in sorted(props, key=lambda p: -p["n"]):
        for o in out:
            if np.linalg.norm(o["center"][:2] - p["center"][:2]) < 0.008:
                o["votes"] += 1
                o["rs"].append(p["r"])
                o["rks"].append(p["rk"])
                break
        else:
            out.append({**p, "votes": 1, "rs": [p["r"]], "rks": [p["rk"]]})
    for o in out:
        o["r"] = float(np.median(o["rs"]))
    out.sort(key=lambda o: (-o["votes"], -o["n"]))
    return out


class R1(Library):
    version = "r1"

    def __init__(self, sup):
        super().__init__(sup)
        ccfg = getattr(sup, "ccfg", {}) or {}
        self.approach_plan = list(ccfg.get("r1_approach") or ["precheck"])
        self.enumerate_arms = bool(ccfg.get("r1_enumerate", True))
        self.n_approach = 0
        self.n_no_arm = 0
        self.n_walls = 0
        self.fail_side: str | None = None
        self.avoid_side: str | None = None
        self.bad_yaws: list[tuple] = []      # (side, yaw rad): wide-window exclusions per arm
        self.cur_side: str | None = None     # the arm the routine is picking / planning with right now
        self.allowed: dict = {}              # side -> grasp yaws (rad) whose approach passed the sag-aware pre-check
        self.low_pre: dict = {}              # side -> pre-grasp height (m) for the next attempts
        self.last_fail: dict = {}            # the failed approach: side, ball centre, measured pre-grasp shift
        self.target = None                   # located ball xy (world) for the pick filter
        self.stn0 = None                     # the routine's own pick station (before any widening)
        self.installed = False
        self.precheck = False
        self.wide_off = False
        self.notes: list[dict] = []

    # ---- monitor / hold: the hand judge -----------------------------------------------------------------------------
    def monitor(self, frames, sensors, stage):
        return _judge()(frames, sensors)

    def hold(self, frames, sensors, stage):
        m = _judge()(frames, sensors)
        return None if m is None else {"hand": m["hand"], "confident": m["confident"]}

    # ---- accept rules (fit to accepts.jsonl) -------------------------------------------------------------------------
    def accept(self, wid, reason, sensors, frames, stage):
        if wid not in ("T1.recentre_iterate", "B.recentre_iterate"):
            return None
        m = re.search(r"still ([0-9.]+) mm", str(reason))
        if not m:
            return None
        mm = float(m.group(1))
        if mm <= ACCEPT_GO_MM:
            return {"go_on": True, "p": 0.85, "confident": True, "rule": f"recentre<= {ACCEPT_GO_MM}mm"}
        if mm >= ACCEPT_STOP_MM:
            return {"go_on": False, "p": 0.15, "confident": True, "rule": f"recentre>= {ACCEPT_STOP_MM}mm"}
        return {"go_on": True, "p": 0.55, "confident": False, "rule": "recentre:uncertain"}

    # ---- decision reflexes per failure cluster ----------------------------------------------------------------------
    def decide(self, task, verdict, att, history, sensors, frames, stage):
        if task != "P4a":
            return None
        reason = att.get("reason") or (verdict or {}).get("reason") or ""
        k = cluster(reason)
        side = (verdict or {}).get("arm")
        if k == "approach":
            self.n_approach += 1
            self.fail_side = side
            self.last_fail = self._approach_facts(side)
            y = self._tcp_yaw(side) if self._approached() else None
            if y is not None and side:
                self.bad_yaws.append((side, y))
            n = self.n_approach
            return {"action": "RETRY_STAGE", "reflex": f"r1:approach:{self._approach_variant(n)}", "confident": True,
                    "run": lambda sup, ex, n=n: self._run_approach(sup, ex, n)}
        if k == "no_ball":
            return {"action": "REPLAN_TO_OBSERVED", "reflex": "r1:no_ball:search", "confident": True,
                    "run": lambda sup, ex: self._run_search(sup, ex, "no_ball")}
        if k == "slip":
            return {"action": "REGRASP", "reflex": "r1:slip:search", "confident": True,
                    "run": lambda sup, ex: self._run_search(sup, ex, "slip")}
        if k == "no_arm":
            self.n_no_arm += 1
            if self.n_no_arm >= 2:  # r0: 41 re-looks, 0 recovered; the arm-choice enumeration already ran once
                return {"action": "GIVE_UP", "reflex": "r1:no_arm:give_up", "confident": False}
            return {"action": "RETRY_STAGE", "reflex": "r1:no_arm:enumerate", "confident": True,
                    "run": lambda sup, ex: self._run_no_arm(sup, ex)}
        if k in ("place", "verify"):
            return {"action": "REGRASP" if k == "place" else "RETRY_STAGE", "reflex": f"r1:{k}:search", "confident": True,
                    "run": lambda sup, ex, k=k: self._run_search(sup, ex, k)}
        if k == "recentre":
            return {"action": "RETRY_STAGE", "reflex": "r1:recentre:retry", "confident": True}
        if k == "walls":
            self.n_walls += 1
            if self.n_walls >= 3:  # r0: 14 re-looks, 0 recovered
                return {"action": "GIVE_UP", "reflex": "r1:walls:give_up", "confident": False}
            return {"action": "RETRY_STAGE", "reflex": "r1:walls:relook", "confident": False,
                    "run": lambda sup, ex: self._run_search(sup, ex, "walls")}
        return None

    def default_decide(self, task, verdict, att):
        # r0: a retry recovered 23/182 decisions, giving up never scores; the mainline's own default (give up) is worse
        return {"action": "RETRY_STAGE", "reflex": "default:retry"}

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def _approach_variant(self, n: int) -> str:
        plan = self.approach_plan or ["wide_yaw"]
        return plan[min(n, len(plan)) - 1]

    def _approach_facts(self, side) -> dict:
        """From the routine's own notes since its last plan_task: the ball it aimed at and the wrist camera's measured
        pre-grasp side-step (the soft arm's sag correction the descent must carry)."""
        out = {"side": side, "ball": None, "shift": (0.0, 0.0)}
        try:
            ev = list(getattr(self.sup.stask, "events", []) or [])
            k0 = max([i for i, e in enumerate(ev) if e.get("event") == "plan_task"], default=0)
            for e in ev[k0:]:
                if e.get("event") in ("plan_task", "refine_pick") and e.get("ball"):
                    out["ball"] = [float(x) for x in e["ball"]]
                if e.get("event") == "recentre" and e.get("label") == "pre-grasp" and e.get("seen"):
                    sh = e.get("shift_mm") or [0.0, 0.0]
                    out["shift"] = (1e-3 * float(sh[0]), 1e-3 * float(sh[1]))
        except Exception:  # noqa: BLE001
            pass
        try:  # the arm's clearance to the lab map where it stopped (encoders + the routine's own checker)
            st = self.sup.stask
            q = np.asarray(getattr(self.sup.bench.refresh(), side).q, float)
            ck = {**st._ck(side, avoid_balls=False, finger_q=float(st.r) + 0.010), "ignore_env": "fingers"}
            t = st.planners[side].checker.terms_batch(q[None], **ck)
            out["clearance"] = {k: round(float(v[0]), 4) for k, v in t.items()}
        except Exception:  # noqa: BLE001
            pass
        return out

    def _approached(self) -> bool:
        """The failed attempt planned a pre-grasp (the arm is at / near its approach yaw), from the routine's notes."""
        try:
            ev = list(getattr(self.sup.stask, "events", []) or [])
            k0 = max([i for i, e in enumerate(ev) if e.get("event") == "plan_task"], default=0)
            return any(e.get("event") == "plan" and e.get("label") == "pre-grasp" for e in ev[k0:])
        except Exception:  # noqa: BLE001
            return False

    def _tcp_yaw(self, side):
        try:
            st = self.sup.stask
            q = np.asarray(getattr(self.sup.bench.refresh(), side).q, float)
            T = st.models[side].tcp_pose(q).matrix
            return float(np.arctan2(T[1, 0], T[0, 0]))
        except Exception:  # noqa: BLE001
            return None

    def _install(self, st) -> None:
        """Instance-level candidate filters on the routine (once): arm choice, grasp yaws, pick-station detections."""
        if self.installed:
            return
        self.installed = True
        if not all(hasattr(st, k) for k in ("choose_arm", "grasp_candidates", "observe_top", "pick")):
            return  # not a Transfer routine
        lib = self
        o_ca, o_gc, o_ot, o_pick = st.choose_arm, st.grasp_candidates, st.observe_top, st.pick

        def pick(side, ball):
            lib.cur_side = side
            try:
                return o_pick(side, ball)
            finally:
                lib.cur_side = None

        def choose_arm(ball, spot, floor_z, hmap):
            side = o_ca(ball, spot, floor_z, hmap)
            try:
                if lib.avoid_side is not None and side == lib.avoid_side:
                    other = "right" if side == "left" else "left"
                    if lib._side_ok(st, other, ball, spot, floor_z, hmap, n_grasp=3):
                        st.note("r1_arm", why="avoid the arm whose approach failed", side=other)
                        return other
                if side is None and lib.enumerate_arms:
                    for sd in ("left", "right"):
                        if lib._side_ok(st, sd, ball, spot, floor_z, hmap, n_grasp=3):
                            st.note("r1_arm", why="enumerated grasp seeds", side=sd)
                            return sd
            except Exception as e:  # noqa: BLE001
                log.warning("r1 choose_arm: %r", e)
            return side

        def grasp_candidates(ball_c, yaws=None):
            c = o_gc(ball_c, yaws)
            if lib.cur_side is None or lib.precheck:
                return c
            try:
                if lib.cur_side in lib.low_pre:
                    c = [(low_pre_pose(p_, lib.low_pre[lib.cur_side]), y) for p_, y in c]
                ok = lib.allowed.get(lib.cur_side)
                if ok:
                    keep = [(p_, y) for p_, y in c if any(_ang(y, a) < np.radians(1.0) for a in ok)]
                    if keep:
                        return keep
                bad = [] if lib.wide_off else [y for sd, y in lib.bad_yaws if sd == lib.cur_side]
                if not bad:
                    return c
                keep = [(p_, y) for p_, y in c if all(_ang(y, b) > YAW_WINDOW for b in bad)]
                return keep or c
            except Exception as e:  # noqa: BLE001 - a filter error is the routine's own candidates
                log.warning("r1 grasp filter: %r", e)
                return c

        def observe_top(*a, **k):
            sc = o_ot(*a, **k)
            try:
                if lib.stn0 is not None and lib.target is not None and sc is not None:
                    s0 = lib.stn0
                    plc = st.stations.get("place")
                    keep = []
                    for b in sc.balls:
                        if b.extra.get("station") != "pick":
                            keep.append(b)
                            continue
                        c = np.asarray(b.center, float)
                        if plc is not None and np.max(np.abs(c[:2] - np.asarray(plc.center[:2], float))) < plc.half_size + 0.02:
                            continue
                        if np.max(np.abs(c[:2] - np.asarray(s0.center[:2], float))) < s0.half_size:
                            keep.append(b)
                        elif lib.target is not None and np.linalg.norm(c[:2] - lib.target[:2]) < 0.03:
                            keep.append(b)
                    sc.balls = keep
            except Exception as e:  # noqa: BLE001
                log.warning("r1 observe filter: %r", e)
            return sc

        st.choose_arm, st.grasp_candidates, st.observe_top, st.pick = choose_arm, grasp_candidates, observe_top, pick

    def _side_ok(self, st, side, ball, spot, floor_z, hmap, n_grasp: int = 6) -> bool:
        """Planning only: does ``side`` reach a grasp of ``ball`` from which ``spot`` has a release plan? Grasp IK
        solutions for up to ``n_grasp`` yaws are each tried as the place plan's seed."""
        q0 = np.asarray(getattr(st.bench.refresh(), side).q, float)
        ck = st._ck(side, avoid_balls=False, finger_q=st.r + 0.010)
        ck = {**ck, "ignore_env": "fingers"}
        n = 0
        self.cur_side = side
        try:
            cands = st.grasp_candidates(ball.center)
        finally:
            self.cur_side = None
        for pose, _y in cands:
            qg = st.planners[side].ik(pose, q0, collision_kwargs=ck)
            if qg is None:
                continue
            n += 1
            if st.place_plan(side, spot, floor_z, hmap, qg) is not None:
                return True
            if n >= n_grasp:
                break
        return False

    # ---- reflex bodies (run after the back-off, before the next attempt) --------------------------------------------
    def _run_approach(self, sup, ex, n: int):
        st = sup.stask
        self._install(st)
        v = self._approach_variant(n)
        out = {"variant": v, "fail_side": self.fail_side,
               "bad_yaws_deg": [[sd, round(float(np.degrees(b)), 1)] for sd, b in self.bad_yaws]}
        lf = self.last_fail or {}
        side = lf.get("side") or self.fail_side
        if v == "precheck" and side and lf.get("ball") is not None:
            try:
                ok = self._feasible_yaws(st, side, np.asarray(lf["ball"], float), lf.get("shift") or (0.0, 0.0))
            except Exception as e:  # noqa: BLE001
                ok = None
                out["precheck_error"] = repr(e)
            out["shift_mm"] = [round(1e3 * x, 1) for x in (lf.get("shift") or (0, 0))]
            out["feasible_deg"] = None if ok is None else [round(float(np.degrees(y)), 1) for y, _ in ok]
            out["clear_mm"] = getattr(self, "clear_deg", None)
            if ok:  # the pre-check is optimistic near a failed yaw (s940000: 150-195 passed it, failed for real): keep
                # only feasible yaws outside +-50 deg of every yaw that failed on this arm, then prefer roomy ones
                failed = [b for sd, b in self.bad_yaws if sd == side]
                wide = [(y, c) for y, c in ok if all(_ang(y, b) > YAW_WINDOW for b in failed)]
                ok = wide or ok
                roomy = [(y, c) for y, c in ok if c >= CLEAR_ROOMY]
                ok = [y for y, _ in (roomy or ok)]
                out["allowed_deg"] = [round(float(np.degrees(y)), 1) for y in ok]
            if ok:
                self.allowed[side] = ok
                self.avoid_side = None
            else:  # no approach of this arm carries the correction (or the check failed): the other arm if it reaches
                self.allowed.pop(side, None)
                self.avoid_side = side
        elif v in ("low_pre", "low_pre_wide") and side:
            # the soft arm stops ~1 cm off its pre-grasp (gravity sag; the wrist camera's side-step measures it), inside
            # the lab map's margin of whatever is above the arm (backing UP from there gets closer still, r0 escape
            # notes env 3-8 mm): start the straight descent lower, 3.5 cm above the grasp instead of 7 cm
            self.low_pre[side] = LOW_PRE
            self.avoid_side = None
            if v == "low_pre":  # the plain retry's +-10 deg exclusion only (the supervisor's); the yaw was not the problem
                self.wide_off = True
            else:
                self.wide_off = False
            out["low_pre_m"] = LOW_PRE
        elif v == "other_arm":
            self.avoid_side = self.fail_side
        elif v == "wide_yaw":
            self.avoid_side = None
        out["clearance"] = (self.last_fail or {}).get("clearance")
        self.notes.append(out)
        return out

    def _feasible_yaws(self, st, side, ball_c, shift) -> list:
        """Planning only (no motion): the grasp yaws whose whole approach passes the routine's own checks WITH the
        measured sag correction: grasp IK, pre-grasp IK (7 cm up), then the straight descent from where the soft arm
        really stops (pre-grasp minus the side-step) to the corrected hover (2 cm up) and on to the corrected grasp."""
        from lab_autonomy.transfer import GRIPPER

        pl = st.planners[side]
        q0 = np.asarray(getattr(st.bench.refresh(), side).q, float)
        r = float(st.r)
        open_q = min(GRIPPER.max_opening_per_finger, r + 0.010)
        ck_open = st._ck(side, avoid_balls=False, finger_q=open_q)
        ck_open["dynamic"] = (np.array([ball_c]), np.array([r + 0.001]))
        ck_g = {k: v for k, v in ck_open.items() if k != "dynamic"}
        ck_g["ignore_env"] = "fingers"
        sx, sy = float(shift[0]), float(shift[1])
        hm = st.scene.hmaps.get("pick") if getattr(st, "scene", None) is not None else None
        floor = st.scene.floor_z.get("pick", ball_c[2] - r) if hm is not None else None
        self.precheck = True
        try:
            cands = st.grasp_candidates(ball_c)
        finally:
            self.precheck = False
        ok = []
        for pose, yaw in cands:
            if hm is not None and st.finger_top(ball_c[:2], yaw, open_q, hm) > floor + st.tip_clear - 0.0015:
                continue
            q_g = pl.ik(pose, q0, collision_kwargs=ck_g)
            if q_g is None:
                continue
            pre = pose.translated(dz=0.07)
            q_pre = pl.ik(pre, q_g, collision_kwargs=ck_open)
            if q_pre is None:
                continue
            q_s = pl.ik(pre.translated(dx=-sx, dy=-sy, dz=-0.004), q_pre, collision_kwargs=ck_g)
            q_s = q_pre if q_s is None else q_s
            path = pl.cartesian(q_s, pose.translated(dx=sx, dy=sy, dz=0.02), step=0.004, **ck_g)
            if path is None:
                continue
            if pl.cartesian(path[-1], pose.translated(dx=sx, dy=sy), step=0.004, **ck_g) is None:
                continue
            # clearance to the lab map (fingers exempt) at the planned pre-grasp and at the sagged start: the real arm
            # stopped 2-3 mm closer than planned (s940000: 5.2-6.2 mm measured at the failure vs the 8 mm margin)
            try:
                c_pre = float(pl.checker.terms_batch(q_pre[None], **ck_g)["env"][0])
                c_s = float(pl.checker.terms_batch(np.asarray(q_s)[None], **ck_g)["env"][0])
            except Exception:  # noqa: BLE001
                c_pre = c_s = 1.0
            ok.append((float(yaw), min(c_pre, c_s)))
        failed = [b for sd, b in self.bad_yaws if sd == side]  # the exact yaws that already failed stay out
        ok = [(y, c) for y, c in ok if all(_ang(y, b) > np.radians(10.0) for b in failed)]
        self.clear_deg = {round(float(np.degrees(y)), 1): round(1e3 * c, 1) for y, c in ok}
        return ok

    def _run_no_arm(self, sup, ex):
        st = sup.stask
        self._install(st)
        out = {"enumerate": self.enumerate_arms}
        try:
            out["search"] = self._search(sup, adapt=True)
        except Exception as e:  # noqa: BLE001
            out["search_error"] = repr(e)
        try:
            b = (out.get("search") or {}).get("ball")
            if b is not None:
                out["reach"] = self._reach_diag(st, np.asarray(b, float))
        except Exception as e:  # noqa: BLE001
            out["reach_error"] = repr(e)
        return out

    def _reach_diag(self, st, ball_c) -> dict:
        """Planning-only evidence for the log: per arm, how many of the 24 top-down grasp yaws solve kinematically,
        collision-free without the lab map, and collision-free with it (fingers exempt, as the routine checks)."""
        out = {}
        self.precheck = True
        try:
            cands = st.grasp_candidates(ball_c)
        finally:
            self.precheck = False
        for side in ("left", "right"):
            pl = st.planners[side]
            q0 = np.asarray(getattr(st.bench.refresh(), side).q, float)
            ck = st._ck(side, avoid_balls=False, finger_q=st.r + 0.010)
            n_kin = n_noenv = n_env = 0
            for pose, _y in cands:
                if pl.ik(pose, q0, collision_kwargs={**ck, "ignore_env": "fingers"}) is not None:
                    n_env += 1
                    n_noenv += 1
                    n_kin += 1
                    continue
                if pl.ik(pose, q0, collision_kwargs={**ck, "ignore_env": True}) is not None:
                    n_noenv += 1
                    n_kin += 1
                    continue
                tgt = pl._base_inv @ pose
                if any(pl.chain.ik(tgt, q0 + d, restarts=0, max_iters=200, tol_m=1e-3, tol_rad=np.radians(1.0)).success
                       for d in (np.zeros(6), np.full(6, 0.5), np.full(6, -0.5))):
                    n_kin += 1
            out[side] = {"kinematic": n_kin, "free_no_map": n_noenv, "free": n_env, "of": len(cands)}
        return out

    def _run_search(self, sup, ex, why: str):
        st = sup.stask
        self._install(st)
        try:
            return {"why": why, **self._search(sup, adapt=True)}
        except Exception as e:  # noqa: BLE001
            log.warning("r1 search failed: %r", e)
            return {"why": why, "error": repr(e)}

    def _search(self, sup, *, adapt: bool) -> dict:
        """Pole camera, the routine's perception: find the ball (any radius 7-17 mm) in the dish or on the bench round
        it; adopt its radius when it differs from the routine's; widen the pick search to cover it."""
        from lab_autonomy import perception as P

        st = sup.stask
        if self.stn0 is None:
            w = getattr(sup, "wide", None)
            self.stn0 = w[0] if w else st.stations["pick"]
        s0 = self.stn0
        fr = st.read_fresh("top")
        pts, _ = P.deproject(fr)
        c0 = np.asarray(s0.center[:2], float)
        half = float(s0.half_size) + SEARCH_EXTRA
        m = (np.abs(pts[:, 0] - c0[0]) < half + 0.02) & (np.abs(pts[:, 1] - c0[1]) < half + 0.02) \
            & (np.abs(pts[:, 2] - float(s0.surface_z)) < 0.08)
        sp = pts[m]
        pl = P.fit_plane(sp[np.abs(sp[:, 2] - float(s0.surface_z)) < 0.03], rng=np.random.default_rng(0)) if len(sp) > 100 else None
        if pl is None:
            pl = (getattr(st, "scene", None) and st.scene.planes.get("pick")) or None
        plc = st.stations.get("place")
        excl = [(plc.center, float(plc.half_size) + 0.03)] if plc is not None else []
        balls = find_balls(sp, pl, c0, half, exclude=excl)
        out = {"found": [[*np.round(b["center"], 4).tolist(), round(1e3 * b["r"], 1), b["votes"]] for b in balls[:4]],
               "r_routine_mm": round(1e3 * float(st.r), 1)}
        if not balls:
            return out
        # the ball: one in the dish first (nearest the dish centre), else the nearest on the bench
        def key(b):
            c = b["center"]
            inside = np.max(np.abs(c[:2] - c0)) < float(s0.half_size)
            return (0 if inside else 1, float(np.linalg.norm(c[:2] - c0)))
        cand = [b for b in balls if b["votes"] >= 2] or balls
        b = min(cand, key=key)
        out["ball"] = [*np.round(b["center"], 4).tolist()]
        out["r_mm"] = round(1e3 * b["r"], 1)
        if not adapt:
            return out
        # radius: the routine's detector fits spheres of its configured radius only
        inside = bool(np.max(np.abs(b["center"][:2] - c0)) < float(s0.half_size))
        own_r = any(abs(rk - float(getattr(st, "_r1_r0", (st.r,))[0])) <= 0.0011 for rk in b.get("rks", []))
        out["inside_dish"] = inside
        if inside and not own_r and abs(b["r"] - float(st.r)) > 0.002:
            r_new = round(float(b["r"]) * 2000) / 2000.0  # 0.5 mm
            if getattr(st, "_r1_r0", None) is None:
                st._r1_r0 = (float(st.r), float(st.mass))
            r_old, m_old = st._r1_r0
            st.r = r_new
            st.mass = float(m_old) * (r_new / r_old) ** 3
            out["adopt_r_mm"] = round(1e3 * r_new, 1)
        # where: outside the routine's pick square -> widen it to cover the ball (+3 cm), keep the dish square for
        # the filter; the supervisor's table-level filter (sup.wide) is replaced by this one (the ball may rest on
        # something low on the bench)
        c = b["center"]
        need = float(np.max(np.abs(c[:2] - c0))) + 0.03
        self.target = np.asarray(c, float)
        cur = st.stations["pick"]
        if need > float(cur.half_size):
            st.stations["pick"] = dataclasses.replace(cur, half_size=need)
            out["widen_m"] = round(need, 3)
        # the supervisor's look-wider filter (table-level detections only) would drop a ball resting on something low:
        # mark the search as widened to the current square (it then passes everything in it; this library filters)
        sup.wide = (st.stations["pick"], st.stations.get("place"))
        return out


def make(sup):
    return R1(sup)
