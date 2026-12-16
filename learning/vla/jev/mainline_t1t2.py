"""Mainline-only scripted teacher for P4a (T1) and P1 / P2 / P7 (T2): withhold the routines' pre-scripted edge-case
handling at runtime, from outside, so a supervisor (TypeSafe Jev) has to handle the surprises.

Nothing under robots/lab_autonomy is edited. ``withhold(task, stask, report)`` patches ONE routine object (instance
attributes only: ``types.MethodType`` wrappers and, for ``Transfer.run``, a copied-and-edited single-pass ``run``),
so other routine objects and the classes are untouched. When a withheld branch would fire, the patched routine
calls ``report(id, reason)`` and then fails the way that routine already fails a step, with the reason
``'withheld:<id>: <original reason>'``. On the nominal path every wrapper only passes through (same calls, same
``note()`` events in the same order, so the planners' event-count seeds are unchanged).

The audit (rule, tables, stage maps, ground-truth reads) is WITHHELD_t1t2.md next to this file.

Import-safe: lab_autonomy is imported lazily (the harness has robots/ on sys.path: ``from lab_autonomy import ...``).
"""
from __future__ import annotations

import types
from typing import Callable

Report = Callable[[str, str], None]

# sha256[:16] of ast.get_source_segment(...) of the routine functions copied/edited or wrapped by line-sensitive logic.
# test_mainline_t1t2.py checks them against robots/lab_autonomy so a change upstream is noticed (re-audit then).
SOURCE_FINGERPRINTS = {
    ("transfer.py", "Transfer.run"): "ed941d7a28e2f9a3",
}

# --------------------------------------------------------------------------------------------- the withheld list
WITHHELD: list[dict] = [
    # ---------------------------------------------------------------- P4a (furnace_loop.BoatFill -> transfer.Transfer)
    {"id": "T1.retry_after_pick_fail", "tasks": ["P4a"],
     "where": "robots/lab_autonomy/transfer.py:Transfer.run:1373-1419 (while attempts < retries; pick failed -> park, observe_top, continue)",
     "commits": ["f5fc1de (retries, 2026-11-11)"],
     "what": "a failed pick (grasp missed / nothing between the fingers after the lift / approach failed) parks both arms, "
             "re-perceives with the pole camera and starts attempt 2..retries (cfg retries: 3)",
     "why": "retry-loop iteration >= 2 entered only because the pick's own check observed a failed grasp",
     "mechanism": "instance run = copied single-pass Transfer.run (_transfer_run_mainline, source lines 1355-1449): the "
                  "pick failure breaks out with the routine's verdict {'success': False, 'reason': 'withheld:...', 'attempts': 1}"},
    {"id": "T1.put_back_bad_spot", "tasks": ["P4a"],
     "where": "transfer.py:Transfer.run:1432-1437 (+ Transfer.put_back:1163-1176, bad_spots filter 1394)",
     "commits": ["03ac747 (put_back, bad_spots, 2026-11-12)"],
     "what": "a failed place (transport / descend to release / pre-place) marks the spot bad, sets the held ball back where it "
             "was picked (put_back), parks, verifies and retries another spot",
     "why": "put_back + bad-spot list after an execution failure, then a retry iteration",
     "mechanism": "copied single-pass run: place failure -> report + verdict 'withheld:T1.put_back_bad_spot: <reason>' "
                  "(no put_back, no park: the ball stays in the hand for the supervisor)"},
    {"id": "T1.retry_after_verify_fail", "tasks": ["P4a"],
     "where": "transfer.py:Transfer.run:1440-1447 (verify not ok -> sc = self.scene; next attempt from wherever the ball is)",
     "commits": ["f5fc1de"],
     "what": "the final pole-camera verify fails -> pick the ball again from wherever it is now",
     "why": "retry-loop iteration >= 2 after the self-check observed the ball not placed",
     "mechanism": "copied single-pass run: verify still runs once (self-check, it only reports); a miss -> report + verdict "
                  "'withheld:T1.retry_after_verify_fail: placement not verified'"},
    {"id": "T1.recentre_iterate", "tasks": ["P4a"],
     "where": "transfer.py:Transfer.pick:1020-1030 (for k in range(3): grasp height (2), (3))",
     "commits": ["7e559c6 (iterated wrist-camera re-centre, 2026-11-13)"],
     "what": "after the grasp-height side-step, measure again and side-step again while the ball is > 1 mm off the aim (<= 3x)",
     "why": "re-centre iterations >= 2, entered only because the wrist camera observed the previous side-step overshoot",
     "mechanism": "instance _recentre wrapper: the 'grasp height (2)' measurement still runs; if it would shift > 1 mm, "
                  "report + pick returns StepResult(False, 'withheld:T1.recentre_iterate: ...')"},
    {"id": "T1.pregrasp_next_yaw_after_exec_fail", "tasks": ["P4a"],
     "where": "transfer.py:Transfer.pick:988-1000 (for ... in scored: plan_and_go('pre-grasp'); next yaw if not r.ok)",
     "commits": ["48f7b16 (next yaw when an approach is blocked, 2026-11-11)"],
     "what": "the approach to the pre-grasp FAILED IN EXECUTION (trajectory timeout: the arm did not arrive) -> try the next grasp yaw",
     "why": "fallback pose triggered by an execution failure (the planning-time part of this loop - no IK / no path / capacity "
            "check - is kept: candidate enumeration before motion)",
     "mechanism": "instance plan_and_go wrapper (label 'pre-grasp', failure not 'no collision-free path'/'capacity check "
                  "failed'/trip) -> report + pick returns StepResult(False, 'withheld:...')"},
    # ---------------------------------------------------------------- P1 (carton.CartonPick)
    {"id": "P1.grasp_height_sidestep", "tasks": ["P1"],
     "where": "carton.py:CartonPick.servo_descend:629-639 (recentre at grasp height; side-step if > recentre_bottom 3 mm)",
     "commits": ["478c7e8 (side-step only > 3 mm, 2026-11-13)"],
     "what": "at grasp height the wrist camera finds the ball > 3 mm off the aim -> side-step in the gaps",
     "why": "re-centre entered only because a check after the descent observed the ball/hand off by more than the nominal tolerance",
     "mechanism": "instance recentre wrapper (label 'grasp height'): measurement runs; if the accepted shift > recentre_bottom "
                  "-> report + pick returns StepResult(False, 'withheld:...') (run's step 'pick' fails, run parks as it does)"},
    {"id": "P1.second_look_hand", "tasks": ["P1"],
     "where": "carton.py:CartonPick.look:839-849 (eye looked but layer None -> the hand looks into the carton)",
     "commits": ["07c65e9 (carton station, 2026-11-12)"],
     "what": "the eye's wrist camera looked into the carton but the ball layer was not perceived -> the hand arm looks again",
     "why": "second look after a failed look (the branch where the eye has NO IK for the look is planning and is kept)",
     "mechanism": "instance look_q / perceive_layer / look wrappers: the eye's perceive_layer returning None after its look "
                  "-> report + look returns StepResult(False, 'withheld:P1.second_look_hand: ball layer not perceived')"},
    {"id": "P1.inspect_roll_skip", "tasks": ["P1"],
     "where": "carton.py:CartonPick.inspect:982-990 (roll motion failed -> note roll_failed, continue with the next roll)",
     "commits": ["07c65e9"],
     "what": "a wrist-roll move of the inspection fails in execution -> skip that view and roll on",
     "why": "tries something else after an observed execution failure",
     "mechanism": "instance _both wrapper (label 'roll ...', failure after motion started: t_end > t_start) -> report + "
                  "inspect returns StepResult(False, 'withheld:...'); a roll that fails before any motion passes through"},
    # ---------------------------------------------------------------- P2 / P7 (balance.Weigh / balance.Reweigh)
    {"id": "B.recentre_iterate", "tasks": ["P2", "P7"],
     "where": "balance.py:Weigh.descend_recentred:1138-1146 (for k in range(3): measure again after each side-step)",
     "commits": ["e5753fc (P2 dish pick ported to the GPU grasp lessons, 2026-11-13)"],
     "what": "after the grasp-height side-step, measure again and side-step again while the ball is > 1 mm off",
     "why": "re-centre iterations >= 2 entered because the previous side-step overshot (observed by the wrist camera)",
     "mechanism": "instance descend_recentred + _recentre wrappers: the 2nd 'grasp height' measurement runs; > 1 mm -> report "
                  "+ descend_recentred fails via the routine's step() (verdict reason 'withheld:B.recentre_iterate: ...')"},
    {"id": "B.regrasp", "tasks": ["P2", "P7"],
     "where": "balance.py:Weigh.check_ball_in_hand:1274-1277 -> Weigh.regrasp:1282-1322",
     "commits": ["070295f (ball measured in the hand, 2026-11-13)"],
     "what": "the held ball measured > bih_tol_m (3 mm) off its aimed spot after the lift -> set it back in the dish, open, "
             "grasp it again",
     "why": "re-grasp entered because the wrist camera observed the ball slipped off its spot in the hand",
     "mechanism": "instance regrasp = report + step('ball in hand (wrist camera)', fail 'withheld:B.regrasp: ...'); returns False"},
    {"id": "B.door_repush", "tasks": ["P2", "P7"],
     "where": "balance.py:Weigh.push_door_shut:1620-1674 (attempts 2..close_pushes=5: re-plan from where the door stopped, push again)",
     "commits": ["a38ab4d (door slid shut at the end, 2026-11-13)", "acb0bf9 (close_arm right)"],
     "what": "the door's slide reading says not shut after the push -> go back to the door and push again (up to 5x)",
     "why": "retry-loop iteration >= 2 after the door-slide check observed the door not shut",
     "mechanism": "instance push_door_shut + door_shut wrappers: the first post-push reading 'not shut' -> report + "
                  "step('draft door shut (door slide reading)', fail 'withheld:B.door_repush: door slide ... not shut')"},
    {"id": "B.door_reopen", "tasks": ["P2", "P7"],
     "where": "balance.py:Weigh.ball_back_to_dish:1507-1521 (sync_door() > -0.12 -> open the door again)",
     "commits": ["0849d73 (door left open for the reading, 2026-11-12)"],
     "what": "before taking the ball off the pan, the door is found not open -> the door arm opens it again",
     "why": "with close_for_reading: false (lab_balance.yaml) the door is left open; this branch fires only when the door "
            "slide reading shows it moved shut (a surprise). With close_for_reading: true it is nominal and NOT withheld",
     "mechanism": "instance ball_back_to_dish + plan_door wrappers: plan_door(mode='open') inside ball_back_to_dish with "
                  "close_for_reading false -> report + step('door open for the pan pick', fail 'withheld:B.door_reopen: ...')"},
    # ---------------------------------------------------------------- all
    {"id": "ALL.resume_oracle", "tasks": ["P4a", "P1", "P2", "P7"],
     "where": "robots/lab_autonomy/resume.py (whole module: DAgger correction oracle)",
     "commits": ["(resume.py)"],
     "what": "takes over from any bench state using simulator ground truth (observe(): props, machine.list, arm states)",
     "why": "recovery from off-nominal states with GT; not part of a routine",
     "mechanism": "nothing to patch: no routine (transfer/carton/balance/furnace_loop) nor learning/eval/episode.py imports "
                  "it; only learning/data/dagger/{hook,monitor}.py do, via spec['hooks']. A mainline run must not load the "
                  "dagger hook (not applied by withhold(); listed for completeness)"},
]

_IDS_BY_TASK = {
    "P4a": ["T1.retry_after_pick_fail", "T1.put_back_bad_spot", "T1.retry_after_verify_fail", "T1.recentre_iterate",
            "T1.pregrasp_next_yaw_after_exec_fail"],
    "P1": ["P1.grasp_height_sidestep", "P1.second_look_hand", "P1.inspect_roll_skip"],
    "P2": ["B.recentre_iterate", "B.regrasp", "B.door_repush", "B.door_reopen"],
}
_IDS_BY_TASK["T1"] = _IDS_BY_TASK["P4a"]
_IDS_BY_TASK["P7"] = _IDS_BY_TASK["P2"]


class _Withheld(Exception):
    """Raised inside a routine method by a wrapper when a withheld branch would fire; caught by the wrapper of the
    enclosing step method, which turns it into that step's own failure."""

    def __init__(self, wid: str, reason: str):
        super().__init__(f"withheld:{wid}: {reason}")
        self.wid, self.reason = wid, reason


def _jev_accepts(stask, wid: str, why: str) -> bool:
    """The Jev layer (supervisor, jev mode only) may judge a withheld post-motion check inline: True = the scene already
    looks right, go on with no correction. Absent (mainline rows) or any error -> False (the mainline's own failure)."""
    acc = getattr(stask, "_jev_accept", None)
    if acc is None:
        return False
    try:
        return bool(acc(wid, why))
    except Exception:  # noqa: BLE001
        return False


def _fire(stask, report: Report, wid: str, reason: str) -> str:
    """Report a withheld branch once per (id, reason) call site and return the routine-facing reason. Deliberately
    adds NO note() event (the planners seed on len(stask.events))."""
    msg = f"withheld:{wid}: {reason}"
    fired = stask.__dict__.setdefault("_mlo_fired", [])
    fired.append({"id": wid, "reason": reason, "t": round(float(getattr(getattr(stask, "ex", None), "t", 0.0) or 0.0), 3)})
    try:
        report(wid, reason)
    except Exception:  # noqa: BLE001  (a supervisor's callback must never change the routine's behaviour)
        pass
    return msg


def _bind(stask, name: str, fn) -> Callable:
    """Instance-level override: stask.<name> = fn bound to stask; returns the ORIGINAL bound method (instance or class)."""
    orig = getattr(stask, name)
    stask.__dict__[name] = types.MethodType(fn, stask)
    return orig


def _step_fail_result(msg: str):
    from lab_autonomy.executor import StepResult

    return StepResult(False, msg)


# ============================================================================================ P4a: Transfer
def _transfer_run_mainline(self, ex) -> dict:
    """Transfer.run (robots/lab_autonomy/transfer.py:1355-1449, fingerprint SOURCE_FINGERPRINTS) copied and edited to ONE
    attempt. Kept verbatim: grip_check note, park, observe_top, pick-ball / free-spot selection (incl. the planning-time
    loop over spots via choose_arm), the pockets refine look, the wrist-camera refine look, pick, place, park, verify.
    Removed: the attempts loop (iterations >= 2), the loop-top 'placed' re-check (only reachable on a retry), the
    bad_spots filter (empty on attempt 1), pick-fail park/re-observe/continue, place-fail bad_spots + put_back, the
    verify-fail re-perceive/continue. Each removed branch reports and ends with the routine's own verdict shape."""
    import numpy as np
    from lab_autonomy import transfer as T

    report = self._mlo_report
    self.ex = ex
    if T._DEBUG_GT and self.bench.simulated:
        ex.trace_prop = self.cfg["densetone"]["prop"]
    self.events = []
    self.scene = T.Scene()
    self.bad_spots = []
    gc = T.grip_check(self.mass, self.mu, torque=T.GRIPPER.feedforward_torque * min(1.0, (T.GRIP_PRELOAD - 0.0005) / 0.003))
    self.note("grip_check", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in gc.items()})
    self.park()
    sc = self.observe_top()
    attempts = 0
    verdict = {"success": False, "reason": ""}
    for _once in range(1):  # was: while attempts < retries
        attempts += 1
        stn = self.stations["pick"]
        pick_balls = sorted([b for b in sc.balls if b.extra.get("station") == "pick"
                             and np.max(np.abs(b.center[:2] - stn.center[:2])) < stn.half_size],
                            key=lambda b: float(np.linalg.norm(b.center[:2] - stn.center[:2])))
        if not pick_balls:
            verdict["reason"] = "no densetone found at the pick station"
            break
        ball = pick_balls[0]
        if not sc.spots:
            verdict["reason"] = "no free spot found in the place fixture"
            break
        side = None
        for spot in list(sc.spots):  # planning-time enumeration of free spots (bad_spots is empty on attempt 1)
            floor = spot.get("floor_z", sc.floor_z.get("place", self.stations["place"].surface_z + 0.004))
            side = self.choose_arm(ball, spot, floor, sc.hmaps["place"])
            if side is not None:
                break
            self.note("spot_unreachable", spot=np.round(spot["xy"], 4).tolist())
        if side is None:
            verdict["reason"] = "no arm reaches both the pick and a free place spot"
            break
        self.place_before = [b_.center[:2].copy() for b_ in sc.balls if b_.extra.get("station") == "place"]
        self.place_hmap_before = sc.hmaps.get("place")
        self.note("plan_task", attempt=attempts, arm=side, ball=np.round(ball.center, 4).tolist(), spot=np.round(spot["xy"], 4).tolist(),
                  place_before=[np.round(c, 4).tolist() for c in self.place_before])
        hmap_place = sc.hmaps["place"]
        if self.cfg["place"].get("kind") == "pockets":
            tsc = self.look_with_wrist(side, np.array([*spot["xy"], floor + self.r]), label="inspect furnace tray")
            if tsc is not None:
                near = [s_ for s_ in tsc.spots if np.linalg.norm(s_["xy"] - spot["xy"]) < 0.02]
                if near:
                    spot = min(near, key=lambda s_: float(np.linalg.norm(s_["xy"] - spot["xy"])))
                    floor = spot["floor_z"]
                    hmap_place = tsc.hmaps["place"]
                    self.note("refine_place", arm=side, spot=np.round(spot["xy"], 4).tolist(), seat_z=round(spot["seat_z"], 4))
        wsc = self.look_with_wrist(side, ball.center, label="inspect densetone")
        if wsc is not None:
            near = [b for b in wsc.balls if np.linalg.norm(b.center - ball.center) < 0.03]
            if near:
                ball = near[0]
                self.note("refine_pick", arm=side, ball=np.round(ball.center, 4).tolist())
        r = self.pick(side, ball)
        if not r.ok:
            self.note("pick_failed", reason=r.reason)
            if r.reason.startswith("withheld:"):  # a withheld branch inside pick already reported
                verdict["reason"] = r.reason
            else:
                verdict["reason"] = _fire(self, report, "T1.retry_after_pick_fail", r.reason)
            verdict["arm"] = side
            break
        r = self.place(side, spot, floor, hmap_place)
        if not r.ok:
            self.note("place_failed", reason=r.reason)
            verdict["reason"] = r.reason if r.reason.startswith("withheld:") else _fire(self, report, "T1.put_back_bad_spot", r.reason)
            verdict["arm"] = side
            break
        self.park()
        ok, b = self.verify(spot, floor)
        self.note("verify", ok=ok, ball=None if b is None else np.round(b.center, 4).tolist())
        verdict["arm"] = side
        if ok:
            verdict = {"success": True, "reason": "", "arm": side}
            break
        verdict["reason"] = _fire(self, report, "T1.retry_after_verify_fail", "placement not verified")
    verdict["attempts"] = attempts
    return verdict


_PLANNING_FAIL = ("no collision-free path", "capacity check failed", "no straight-line path")


def _withhold_transfer(stask, report: Report) -> list[str]:
    stask._mlo_report = report
    o_pick = _bind(stask, "pick", lambda self, side, ball: _call_step(self, o_pick, side, ball))
    _bind(stask, "run", _transfer_run_mainline)

    o_rec = stask._recentre

    def _recentre(self, side, p_target, ball, *, label, max_shift=0.012):
        import numpy as np

        out = o_rec(side, p_target, ball, label=label, max_shift=max_shift)
        d = float(np.linalg.norm(out.position - p_target.position))
        if label.startswith("grasp height (") and d > 0.001:  # Transfer.pick would side-step again (k >= 1)
            why = f"ball still {1e3 * d:.1f} mm off the aim after the grasp-height side-step ({label})"
            _fire(self, report, "T1.recentre_iterate", why)
            if _jev_accepts(self, "T1.recentre_iterate", why):
                return p_target  # Jev: the ball is between the pads: close here (no further side-step)
            raise _Withheld("T1.recentre_iterate", why)
        return out

    _bind(stask, "_recentre", _recentre)

    o_pg = stask.plan_and_go

    def plan_and_go(self, side, q_goal, **kw):
        r = o_pg(side, q_goal, **kw)
        if (kw.get("label") == "pre-grasp" and not r.ok and not r.reason.startswith(_PLANNING_FAIL)
                and "trip" not in r.reason):
            why = f"pre-grasp approach failed in execution: {r.reason}"
            _fire(self, report, "T1.pregrasp_next_yaw_after_exec_fail", why)
            raise _Withheld("T1.pregrasp_next_yaw_after_exec_fail", why)
        return r

    _bind(stask, "plan_and_go", plan_and_go)
    return list(_IDS_BY_TASK["P4a"])


def _call_step(self, orig, *a, **kw):
    """Call a StepResult-returning step method; a _Withheld raised inside becomes that step's failure."""
    try:
        return orig(*a, **kw)
    except _Withheld as w:
        return _step_fail_result(f"withheld:{w.wid}: {w.reason}")


# ============================================================================================ P1: CartonPick
def _withhold_carton(stask, report: Report) -> list[str]:
    import numpy as np

    o_rec = stask.recentre

    def recentre(self, side, p_target, ball, *, label, max_shift=0.004, in_hand=True):
        out = o_rec(side, p_target, ball, label=label, max_shift=max_shift, in_hand=in_hand)
        if label == "grasp height":
            d = float(np.linalg.norm(out.position - p_target.position))
            lim = float(self.cc.get("recentre_bottom", 0.003))
            if d > lim:
                why = f"ball {1e3 * d:.1f} mm off the aim at grasp height (> recentre_bottom {1e3 * lim:.1f} mm)"
                _fire(self, report, "P1.grasp_height_sidestep", why)
                raise _Withheld("P1.grasp_height_sidestep", why)
        return out

    _bind(stask, "recentre", recentre)
    o_pick = _bind(stask, "pick", lambda self, g, q: _call_step(self, o_pick, g, q))

    # second look: eye's look planned (look_q not None) but its perceive_layer -> None
    o_lq = stask.look_q

    def look_q(self, side, target_b, heights, q0, ck=None):
        out = o_lq(side, target_b, heights, q0, ck)
        if getattr(self, "_mlo_in_look", False) and side == self.EYE and self._mlo_eye_look is None:
            self._mlo_eye_look = out[0] is not None
        return out

    _bind(stask, "look_q", look_q)
    o_pl = stask.perceive_layer

    def perceive_layer(self, frames):
        out = o_pl(frames)
        if out is None and getattr(self, "_mlo_in_look", False) and self._mlo_eye_look and self._mlo_layer_calls == 0:
            why = "ball layer not perceived"
            _fire(self, report, "P1.second_look_hand", why)
            self._mlo_layer_calls += 1
            raise _Withheld("P1.second_look_hand", why)
        if getattr(self, "_mlo_in_look", False):
            self._mlo_layer_calls += 1
        return out

    _bind(stask, "perceive_layer", perceive_layer)
    o_look = stask.look

    def look(self):
        self._mlo_in_look, self._mlo_eye_look, self._mlo_layer_calls = True, None, 0
        try:
            return _call_step(self, o_look)
        finally:
            self._mlo_in_look = False

    _bind(stask, "look", look)

    o_both = stask._both

    def _both(self, hand=None, eye=None, *, label, first=None):
        r = o_both(hand, eye, label=label, first=first)
        if getattr(self, "_mlo_in_inspect", False) and label.startswith("roll ") and not r.ok \
                and float(getattr(r, "t_end", 0.0) or 0.0) > float(getattr(r, "t_start", 0.0) or 0.0):
            why = f"roll failed: {r.reason}"
            _fire(self, report, "P1.inspect_roll_skip", why)
            raise _Withheld("P1.inspect_roll_skip", why)
        return r

    _bind(stask, "_both", _both)
    o_insp = stask.inspect

    def inspect(self, plan):
        self._mlo_in_inspect = True
        try:
            return _call_step(self, o_insp, plan)
        finally:
            self._mlo_in_inspect = False

    _bind(stask, "inspect", inspect)
    return list(_IDS_BY_TASK["P1"])


# ============================================================================================ P2 / P7: Weigh / Reweigh
def _bal_fail(self, report: Report, wid: str, why: str, step_name: str) -> bool:
    """Fail the way Weigh fails a step: v['reason'] (first failure wins, as Weigh.step) + step(name, False)."""
    msg = _fire(self, report, wid, why)
    v = getattr(self, "v", None)
    if isinstance(v, dict) and not v.get("reason"):
        v["reason"] = msg
    return self.step(step_name, _step_fail_result(msg))


def _withhold_balance(stask, report: Report) -> list[str]:
    import numpy as np

    # B.recentre_iterate: the 2nd 'grasp height' measurement within one descend_recentred
    o_rec = stask._recentre

    def _recentre(self, side, p_target, ball, *, label, max_shift=0.012):
        out = o_rec(side, p_target, ball, label=label, max_shift=max_shift)
        if getattr(self, "_mlo_in_descend", False) and label == "grasp height":
            self._mlo_gh += 1
            d = float(np.linalg.norm(out.position - p_target.position))
            if self._mlo_gh >= 2 and d > 0.001:
                why = f"ball still {1e3 * d:.1f} mm off the aim after the grasp-height side-step"
                if _jev_accepts(self, "B.recentre_iterate", why):
                    _fire(self, report, "B.recentre_iterate", why)  # (the withheld branch would have fired)
                    return p_target
                raise _Withheld("B.recentre_iterate", why)
        return out

    _bind(stask, "_recentre", _recentre)
    o_desc = stask.descend_recentred

    def descend_recentred(self, side, g, ball, *, other=None, label="descend"):
        self._mlo_in_descend, self._mlo_gh = True, 0
        try:
            return o_desc(side, g, ball, other=other, label=label)
        except _Withheld as w:
            return _bal_fail(self, report, w.wid, w.reason, "centre on the ball")
        finally:
            self._mlo_in_descend = False

    _bind(stask, "descend_recentred", descend_recentred)

    # B.regrasp
    def regrasp(self, side, g, c):
        off = float(np.linalg.norm(np.asarray(c, float) - self.aim_in_tcp()))
        tol = float(self.bc.get("bih_tol_m", 0.003))
        return _bal_fail(self, report, "B.regrasp", f"ball {1e3 * off:.1f} mm off its spot in the hand (> {1e3 * tol:.1f} mm)",
                         "ball in hand (wrist camera)")

    _bind(stask, "regrasp", regrasp)

    # B.door_repush: the first post-push door reading 'not shut' inside push_door_shut
    o_ds = stask.door_shut

    def door_shut(self):
        out = o_ds()
        if getattr(self, "_mlo_in_push", False) and not out[0]:
            raise _Withheld("B.door_repush", f"door slide {1e3 * out[1]:+.1f} mm: not shut")
        return out

    _bind(stask, "door_shut", door_shut)
    o_push = stask.push_door_shut

    def push_door_shut(self, side, dc):
        self._mlo_in_push = True
        try:
            return o_push(side, dc)
        except _Withheld as w:
            self._mlo_in_push = False
            return _bal_fail(self, report, w.wid, w.reason, "draft door shut (door slide reading)")
        finally:
            self._mlo_in_push = False

    _bind(stask, "push_door_shut", push_door_shut)

    # B.door_reopen: plan_door(mode='open') inside ball_back_to_dish when the door is meant to stay open
    o_pd = stask.plan_door

    def plan_door(self, side, mode, *a, **kw):
        if getattr(self, "_mlo_in_back", False) and mode == "open" and not bool(self.bc.get("close_for_reading", False)):
            raise _Withheld("B.door_reopen", f"draft door found at slide {1e3 * float(self.geom.slide.get(self.DOOR, 0.0)):+.1f} mm "
                                             "(not open) before the pan pick")
        return o_pd(side, mode, *a, **kw)

    _bind(stask, "plan_door", plan_door)
    o_back = stask.ball_back_to_dish

    def ball_back_to_dish(self):
        self._mlo_in_back = True
        try:
            return o_back()
        except _Withheld as w:
            return _bal_fail(self, report, w.wid, w.reason, "door open for the pan pick")
        finally:
            self._mlo_in_back = False

    _bind(stask, "ball_back_to_dish", ball_back_to_dish)
    return list(_IDS_BY_TASK["P2"])


# ============================================================================================ entry points
def _safety_net(stask, task: str) -> None:
    """A _Withheld that escaped every step wrapper (an unforeseen call path) still ends as the routine's failure verdict
    instead of an exception in the harness."""
    o_run = stask.run

    def run(self, ex):
        self._mlo_fired = []
        try:
            v = o_run(ex)
        except _Withheld as w:
            msg = f"withheld:{w.wid}: {w.reason}"
            if task in ("P2", "P7"):
                v = getattr(self, "v", None) or {"success": False, "steps": {}, "reason": ""}
                v["success"], v["reason"] = False, v.get("reason") or msg
            elif task == "P1":
                v = {"success": False, "steps": getattr(self, "steps", {}), "reason": msg}
            else:
                v = {"success": False, "reason": msg, "attempts": 1}
        if isinstance(v, dict):  # additive key only: the withheld branches that fired (empty on a nominal run)
            v["withheld"] = withheld_fired(self)
        return v

    _bind(stask, "run", run)


def withhold(task: str, stask, report: Report) -> list[str]:
    """Apply the mainline-only patches for ``task`` (P4a | T1 | P1 | P2 | P7) to THIS routine object. Returns the ids
    applied. ``report(id, reason)`` is called when a withheld branch would have fired. Idempotent per object."""
    if getattr(stask, "_mlo_applied", None) is not None:
        return list(stask._mlo_applied)
    t = "P4a" if task == "T1" else task
    if t == "P4a":
        ids = _withhold_transfer(stask, report)
    elif t == "P1":
        ids = _withhold_carton(stask, report)
    elif t in ("P2", "P7"):
        ids = _withhold_balance(stask, report)
    else:
        raise ValueError(f"mainline_t1t2: task {task!r} not covered (P4a, P1, P2, P7)")
    _safety_net(stask, t)
    stask._mlo_applied = list(ids)
    return ids


def withheld_fired(stask) -> list[dict]:
    """The withheld branches that fired on this routine object (id, reason, sim t)."""
    return list(getattr(stask, "_mlo_fired", []) or [])


# ============================================================================================ stage maps
_STAGES = {
    "P4a": [
        {"name": "observe", "methods": ["Transfer.park", "Transfer.observe_top"], "resumable_from_own_perception": True,
         "notes": "both arms to home (camera-clear), pole camera RGB-D -> station planes, balls (sphere RANSAC), boat height map + free "
                  "spots. Assumes nothing: re-running from here IS Transfer.run (re-entrant; resume.py _res_p4a uses it). Needs both "
                  "arms able to plan home and nothing held."},
        {"name": "plan", "methods": ["Transfer.choose_arm", "Transfer.grasp_candidates", "Transfer.place_plan"],
         "resumable_from_own_perception": True,
         "notes": "no motion; IK over 24 grasp yaws x arms x free spots from the last scene. Safe to redo after observe."},
        {"name": "look", "methods": ["Transfer.look_with_wrist('inspect densetone')"], "resumable_from_own_perception": True,
         "notes": "wrist camera 20 cm over the ball -> refined ball estimate. Assumes the ball near the pole-camera estimate (3 cm)."},
        {"name": "pick", "methods": ["Transfer.pick (pre-grasp, _recentre x3, descend, close, lift, holding)"],
         "resumable_from_own_perception": True,
         "notes": "needs a ball estimate (scene) and an empty, open-able hand; re-perceives the ball with the wrist camera at the "
                  "pre-grasp/hover/grasp height. A retry from here needs a fresh observe/look first (stale ball pose otherwise)."},
        {"name": "place", "methods": ["Transfer.place (place_plan, transport plan_and_go, descend, release, retreat)"],
         "resumable_from_own_perception": False,
         "notes": "assumes the ball HELD in the hand at the nominal spot (PAD_X), a spot/floor/height map from the pre-pick "
                  "observe and place_before/place_hmap_before set; resume.py re-observes for a spot first (observe_top + place)."},
        {"name": "verify", "methods": ["Transfer.park", "Transfer.verify"], "resumable_from_own_perception": True,
         "notes": "self-check only (pole camera + change detection vs place_hmap_before). Needs place_hmap_before from before the "
                  "placement; without it falls back to the sphere fit."},
    ],
    "P1": [
        {"name": "look", "methods": ["CartonPick.look (dish look + carton ball-layer look, perceive_layer)"],
         "resumable_from_own_perception": True,
         "notes": "both wrist cameras; sets dish_scene, dish_hmap_before (EMPTY dish: verify's change map) and layer. Re-running "
                  "it after the ball is in the dish would make the 'before' map wrong for verify."},
        {"name": "grasp selection", "methods": ["CartonPick.choose_grasp (grasp_candidates, plan_grasp)"],
         "resumable_from_own_perception": True, "notes": "no motion; from the layer; seeded ball choice (self.seed)."},
        {"name": "inspection plan", "methods": ["CartonPick.inspect_plan"], "resumable_from_own_perception": True,
         "notes": "no motion; hand/eye configuration for the inspection, planned from the grasp's pre-grasp."},
        {"name": "pick", "methods": ["CartonPick.pick (pre-grasp, servo_descend: servo_to + recentre, two-stage close, lift)"],
         "resumable_from_own_perception": True,
         "notes": "needs the hand empty and open and a grasp g from the current layer (the layer is stale if balls moved: redo look)."},
        {"name": "inspect", "methods": ["CartonPick.inspect"], "resumable_from_own_perception": False,
         "notes": "assumes the ball held between the pads at ball_in_tcp and the inspection plan; reading only."},
        {"name": "place", "methods": ["CartonPick.place_in_dish"], "resumable_from_own_perception": False,
         "notes": "uses dish_scene.spots[0] from the FIRST look (not re-perceived); with the ball in the hand the hand's own camera "
                  "cannot see the dish well (resume.py falls back to GT for the dish there)."},
        {"name": "verify", "methods": ["CartonPick.verify_dish"], "resumable_from_own_perception": True,
         "notes": "self-check; change detection needs dish_hmap_before from the first (empty-dish) look."},
    ],
    "P2": [
        {"name": "balance ready (on, zero)", "methods": ["Weigh.ensure_ready (+press_key on/off / tare)"],
         "resumable_from_own_perception": True, "notes": "reads the balance display (machine state); presses keys only if off/non-zero."},
        {"name": "open door + pick", "methods": ["Weigh.open_door_with_pick (find_ball, plan_door, wrist_ball, plan_grasp, "
                                                 "descend_recentred, close_on_ball, lift, holding, check_ball_in_hand)"],
         "resumable_from_own_perception": True,
         "notes": "assumes the door SHUT (the push opens it from the closed stop; resume.py shuts it first), the ball in its dish, "
                  "both hands empty. Ball from pole + wrist camera; door from its slide joint."},
        {"name": "onto the pan", "methods": ["Weigh.ball_onto_pan (plan_pan, plan_via, carry_traj, sag_correct, release)"],
         "resumable_from_own_perception": False,
         "notes": "assumes the ball held and self.bih (ball-in-hand measured by check_ball_in_hand after the lift), door open."},
        {"name": "park + read", "methods": ["Weigh.park_both", "Weigh.read_mass (wait_stable)"], "resumable_from_own_perception": True,
         "notes": "no manipulation; reads the display. Safe to redo while the ball rests on the pan."},
        {"name": "back to dish + close door", "methods": ["Weigh.ball_back_to_dish (observe_top, plan_pan(ball_on_pan_B), "
                                                          "close_on_ball, place_plan, push_door_shut)"],
         "resumable_from_own_perception": False,
         "notes": "the pan grasp aims at pan_plan['ball_B'] = where the routine RELEASED the ball (memory, not perceived; resume.py "
                  "substitutes GT); needs self.ball (dish detection) and the door open (close_for_reading false)."},
        {"name": "final check", "methods": ["Weigh.park_both", "Weigh.observe_top (ball back in the dish)"],
         "resumable_from_own_perception": True, "notes": "self-check (pole camera)."},
    ],
}
_STAGES["T1"] = _STAGES["P4a"]
_STAGES["P7"] = [dict(s) for s in _STAGES["P2"]] + [
    {"name": "crack check", "methods": ["Reweigh.on_wrist_look (called from open_door_with_pick's wrist look)", "Reweigh.run"],
     "resumable_from_own_perception": True,
     "notes": "the wrist-camera sphere-fit residual taken during the dish look of 'open door + pick'; Reweigh.run fails if it "
              "never ran (crack None)."},
]
_STAGES["P7"][1] = {**_STAGES["P7"][1], "notes": _STAGES["P2"][1]["notes"] + " P7: Reweigh.wrist_ball (35 mm crop) + crack check."}


def stages(task: str) -> list[dict]:
    """The routine's nominal stage sequence for Jev's RETRY_STAGE / RESET_TO_STAGE: [{name, methods, method,
    resumable_from_own_perception, notes}]."""
    out = []
    for s in _STAGES[task]:
        d = dict(s)
        d["method"] = d["methods"][0]
        out.append(d)
    return out
