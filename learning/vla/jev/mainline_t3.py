"""Mainline-only scripted teacher (experiment T3): withhold the routine's pre-scripted edge-case handling at runtime.

The scripted routines in robots/lab_autonomy are NOT edited. ``withhold(task, stask, report)`` patches ONE routine
object (``stask``, built by learning/data/record_ep.make_task) in place, per instance (instance attributes that shadow
the class methods: ``types.MethodType``), so that every branch the pre-registered rule calls an edge case FAILS the way
the routine already fails a step, with reason ``withheld:<id>: <original reason>``, and calls ``report(id, reason)``
so a supervisor (TypeSafe Jev) learns it. No class is patched; ``undo(stask)`` removes the instance attributes again.

Pre-registered rule and the audit: learning/vla/jev/WITHHELD_t3.md.

Mechanisms (all per instance):
  * interceptors on the routine's motion calls (linear / parallel / plan_and_go / follow_path / cart / ...), keyed by
    the routine's own motion labels: a withheld branch's first motion returns a failed StepResult WITHOUT moving, so
    the routine's own failure path (let go, back out, park) runs as written;
  * small copied-and-edited methods (pinch_wedges, close_door_any) with the retry removed (source lines cited);
  * step wrappers on the routine's step methods: if any withheld branch fired during the step, its result becomes
    StepResult(False, 'withheld:<id>: <reason>') (the routine then stops its step sequence as on any failed step).

Import-safe: lab_autonomy is imported lazily (the harness has robots/ on sys.path).
"""
from __future__ import annotations

import dataclasses
import types

# ----------------------------------------------------------------------------------------------------------- registry
WITHHELD: list[dict] = [
    {"id": "door_topup", "tasks": ["P4b", "P4c", "P5"],
     "where": "robots/lab_autonomy/furnace.py:FurnaceLoad.move_door:428-445 (top-up + 'stroke orientation' retry); "
              "furnace.py:FurnaceLoad.move_door_both:694-699 (two-hand top-up)",
     "commits": ["0451c88", "16411ea", "8c72512", "cffaf10"],
     "what": "after the door stroke the hand's measured travel is >= 8 mm short of the planned lift ('door_short'): a "
             "second stroke tops it up (and, if that line is unplannable, again in the stroke's own orientation)",
     "why": "entered only because a check after motion observed an unexpected world outcome (door short); then tries "
            "another stroke = top-up strokes after a short door",
     "mechanism": "interceptor: linear/parallel labelled '<label>: top up' / ': top up (stroke orientation)' returns a "
                  "failed StepResult without moving; move_door(_both) then lets go as written; step wrapper fails the step"},
    {"id": "pinch_recentre", "tasks": ["P4b", "P4c", "P5"],
     "where": "robots/lab_autonomy/furnace.py:FurnaceLoad.pinch_wedges:625-643 (for deeper in (0.0, 0.004))",
     "commits": ["d26f32f", "4fa60e4", "c3b83b7", "75ab626 (superseded by d26f32f)"],
     "what": "a wedge pinch whose force-commanded close stopped one-sided or missed (executor expect=): open, re-centre "
             "on the wedge, close again; then 4 mm deeper and close again",
     "why": "re-grasp / re-centre / deeper pinch after a missed or one-sided pinch",
     "mechanism": "instance method replaced by a copy of furnace.py:601-648 without the retry loop: the first bad close "
                  "returns the routine's own failure (no squeeze, no stroke); move_door / move_door_both let go"},
    {"id": "boat_look2", "tasks": ["P4b", "P5"],
     "where": "robots/lab_autonomy/furnace.py:FurnaceLoad.observe_boat:840-843 + _boat_second_look:879-915 "
              "(P5 reaches it through Unload.verify_on_bench -> observe_boat)",
     "commits": ["31b867d"],
     "what": "the first wrist look finds no boat: look again from a camera shifted 40-80 mm, merge clouds, ring-fit",
     "why": "second look after a failed look (object not found)",
     "mechanism": "instance _boat_second_look -> report + (None, None): observe_boat returns None -> load_boat 'boat not "
                  "found at the staging spot' / verify_on_bench 'no boat on the staging spot'"},
    {"id": "push_strokes", "tasks": ["P4c"],
     "where": "robots/lab_autonomy/furnace.py:FurnaceLoad.push_boat:1157-1219 (for stroke in range(5), stroke >= 1)",
     "commits": ["0451c88", "2fff949"],
     "what": "after a push stroke the pole camera finds the boat's rear > push_tol (5 mm) short of the goal: another "
             "(correction) stroke, up to 5",
     "why": "retry-loop iteration >= 2 entered because the post-motion check saw the boat short",
     "mechanism": "instance _push_plan: the 2nd call within one push_boat returns None (push_boat's own 'no plan' exit: "
                  "final look + park run as written); step wrapper fails push_boat"},
    {"id": "close_strokes", "tasks": ["P4c"],
     "where": "robots/lab_autonomy/furnace.py:FurnaceLoad.close_door_any:717-734",
     "commits": ["0edbbb7", "16411ea", "f44e018"],
     "what": "door still above 4 mm after a closing pinch stroke: up to 3 strokes; with close_by_wedge_top a failed "
             "wedge-top push falls back to pinch strokes",
     "why": "retry-loop iterations >= 2 / fallback after an observed failure (door not shut)",
     "mechanism": "instance close_door_any replaced by a copy with one stroke (and no wedge-top -> stroke fallback)"},
    {"id": "exec_fallback", "tasks": ["P4b", "P4c", "P5"],
     "where": "furnace.py move_door:394-396 (pre-grasp alone after the parallel), 462-468 (let-go alternatives), "
              "load_boat:1013-1015, push_boat:1182-1192/1197-1201 (staging approach, joint move, shallower push), "
              "move_door_both:707-711, hand_out_of_mouth:1074-1078; furnace_unload.py pull_to_lip:726-733/786-789, "
              "unload_boat:1028-1048 (RRT carry, further out, re-plan after level_carry), _unload_pick:1149-1152",
     "commits": ["16411ea", "8cf89c8", "2fff949", "cae152b", "bcb269e", "a1c3982", "023f8f1", "098f42e", "e9e0c77", "ef68b43"],
     "what": "a motion FAILED IN EXECUTION (executor trip / timeout / stop; not a planner refusal) and the routine tries "
             "another motion for the same goal (alone instead of in parallel, another let-go line, a shallower push, ...)",
     "why": "fallback poses / margins triggered by an execution failure. The same fallbacks after a PLANNING failure "
            "(no straight-line path / no collision-free path / capacity check / parallel plan_failed) are kept",
     "mechanism": "interceptor: the fallback motion's label after an execution-failed primary returns a failed "
                  "StepResult without moving; step wrapper fails the step"},
    {"id": "tc_follow", "tasks": ["P6"],
     "where": "robots/lab_autonomy/thermal.py:TCProbe.run:2043-2061 (hold: 'probe: follow the ball')",
     "commits": ["b04675e", "ffb14a6"],
     "what": "during the hold the watching wrist camera sees the ball has moved > follow_min_mm: the hand follows it",
     "why": "object moved -> the routine re-positions (written for the ball creeping under the probe on GPU)",
     "mechanism": "interceptor on cart('probe: follow the ball'): no motion, hold ended (pc['max_hold_s'] -> -1 until "
                  "the next step), the routine's own 'settle' step fails ('reading did not settle'), the probe goes back"},
    {"id": "tc_reaim", "tasks": ["P6"],
     "where": "robots/lab_autonomy/thermal.py:TCProbe.run:2065-2121 (falling reading: re-press, re-aim, retouch, press again)",
     "commits": ["5e437c5", "2487968", "268f5fb", "e634751", "bb04f04", "dfbebd4"],
     "what": "the reading falls (> 1 C per 0.5 s): the tip lost the ball; re-press 0.4 mm, else 4 mm up / across / down "
             "until the reading rises (up to 5 times), else press 0.5 mm more",
     "why": "retry after a lost contact (failed reading)",
     "mechanism": "interceptors on cart('probe: press again' / 'probe: over the ball again') and line_path while the hold "
                  "is stopped: no motion, hold ended, 'settle' step fails withheld"},
    {"id": "ball_recheck_reaim", "tasks": ["P6"],
     "where": "robots/lab_autonomy/thermal.py:TCProbe.run:1972-1986 ('probe: over the ball (re-aimed)')",
     "commits": ["5e437c5"],
     "what": "the right wrist camera's second look finds the ball > 2 mm from the first fix: re-plan the touch, re-aim",
     "why": "object moved (seen by a check after the move over the ball) -> re-aim",
     "mechanism": "interceptor on plan_and_go_payload('probe: over the ball (re-aimed)'): failed StepResult -> the "
                  "routine's own step 'over ball (re-aimed)' fails and run() returns"},
    {"id": "probe_look_wider", "tasks": ["P6"],
     "where": "robots/lab_autonomy/thermal.py:TCProbe.run:2269-2270 (measure_probe(..., cone=1.0, max_turn=60))",
     "commits": ["48c469a"],
     "what": "the probe is not found where it should hang in the hand: look again with a wider cone",
     "why": "second look after a failed look (object not found / slipped in the pinch)",
     "mechanism": "interceptor on measure_probe(cone=1.0): None; the next servo_tip is blocked -> step 'tip over the "
                  "bore' fails withheld"},
    {"id": "probe_upright", "tasks": ["P6"],
     "where": "robots/lab_autonomy/thermal.py:TCProbe.run:2277-2286 ('probe: upright over the clip')",
     "commits": ["5e92c64"],
     "what": "the measured probe shaft is tilted > 1.5 deg in the pinch: turn the hand about the tip until vertical (x2)",
     "why": "object slipped/turned in the grasp (observed after motion) -> corrective re-orientation",
     "mechanism": "interceptor on cart('probe: upright over the clip ...'): no motion; servo_tip blocked -> step 'tip "
                  "over the bore' fails withheld"},
    {"id": "resume", "tasks": ["P4b", "P4c", "P5", "P6"],
     "where": "robots/lab_autonomy/resume.py (whole module)",
     "commits": ["(DAgger oracle)"],
     "what": "resume-from-state correction oracle (DAgger)",
     "why": "recovery from arbitrary states; listed as withheld by the rule",
     "mechanism": "nothing to patch: no routine imports it; only learning/data/dagger/{hook,monitor}.py (episode hooks "
                  "named in spec['hooks']) do. A nominal stask.run(ex) never calls it"},
]

_IDS_BY_TASK = {t: [w["id"] for w in WITHHELD if t in w["tasks"] and w["id"] != "resume"] for t in ("P4b", "P4c", "P5", "P6")}

# planner refusals (KEPT: planning-internal fallbacks) vs execution failures (fallbacks WITHHELD)
_PLAN_REASONS = ("no straight-line path", "no collision-free path", "capacity check failed", "level carry: no level path",
                 "push: no approach above the start")


def _is_exec_failure(r) -> bool:
    if r is None or getattr(r, "ok", True):
        return False
    reason = str(getattr(r, "reason", "") or "")
    if reason.startswith("withheld:"):
        return True  # a blocked motion counts as failed: its own fallbacks stay blocked
    if reason.startswith(_PLAN_REASONS):
        return False
    info = getattr(r, "info", None) or {}
    if isinstance(info, dict) and info.get("mode") in ("plan_failed", "conflict"):
        return False
    return True


class _SR:
    """Fallback StepResult (only when lab_autonomy is not importable, e.g. offline tests)."""

    def __init__(self, ok, reason="", t_start=0.0, t_end=0.0, info=None):
        self.ok, self.reason, self.t_start, self.t_end, self.info = ok, reason, t_start, t_end, info or {}


def _fail(reason: str, like=None):
    if like is not None and dataclasses.is_dataclass(like) and not isinstance(like, type):
        try:
            return dataclasses.replace(like, ok=False, reason=reason)
        except Exception:  # noqa: BLE001
            pass
    try:
        from lab_autonomy.executor import StepResult
    except Exception:  # noqa: BLE001
        return _SR(False, reason)
    return StepResult(False, reason)


# -------------------------------------------------------------------------------------------------------------- guard
class _Guard:
    def __init__(self, task, stask, report):
        self.task, self.stask, self.report = task, stask, report
        self.fired: list[tuple[str, str]] = []
        self.last = None  # (method, label, result) of the last intercepted motion
        self.installed: list[str] = []
        self.push_plans = 0
        self.pending = None  # P6: a withheld id waiting for the routine's next step() record
        self.hold_saved = None
        self.accepted: list[tuple[str, str]] = []  # fired checks Jev judged fine (reported, but not failing the step)
        self.accept = None  # Jev layer: accept(wid, reason) -> bool (the scene already looks right: go on, no correction)

    def fire(self, wid: str, reason: str) -> str:
        self.fired.append((wid, reason))
        try:
            self.stask.note("withheld", id=wid, reason=reason)
        except Exception:  # noqa: BLE001 - notes are a nicety
            pass
        try:
            self.report(wid, reason)
        except Exception:  # noqa: BLE001 - the supervisor's hook never breaks the routine
            pass
        return f"withheld:{wid}: {reason}"


def _install(g: _Guard, name: str, make):
    """Shadow stask.<name> with an instance attribute make(orig_bound) -> function(self, *a, **kw)."""
    stask = g.stask
    orig = getattr(stask, name, None)
    if orig is None:
        return False
    setattr(stask, name, types.MethodType(make(orig), stask))
    g.installed.append(name)
    return True


def undo(stask) -> None:
    """Remove every instance attribute withhold() installed (the class methods show through again)."""
    g = getattr(stask, "_mainline_guard", None)
    if g is None:
        return
    for name in reversed(g.installed):
        stask.__dict__.pop(name, None)
    if g.hold_saved is not None:
        stask.pc["max_hold_s"] = g.hold_saved
    del stask._mainline_guard


# ------------------------------------------------------------------------------------- furnace (P4b / P4c / P5) rules
def _ends(label: str, *suf) -> bool:
    return any(label.endswith(s) for s in suf)


def _furnace_exec_fallback(prev_label: str, label: str) -> bool:
    """Is ``label`` the routine's fallback for the motion ``prev_label`` (which failed)?"""
    if ": pre-grasp + " in prev_label and _ends(label, ": pre-grasp"):  # move_door / load_boat parallel -> alone
        return True
    if prev_label == "push: over the rim" and label == "push: behind the boat":  # -> _approach_via_staging
        return True
    if prev_label == "push: behind the boat" and label in ("push: behind the boat", "push: in under the door"):
        return True
    if prev_label == "push: down behind the wall" and label == "push: down behind the wall (joint move)":
        return True
    if prev_label == "push" and label == "push":  # shallower push target
        return True
    if (": let go" in prev_label or _ends(prev_label, ": fingers off the wedges")) and "let go" in label:
        return True
    if prev_label == label and label in ("boat: hand out of the mouth", "right hand: out of the mouth", "boat: further out"):
        return True
    if prev_label == "right hand in, left hand parks" and (label.startswith("park ") or label.startswith("right hand over the boat")):
        return True
    if prev_label.startswith("park ") and label.startswith("right hand over the boat"):
        return True
    if prev_label == "left hand to the boat at the lip" and label == "boat: over the side wall":
        return True
    if prev_label in ("level carry", "boat: carry to the bench", "boat: further out") and label in ("boat: carry to the bench", "boat: further out"):
        return True
    return False


def _motion_interceptor(g: _Guard, meth: str):
    def make(orig):
        def w(self, *a, **kw):
            label = str(kw.get("label", "") or "")
            if _ends(label, ": top up", ": top up (stroke orientation)"):
                why = f"{label}: door short after the stroke (hand travel >= 8 mm short): top-up stroke"
                r = _fail(g.fire("door_topup", why))
                if g.accept is not None:  # the Jev layer looks at the door: open/closed enough -> go on without a top-up
                    try:
                        sens = None
                        try:  # the routine's own door-lift reading (the door switch stand-in it already reads)
                            sens = {"furnace_door_lift_mm": round(1e3 * float(self.joint("door_lift")))}
                        except Exception:  # noqa: BLE001
                            pass
                        if (g.accept("door_topup", why, sens) if sens else g.accept("door_topup", why)):
                            r = _ok()
                            g.accepted.append(g.fired.pop())  # judged fine: the step wrapper must not fail the step
                    except Exception:  # noqa: BLE001 - fail closed to the mainline's own failure
                        pass
                g.last = (meth, label, r)
                return r
            if g.last is not None and _is_exec_failure(g.last[2]) and _furnace_exec_fallback(g.last[1], label):
                r = _fail(g.fire("exec_fallback", f"'{g.last[1]}' failed in execution ({str(g.last[2].reason)[:120]}): "
                                                  f"fallback '{label}'"))
                g.last = (meth, label, r)
                return r
            r = orig(*a, **kw)
            g.last = (meth, label, r)
            return r
        return w
    return make


def _level_carry_recorder(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            r = orig(*a, **kw)
            g.last = ("level_carry", "level carry", r)
            return r
        return w
    return make


def _step_wrapper(g: _Guard, name: str):
    def make(orig):
        def w(self, *a, **kw):
            n0 = len(g.fired)
            g.last = None
            if name == "push_boat":
                g.push_plans = 0
            r = orig(*a, **kw)
            g.last = None
            if len(g.fired) > n0 and r is not None and hasattr(r, "ok"):
                reason = str(getattr(r, "reason", "") or "")
                if not reason.startswith("withheld:"):
                    wid, why = g.fired[n0]
                    reason = f"withheld:{wid}: {why}" + (f" | {reason}" if reason else "")
                return _fail(reason, like=r)
            return r
        return w
    return make


def _second_look(g: _Guard):
    def make(orig):
        def w(self, c, sp1, fr1):
            g.fire("boat_look2", "boat not found at the staging spot on the first wrist look: second look")
            return None, None
        return w
    return make


def _push_plan(g: _Guard):
    def make(orig):
        def w(self, at_y, x_rear, goal_rear, ck):
            g.push_plans += 1
            if g.push_plans >= 2:
                g.fire("push_strokes", f"after the push stroke the pole camera sees the boat rear at {float(x_rear):.4f}, more than "
                                       f"push_tol short of {float(goal_rear):.4f}: another stroke")
                return None
            return orig(at_y, x_rear, goal_rear, ck)
        return w
    return make


def _pinch_wedges_mainline(g: _Guard):
    """Copy of robots/lab_autonomy/furnace.py FurnaceLoad.pinch_wedges (lines 601-648) with the re-centre / deeper
    retry loop (lines 625-643) replaced by: report + the routine's own failure result."""

    def make(orig):
        def pinch_wedges(self, sides, label, *, speed=0.008, picks=None):
            from lab_autonomy.furnace import DOOR_WEDGE_Q, GRIPPER, Grip

            closed = {s_: self.desc.arms[s_].gripper.closed for s_ in sides}
            wq = float(self.fc.get("door_wedge_q", DOOR_WEDGE_Q))
            if picks:
                self.centre_on_wedges(picks, label)
            r_ = self.parallel(**{s_: Grip(closed[s_], torque=GRIPPER.feedforward_torque, max_time=2.0, speed=speed, expect=wq)
                                  for s_ in sides}, label=f"{label}: pinch")
            arms = r_.info.get("arms", {})
            info = {s_: dict(arms.get(s_, {})) for s_ in sides}
            self.note("door_pinch", finger={s_: round(float(v.get("position", 0.0)), 4) for s_, v in info.items()},
                      contact_q={s_: v.get("contact_q") for s_, v in info.items()}, one_sided=[s_ for s_, v in info.items() if v.get("one_sided")],
                      missed=[s_ for s_, v in info.items() if v.get("missed")], wedge_q=wq)
            bad = [s_ for s_ in sides if info[s_].get("one_sided") or info[s_].get("missed")]
            if bad:
                kinds = {s_: ("one_sided" if info[s_].get("one_sided") else "missed") for s_ in bad}
                why = f"{label}: {', '.join(bad)} never got both pads on the wedge (no squeeze, no stroke) {kinds}"
                return _fail(g.fire("pinch_recentre", why + ": re-centre / deeper pinch"))
            from lab_autonomy.executor import StepResult

            return StepResult(True, "", info={"pinch": info})
        return pinch_wedges
    return make


def _close_door_any_mainline(g: _Guard):
    """Copy of robots/lab_autonomy/furnace.py FurnaceLoad.close_door_any (lines 717-734): one stroke, no fallback."""

    def make(orig):
        def close_door_any(self):
            if self.fc.get("close_by_wedge_top", False):
                r = self.close_door()
                if r.ok:
                    return r
                return _fail(g.fire("close_strokes", f"wedge-top push failed ({r.reason}): pinch-stroke fallback"), like=r)
            self.move_door(-0.02, "close the door (stroke 1)")
            L = self.joint("door_lift")
            self.note("door_close_stroke", stroke=1, lift=round(L, 4))
            if L <= 0.004:
                st = self.state()
                return _fail("", like=None) if st.get("door_open") else _ok()
            return _fail(g.fire("close_strokes", f"door still at {L:.3f} m after closing stroke 1: another stroke"))
        return close_door_any
    return make


def _ok():
    try:
        from lab_autonomy.executor import StepResult
    except Exception:  # noqa: BLE001
        return _SR(True, "")
    return StepResult(True, "")


# ----------------------------------------------------------------------------------------------------- P6 TCProbe rules
def _stop_hold(g: _Guard):
    pc = g.stask.pc
    if g.hold_saved is None:
        g.hold_saved = pc.get("max_hold_s")
    pc["max_hold_s"] = -1.0  # TCProbe.run's hold loop (thermal.py:2032) ends at its next test


def _restore_hold(g: _Guard):
    if g.hold_saved is not None:
        g.stask.pc["max_hold_s"] = g.hold_saved
        g.hold_saved = None


_P6_CART = {"probe: follow the ball": ("tc_follow", "the watching camera saw the ball move during the hold: follow it"),
            "probe: press again": ("tc_reaim", "the reading fell (tip lost the ball): press again / re-aim"),
            "probe: over the ball again": ("tc_reaim", "the reading fell (tip lost the ball): re-aim over the ball")}


def _p6_cart(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            label = str(kw.get("label", "") or "")
            if g.pending is not None:  # a withheld branch already fired: its follow-on motions stay blocked
                return _fail(f"withheld:{g.pending[0]}: {g.pending[1]}")
            if label in _P6_CART:
                wid, why = _P6_CART[label]
                g.pending = g.pending or (wid, why)
                _stop_hold(g)
                return _fail(g.fire(wid, why))
            if label.startswith("probe: upright over the clip"):
                why = f"the measured probe shaft is tilted in the pinch: {label}"
                g.pending = g.pending or ("probe_upright", why)
                return _fail(g.fire("probe_upright", why))
            return orig(*a, **kw)
        return w
    return make


def _p6_line_path(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            if g.pending is not None:
                return None
            return orig(*a, **kw)
        return w
    return make


def _p6_payload(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            label = str(kw.get("label", "") or "")
            if label == "probe: over the ball (re-aimed)":
                why = "the right wrist camera's re-check found the ball > 2 mm from the first fix: re-aim the touch"
                return _fail(g.fire("ball_recheck_reaim", why))
            return orig(*a, **kw)
        return w
    return make


def _p6_measure(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            if float(kw.get("cone", 0.45)) >= 1.0:
                why = "the probe was not found where it should hang in the hand: look again with a wider cone"
                g.pending = g.pending or ("probe_look_wider", why)
                g.fire("probe_look_wider", why)
                return None
            return orig(*a, **kw)
        return w
    return make


def _p6_servo(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            if g.pending is not None:
                return _fail(f"withheld:{g.pending[0]}: {g.pending[1]}"), None
            return orig(*a, **kw)
        return w
    return make


def _p6_step(g: _Guard):
    def make(orig):
        def w(self, verdict, name, r):
            if g.pending is not None:
                wid, why = g.pending
                g.pending = None
                _restore_hold(g)
                reason = str(getattr(r, "reason", "") or "")
                if not reason.startswith("withheld:"):
                    reason = f"withheld:{wid}: {why}" + (f" | {reason}" if reason else "")
                r = _fail(reason, like=r)
            return orig(verdict, name, r)
        return w
    return make


def _p6_run(g: _Guard):
    def make(orig):
        def w(self, *a, **kw):
            try:
                return orig(*a, **kw)
            finally:
                _restore_hold(g)
        return w
    return make


# ------------------------------------------------------------------------------------------------------------ public
_FURNACE_STEPS = ("move_door", "move_door_both", "load_boat", "push_boat", "close_door_any", "close_door", "pull_to_lip",
                  "unload_boat", "verify_on_bench")
_FURNACE_MOTIONS = ("linear", "parallel", "plan_and_go", "follow_path")


def withhold(task: str, stask, report) -> list[str]:
    """Apply the mainline-only patches for ``task`` (P4b / P4c / P5 / P6) to this routine object. Returns the withheld
    ids this task can fire (all patches installed). ``report(id, reason)`` is called whenever a withheld branch would
    have fired. Idempotent per object; undo(stask) removes the patches."""
    if task not in _IDS_BY_TASK:
        raise ValueError(f"mainline_t3: unknown task {task!r} (P4b, P4c, P5, P6)")
    if getattr(stask, "_mainline_guard", None) is not None:
        return list(_IDS_BY_TASK[task])
    g = _Guard(task, stask, report)
    stask._mainline_guard = g
    if task == "P6":
        _install(g, "cart", _p6_cart(g))
        _install(g, "line_path", _p6_line_path(g))
        _install(g, "plan_and_go_payload", _p6_payload(g))
        _install(g, "measure_probe", _p6_measure(g))
        _install(g, "servo_tip", _p6_servo(g))
        _install(g, "step", _p6_step(g))
        _install(g, "run", _p6_run(g))
        return list(_IDS_BY_TASK[task])
    # furnace routines: copies first, then motion interceptors, then step wrappers (outermost)
    _install(g, "pinch_wedges", _pinch_wedges_mainline(g))
    if task == "P4c":
        _install(g, "close_door_any", _close_door_any_mainline(g))
        _install(g, "_push_plan", _push_plan(g))
    if task in ("P4b", "P5"):
        _install(g, "_boat_second_look", _second_look(g))
    for m in _FURNACE_MOTIONS:
        _install(g, m, _motion_interceptor(g, m))
    if task == "P5":
        _install(g, "level_carry", _level_carry_recorder(g))
    for m in _FURNACE_STEPS:
        _install(g, m, _step_wrapper(g, m))
    return list(_IDS_BY_TASK[task])


_STAGES = {
    "P4b": [
        {"name": "open door", "methods": ["LoadA.run", "FurnaceLoad.move_door(door_open_lift, with_pre=boat look pose)"],
         "resumable_from_own_perception": True,
         "notes": "re-reads door lift + wedge pose from machine.list each call (sim state); assumes the door arm is empty "
                  "and nothing is pinched; plans its own pinch + way in from the current joints"},
        {"name": "boat into the mouth", "methods": ["FurnaceLoad.load_boat(with_pre=door arm parks)", "observe_boat", "boat_grasps"],
         "resumable_from_own_perception": True,
         "notes": "wrist look at the staging spot every call; assumes the door is open (door spheres from the live lift), "
                  "boat on the staging spot, boat arm empty; push_to_x None so it ends with hand_out_of_mouth + park"},
        {"name": "boat seen in the mouth", "methods": ["FurnaceLoad.park", "_Phase.verify_in_mouth", "observe_boat_in_mouth"],
         "resumable_from_own_perception": True, "notes": "pure pole-camera check after parking both arms"},
    ],
    "P4c": [
        {"name": "push boat home", "methods": ["CloseB.run: observe_boat_in_mouth", "FurnaceLoad.push_boat(xy, push_to_x)", "park_side"],
         "resumable_from_own_perception": True,
         "notes": "pole camera before the stroke; assumes the door is open and the boat arm empty and outside the mouth"},
        {"name": "close door", "methods": ["FurnaceLoad.close_door_any", "move_door(-0.02)"],
         "resumable_from_own_perception": True, "notes": "door lift from machine.list; assumes the door arm free"},
        {"name": "power on", "methods": ["FurnaceLoad.press('rocker/aff_on')", "state()['power']"],
         "resumable_from_own_perception": True, "notes": "skipped if the 301 reports power; ends with park + setpoint reading"},
    ],
    "P5": [
        {"name": "open door (both hands)", "methods": ["Unload.run: station_moved('start')", "FurnaceLoad.move_door_both(door_open_lift)"],
         "resumable_from_own_perception": True,
         "notes": "skipped by run() if door_lift >= door_min (machine state); assumes both hands empty"},
        {"name": "furnace still in place", "methods": ["Unload.station_moved"], "resumable_from_own_perception": True,
         "notes": "compares live furnace/bench body frames (sim) with the baseline at the run start"},
        {"name": "boat pulled out to the lip", "methods": ["perceive_mouth(boat_guess_xy)", "pull_to_lip(seen)", "park_side(pull arm)",
                                                            "perceive_mouth([x_lip, y])"],
         "resumable_from_own_perception": True,
         "notes": "starts with the pole camera; a boat already within 1 cm of the lip skips the pull; assumes door open"},
        {"name": "boat to the bench (wall pinch)", "methods": ["Unload.unload_boat(seen)", "plan_unload", "_unload_pick", "level_carry"],
         "resumable_from_own_perception": True,
         "notes": "needs 'seen' = perceive_mouth([x_lip, y]) (re-run that first); assumes the boat at the lip, carry arm empty"},
        {"name": "check: boat on the staging spot, ball in it (left wrist camera)", "methods": ["Unload.verify_on_bench", "observe_boat"],
         "resumable_from_own_perception": True, "notes": "pure wrist-camera check; then both arms park"},
    ],
    "P6": [
        {"name": n, "methods": ["TCProbe.run"], "resumable_from_own_perception": n == "look",
         "notes": "TCProbe.run is one method with local state (ball fix, probe grasp, probe-in-hand estimate, start "
                  "poses h0/tip0/clip0 read from machine.list at its start): only RESET_TO_STAGE 'look' (probe in its "
                  "clip, arms home) is safe; no per-step entry point"}
        for n in ("look", "perceive ball", "probe grasp plan", "to probe", "to handle", "grasp probe", "probe out", "clear of clip",
                  "touch plan", "over ball", "touch", "settle", "back to clip", "beside clip", "down beside clip", "over clip",
                  "tip over the bore", "probe parked")
    ],
}


def stages(task: str) -> list[dict]:
    """The routine's nominal step sequence (step names = the verdict['steps'] keys) for RETRY_STAGE / RESET_TO_STAGE."""
    return [dict(s) for s in _STAGES[task]]
