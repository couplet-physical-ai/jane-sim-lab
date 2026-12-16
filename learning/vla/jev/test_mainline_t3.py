"""Offline tests for learning/vla/jev/mainline_t3.py (no simulator).

    cd jane-sim-lab && timeout 120 python -m unittest learning.vla.jev.test_mainline_t3 -v

(a) the real lab_autonomy routines import (skipped offline when robots/vendor/openyam-bench is not checked out or
    numpy/scipy/yaml are missing), (b) withhold() on minimal fake routine objects installs its patches, the withheld
    paths call report() and fail with 'withheld:<id>: ...', and the nominal paths pass through untouched.
"""
from __future__ import annotations

import dataclasses
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "robots", ROOT / "robots" / "vendor" / "openyam-bench", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from learning.vla.jev import mainline_t3 as M  # noqa: E402  (import-safe: no lab_autonomy at import time)


def _real_lab_autonomy() -> str | None:
    try:
        import lab_autonomy.furnace  # noqa: F401
        import lab_autonomy.furnace_loop  # noqa: F401
        import lab_autonomy.furnace_unload  # noqa: F401
        import lab_autonomy.thermal  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return repr(e)
    return None


_IMPORT_ERR = _real_lab_autonomy()


@dataclasses.dataclass
class SR:
    ok: bool
    reason: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    info: dict = dataclasses.field(default_factory=dict)


def _fake_lab_autonomy():
    """Stand-in lab_autonomy.{executor,furnace} (only what mainline_t3's copied methods import)."""
    if _IMPORT_ERR is None:
        return
    pkg = types.ModuleType("lab_autonomy")
    pkg.__path__ = []
    ex = types.ModuleType("lab_autonomy.executor")
    ex.StepResult = SR
    fu = types.ModuleType("lab_autonomy.furnace")
    fu.DOOR_WEDGE_Q = 0.014
    fu.GRIPPER = types.SimpleNamespace(feedforward_torque=0.8)
    fu.Grip = lambda *a, **kw: ("grip", a, kw)
    sys.modules.update({"lab_autonomy": pkg, "lab_autonomy.executor": ex, "lab_autonomy.furnace": fu})


class FakeFurnace:
    """Minimal FurnaceLoad-like routine: its methods mimic the control flow of the withheld branches."""

    def __init__(self):
        self.fc = {"door_wedge_q": 0.014}
        self.desc = types.SimpleNamespace(arms={"left": types.SimpleNamespace(gripper=types.SimpleNamespace(closed=0.0)),
                                                "right": types.SimpleNamespace(gripper=types.SimpleNamespace(closed=0.0))})
        self.moves, self.notes, self.pinch_info = [], [], {"right": {"position": 0.014}}
        self.lift = 0.0
        self.door_short = False
        self.exec_fail = set()

    def note(self, ev, **kw):
        self.notes.append((ev, kw))

    def _motion(self, label):
        self.moves.append(label)
        if label in self.exec_fail:
            return SR(False, "joint 4 tripped")
        return SR(True, "")

    def linear(self, side, target, *, label="linear", **kw):
        return self._motion(label)

    def plan_and_go(self, side, q, *, label="move", **kw):
        return self._motion(label)

    def follow_path(self, side, path, *, label="path", **kw):
        return self._motion(label)

    def parallel(self, *, label="parallel", **kw):
        if label.endswith(": pinch"):
            self.moves.append(label)
            return SR(True, "", info={"arms": dict(self.pinch_info)})
        return self._motion(label)

    def centre_on_wedges(self, picks, label):
        self.moves.append(f"{label}: centre")

    def pinch_wedges(self, sides, label, *, speed=0.008, picks=None):
        raise AssertionError("the original pinch_wedges must be replaced")

    def move_door(self, to_lift, label, *, with_pre=None, with_stroke=None):
        if with_pre is not None:
            r = self.parallel(label=f"{label}: pre-grasp + other arm")
            if not r.ok:
                r = self.plan_and_go("right", None, label=f"{label}: pre-grasp")
            if not r.ok:
                return r
        gr = self.pinch_wedges(["right"], label)
        if not gr.ok:
            self.moves.append(f"{label}: let go (grip)")
            return gr
        r = self.linear("right", None, label=f"{label}: move door")
        if self.door_short and r.ok:  # furnace.py:431-445
            r = self.linear("right", None, label=f"{label}: top up")
            if not r.ok and r.reason.startswith("no straight-line path"):
                r = self.linear("right", None, label=f"{label}: top up (stroke orientation)")
        self.linear("right", None, label=f"{label}: let go")
        self.lift = to_lift if to_lift > 0 else 0.0
        return SR(True, "")

    def joint(self, name):
        return self.lift

    def state(self):
        return {"door_open": self.lift > 0.004, "power": False}

    def close_door_any(self):
        raise AssertionError("the original close_door_any must be replaced")

    def close_door(self):
        return SR(False, "the wedge top is out of reach")

    def _boat_second_look(self, c, sp1, fr1):
        raise AssertionError("the second look must be withheld")

    def observe_boat(self):
        box = None
        if box is None:
            box, _ = self._boat_second_look(None, None, None)
        return box

    def load_boat(self, *, with_pre=None):
        if self.observe_boat() is None:
            return SR(False, "boat not found at the staging spot")
        return SR(True, "")

    def _push_plan(self, at_y, x_rear, goal_rear, ck):
        return ("plan", x_rear)

    def push_boat(self, at_xy, to_x):
        x_rear = -2.10
        for stroke in range(5):  # furnace.py:1157
            if x_rear <= to_x + 0.005:
                break
            plan = self._push_plan(1.0, x_rear, to_x, {})
            if plan is None:
                self.note("push_no_plan")
                break
            self.linear("left", None, label="push")
            x_rear -= 0.05  # each stroke 5 cm
        ok = x_rear <= -2.135
        return SR(ok, "" if ok else "push: boat rear short")


class FakeTC:
    def __init__(self):
        self.pc = {"max_hold_s": 50.0}
        self.moves, self.notes = [], []
        self.ball_moves = False
        self.tilted = False

    def note(self, ev, **kw):
        self.notes.append((ev, kw))

    def step(self, verdict, name, r):
        verdict["steps"][name] = {"ok": bool(r.ok), "reason": r.reason}
        return bool(r.ok)

    def cart(self, side, T, *, label="", **kw):
        self.moves.append(label)
        return SR(True, "")

    def line_path(self, *a, **kw):
        return [0, 1]

    def plan_and_go_payload(self, side, q, *, label="", **kw):
        self.moves.append(label)
        return SR(True, "")

    def measure_probe(self, *a, cone=0.45, **kw):
        return ("grip", "tip")

    def servo_tip(self, *a, label="", **kw):
        self.moves.append("servo_tip")
        return SR(True, ""), 0.0

    def run(self, ex):
        v = {"success": False, "steps": {}}
        t, settled = 0.0, False
        while t < float(self.pc["max_hold_s"]):  # thermal.py:2032 hold loop
            t += 0.5
            if self.ball_moves:
                self.cart("left", None, label="probe: follow the ball")
                continue
            if t >= 2.0:
                settled = True
                break
        if not settled:
            self.step(v, "settle", SR(False, "reading did not settle"))
        meas = self.measure_probe() if not self.tilted else ("g", "t")
        if meas is None:
            meas = self.measure_probe(cone=1.0, max_turn=60.0)
        if self.tilted:
            self.cart("left", None, label="probe: upright over the clip (3.0 deg)")
        r, e = self.servo_tip(label="probe tip onto the clip axis")
        if not self.step(v, "tip over the bore", r):
            return v
        self.step(v, "probe parked", SR(True, ""))
        v["success"] = settled
        return v


class TestImport(unittest.TestCase):
    @unittest.skipIf(_IMPORT_ERR is not None, f"lab_autonomy not importable offline: {_IMPORT_ERR}")
    def test_real_routines_import_and_have_patched_methods(self):
        from lab_autonomy import furnace, furnace_loop, furnace_unload, thermal

        for cls, names in ((furnace_loop.LoadA, ("move_door", "load_boat", "pinch_wedges", "_boat_second_look", "linear", "parallel")),
                           (furnace_loop.CloseB, ("push_boat", "_push_plan", "close_door_any", "close_door")),
                           (furnace_unload.Unload, ("move_door_both", "pull_to_lip", "unload_boat", "verify_on_bench", "level_carry")),
                           (thermal.TCProbe, ("cart", "line_path", "plan_and_go_payload", "measure_probe", "servo_tip", "step", "run"))):
            for n in names:
                self.assertTrue(hasattr(cls, n), f"{cls.__name__}.{n}")
        self.assertEqual(furnace.DOOR_WEDGE_Q, 0.014)

    def test_module_import_safe_and_registry(self):
        ids = {w["id"] for w in M.WITHHELD}
        self.assertTrue({"door_topup", "pinch_recentre", "boat_look2", "push_strokes", "close_strokes", "exec_fallback",
                         "tc_follow", "tc_reaim", "ball_recheck_reaim", "probe_look_wider", "probe_upright", "resume"} <= ids)
        for w in M.WITHHELD:
            for k in ("id", "tasks", "where", "commits", "what", "why", "mechanism"):
                self.assertIn(k, w)
        for t in ("P4b", "P4c", "P5", "P6"):
            st = M.stages(t)
            self.assertTrue(st and all({"name", "methods", "resumable_from_own_perception", "notes"} <= set(s) for s in st))


class TestFurnace(unittest.TestCase):
    def setUp(self):
        _fake_lab_autonomy()
        self.reports = []
        self.f = FakeFurnace()

    def _w(self, task):
        return M.withhold(task, self.f, lambda i, r: self.reports.append((i, r)))

    def test_nominal_passes_through(self):
        ids = self._w("P4b")
        self.assertIn("pinch_recentre", ids)
        r = self.f.move_door(0.28, "open the door")
        self.assertTrue(r.ok, r.reason)
        self.assertEqual(self.reports, [])
        self.assertIn("open the door: let go", self.f.moves)

    def test_door_topup_withheld(self):
        self._w("P4b")
        self.f.door_short = True
        r = self.f.move_door(0.28, "open the door")
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:door_topup:"), r.reason)
        self.assertEqual([i for i, _ in self.reports], ["door_topup"])
        self.assertNotIn("open the door: top up", self.f.moves)  # no motion
        self.assertIn("open the door: let go", self.f.moves)  # the routine's own let-go still runs

    def test_pinch_recentre_withheld(self):
        self._w("P5")
        self.f.pinch_info = {"right": {"position": 0.0165, "one_sided": True}}
        r = self.f.move_door(0.28, "open the door")
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:pinch_recentre:"), r.reason)
        self.assertEqual(self.f.moves.count("open the door: pinch"), 1)  # no second close
        self.assertIn("open the door: let go (grip)", self.f.moves)

    def test_boat_look2_withheld(self):
        self._w("P4b")
        r = self.f.load_boat()
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:boat_look2:"), r.reason)
        self.assertIn("boat not found at the staging spot", r.reason)

    def test_push_strokes_withheld(self):
        self._w("P4c")
        r = self.f.push_boat((-2.16, 1.0), -2.19)  # needs two 5 cm strokes
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:push_strokes:"), r.reason)
        self.assertEqual(self.f.moves.count("push"), 1)
        self.reports.clear()
        r = self.f.push_boat((-2.16, 1.0), -2.15)  # one stroke is enough: nominal
        self.assertTrue(r.ok, r.reason)
        self.assertEqual(self.reports, [])

    def test_close_strokes(self):
        self._w("P4c")
        r = self.f.close_door_any()  # the fake door shuts in one stroke
        self.assertTrue(r.ok, r.reason)
        self.f.move_door = lambda to, label, **kw: SR(True, "")  # door stays up
        self.f.lift = 0.05
        r = self.f.close_door_any()
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:close_strokes:"), r.reason)

    def test_exec_fallback_vs_planning_fallback(self):
        self._w("P4b")
        self.f.exec_fail = {"open the door: pre-grasp + other arm"}
        r = self.f.move_door(0.28, "open the door", with_pre=object())
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:exec_fallback:"), r.reason)
        self.assertNotIn("open the door: pre-grasp", self.f.moves)
        # a planning failure of the parallel keeps the sequential fallback
        f2 = FakeFurnace()
        f2.parallel = lambda *, label="parallel", **kw: (f2.moves.append(label), SR(False, "both", info={"mode": "plan_failed"}))[1] \
            if label.endswith("other arm") else FakeFurnace.parallel(f2, label=label, **kw)
        rep2 = []
        M.withhold("P4b", f2, lambda i, r: rep2.append(i))
        r = f2.move_door(0.28, "open the door", with_pre=object())
        self.assertTrue(r.ok, r.reason)
        self.assertIn("open the door: pre-grasp", f2.moves)
        self.assertEqual(rep2, [])

    def test_undo(self):
        self._w("P4c")
        M.undo(self.f)
        self.assertNotIn("_mainline_guard", self.f.__dict__)
        with self.assertRaises(AssertionError):
            self.f.close_door_any()


class TestP6(unittest.TestCase):
    def setUp(self):
        _fake_lab_autonomy()
        self.reports = []
        self.t = FakeTC()
        M.withhold("P6", self.t, lambda i, r: self.reports.append((i, r)))

    def test_nominal(self):
        v = self.t.run(None)
        self.assertTrue(v["success"], v)
        self.assertEqual(self.reports, [])

    def test_tc_follow_ends_hold_and_fails_settle(self):
        self.t.ball_moves = True
        v = self.t.run(None)
        self.assertFalse(v["success"])
        self.assertTrue(v["steps"]["settle"]["reason"].startswith("withheld:tc_follow:"), v)
        self.assertEqual(self.t.pc["max_hold_s"], 50.0)  # restored
        self.assertNotIn("probe: follow the ball", self.t.moves)
        self.assertTrue(v["steps"]["probe parked"]["ok"])  # the routine still puts the probe back
        self.assertEqual([i for i, _ in self.reports], ["tc_follow"])

    def test_probe_look_wider(self):
        class Lost(FakeTC):
            def measure_probe(self, *a, cone=0.45, **kw):  # not where it should hang: the first look finds nothing
                return None if cone < 1.0 else ("grip", "tip")

        self.t = Lost()
        M.withhold("P6", self.t, lambda i, r: self.reports.append((i, r)))
        v = self.t.run(None)
        self.assertTrue(v["steps"]["tip over the bore"]["reason"].startswith("withheld:probe_look_wider:"), v)
        self.assertNotIn("servo_tip", self.t.moves)

    def test_probe_upright(self):
        self.t.tilted = True
        v = self.t.run(None)
        self.assertFalse(v["steps"]["tip over the bore"]["ok"])
        self.assertTrue(v["steps"]["tip over the bore"]["reason"].startswith("withheld:probe_upright:"), v)
        self.assertEqual([i for i, _ in self.reports], ["probe_upright"])

    def test_ball_recheck(self):
        r = self.t.plan_and_go_payload("left", None, label="probe: over the ball (re-aimed)")
        self.assertFalse(r.ok)
        self.assertTrue(r.reason.startswith("withheld:ball_recheck_reaim:"))
        r = self.t.plan_and_go_payload("left", None, label="probe: over the ball")
        self.assertTrue(r.ok)


if __name__ == "__main__":
    unittest.main()
