"""Offline tests for learning/vla/jev/mainline_t1t2.py (no simulator, no scipy needed).

    cd jane-sim-lab && PYTHONPATH=robots:robots/vendor/openyam-bench:. \
        python -m unittest learning.vla.jev.test_mainline_t1t2 -v

(/usr/bin/python3 has no numpy on this box; the bakeoff venv has numpy but no scipy, so lab_autonomy.transfer /
carton / balance cannot be imported offline: the routines are stand-ins with the same method names and call
structure, and lab_autonomy.transfer is stubbed for the copied Transfer.run. lab_autonomy.executor (numpy only) is real.)
"""
from __future__ import annotations

import ast
import hashlib
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "robots", REPO / "robots" / "vendor" / "openyam-bench", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from learning.vla.jev import mainline_t1t2 as M  # noqa: E402

try:
    from lab_autonomy.executor import StepResult  # noqa: E402
except Exception:  # noqa: BLE001
    StepResult = None


def pose(x=0.0, y=0.0, z=0.0):
    return NS(position=np.array([x, y, z], float))


class Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, wid, reason):
        self.calls.append((wid, reason))

    @property
    def ids(self):
        return [c[0] for c in self.calls]


# --------------------------------------------------------------------------------------------- stubs
def _transfer_stub():
    m = types.ModuleType("lab_autonomy.transfer")
    m._DEBUG_GT = False
    m.Scene = lambda: NS(balls=[], spots=[], hmaps={}, floor_z={})
    m.grip_check = lambda mass, mu, torque: {"squeeze_N": 1.0, "ok": True}
    m.GRIPPER = NS(feedforward_torque=0.8)
    m.GRIP_PRELOAD = 0.002
    return m


class FakeTransfer:
    """Transfer stand-in: the methods Transfer.run calls, scripted outcomes."""

    def __init__(self, pick_ok=True, place_ok=True, verify_ok=True, pick_body=None):
        self.bench = NS(simulated=False)
        self.cfg = {"densetone": {"prop": "densetone"}, "place": {}, "retries": 3}
        self.mass, self.mu, self.r = 0.026, 0.5, 0.014
        self.stations = {"pick": NS(center=np.zeros(3), half_size=0.1, surface_z=0.8),
                         "place": NS(center=np.ones(3), half_size=0.1, surface_z=0.8)}
        self.events, self.log = [], []
        self.pick_ok, self.place_ok, self.verify_ok, self.pick_body = pick_ok, place_ok, verify_ok, pick_body

    def note(self, what, **kw):
        self.events.append({"event": what, **kw})

    def park(self):
        self.log.append("park")

    def observe_top(self):
        self.log.append("observe_top")
        ball = NS(center=np.array([0.0, 0.0, 0.82]), extra={"station": "pick"})
        return NS(balls=[ball], spots=[{"xy": np.array([1.0, 1.0]), "floor_z": 0.804}], hmaps={"place": object()}, floor_z={})

    def choose_arm(self, ball, spot, floor, hmap):
        return "left"

    def look_with_wrist(self, side, target, label=""):
        self.log.append("look")
        return None

    def pick(self, side, ball):
        self.log.append("pick")
        if self.pick_body:
            return self.pick_body(self, side, ball)
        return StepResult(self.pick_ok, "" if self.pick_ok else "grasp missed: fingers closed to 1.0 mm")

    def place(self, side, spot, floor, hmap):
        self.log.append("place")
        return StepResult(self.place_ok, "" if self.place_ok else "no collision-free path (transport: no path)")

    def put_back(self, side):
        self.log.append("put_back")

    def verify(self, spot, floor):
        self.log.append("verify")
        return self.verify_ok, None

    def _recentre(self, side, p_target, ball, *, label, max_shift=0.012):
        return self._next_recentre if hasattr(self, "_next_recentre") else p_target

    def plan_and_go(self, side, q_goal, *, holding=False, slow=False, label="move", ck=None, timeout=4.0):
        return self._next_pg if hasattr(self, "_next_pg") else StepResult(True, "")

    def run(self, ex):  # the class's own run (with retries) - must be replaced by withhold()
        raise AssertionError("original Transfer.run must not be called")


@unittest.skipIf(StepResult is None, "lab_autonomy.executor not importable (numpy missing)")
class TestP4a(unittest.TestCase):
    def run_task(self, st):
        rep = Rec()
        ids = M.withhold("P4a", st, rep)
        self.assertEqual(sorted(ids), sorted(M._IDS_BY_TASK["P4a"]))
        with mock.patch.dict(sys.modules, {"lab_autonomy.transfer": _transfer_stub()}):
            v = st.run(NS(t=1.0))
        return v, rep

    def test_nominal_passes_through(self):
        st = FakeTransfer()
        v, rep = self.run_task(st)
        self.assertTrue(v["success"])
        self.assertEqual(rep.calls, [])
        self.assertEqual(v["withheld"], [])
        self.assertEqual(st.log, ["park", "observe_top", "look", "pick", "place", "park", "verify"])
        self.assertEqual([e["event"] for e in st.events], ["grip_check", "plan_task", "verify"])

    def test_pick_fail_no_retry(self):
        st = FakeTransfer(pick_ok=False)
        v, rep = self.run_task(st)
        self.assertFalse(v["success"])
        self.assertEqual(rep.ids, ["T1.retry_after_pick_fail"])
        self.assertTrue(v["reason"].startswith("withheld:T1.retry_after_pick_fail: grasp missed"))
        self.assertEqual(st.log.count("pick"), 1)
        self.assertEqual(st.log.count("observe_top"), 1)  # no re-perception for attempt 2
        self.assertEqual(v["attempts"], 1)

    def test_place_fail_no_put_back(self):
        st = FakeTransfer(place_ok=False)
        v, rep = self.run_task(st)
        self.assertEqual(rep.ids, ["T1.put_back_bad_spot"])
        self.assertNotIn("put_back", st.log)
        self.assertTrue(v["reason"].startswith("withheld:T1.put_back_bad_spot: no collision-free path"))

    def test_verify_fail_no_retry(self):
        st = FakeTransfer(verify_ok=False)
        v, rep = self.run_task(st)
        self.assertEqual(rep.ids, ["T1.retry_after_verify_fail"])
        self.assertEqual(v["reason"], "withheld:T1.retry_after_verify_fail: placement not verified")
        self.assertEqual(st.log.count("pick"), 1)

    def test_recentre_iteration_withheld(self):
        def body(self, side, ball):
            p0 = pose()
            self._next_recentre = pose(0.002)  # k=0: side-step (kept)
            p1 = self._recentre(side, p0, ball, label="grasp height")
            self._next_recentre = pose(0.002 + 0.0015)  # k=1: still 1.5 mm off -> would side-step again
            self._recentre(side, p1, ball, label="grasp height (2)")
            raise AssertionError("not reached")

        st = FakeTransfer(pick_body=body)
        v, rep = self.run_task(st)
        self.assertEqual(rep.ids, ["T1.recentre_iterate"])  # reported once, not also as a pick retry
        self.assertTrue(v["reason"].startswith("withheld:T1.recentre_iterate: ball still 1.5 mm"))

    def test_recentre_converged_passes(self):
        def body(self, side, ball):
            self._next_recentre = pose(0.0005)
            self._recentre(side, pose(), ball, label="grasp height (2)")
            return StepResult(True, "")

        st = FakeTransfer(pick_body=body)
        v, rep = self.run_task(st)
        self.assertTrue(v["success"])
        self.assertEqual(rep.calls, [])

    def test_pregrasp_exec_fail_withheld_planning_fail_kept(self):
        def body(self, side, ball):
            self._next_pg = StepResult(False, "no collision-free path (pre-grasp: no path within 4.0 s)")
            r = self.plan_and_go(side, None, label="pre-grasp")  # planning failure: next yaw is mainline
            assert not r.ok
            self._next_pg = StepResult(False, "trajectory timeout")
            self.plan_and_go(side, None, label="pre-grasp")
            raise AssertionError("not reached")

        st = FakeTransfer(pick_body=body)
        v, rep = self.run_task(st)
        self.assertEqual(rep.ids, ["T1.pregrasp_next_yaw_after_exec_fail"])
        self.assertIn("trajectory timeout", v["reason"])

    def test_idempotent(self):
        st = FakeTransfer()
        ids = M.withhold("T1", st, Rec())
        self.assertEqual(M.withhold("P4a", st, Rec()), ids)


# --------------------------------------------------------------------------------------------- P1
class FakeCarton:
    HAND, EYE = "left", "right"

    def __init__(self, layer_ok=True, grasp_off=0.001, roll=None):
        self.cc = {"recentre_bottom": 0.003}
        self.steps, self.events, self.log = {}, [], []
        self.layer_ok, self.grasp_off, self.roll = layer_ok, grasp_off, roll
        self.layer = None

    def note(self, what, **kw):
        self.events.append(what)

    def step(self, name, r):
        self.steps[name] = {"ok": bool(r.ok), "reason": r.reason}
        return bool(r.ok)

    def look_q(self, side, target_b, heights, q0, ck=None):
        return (np.zeros(6), 0.3)

    def perceive_layer(self, frames):
        self.log.append("perceive_layer")
        return {"centres_b": []} if self.layer_ok else None

    def look(self):  # CartonPick.look's structure: eye look planned -> eye perceive -> (hand looks again if None)
        self.look_q(self.HAND, None, (), None)
        q_l, _ = self.look_q(self.EYE, None, (), None)
        if q_l is not None:
            self.layer = self.perceive_layer([None])
        if self.layer is None:
            self.log.append("hand looks into the carton")
            self.layer = self.perceive_layer([None])
        return StepResult(self.layer is not None, "" if self.layer is not None else "ball layer not perceived")

    def recentre(self, side, p_target, ball, *, label, max_shift=0.004, in_hand=True):
        return pose(self.grasp_off) if label == "grasp height" else p_target

    def pick(self, g, q_eye):
        self.recentre(self.HAND, pose(), None, label="hover", in_hand=False)
        p_c = self.recentre(self.HAND, pose(), None, label="grasp height")
        if np.linalg.norm(p_c.position) > self.cc["recentre_bottom"]:
            self.log.append("side-step")
        return StepResult(True, "")

    def _both(self, hand=None, eye=None, *, label, first=None):
        if label.startswith("roll ") and self.roll is not None:
            return self.roll
        return StepResult(True, "")

    def inspect(self, plan):
        for d in (0, 90, 180):
            if d:
                rr = self._both(object(), None, label=f"roll {d:+d}")
                if not rr.ok:
                    self.log.append(f"skip roll {d}")
                    continue
        return StepResult(True, "")

    def run(self, ex):
        ok = self.step("look", self.look())
        ok = ok and self.step("pick", self.pick({}, None))
        ok = ok and self.step("inspect", self.inspect({}))
        return {"success": ok, "steps": self.steps}


@unittest.skipIf(StepResult is None, "lab_autonomy.executor not importable (numpy missing)")
class TestP1(unittest.TestCase):
    def go(self, st):
        rep = Rec()
        self.assertEqual(sorted(M.withhold("P1", st, rep)), sorted(M._IDS_BY_TASK["P1"]))
        return st.run(NS(t=0.0)), rep

    def test_nominal(self):
        st = FakeCarton()
        v, rep = self.go(st)
        self.assertTrue(v["success"])
        self.assertEqual(rep.calls, [])
        self.assertEqual(v["withheld"], [])

    def test_second_look(self):
        st = FakeCarton(layer_ok=False)
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["P1.second_look_hand"])
        self.assertNotIn("hand looks into the carton", st.log)
        self.assertEqual(v["steps"]["look"]["reason"], "withheld:P1.second_look_hand: ball layer not perceived")

    def test_grasp_height_sidestep(self):
        st = FakeCarton(grasp_off=0.0045)
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["P1.grasp_height_sidestep"])
        self.assertNotIn("side-step", st.log)
        self.assertTrue(v["steps"]["pick"]["reason"].startswith("withheld:P1.grasp_height_sidestep: ball 4.5 mm"))

    def test_roll_exec_fail(self):
        st = FakeCarton(roll=StepResult(False, "trajectory timeout", 1.0, 2.0))
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["P1.inspect_roll_skip"])
        self.assertFalse(v["success"])

    def test_roll_planning_fail_passes(self):
        st = FakeCarton(roll=StepResult(False, "no plan", 1.0, 1.0))
        v, rep = self.go(st)
        self.assertEqual(rep.calls, [])
        self.assertTrue(v["success"])


# --------------------------------------------------------------------------------------------- P2 / P7
class FakeWeigh:
    DOOR = "door_l"

    def __init__(self, gh=(0.002, 0.0005), off=0.001, shut=True, door_open=True):
        self.bc = {"bih_tol_m": 0.003, "close_for_reading": False}
        self.v = {"success": False, "steps": {}, "reason": ""}
        self.events, self.log = [], []
        self.gh, self.off, self.shut, self.door_open = list(gh), off, shut, door_open
        self.geom = NS(slide={"door_l": -0.147 if door_open else -0.01})

    def note(self, *a, **k):
        pass

    def step(self, name, r):
        ok = bool(r.ok) if hasattr(r, "ok") else bool(r)
        reason = getattr(r, "reason", "" if ok else "failed")
        self.v["steps"][name] = {"ok": ok, "reason": reason}
        if not ok and not self.v["reason"]:
            self.v["reason"] = f"{name}: {reason}"
        return ok

    def aim_in_tcp(self):
        return np.zeros(3)

    def _recentre(self, side, p_target, ball, *, label, max_shift=0.012):
        if label == "grasp height":
            return pose(p_target.position[0] + self.gh.pop(0))
        return p_target

    def descend_recentred(self, side, g, ball, *, other=None, label="descend"):
        p_g = pose()
        for k in range(3):
            p_c = self._recentre(side, p_g, ball, label="grasp height")
            if np.linalg.norm(p_c.position - p_g.position) <= 0.001:
                break
            self.log.append("side-step")
            p_g = p_c
        return True

    def regrasp(self, side, g, c):
        self.log.append("regrasp")
        return True

    def check_ball_in_hand(self, side, g, retry=True):
        c = np.array([self.off, 0, 0])
        if self.off > self.bc["bih_tol_m"] and retry:
            if not self.regrasp(side, g, c):
                return False
        return True

    def door_shut(self):
        return self.shut, 0.0 if self.shut else -0.010, self.shut

    def plan_door(self, side, mode, q_from=None, max_s=40.0):
        self.log.append(f"plan_door {mode}")
        return {"q_pre": None}

    def push_door_shut(self, side, dc):
        for attempt in range(5):
            self.log.append("push")
            shut, q, _ = self.door_shut()
            if shut:
                return self.step("draft door shut (door slide reading)", True)
            self.plan_door(side, "close")
        return self.step("draft door shut (door slide reading)", False)

    def ball_back_to_dish(self):
        if self.geom.slide["door_l"] > -0.12:
            self.plan_door("left", "open")
            self.log.append("reopen")
        return self.push_door_shut("right", {})

    def run(self, ex):
        ok = self.step("pick", self.descend_recentred("right", {}, None)) and self.check_ball_in_hand("right", {})
        ok = ok and self.ball_back_to_dish()
        self.v["success"] = bool(ok)
        return self.v


@unittest.skipIf(StepResult is None, "lab_autonomy.executor not importable (numpy missing)")
class TestBalance(unittest.TestCase):
    def go(self, st, task="P2"):
        rep = Rec()
        self.assertEqual(sorted(M.withhold(task, st, rep)), sorted(M._IDS_BY_TASK["P2"]))
        return st.run(NS(t=0.0)), rep

    def test_nominal(self):
        st = FakeWeigh()
        v, rep = self.go(st)
        self.assertTrue(v["success"], v)
        self.assertEqual(rep.calls, [])
        self.assertEqual(st.log, ["side-step", "push"])  # first grasp-height side-step is mainline

    def test_recentre_iterate(self):
        st = FakeWeigh(gh=(0.002, 0.0015, 0.0))
        v, rep = self.go(st, "P7")
        self.assertEqual(rep.ids, ["B.recentre_iterate"])
        self.assertEqual(st.log.count("side-step"), 1)
        self.assertTrue(v["reason"].startswith("withheld:B.recentre_iterate: ball still 1.5 mm"))
        self.assertFalse(v["success"])

    def test_regrasp(self):
        st = FakeWeigh(off=0.004)
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["B.regrasp"])
        self.assertNotIn("regrasp", st.log)
        self.assertEqual(v["reason"], "withheld:B.regrasp: ball 4.0 mm off its spot in the hand (> 3.0 mm)")

    def test_door_repush(self):
        st = FakeWeigh(shut=False)
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["B.door_repush"])
        self.assertEqual(st.log.count("push"), 1)
        self.assertTrue(v["reason"].startswith("withheld:B.door_repush: door slide -10.0 mm: not shut"))

    def test_door_reopen(self):
        st = FakeWeigh(door_open=False)
        v, rep = self.go(st)
        self.assertEqual(rep.ids, ["B.door_reopen"])
        self.assertNotIn("reopen", st.log)
        self.assertNotIn("plan_door open", st.log)

    def test_door_reopen_kept_when_closed_for_reading(self):
        st = FakeWeigh(door_open=False)
        st.bc["close_for_reading"] = True
        v, rep = self.go(st)
        self.assertEqual(rep.calls, [])
        self.assertIn("reopen", st.log)


# --------------------------------------------------------------------------------------------- static
class TestStatic(unittest.TestCase):
    def test_withheld_table(self):
        ids = [w["id"] for w in M.WITHHELD]
        self.assertEqual(len(ids), len(set(ids)))
        for t, lst in M._IDS_BY_TASK.items():
            for i in lst:
                self.assertIn(i, ids, (t, i))
        for w in M.WITHHELD:
            for k in ("id", "tasks", "where", "commits", "what", "why", "mechanism"):
                self.assertTrue(w.get(k), (w.get("id"), k))

    def test_stages(self):
        for t in ("P4a", "T1", "P1", "P2", "P7"):
            st = M.stages(t)
            self.assertGreaterEqual(len(st), 5)
            for s in st:
                self.assertIsInstance(s["resumable_from_own_perception"], bool)
                self.assertTrue(s["name"] and s["methods"] and s["notes"])

    def test_unknown_task(self):
        with self.assertRaises(ValueError):
            M.withhold("P5", NS(), Rec())

    def test_source_fingerprints(self):
        """The copied Transfer.run must match the routine it was copied from (else re-audit + re-copy)."""
        for (fname, qual), h in M.SOURCE_FINGERPRINTS.items():
            src = (REPO / "robots" / "lab_autonomy" / fname).read_text()
            cls, fn = qual.split(".")
            node = next(f for c in ast.parse(src).body if isinstance(c, ast.ClassDef) and c.name == cls
                        for f in c.body if isinstance(f, ast.FunctionDef) and f.name == fn)
            self.assertEqual(hashlib.sha256(ast.get_source_segment(src, node).encode()).hexdigest()[:16], h, qual)

    def test_import_is_lazy(self):
        self.assertNotIn("lab_autonomy", M.__dict__)  # lab_autonomy is only imported inside functions

if __name__ == "__main__":
    unittest.main()
