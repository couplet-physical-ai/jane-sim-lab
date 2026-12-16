"""Lineage-12 lab rate (jane-hegemon L12 world change): 480 Hz = 2 PhysX steps per 1/240 s server tick, scene-wide
iterations 64 / 1, and the wipe referee's force from the impulse over the physics STEP.

Pure tests (no Isaac): serve_lab's tick and time base on a fake SimulationManager (needs openyam_bench importable: the
vendored submodule, robots/vendor/openyam-bench, or PYTHONPATH), the lab stage's PhysicsScene text, and
wipe_cover's force on a fake contact report. unittest style: runs under pytest or `python -m unittest`.
"""
from __future__ import annotations

import re
import sys
import types
import unittest
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[1]
REPO = ROBOTS.parent
sys.path.insert(0, str(ROBOTS))
for p in (ROBOTS / "vendor" / "openyam-bench", ROBOTS / "tools"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from lab_autonomy import wipe_cover as WC  # noqa: E402

try:
    import serve_lab  # noqa: E402
except ModuleNotFoundError as e:   # no openyam_bench on this host: the server tests skip, the rest run
    serve_lab = None
    _SKIP = f"serve_lab not importable here ({e})"
else:
    _SKIP = ""


class FakeSM:
    """SimulationManager stand-in: get_physics_dt = 1 / the scene's timeStepsPerSecond; step() logs its calls."""

    def __init__(self, hz: float, log: list):
        self.hz, self.log = hz, log

    def get_physics_dt(self):
        return 1.0 / self.hz

    def step(self, steps=1, update_fabric=False):
        self.log.append(("step", steps))


def fake_backend(stage_hz: float, tick_hz: float = 240.0):
    """A LabIsaacBackend without Isaac: the description's control_hz is the tick (the server's --physics-hz, 240 in
    the lanes), the fake SimulationManager steps at the stage's rate; _apply logs (the drive law)."""
    be = serve_lab.LabIsaacBackend.__new__(serve_lab.LabIsaacBackend)
    log: list = []
    be.description = types.SimpleNamespace(control_hz=tick_hz)
    be._sm = FakeSM(stage_hz, log)
    be._fabric = False
    be._t = 0.0
    be._apply = lambda: log.append(("apply",))
    return be, log


@unittest.skipIf(serve_lab is None, _SKIP)
class StepsPerTick(unittest.TestCase):
    def test_480_runs_two_steps_and_reapplies_the_drive_law(self):
        be, log = fake_backend(480)
        be._time_base()
        self.assertEqual(be._steps_per_tick, 2)
        self.assertAlmostEqual(be.physics_dt, 1.0 / 480, places=15)
        be.tick()
        self.assertEqual(log, [("apply",), ("step", 1), ("apply",), ("step", 1)])
        self.assertAlmostEqual(be.now(), 1.0 / 240, places=15)   # the clock advances one tick, not two
        be.tick()
        self.assertAlmostEqual(be.now(), 2.0 / 240, places=15)
        self.assertEqual(len(log), 8)

    def test_960_runs_four(self):
        be, log = fake_backend(960)
        be._time_base()
        self.assertEqual(be._steps_per_tick, 4)
        be.tick()
        self.assertEqual([x[0] for x in log], ["apply", "step"] * 4)

    def test_240_is_the_stock_tick(self):
        """One step per tick: openyam-bench's IsaacBackend.tick itself (every 240 Hz record unchanged); physics_dt is
        the tick dt exactly (the wipe force divides by the same float as before)."""
        be, log = fake_backend(240)
        be._time_base()
        self.assertEqual(be._steps_per_tick, 1)
        self.assertEqual(be.physics_dt, be.dt)
        called = []
        try:
            # LabIsaacBackend's parent is the stock IsaacBackend (serve_lab re-binds isaac.IsaacBackend to the subclass)
            parent = serve_lab.LabIsaacBackend.__mro__[1]
            real = parent.tick
            parent.tick = lambda self: called.append("stock")
            be.tick()
        finally:
            parent.tick = real
        self.assertEqual(called, ["stock"])
        self.assertEqual(log, [])

    def test_stock_tick_is_apply_one_step(self):
        """The parent tick the n == 1 path calls: one _apply, one step, the clock + dt (the lab's 240 Hz world)."""
        be, log = fake_backend(240)
        be._time_base()
        serve_lab.LabIsaacBackend.__mro__[1].tick(be)
        self.assertEqual(log, [("apply",), ("step", 1)])
        self.assertAlmostEqual(be.now(), 1.0 / 240, places=15)

    def test_a_rate_that_does_not_divide_the_tick_is_refused(self):
        for hz in (360, 120, 500, 239):
            be, _ = fake_backend(hz)
            with self.assertRaises(RuntimeError, msg=hz) as cm:
                be._time_base()
            self.assertIn("does not divide the server tick", str(cm.exception))

class NoLimit(unittest.TestCase):
    def test_no_limit_in_the_tick(self):
        """Fidelity rule: the steps-per-tick tick adds no clamp, limit or rate limiter (source check)."""
        src = (ROBOTS / "tools" / "serve_lab.py").read_text()
        body = src[src.index("    def tick(self) -> None:"):src.index("    def _init_arms")]
        for word in ("clip", "clamp", "min(", "max("):
            self.assertNotIn(word, body)


class LabStage(unittest.TestCase):
    """The composed lab stage (the PhysicsScene the task kit copies into every episode stage)."""

    def setUp(self):
        t = (REPO / "scenes" / "stage" / "physical_ai_lab_stage.usda").read_text()
        i = t.index('def PhysicsScene "PhysicsScene"')
        self.scene = t[i:t.index("}", i)]
        self.text = t

    def attr(self, name):
        m = re.search(r"custom uint physxScene:" + name + r" = (\d+)", self.scene)
        return int(m.group(1)) if m else None

    def test_480_hz_two_steps_per_tick(self):
        self.assertEqual(self.attr("timeStepsPerSecond"), 480)
        self.assertEqual(480 % 240, 0)
        self.assertIn("int physics_hz = 480", self.text)

    def test_scene_wide_position_iterations_64(self):
        """min = max clamps every body's / articulation's own position count: a task's authored count is ignored.
        Velocity counts are not clamped (as today: the arms author 1)."""
        self.assertEqual(self.attr("minPositionIterationCount"), 64)
        self.assertEqual(self.attr("maxPositionIterationCount"), 64)
        self.assertIsNone(self.attr("minVelocityIterationCount"))
        self.assertIsNone(self.attr("maxVelocityIterationCount"))

    def test_generator_agrees(self):
        src = (REPO / "scenes" / "stage" / "tools" / "build_stage.py").read_text()
        self.assertRegex(src, r"(?m)^HZ = 480$")
        self.assertRegex(src, r"(?m)^POS_ITERS = 64$")
        self.assertNotIn("VelocityIterationCount", src)

    def test_the_rest_of_the_scene_unchanged(self):
        for k, v in (("gpuMaxNumPartitions", 32), ("gpuMaxRigidContactCount", 1048576), ("gpuMaxRigidPatchCount", 262144)):
            self.assertEqual(self.attr(k), v)
        for line in ('physxScene:solverType = "TGS"', 'physxScene:broadphaseType = "GPU"', "physxScene:enableGPUDynamics = 1",
                     "physxScene:enableStabilization = 0", 'physxScene:frictionType = "patch"', "physxScene:enableCCD = 1",
                     'physxScene:collisionSystem = "PCM"'):
            self.assertIn(line, self.scene)


# ------------------------------------------------------------------------------------------- wipe force (C8)
class _Pt:
    def __init__(self, pos, normal, impulse, sep=0.0):
        self.position, self.normal, self.impulse, self.separation = pos, normal, impulse, sep


class _Hdr:
    def __init__(self, c0, c1, off, n):
        self.collider0, self.collider1, self.actor0, self.actor1 = c0, c1, c0, c1
        self.contact_data_offset, self.num_contact_data = off, n


def _install_fake_physx(report):
    """omni.physx.get_physx_simulation_interface().get_contact_report() -> report; PhysicsSchemaTools.intToSdfPath =
    identity (paths are plain strings here)."""
    omni = sys.modules.get("omni") or types.ModuleType("omni")
    physx = types.ModuleType("omni.physx")
    physx.get_physx_simulation_interface = lambda: types.SimpleNamespace(get_contact_report=lambda: report)
    omni.physx = physx
    sys.modules["omni"], sys.modules["omni.physx"] = omni, physx
    try:
        import pxr  # noqa: PLC0415
    except ModuleNotFoundError:
        pxr = types.ModuleType("pxr")
        sys.modules["pxr"] = pxr
    pst = types.ModuleType("pxr.PhysicsSchemaTools")
    pst.intToSdfPath = lambda x: x
    pxr.PhysicsSchemaTools = pst
    sys.modules["pxr.PhysicsSchemaTools"] = pst


def _wipe_world(tick_dt, physics_dt=None):
    be = types.SimpleNamespace(dt=tick_dt, now=lambda: 1.0)
    if physics_dt is not None:
        be.physics_dt = physics_dt
    marks = {"wipers": {"sponge": "/World/Props/sponge"}, "surfaces": {}}
    ww = WC.WipeWorld(be, marks)
    ww.surfaces = {"top": {"path": "/World/Setting/bench_top", "z": 0.0, "M": np.eye(4),
                           "grids": {"r": WC.Grid([0.0, 0.0], [0.05, 0.05], 0.005)}}}
    return ww


def _press(force_n, step_s, n=4):
    """A flat 20 x 20 mm pad pressing force_n on the +z face for one physics step of step_s: n points sharing the
    impulse force_n x step_s (what PhysX reports for that step)."""
    j = force_n * step_s / n
    pts = [_Pt((x, y, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, j)) for x, y in ((-.01, -.01), (.01, -.01), (.01, .01), (-.01, .01))][:n]
    return [_Hdr("/World/Props/sponge/c", "/World/Setting/bench_top/c", 0, n)], pts


class WipeForce(unittest.TestCase):
    def tearDown(self):
        for k in ("omni.physx", "pxr.PhysicsSchemaTools"):
            sys.modules.pop(k, None)

    def test_physics_step_helper(self):
        self.assertEqual(WC.physics_step(types.SimpleNamespace(dt=1 / 240)), 1 / 240)
        self.assertEqual(WC.physics_step(types.SimpleNamespace(dt=1 / 240, physics_dt=1 / 480)), 1 / 480)
        self.assertEqual(WC.physics_step(types.SimpleNamespace(dt=1 / 240, physics_dt=None)), 1 / 240)

    def _max_force(self, tick_dt, physics_dt, step_s):
        _install_fake_physx(_press(5.0, step_s))
        ww = _wipe_world(tick_dt, physics_dt)
        ww.step()
        r = ww.read()
        return r["surfaces"]["top"]["regions"]["r"]["max_force_n"], r

    def test_a_5_n_press_reads_5_n_at_240_and_480(self):
        """T965's known press (C8): the last physics step's impulse over THAT step = the press, at both rates (the
        bug read impulse(1/480 s) / (1/240 s) = half)."""
        f240, r240 = self._max_force(1 / 240, 1 / 240, 1 / 240)   # serve_lab at 240: physics_dt == dt
        f480, r480 = self._max_force(1 / 240, 1 / 480, 1 / 480)   # 480 Hz: 2 steps per tick, the report = the last
        f_stock, _ = self._max_force(1 / 240, None, 1 / 240)      # a backend without physics_dt (stock server)
        self.assertAlmostEqual(f240, 5.0, places=9)
        self.assertAlmostEqual(f480, 5.0, places=9)
        self.assertAlmostEqual(f_stock, 5.0, places=9)
        self.assertNotIn("physics_dt", r240)                       # a 240 Hz answer is unchanged
        self.assertAlmostEqual(r480["physics_dt"], 1 / 480, places=15)
        self.assertEqual(r480["dt"], 1 / 240)

    def test_960_reads_the_press_too(self):
        f, _ = self._max_force(1 / 240, 1 / 960, 1 / 960)
        self.assertAlmostEqual(f, 5.0, places=9)


if __name__ == "__main__":
    unittest.main()
