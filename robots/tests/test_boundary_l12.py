"""Lineage-12 boundary, lab side (jane-hegemon L12 list; jh-l12-boundary-lab): the body rule (no PhysX spin clip),
the GPU aggregate-pair capacities, and the opt-in per-frame contact trace.

Pure tests (no Isaac): the lab stage's PhysicsScene text and its generator, the contact trace's per-step accumulation
on a fake report, serve_lab's per-step hook on a fake SimulationManager, the exec rows. The body rule's USD edit is
tested only where pxr's PhysxSchema is importable (the Isaac venv); its effect on PhysX is measured by
scratch/jh-l12-boundary-lab/stage/wprobe.py (a body spins past 100 rad/s only with it). unittest style.
"""
from __future__ import annotations

import os
import re
import sys
import types
import unittest
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[1]
REPO = ROBOTS.parent
sys.path.insert(0, str(ROBOTS))
sys.path.insert(0, str(REPO))
for p in (ROBOTS / "vendor" / "openyam-bench", ROBOTS / "tools"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from lab_autonomy import body_rules as BR  # noqa: E402
from lab_autonomy import contact_trace as CT  # noqa: E402

try:
    import serve_lab  # noqa: E402
except ModuleNotFoundError as e:
    serve_lab = None
    _SKIP = f"serve_lab not importable here ({e})"
else:
    _SKIP = ""

try:
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402
except Exception as e:  # noqa: BLE001 - plain usd-core has no PhysxSchema
    PhysxSchema = None
    _NOPX = f"pxr.PhysxSchema not importable here ({e})"
else:
    _NOPX = ""


def _scene_text() -> str:
    t = (REPO / "scenes" / "stage" / "physical_ai_lab_stage.usda").read_text()
    i = t.index('def PhysicsScene "PhysicsScene"')
    return t[i:t.index("}", i)]


class StageText(unittest.TestCase):
    def test_capacities_authored(self):
        s = _scene_text()
        for k in ("gpuTotalAggregatePairsCapacity", "gpuFoundLostAggregatePairsCapacity"):
            m = re.search(r"custom uint physxScene:" + k + r" = (\d+)", s)
            self.assertIsNotNone(m, k)
            self.assertEqual(int(m.group(1)), 65536)
            self.assertGreaterEqual(int(m.group(1)), 20 * 1024)   # far above the 50 measured, 64x the 1024 default

    def test_body_rule_on_the_physics_scene(self):
        """The rule sits INSIDE the PhysicsScene prim (the task kit copies that prim's text into every episode stage)."""
        m = re.search(r"custom float exowatt:bodyMaxAngularVelocity = ([0-9.e+]+)", _scene_text())
        self.assertIsNotNone(m)
        self.assertEqual(float(m.group(1)), 1.0e8)
        self.assertEqual(BR.KEY, "exowatt:bodyMaxAngularVelocity")

    def test_generator_agrees(self):
        src = (REPO / "scenes" / "stage" / "tools" / "build_stage.py").read_text()
        self.assertRegex(src, r"(?m)^BODY_MAX_ANG_VEL = 1\.0e8$")
        self.assertRegex(src, r"(?m)^AGG_PAIRS_CAPACITY = 1 << 16$")
        for k in ("gpuTotalAggregatePairsCapacity", "gpuFoundLostAggregatePairsCapacity", "exowatt:bodyMaxAngularVelocity"):
            self.assertIn(k, src)

    def test_the_lineage12_scene_otherwise_unchanged(self):
        s = _scene_text()
        for line in ("physxScene:timeStepsPerSecond = 480", "physxScene:minPositionIterationCount = 64",
                     "physxScene:maxPositionIterationCount = 64", "physxScene:gpuMaxNumPartitions = 32"):
            self.assertIn(line, s)
        self.assertNotIn("VelocityIterationCount", s)


@unittest.skipIf(PhysxSchema is None, _NOPX)
class BodyRuleUsd(unittest.TestCase):
    def test_every_body_gets_the_rule_with_the_api(self):
        st = Usd.Stage.CreateInMemory()
        sc = UsdPhysics.Scene.Define(st, "/World/PhysicsScene").GetPrim()
        self.assertIsNone(BR.scene_rule(sc))
        sc.CreateAttribute(BR.KEY, __import__("pxr").Sdf.ValueTypeNames.Float, custom=True).Set(1.0e8)
        self.assertEqual(BR.scene_rule(sc), 1.0e8)

        def body(path, api=False, w=None, raw=False):
            p = UsdGeom.Xform.Define(st, path).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(p)
            if api:
                PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            if w is not None:
                if raw:
                    p.CreateAttribute(BR.ATTR, __import__("pxr").Sdf.ValueTypeNames.Float).Set(w)
                else:
                    PhysxSchema.PhysxRigidBodyAPI(p).CreateMaxAngularVelocityAttr().Set(w)
            return p

        a = body("/World/a")                          # a prop as the kit authors it: no API, nothing set
        b = body("/World/b", api=True)                # an arm link: API, unset (PhysX 100 rad/s)
        c = body("/World/c", api=True, w=1.0e7)       # lab equipment key: 1e7, lower than the rule
        d = body("/World/d", api=True, w=1.0e9)       # higher: kept
        e = body("/World/e", w=1.0e9, raw=True)       # authored WITHOUT the API (ignored by PhysX): gets the API
        UsdGeom.Xform.Define(st, "/World/not_a_body")
        rec = BR.apply(st, 1.0e8)
        self.assertEqual(rec["bodies"], 5)
        self.assertEqual(rec["kept_higher"], 1)
        self.assertEqual(rec["set"], 4)
        self.assertEqual(rec["api_applied"], 2)
        self.assertEqual(rec["attr_without_api"], 1)
        for p, want in ((a, 1.0e8), (b, 1.0e8), (c, 1.0e8), (d, 1.0e9), (e, 1.0e8)):
            self.assertTrue(p.HasAPI(PhysxSchema.PhysxRigidBodyAPI), p.GetPath())
            self.assertEqual(p.GetAttribute(BR.ATTR).Get(), want, p.GetPath())


# ------------------------------------------------------------------------------------------- contact trace
class _Pt:
    def __init__(self, normal, impulse):
        self.normal, self.impulse = normal, impulse


class _Hdr:
    def __init__(self, a0, a1, off, n):
        self.actor0, self.actor1, self.collider0, self.collider1 = a0, a1, a0 + "/c", a1 + "/c"
        self.contact_data_offset, self.num_contact_data = off, n


L = "/World/Bench/left_arm/Geometry/l0/hand/follower_l_left_finger"
R = "/World/Bench/left_arm/Geometry/l0/hand/follower_l_right_finger"
CAP = "/World/Props/cap"


def _trace(h=1.0 / 480):
    be = types.SimpleNamespace(dt=1.0 / 240, physics_dt=h, now=lambda: 2.0)
    ct = CT.ContactTrace(be)
    ct.links = {L: "follower_l_left_finger", R: "follower_l_right_finger"}
    return ct


def _report(force_on_cap, force_ff, h):
    """One step: the left finger on the cap (2 points sharing force_on_cap), the two fingers on each other (1 point),
    a pair without a robot link (ignored) and a lost-contact header with no points (ignored)."""
    pts = [_Pt((0.0, 1.0, 0.0), (0.0, force_on_cap * h / 2, 0.0)), _Pt((0.0, 1.0, 0.0), (0.0, -force_on_cap * h / 2, 0.0)),
           _Pt((0.0, 0.0, 1.0), (0.0, 0.0, force_ff * h)), _Pt((0.0, 0.0, 1.0), (0.0, 0.0, 9.0))]
    hdr = [_Hdr(L, CAP, 0, 2), _Hdr(R, L, 2, 1), _Hdr(CAP, "/World/Setting/table", 3, 1), _Hdr(L, "/World/Props/x", 4, 0)]
    return hdr, pts


class ContactTraceAdd(unittest.TestCase):
    def test_force_points_and_frame_mean(self):
        h = 1.0 / 480
        ct = _trace(h)
        for f in (4.0, 6.0):                      # two steps in contact
            hd, pts = _report(f, 1.5, h)
            ct.add(hd, pts, lambda x: x, h)
            ct.steps += 1
        ct.steps += 2                             # two more steps of the frame without contact
        r = ct.read()
        self.assertTrue(r["on"])
        self.assertEqual(r["steps"], 4)
        pairs = {(p[0], p[1]): p[2:] for p in r["pairs"]}
        self.assertEqual(set(pairs), {("follower_l_left_finger", CAP), ("follower_l_left_finger", "follower_l_right_finger")})
        mean, fmax, npts, steps = pairs[("follower_l_left_finger", CAP)]
        self.assertAlmostEqual(mean, (4.0 + 6.0) / 4, places=4)   # averaged over ALL the frame's steps
        self.assertAlmostEqual(fmax, 6.0, places=4)
        self.assertEqual((npts, steps), (2, 2))
        self.assertAlmostEqual(pairs[("follower_l_left_finger", "follower_l_right_finger")][1], 1.5, places=4)
        r2 = ct.read()                            # read resets the frame
        self.assertEqual((r2["steps"], r2["pairs"]), (0, []))

    def test_force_is_over_the_physics_step(self):
        """A 5 N press over a 1/480 s step reads 5 N (the impulse over the physics step, as the wipe referee)."""
        for h in (1.0 / 240, 1.0 / 480, 1.0 / 960):
            ct = _trace(h)
            hd, pts = _report(5.0, 0.0, h)
            ct.add(hd, pts, lambda x: x, h)
            ct.steps += 1
            p = [x for x in ct.read()["pairs"] if x[1] == CAP][0]
            self.assertAlmostEqual(p[2], 5.0, places=6)

    def test_off_by_default(self):
        self.assertFalse(CT.enabled({}))
        self.assertTrue(CT.enabled({"LAB_CONTACT_TRACE": "1"}))
        old = os.environ.pop("LAB_CONTACT_TRACE", None)
        try:
            self.assertIsNone(CT.gate(types.SimpleNamespace()))
        finally:
            if old is not None:
                os.environ["LAB_CONTACT_TRACE"] = old


class _Prop:
    def __init__(self, name, view):
        self.name, self.view = name, view


class PropsAndStatics(unittest.TestCase):
    def _be(self):
        be = types.SimpleNamespace(dt=1.0 / 240, physics_dt=1.0 / 480, now=lambda: 1.0)
        be._props = {"cap": _Prop("cap", object()), "never_read": _Prop("never_read", None)}
        be._prop_state = lambda p: types.SimpleNamespace(pose=types.SimpleNamespace(position=np.array([0.1, 0.2, 0.3])))
        return be

    def test_props_every_third_read_and_never_a_new_view(self):
        ct = CT.ContactTrace(self._be())
        got = [ct.read().get("props") for _ in range(7)]
        self.assertEqual([g is not None for g in got], [True, False, False, True, False, False, True])
        self.assertEqual(got[0], {"cap": [0.1, 0.2, 0.3]})   # the prop without a view is not read (no view created)
        self.assertIsNone(ct.be._props["never_read"].view)

    def test_static_boxes(self):
        try:
            from pxr import Gf, Usd as _Usd, UsdGeom as _G, UsdPhysics as _P
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"no pxr ({e})")
        st = _Usd.Stage.CreateInMemory()
        t = _G.Cube.Define(st, "/World/Setting/table")
        t.CreateSizeAttr(1.0)
        _G.Xformable(t).AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.5))
        _P.CollisionAPI.Apply(t.GetPrim())
        b = _G.Xform.Define(st, "/World/Props/cap")
        _P.RigidBodyAPI.Apply(b.GetPrim())
        c = _G.Cube.Define(st, "/World/Props/cap/geom")   # a collider of a body: not static
        _P.CollisionAPI.Apply(c.GetPrim())
        off = _G.Cube.Define(st, "/World/Setting/off")
        _P.CollisionAPI.Apply(off.GetPrim()).CreateCollisionEnabledAttr(False)
        be = types.SimpleNamespace(stage=st, _world_T_stage=np.eye(4))
        boxes = CT.static_boxes(be)
        self.assertEqual([x[0] for x in boxes], ["/World/Setting/table"])
        self.assertEqual(boxes[0][1:], [0.5, -0.5, 0.0, 1.5, 0.5, 1.0])
        M = np.eye(4)
        M[:3, 3] = [0.0, 0.0, -1.0]   # bench world = stage moved down 1 m
        be._world_T_stage = M
        self.assertEqual(CT.static_boxes(be)[0][1:], [0.5, -0.5, -1.0, 1.5, 0.5, 0.0])


class _FakeSM:
    def __init__(self, hz, log):
        self.hz, self.log = hz, log

    def get_physics_dt(self):
        return 1.0 / self.hz

    def step(self, steps=1, update_fabric=False):
        self.log.append("step")


@unittest.skipIf(serve_lab is None, _SKIP)
class PerStepHook(unittest.TestCase):
    def _be(self, hz, trace):
        be = serve_lab.LabIsaacBackend.__new__(serve_lab.LabIsaacBackend)
        log: list = []
        be.description = types.SimpleNamespace(control_hz=240.0)
        be._sm = _FakeSM(hz, log)
        be._fabric = False
        be._t = 0.0
        be._apply = lambda: log.append("apply")
        if trace:
            be._contact_trace = types.SimpleNamespace(step=lambda: log.append("read"), errors=0)
        be._time_base()
        return be, log

    def test_480_reads_after_every_step(self):
        be, log = self._be(480, True)
        be.tick()
        self.assertEqual(log, ["apply", "step", "read", "apply", "step", "read"])

    def test_off_is_the_same_tick(self):
        be, log = self._be(480, False)
        be.tick()
        self.assertEqual(log, ["apply", "step", "apply", "step"])

    def test_240_reads_after_the_stock_tick(self):
        be, log = self._be(240, True)
        parent = serve_lab.LabIsaacBackend.__mro__[1]
        real = parent.tick
        try:
            parent.tick = lambda self: log.append("stock")
            be.tick()
        finally:
            parent.tick = real
        self.assertEqual(log, ["stock", "read"])

    def test_a_failing_read_never_stops_the_tick(self):
        be, log = self._be(480, True)

        def boom():
            raise RuntimeError("x")

        be._contact_trace = types.SimpleNamespace(step=boom, errors=0)
        be.tick()
        self.assertEqual(be._contact_trace.errors, 2)
        self.assertEqual(log.count("step"), 2)


class ExecRow(unittest.TestCase):
    def test_contacts_only_when_present(self):
        from learning.eval.episode import exec_row
        f = {"t": 1.0, "left_q": [0.0] * 6, "right_q": [0.0] * 6, "left_tau": [0.0] * 6, "right_tau": [0.0] * 6,
             "left_g": 0.01, "right_g": 0.02}
        pk = np.full(6, 100.0)
        self.assertNotIn("contacts", exec_row(dict(f), pk))
        row = exec_row({**f, "contacts": [["follower_l_left_finger", CAP, 5.0, 6.0, 2, 4]], "contact_steps": 16}, pk)
        self.assertEqual(row["contacts"][0][1], CAP)
        self.assertEqual(row["contact_steps"], 16)


if __name__ == "__main__":
    unittest.main()
