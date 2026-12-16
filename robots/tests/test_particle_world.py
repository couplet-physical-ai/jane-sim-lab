"""lab_autonomy.particle_world: the particle-scene gate, the floor check, vessel interiors and the GT reads (pure USD; no
Isaac). The USD parts skip without pxr (run them with usd-core or in the lanes' venv)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_autonomy import particle_world as PW  # noqa: E402


def test_interior_round_staves_and_box_tray():
    # 12 rotated staves (r_out 0.044) + a 4 mm bottom slab: round, floor top at 4 mm, rim at 80 mm
    parts = [{"lo": np.array([-0.044, -0.044, 0.0]), "hi": np.array([0.044, 0.044, 0.004]), "rotated": False, "round": False}]
    for i in range(12):
        a = 2 * math.pi * i / 12
        c = np.array([0.042 * math.cos(a), 0.042 * math.sin(a), 0.04])
        parts.append({"lo": c - [0.003, 0.003, 0.04], "hi": c + [0.003, 0.003, 0.04], "rotated": i % 3 != 0, "round": False})
    it = PW.interior_from_parts(parts)
    assert it["shape"] == "round" and abs(it["z0"] - 0.004) < 1e-9 and abs(it["z1"] - 0.08) < 1e-9
    assert abs(it["radius"] - 0.045) < 1e-6
    L = np.array([[0, 0, 0.01], [0.03, 0, 0.05], [0.0, 0.0, 0.09], [0.04, 0.04, 0.01], [0, 0, 0.001]])
    assert PW.inside(L, it).tolist() == [True, True, False, False, False]
    # an axis-aligned tray (floor + 4 walls): a box
    tray = [{"lo": np.array([-0.05, -0.03, 0]), "hi": np.array([0.05, 0.03, 0.002]), "rotated": False, "round": False},
            {"lo": np.array([-0.05, -0.03, 0]), "hi": np.array([-0.048, 0.03, 0.02]), "rotated": False, "round": False},
            {"lo": np.array([0.048, -0.03, 0]), "hi": np.array([0.05, 0.03, 0.02]), "rotated": False, "round": False}]
    it = PW.interior_from_parts(tray)
    assert it["shape"] == "box" and it["half"] == pytest.approx([0.05, 0.03]) and it["z0"] == pytest.approx(0.002)
    on = PW.on_region(tray, 0.05)
    assert on["z0"] == pytest.approx(0.02) and on["z1"] == pytest.approx(0.07)


def test_gt_kinds():
    r = {"regions": {"boat": {"n": 10, "g": 2.5, "fraction": 0.1}}, "outside_g": 1.25}
    assert PW.mass_in_vessel(r, "boat") == 2.5 and PW.mass_delivered(r, "boat") == 2.5 and PW.spill_below(r) == 1.25


pxr = pytest.importorskip("pxr")


def _stage(particles=True, floor="mesh"):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(st, "/World")
    if floor == "mesh":   # the lab's floor_lab_collider: a 0.2 m box as a triangle mesh (a surface for particles)
        m = UsdGeom.Mesh.Define(st, "/World/floor_collider")
        pts = [(x, y, z) for z in (-0.2, 0.0) for y in (-2, 2) for x in (-3, 3)]
        m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    elif floor == "cube":
        c = UsdGeom.Cube.Define(st, "/World/slab")
        c.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.1))
        c.AddScaleOp().Set(Gf.Vec3f(3, 2, 0.1))   # Cube size 2: 6 x 4 x 0.2 m, top at z = 0
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    # a table top (solid, under the particles but well above the floor)
    t = UsdGeom.Cube.Define(st, "/World/table")
    t.AddTranslateOp().Set(Gf.Vec3d(0.4, 0, 0.77))
    t.AddScaleOp().Set(Gf.Vec3f(1.0, 0.8, 0.02))
    UsdPhysics.CollisionAPI.Apply(t.GetPrim())
    # a static box vessel (a weigh boat) at (0.4, 0.1)
    v = UsdGeom.Xform.Define(st, "/World/boat")
    v.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.1, 0.78))
    for nm, c, s in (("floor", (0, 0, 0.001), (0.08, 0.06, 0.002)), ("w0", (0.039, 0, 0.01), (0.002, 0.06, 0.02)),
                     ("w1", (-0.039, 0, 0.01), (0.002, 0.06, 0.02)), ("w2", (0, 0.029, 0.01), (0.08, 0.002, 0.02)),
                     ("w3", (0, -0.029, 0.01), (0.08, 0.002, 0.02))):
        b = UsdGeom.Cube.Define(st, f"/World/boat/{nm}")
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddScaleOp().Set(Gf.Vec3f(*(x / 2 for x in s)))
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    if particles:
        st.DefinePrim("/World/grain_system", "PhysxParticleSystem")
        p = UsdGeom.Points.Define(st, "/World/grains")
        P = np.array([[0.4, 0.1, 0.79], [0.41, 0.11, 0.79], [0.4, -0.2, 0.79], [0.0, 0.0, 0.01]], np.float32)
        p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P))
        p.GetPrim().AddAppliedSchema("PhysxParticleSetAPI")
        p.GetPrim().CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(4 * 0.0203e-3)
        p.GetPrim().CreateAttribute("physxParticle:fluid", Sdf.ValueTypeNames.Bool).Set(False)
    return st


class _Be:
    def __init__(self, st):
        self.stage = st
        self._props = {}
        self._world_T_stage = np.eye(4)
        self._world_T_stage[:3, 3] = [-0.4, 0.0, -0.78]   # bench world frame: origin on the table

    def now(self):
        return 1.5


def test_gate_off_for_a_rigid_stage_and_nothing_added():
    st = _stage(particles=False)
    before = st.GetRootLayer().ExportToString()
    k = PW.scene_kind(st)
    assert not PW.is_particle_scene(k)
    assert st.GetRootLayer().ExportToString() == before   # the check itself writes nothing


def test_gate_on_floor_added_flush_and_reads():
    st = _stage(particles=True, floor="mesh")
    k = PW.scene_kind(st)
    assert k["particle_systems"] == ["/World/grain_system"] and k["particle_sets"] == ["/World/grains"]
    pw = PW.ParticleWorld(_Be(st), k)
    pw.prepare()
    f = pw.floor
    assert f["floor"]["path"] == "/World/floor_collider" and not f["floor"]["solid"] and f["added"]["top_z"] == pytest.approx(0.0)
    cube = st.GetPrimAtPath(PW.FLOOR_PATH)
    assert cube.IsValid() and cube.GetAttribute("visibility").Get() == "invisible"
    r = pw.read(regions={"boat": {"vessel": "/World/boat"}}, below_z=-0.5)
    assert r["n"] == 4 and r["mass_g"] == pytest.approx(4 * 0.0203, abs=1e-4)
    assert r["regions"]["boat"]["n"] == 2 and r["regions"]["boat"]["g"] == pytest.approx(2 * 0.0203, abs=1e-4)
    assert r["outside_n"] == 2 and r["below_n"] == 1 and r["lost_n"] == 0
    assert r["sets"][0]["bbox"][0][2] == pytest.approx(0.01 - 0.78, abs=1e-5)   # bench world frame
    # a second prepare on the same stage does not stack floors
    assert PW.floor_check(st, 0.79, np.array([0.3, 0.0]), add=False)["ok"]


def test_solid_floor_is_kept():
    st = _stage(particles=True, floor="cube")
    pw = PW.ParticleWorld(_Be(st), PW.scene_kind(st))
    pw.prepare()
    assert pw.floor["ok"] and pw.floor["added"] is None and pw.floor["floor"]["path"] == "/World/slab"
    assert not st.GetPrimAtPath(PW.FLOOR_PATH).IsValid()


def test_authored_vessel_hints_win():
    from pxr import Sdf

    st = _stage()
    v = st.GetPrimAtPath("/World/boat")
    v.CreateAttribute("exowatt:vessel:shape", Sdf.ValueTypeNames.Token).Set("round")
    v.CreateAttribute("exowatt:vessel:radius", Sdf.ValueTypeNames.Float).Set(0.005)
    v.CreateAttribute("exowatt:vessel:floorZ", Sdf.ValueTypeNames.Float).Set(0.0)
    v.CreateAttribute("exowatt:vessel:rimZ", Sdf.ValueTypeNames.Float).Set(0.03)
    pw = PW.ParticleWorld(_Be(st), PW.scene_kind(st))
    r = pw.read(regions={"boat": {"vessel": "/World/boat"}})
    assert pw.interior("/World/boat")["source"] == "authored" and r["regions"]["boat"]["n"] == 1
