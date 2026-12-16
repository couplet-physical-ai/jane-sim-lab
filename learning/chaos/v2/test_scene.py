"""Offline tests of the chaos v2 "scene" and "physics" families (no Isaac): registry, deterministic draws inside their
declared ranges on the dev seeds, collision-free spot picks, the USD layer text, the GT patches, the joint math of
ops_scene.

    PYTHONPATH=.:robots:<openyam-bench> python -m learning.chaos.v2.test_scene      (or pytest)
"""
from __future__ import annotations

import math
import tempfile
import types
from pathlib import Path

import numpy as np

from learning.chaos import v2
from learning.chaos.v2 import ops_scene as O
from learning.chaos.v2 import physics as PH
from learning.chaos.v2 import scene as S
from learning.eval import tasks as T

SCENE = ("wrong_ball", "extra_ball", "extra_objects", "missing_object", "pose_far", "door_half_open", "leftovers", "cart_parked_badly")
PHYS = ("surface_slippery", "surface_sticky", "ball_friction_extreme", "ball_mass", "ball_size_large", "boat_heavy")
DEV = range(900020, 900050)
_HO: dict = {}


def params_of(task: str, seed: int) -> dict:
    if task not in _HO:
        _HO[task] = {int(e["seed"]): e.get("params", e) for e in T.load_holdout(task)}
    return _HO[task][seed]


def plan(name: str, task: str, seed: int):
    sc = v2.instantiate(v2.SCENARIOS[name], task=task)
    ov = sc.server_overrides(params_of(task, seed))
    return sc, ov


def test_registry():
    fam = {n: s for n, s in v2.SCENARIOS.items() if s.family in ("scene", "physics")}
    assert sorted(n for n, s in fam.items() if s.family == "scene") == sorted(SCENE)
    assert sorted(n for n, s in fam.items() if s.family == "physics") == sorted(PHYS)
    for s in fam.values():
        assert s.description and s.severity in (1, 2, 3) and set(s.tasks) <= set(v2.TAUGHT_TASKS), s.name
        assert not s.moved_stations
    ok = sum(s.train_ok for s in fam.values())
    assert 0.55 <= ok / len(fam) <= 0.75, ok
    # every task is covered by both families
    for t in v2.TAUGHT_TASKS:
        assert any(t in s.tasks for s in fam.values() if s.family == "scene"), t
        assert any(t in s.tasks for s in fam.values() if s.family == "physics"), t


def test_deterministic():
    for n in SCENE + PHYS:
        for t in v2.SCENARIOS[n].tasks:
            a, oa = plan(n, t, 900020)
            b, ob = plan(n, t, 900020)
            assert a.plan == b.plan and oa == ob, (n, t)


def test_ball_swap_and_mass():
    for t in S.BALL_TASKS:
        for s in DEV:
            p = params_of(t, s)
            m0 = p["ball"].get("mass_kg") or S.BALL_SIZES["d25"][1]
            sc, ov = plan("wrong_ball", t, s)
            assert ov["ball"]["size"] == "d19" and sc.true_diameter == 0.01902
            assert abs(ov["ball"]["mass_kg"] - 0.008156551 * m0 / 0.026022507) < 1e-6
            sc, ov = plan("ball_size_large", t, s)
            assert ov["ball"]["size"] == "d32" and sc.true_diameter == 0.03175
            sc, ov = plan("ball_mass", t, s)
            assert sc.plan["factor"] in (0.4, 2.5) and abs(ov["ball"]["mass_kg"] - m0 * sc.plan["factor"]) < 1e-6
            for k in ("offset_xy", "quat_xyzw"):  # the rest of the ball's params unchanged
                assert ov["ball"][k] == p["ball"][k]
    modes = {plan("ball_mass", "P4a", s)[0].plan["factor"] for s in DEV}
    assert modes == {0.4, 2.5}
    modes = {plan("ball_friction_extreme", "P4a", s)[0].plan["mode"] for s in DEV}
    assert modes == {"low", "high"}


def test_extra_objects_no_overlap():
    for t in v2.TAUGHT_TASKS:
        for s in DEV:
            sc, ov = plan("extra_objects", t, s)
            objs = sc.plan["objects"]
            assert ov is None and 2 <= len(objs) <= 4, (t, s, len(objs))
            for i, a in enumerate(objs):
                assert any(abs(a["xy"][0] - r[0]) <= 0.0031 and abs(a["xy"][1] - r[1]) <= 0.0031 and a["yaw_deg"] == r[2]
                           for r in S.OBJECT_SPOTS[t][a["asset"]])
                for b in objs[i + 1:]:
                    d = math.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1])
                    assert d >= S.FOOT_R[a["asset"]] + S.FOOT_R[b["asset"]] + 0.01 - 1e-9, (t, s)


def test_extra_ball_and_leftovers():
    for s in DEV:
        for t in ("P4b", "P4c", "P5"):
            sc, _ = plan("extra_ball", t, s)
            p = params_of(t, s)
            o1, o2 = np.asarray(p["ball"]["offset_xy"]), np.asarray(sc.plan["offset_xy"])
            assert np.all(np.abs(o2) <= 0.028 + 1e-9) and np.linalg.norm(o2 - o1) >= 0.0319, (t, s, o1, o2)
        for t in ("P4a", "P1", "P2", "P7", "P6"):
            sc, _ = plan("extra_ball", t, s)
            assert sc.plan["where"] == "surface" and abs(sc.plan["xyz"][2] - (S.SURFACE_Z[t] + 0.0145)) < 1e-6
        sc, _ = plan("leftovers", "P4a", s)  # a boat corner, inside the GT's 46 mm inner half minus the ball
        b = params_of("P4a", s)["boat"]
        loc = S._rot(-b["yaw_deg"], np.asarray(sc.plan["xyz"][:2]) - np.asarray(b["xy"]))
        assert np.all(np.abs(loc) <= 0.0251) and np.all(np.abs(loc) >= 0.0189)
        sc, _ = plan("leftovers", "P2", s)
        assert 0.0245 <= sc.plan["mass_kg"] <= 0.0275
        assert 0.012 - 1e-6 <= math.hypot(sc.plan["xyz"][0] - S.PAN_TOP[0], sc.plan["xyz"][1] - S.PAN_TOP[1]) <= 0.030 + 1e-6
        sc, _ = plan("leftovers", "P5", s)
        x, y, z = sc.plan["xyz"]
        assert -2.62 <= x <= -2.42 and 1.12 <= y <= 1.18 and z == S.HEARTH_Z
        # the crucible (r 57 mm) stays on the hearth (y <= 1.249) and clear of the boat's home (x >= -2.29, y <= 1.05)
        assert y + 0.057 < 1.249 and (x + 0.057 < -2.29 or y - 0.057 > 1.05)


def test_pose_far():
    for t, spec in S.POSE_FAR.items():
        for s in DEV:
            sc, ov = plan("pose_far", t, s)
            p = sc.plan
            assert any(lo <= (p["theta_deg"] if p["theta_deg"] >= lo else p["theta_deg"] + 360) <= hi and dl <= p["dist_m"] <= dh
                       for lo, hi, dl, dh in spec["sectors"]), (t, s, p)
            if "ball_r" in spec:
                r = math.hypot(*p["ball_offset_xy"])
                assert spec["ball_r"][0] - 1e-6 <= r <= spec["ball_r"][1] + 1e-6
            if spec["obj"] == "dish":
                d = np.asarray(ov["dish"]["xy"]) - np.asarray(S.NOMINAL["dish"][t])
                assert abs(np.linalg.norm(d) - p["dist_m"]) < 1e-4
            if spec["obj"] == "boat":
                bx, by = ov["boat"]["xy"]
                ox, oy = params_of(t, s)["ball"]["offset_xy"]
                assert np.allclose(ov["ball"]["lab_xyz"][:2], [bx + ox, by + oy], atol=1e-5)
            if spec["obj"] == "reader":
                x, y, z = ov["ball"]["lab_xyz"]
                assert abs(z - 1.1245) < 1e-6 and np.allclose([x - S.TC_DISH[0], y - S.TC_DISH[1]], p["ball_offset_xy"], atol=1e-5)


def test_cart():
    for t, spec in S.CART_FAR.items():
        (cx, cy), yaw0 = S.NOMINAL["cart"][t]
        for s in DEV:
            sc, ov = plan("cart_parked_badly", t, s)
            c = ov["cart"]
            d = math.hypot(c["xy"][0] - cx, c["xy"][1] - cy)
            assert 0.05 - 1e-4 <= d <= 0.08 + 1e-4
            dyaw = c["yaw_deg"] - yaw0
            assert 5.0 - 1e-3 <= abs(dyaw) <= 8.0 + 1e-3 and math.copysign(1, dyaw) in spec["yaw_sign"]
            ang = math.degrees(math.atan2(c["xy"][1] - cy, c["xy"][0] - cx)) - (yaw0 + 180.0)
            ang = (ang + 180.0) % 360.0 - 180.0
            assert spec["phi"][0] - 0.01 <= ang <= spec["phi"][1] + 0.01, (t, s, ang)


def test_door_and_missing():
    for s in DEV:
        sc, _ = plan("door_half_open", "P2", s)
        assert -0.090 - 1e-6 <= sc.plan["q_m"] <= -0.045 + 1e-6 and sc.plan["joint"].endswith("door_l_slide")
        for t in ("P4b", "P5"):
            sc, _ = plan("door_half_open", t, s)
            assert 0.25 - 1e-9 <= sc.plan["frac_open"] <= 0.50 + 1e-9, (t, s, sc.plan)
            assert abs(sc.plan["q_m"] - 0.360 * sc.plan["frac_open"]) < 1e-3 and sc.plan["joint"].endswith("door_lift")
        for t in v2.TAUGHT_TASKS:
            sc, _ = plan("missing_object", t, s)
            r = sc.plan["removed"]
            assert 1 <= len(r) <= 2 and len(set(r)) == len(r) and set(r) <= set(S.MISSING[t])


def test_materials():
    for s in DEV:
        for t in v2.TAUGHT_TASKS:
            sc, _ = plan("surface_slippery", t, s)
            assert 0.10 <= sc.plan["mu_s"] <= 0.15 and sc.plan["combine"] == "min" and sc.plan["materials"] == PH.SURFACES[t]
            sc, _ = plan("surface_sticky", t, s)
            assert 1.2 <= sc.plan["mu_s"] <= 1.5 and sc.plan["combine"] == "max"
            sc, _ = plan("ball_friction_extreme", t, s)
            lo = sc.plan["mode"] == "low"
            assert (0.05 <= sc.plan["mu_s"] <= 0.08) if lo else (1.0 <= sc.plan["mu_s"] <= 1.3)
            assert sc.plan["combine"] == ("min" if lo else "max")


def test_layer_text():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        st = d / "ep.usda"
        st.write_text('#usda 1.0\n(\n    customLayerData = {\n        dictionary renderSettings = {\n            int "x" = 6\n        }\n    }\n'
                      '    defaultPrim = "World"\n)\n\ndef Xform "World"\n{\n}\n')
        for name, task in (("leftovers", "P6"), ("missing_object", "P2"), ("extra_objects", "P4a"), ("surface_slippery", "P5"),
                           ("boat_heavy", "P4b"), ("leftovers", "P2")):
            sc, _ = plan(name, task, 900021)
            path = sc.stage_layer(str(st), params_of(task, 900021), str(d / "gen"))
            txt = Path(path).read_text()
            assert 'customLayerData = {' in txt and 'int "x" = 6' in txt and "@../ep.usda@" in txt
            assert txt.count('over "World"') == 1 and txt.count("{") == txt.count("}")
            if name == "missing_object":
                assert txt.count("active = false") == len(sc.plan["removed"])
            if name == "extra_objects":
                assert txt.count('def Xform "chaos_obj_') == len(sc.plan["objects"])
                assert "assets/equipment/" in txt
            if name == "surface_slippery":
                assert txt.count('frictionCombineMode = "min"') == 3
        # nothing to write -> no layer
        sc, _ = plan("door_half_open", "P2", 900021)
        assert sc.stage_layer(str(st), params_of("P2", 900021), str(d / "gen")) is None


def test_true_ball_gt():
    cfg = {"densetone": {"diameter": 0.028}, "place": {"gt_inside": {"rest_dz": 0.0137}}}
    ns = types.SimpleNamespace(cfg=cfg, bench=None)
    S.set_true_ball(ns, 0.01902)
    assert cfg["densetone"]["diameter"] == 0.01902 and abs(cfg["place"]["gt_inside"]["rest_dz"] - 0.0137 * 19.02 / 28) < 1e-9
    task = types.SimpleNamespace(cfg={"densetone": {"diameter": 0.028}}, r=0.014)
    sc, _ = plan("ball_size_large", "P2", 900020)
    hooks = sc.hooks({"policy": "scripted"})
    assert len(hooks) == 1
    hooks[0].on_start(None, None, task)
    assert task.r == 0.014  # the scripted routine keeps its taught prior during the run
    sc.hooks({"policy": "vla"})[0].on_start(None, None, task)
    assert task.r == 0.03175 / 2
    task2 = types.SimpleNamespace(cfg={"densetone": {"diameter": 0.028}}, r=0.014)
    sc.before_score(task2)
    assert task2.r == 0.03175 / 2 and task2.cfg["densetone"]["diameter"] == 0.03175
    sc, _ = plan("extra_ball", "P2", 900020)
    assert sc.hooks({"policy": "vla"}) == [] and sc.true_diameter is None


def test_joint_offset():
    ident = [1.0, 0.0, 0.0, 0.0]
    rz180 = [0.0, 0.0, 0.0, 1.0]
    # balance door: body at the root (rotZ 180), localPos0 (-0.1315, 0.106, 0.085), door at q = 0
    p0 = np.array([1.73, 3.9, 0.85])
    R0 = O.quat_wxyz_to_R(rz180)
    p1 = p0 + R0 @ np.array([-0.1315, 0.106, 0.085])
    new, q_now, a = O.joint_offset(p0, rz180, p1, rz180, [-0.1315, 0.106, 0.085], ident, [0, 0, 0], 0, -0.06)
    assert abs(q_now) < 1e-9 and np.allclose(a, [-1, 0, 0]) and np.allclose(new - p1, [0.06, 0, 0])
    _, q2, _ = O.joint_offset(p0, rz180, new, rz180, [-0.1315, 0.106, 0.085], ident, [0, 0, 0], 0, 0.0)
    assert abs(q2 + 0.06) < 1e-9
    # furnace door: localPos0 (0.4335, 0, 0.3605), localPos1 (0.013, 0, 0.0005), Z axis; P4c stage's door at q 0.2787
    pb = np.array([-2.54, 1.055, 0.865])
    pd = pb + np.array([0.4205, 0, 0.36 + 0.2787])
    new, q_now, a = O.joint_offset(pb, ident, pd, ident, [0.4335, 0, 0.3605], ident, [0.013, 0, 0.0005], 2, 0.12)
    assert abs(q_now - 0.2787) < 1e-9 and np.allclose(new - pd, [0, 0, 0.12 - 0.2787])


def test_ball_support():
    p = params_of("P4a", 900020)
    x, y, z = S.ball_support_lab("P4a", p)
    assert abs(z - 0.867) < 1e-9 and abs(x - (p["dish"]["xy"][0] + p["ball"]["offset_xy"][0])) < 1e-9
    p = params_of("P2", 900020)
    assert abs(S.ball_support_lab("P2", p)[2] - 0.852) < 1e-9
    p = params_of("P6", 900020)
    assert abs(S.ball_support_lab("P6", p)[2] - 1.110) < 1e-9


class FrictionProbe:
    """GPU mechanism probe (not a scenario; harness check only): 0.5 s after the policy starts (policy 'hold'), the
    sample dish is set sliding at 0.25 m/s toward lab -x (bench +x for P4a's cart, yaw 180: the free side, >= 50 mm,
    POSE_FAR) once; after_policy reports how far it slid. Coulomb: d = v^2 / (2 mu g): nominal (mu ~0.47) ~7 mm,
    surface_slippery (0.10-0.15, combine min) 21-32 mm, surface_sticky (1.2-1.5, combine max) ~2 mm.
    spec hooks: ["learning.chaos.v2.test_scene:make_friction_probe"]."""

    name = "friction_probe"

    def __init__(self, spec):
        self.v = float(spec.get("probe_speed_mps", 0.25))
        self.p0 = None
        self.t_fire = None

    def on_frame(self, ctx, ex, t):
        if self.p0 is not None or ctx.t0 is None or t - ctx.t0 < 0.5:
            return None
        self.p0 = np.asarray(ctx.bench.world["sample_dish"].pose.position, float)
        self.t_fire = round(t - ctx.t0, 3)
        v2.req(ctx.bench, "praxrec.prop_velocity", prop="sample_dish", linear=[self.v, 0.0, 0.0])
        return None

    def after_policy(self, ctx, ex, stask):
        if self.p0 is None:
            return {"fired": False}
        p1 = np.asarray(ctx.bench.world["sample_dish"].pose.position, float)
        return {"fired_at_s": self.t_fire, "speed_mps": self.v, "slide_mm": round(1e3 * float(np.linalg.norm(p1[:2] - self.p0[:2])), 2),
                "slide_xyz_mm": np.round(1e3 * (p1 - self.p0), 2).tolist()}


def make_friction_probe(spec):
    return FrictionProbe(spec)


if __name__ == "__main__":
    import sys

    fails = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", k)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", k, repr(e))
    sys.exit(1 if fails else 0)
