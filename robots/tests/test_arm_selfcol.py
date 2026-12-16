"""arm_selfcol: gate (dynamics cells only) and the USD edits on a small arm-like stage (needs pxr: Isaac's python)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pxr = pytest.importorskip("pxr")
# PhysxSchema exists only in Isaac's pxr (a plain usd-core build has pxr without it): skip there instead of
# erroring at collection, which would stop the whole devbox suite (jh-l13-dyn-labcand, Dec 2).
pytest.importorskip("pxr.PhysxSchema")
from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from lab_autonomy import arm_selfcol as ASC  # noqa: E402


def _stage(dyn: bool):
    st = Usd.Stage.CreateInMemory()
    if dyn:
        st.GetRootLayer().customLayerData = {"exowatt:dyn_reflex": '{"kind": "cupcatch"}'}
    UsdGeom.Mesh.Define(st, "/OrbAssets/link6_flange")
    arm = "/Scene/World/bench_left_arm"
    UsdGeom.Xform.Define(st, arm)
    for n in ("follower_l_link5", "follower_l_link6", "follower_l_left_finger", "follower_l_right_finger"):
        b = UsdGeom.Xform.Define(st, f"{arm}/{n}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(b)
        if n.endswith("link6"):
            v = UsdGeom.Mesh.Define(st, f"{arm}/{n}/visual_0").GetPrim()
            v.GetReferences().AddReference(Sdf.Reference("", "/OrbAssets/link6_flange"))
        else:
            c = UsdGeom.Mesh.Define(st, f"{arm}/{n}/collision_0").GetPrim()
            UsdPhysics.CollisionAPI.Apply(c)
    j = UsdPhysics.FixedJoint.Define(st, f"{arm}/joints/orb_root_joint").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(j)
    PhysxSchema.PhysxArticulationAPI.Apply(j).CreateEnabledSelfCollisionsAttr(False)
    return st, arm


def test_gate_static_stage_untouched():
    os.environ.pop("LAB_ARM_SELFCOL", None)
    st, _ = _stage(dyn=False)
    assert ASC.gate(st) is False


def test_apply_dynamics_cell():
    st, arm = _stage(dyn=True)
    assert ASC.gate(st) is True
    rec = ASC.apply(st)
    root = st.GetPrimAtPath(f"{arm}/joints/orb_root_joint")
    assert PhysxSchema.PhysxArticulationAPI(root).GetEnabledSelfCollisionsAttr().Get() is True
    hull = st.GetPrimAtPath(f"{arm}/follower_l_link6/{ASC.HULL_NAME}")
    assert hull and hull.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(hull).GetApproximationAttr().Get() == UsdPhysics.Tokens.convexHull
    rel = UsdPhysics.FilteredPairsAPI(st.GetPrimAtPath(f"{arm}/follower_l_left_finger")).GetFilteredPairsRel()
    assert [str(t) for t in rel.GetTargets()] == [f"{arm}/follower_l_right_finger"]
    assert rec["roots"] and rec["link6_hulls"] and rec["filtered_pairs"]


def test_nested_lab_arm_link6_gets_a_hull():
    """The lab arm nests bodies (link6 holds the hand and fingers, which have colliders) and its flange mesh sits under
    an Xform: link6 still gets a hull, built from that mesh in link6's frame."""
    st = Usd.Stage.CreateInMemory()
    st.GetRootLayer().customLayerData = {"exowatt:dyn_reflex": '{"kind": "trap"}'}
    arm = "/World/Bench/left_arm/Geometry/follower_l_link0"
    l0 = UsdGeom.Xform.Define(st, arm).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(l0)
    UsdPhysics.ArticulationRootAPI.Apply(l0)
    l6 = UsdGeom.Xform.Define(st, f"{arm}/follower_l_link6").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(l6)
    fl = UsdGeom.Xform.Define(st, f"{arm}/follower_l_link6/follower_l_link6_flange")
    fl.AddTranslateOp().Set((0.0, 0.0, 0.01))
    m = UsdGeom.Mesh.Define(st, f"{arm}/follower_l_link6/follower_l_link6_flange/follower_l_link6_flange")
    m.CreatePointsAttr([(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.01)])
    m.CreateFaceVertexCountsAttr([3, 3, 3, 3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3])
    h = UsdGeom.Xform.Define(st, f"{arm}/follower_l_link6/follower_l_hand").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(h)
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Mesh.Define(st, f"{arm}/follower_l_link6/follower_l_hand/collision_0").GetPrim())
    assert ASC._has_collider(l6) is False and ASC._has_collider(h) is True
    rec = ASC.apply(st)
    hull = st.GetPrimAtPath(f"{arm}/follower_l_link6/{ASC.HULL_NAME}")
    assert hull and hull.HasAPI(UsdPhysics.CollisionAPI) and rec["link6_hulls"] == [str(hull.GetPath())]
    pts = hull.GetAttribute("points").Get()
    assert len(pts) == 4 and abs(pts[3][2] - 0.02) < 1e-6   # flange Xform offset baked into link6's frame
