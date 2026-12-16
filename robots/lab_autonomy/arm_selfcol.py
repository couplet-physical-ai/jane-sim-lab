"""Arm self-collision for dynamics cells (jane-hegemon L13 dynamics; RULINGS 06:48Z Dec 2, prereg Amendment 17).

The lab stage authors ``physxArticulation:enabledSelfCollisions = 0`` on every arm articulation root (the lab's
convention: no contact inside an arm), and the arm's link6 (the wrist-roll flange) has a drawn mesh but no collider.
For the static stages that stays as it is. A DYNAMICS cell (the stage authors ``exowatt:dyn_reflex``, or
``exowatt:arm_self_collision`` = true, or env LAB_ARM_SELFCOL=1) gets, BEFORE PLAY:

1. ``physxArticulation:enabledSelfCollisions = 1`` on every arm articulation root (a root whose path names an arm:
   ``*_arm*``). PhysX then collides every pair of links of the articulation except those joined by a joint
   (parent / child), i.e. adjacent pairs stay excluded, as in the MuJoCo twin (dyn/runtime scene.selfcol: the lab's
   adjacent <exclude> lines + MuJoCo's parent filter).
2. link6 a collider: a Mesh ``selfcol_hull`` under each ``*link6`` body that has no collider, referencing the same
   asset as its drawn mesh, ``PhysicsCollisionAPI`` + ``PhysicsMeshCollisionAPI`` approximation ``convexHull``,
   purpose ``guide`` (never rendered). The twin uses the convex hull of the same drawn mesh.
3. finger vs finger filtered (``PhysicsFilteredPairsAPI`` on ``*left_finger`` -> its ``*right_finger``): the two
   fingers are siblings that meet when the gripper closes and their hull pieces overlap there (a hull artifact,
   jh-l13-dyn-audit); the twin excludes the same pair.

Everything else in the arm then collides: links 0-6 non-adjacent pairs, hand vs links, fingers vs links, a held tool
vs links. This is physics fidelity, not a limit (D103): nothing is clamped or bounded; a self-collision is a contact.
The record (:func:`apply` return value) goes into physx.json ``arm_self_collision``. Static stages and lineage 12: no
key -> :func:`gate` returns False -> nothing touched (every record unchanged).
"""
from __future__ import annotations

import json
import os

KEY = "exowatt:arm_self_collision"
DYN_KEY = "exowatt:dyn_reflex"
HULL_NAME = "selfcol_hull"


def gate(stage) -> bool:
    """True for a dynamics cell (or an explicit request); False for every other stage."""
    if os.environ.get("LAB_ARM_SELFCOL", "") == "1":
        return True
    data = dict(stage.GetRootLayer().customLayerData)
    v = data.get(KEY)
    if v is not None:
        return bool(json.loads(v) if isinstance(v, str) else v)
    return bool(data.get(DYN_KEY))


def _arm_roots(stage):
    from pxr import Usd, UsdPhysics

    out = []
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI) and "_arm" in str(p.GetPath()):
            out.append(p)
    return out


def _arm_prim(root):
    """The arm's own Xform: the root's ancestor named *_arm* (the root sits on a joint in its ``joints`` scope, or on
    the arm Xform itself)."""
    p = root
    while p and p.GetPath().pathString != "/":
        if "_arm" in p.GetName():
            return p
        p = p.GetParent()
    return root


def _own_prims(body):
    """The prims that belong to this rigid body: its subtree WITHOUT the subtrees of nested rigid bodies (the lab arm
    nests every link under its parent: link6's subtree holds the hand and fingers and their colliders)."""
    from pxr import Usd, UsdPhysics

    it = iter(Usd.PrimRange(body))
    for q in it:
        if q != body and q.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if q != body:
            yield q


def _has_collider(prim) -> bool:
    """A collider of this body itself (not of a nested child body)."""
    from pxr import UsdPhysics

    return any(q.HasAPI(UsdPhysics.CollisionAPI) for q in _own_prims(prim))


def apply(stage) -> dict:
    """Turn arm self-collision on (see module doc). Returns the record."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    rec = {"roots": [], "link6_hulls": [], "link6_skipped": [], "filtered_pairs": [], "instance_proxies": []}
    for root in _arm_roots(stage):
        if root.IsInstanceProxy():
            rec["instance_proxies"].append(str(root.GetPath()))
            continue
        api = PhysxSchema.PhysxArticulationAPI.Apply(root)
        a = api.GetEnabledSelfCollisionsAttr() or api.CreateEnabledSelfCollisionsAttr()
        a.Set(True)
        rec["roots"].append(str(root.GetPath()))
        arm = _arm_prim(root)
        bodies = [q for q in Usd.PrimRange(arm) if q.HasAPI(UsdPhysics.RigidBodyAPI)]
        for b in bodies:
            name = b.GetName()
            if name.endswith("link6") and not _has_collider(b):
                vis = [c for c in b.GetChildren() if c.IsA(UsdGeom.Mesh)]
                nested = [c for c in _own_prims(b) if c.IsA(UsdGeom.Mesh) and c.GetParent() != b
                          and (c.GetAttribute("points").Get() is not None)] if not vis else []
                refs = []
                for c in vis:
                    for spec in c.GetPrimStack():
                        refs += list(spec.referenceList.prependedItems) + list(spec.referenceList.explicitItems)
                if not vis and not nested:
                    rec["link6_skipped"].append(str(b.GetPath()))
                    continue
                hull = UsdGeom.Mesh.Define(stage, b.GetPath().AppendChild(HULL_NAME))
                hp = hull.GetPrim()
                if nested:   # the lab arm: the drawn flange mesh sits under an Xform of link6 -> points baked into
                    import numpy as np   # link6's frame (the mesh's transform relative to the body), one hull of all
                    from pxr import Gf, Vt

                    cache = UsdGeom.XformCache()
                    pts = []
                    for c in nested:
                        M, _ = cache.ComputeRelativeTransform(c, b)
                        P = np.asarray(c.GetAttribute("points").Get(), float)
                        Mn = np.array(M, float)   # row-vector convention: p' = [p 1] M
                        pts.append(P @ Mn[:3, :3] + Mn[3, :3])
                    P = np.concatenate(pts)
                    hull.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, x)) for x in P]))
                    src = UsdGeom.Mesh(nested[0])   # faces: only for the record; the cooker hulls the points
                    if len(nested) == 1:
                        hull.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
                        hull.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
                    rec.setdefault("link6_hull_src", []).append([str(c.GetPath()) for c in nested])
                elif refs:   # the drawn mesh's asset (Orb: a reference to /OrbAssets/<mesh>)
                    hp.GetReferences().AddReference(refs[0])   # an empty asset path = an internal reference
                else:      # an inline mesh: copy its points / faces
                    src = UsdGeom.Mesh(vis[0])
                    for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                        hp.CreateAttribute(attr, src.GetPrim().GetAttribute(attr).GetTypeName()).Set(
                            src.GetPrim().GetAttribute(attr).Get())
                    xf = UsdGeom.Xformable(vis[0]).GetLocalTransformation()
                    UsdGeom.Xformable(hp).AddTransformOp().Set(xf)
                UsdGeom.Imageable(hp).CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(hp)
                UsdPhysics.MeshCollisionAPI.Apply(hp).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
                rec["link6_hulls"].append(str(hp.GetPath()))
        lf = [b for b in bodies if b.GetName().endswith("left_finger")]
        rf = [b for b in bodies if b.GetName().endswith("right_finger")]
        for a_, b_ in zip(lf, rf):
            fp = UsdPhysics.FilteredPairsAPI.Apply(a_)
            fp.CreateFilteredPairsRel().AddTarget(b_.GetPath())
            rec["filtered_pairs"].append([str(a_.GetPath()), str(b_.GetPath())])
    return rec
