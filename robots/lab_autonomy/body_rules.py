"""The stage's body rule (lineage-12 world, jane-hegemon L12 boundary; diag/maxangvel-audit.md): no solver spin clip.

PhysX clips every rigid body's and articulation link's angular speed at ``physxRigidBody:maxAngularVelocity``,
5729.58 deg/s = 100 rad/s when the body does not author it. That is a solver velocity clamp, i.e. a limit, and has no
place in a model: an 8 g key under an applied moment read flat at I x 100 rad/s x rate (the "flat lug" finding); a
part flicked by a finger cannot spin faster than 100 rad/s. Measured in our Isaac (GPU, 480 and 240 Hz;
scratch/jh-l12-boundary-lab/stage/wprobe.py): a free body and an articulation link both stop at 100 rad/s (+ one
step's increment on the link) when unset; the attribute authored WITHOUT PhysxRigidBodyAPI applied is IGNORED (still
100); PhysxRigidBodyAPI applied with the value removes the clip, and before 100 rad/s all four authorings give the same
spin-up to 3 decimals (applying the API changes nothing else there).

The lab stage states the rule once, on its PhysicsScene: ``exowatt:bodyMaxAngularVelocity`` (deg/s; 1e8 on the
lineage-12 stage). The task kit copies that prim into every episode stage. The lab server (robots/tools/serve_lab.py)
calls :func:`apply` on the opened stage BEFORE PLAY: every prim with UsdPhysics.RigidBodyAPI (free bodies, kinematic
ones, articulation links: the arms' links, the kit's task bodies, the lab's props) gets PhysxRigidBodyAPI and the rule's
value, unless it already has the API with a value at least as high (kept as authored). A stage without the key: nothing
is touched (240 Hz / lineage-11 records unchanged). Nothing here limits anything; it removes a clip.
"""
from __future__ import annotations

KEY = "exowatt:bodyMaxAngularVelocity"
ATTR = "physxRigidBody:maxAngularVelocity"


def scene_rule(scene_prim) -> float | None:
    """The rule's value (deg/s) the PhysicsScene authors, else None."""
    if scene_prim is None:
        return None
    a = scene_prim.GetAttribute(KEY)
    if not a or not a.HasAuthoredValue():
        return None
    v = a.Get()
    return float(v) if v is not None else None


def apply(stage, w_deg_s: float) -> dict:
    """Author ``w_deg_s`` as every rigid body's maxAngularVelocity (PhysxRigidBodyAPI applied where missing); a body
    that already has the API and a value >= w_deg_s keeps it. Returns the record (counts; bodies inside instance
    proxies cannot be edited and are listed, never silently skipped)."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    w = float(w_deg_s)
    rec = {"deg_s": w, "bodies": 0, "set": 0, "api_applied": 0, "kept_higher": 0, "attr_without_api": 0,
           "instance_proxies": []}
    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    for p in Usd.PrimRange.Stage(stage, pred):
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        rec["bodies"] += 1
        if p.IsInstanceProxy():
            rec["instance_proxies"].append(str(p.GetPath()))
            continue
        has_api = p.HasAPI(PhysxSchema.PhysxRigidBodyAPI)
        a = p.GetAttribute(ATTR)
        cur = a.Get() if (a and a.HasAuthoredValue()) else None
        if cur is not None and not has_api:
            rec["attr_without_api"] += 1   # authored but ignored by PhysX without the API (measured): set below
        if has_api and cur is not None and float(cur) >= w:
            rec["kept_higher"] += 1
            continue
        if not has_api:
            PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            rec["api_applied"] += 1
        PhysxSchema.PhysxRigidBodyAPI(p).CreateMaxAngularVelocityAttr().Set(w)
        rec["set"] += 1
    return rec
