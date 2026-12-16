#!/usr/bin/env python3
"""Generate scenes/stage/physical_ai_lab_stage.usda: THE composed stage of the Physical AI R&D Lab.

    uv run python scenes/stage/tools/build_stage.py

Stable contract for later phases (robots, interaction, showcase renders) - paths never change:
  /World                      defaultPrim; Z up, metres, kg; WORLD FRAME = LAB FRAME (identity, no offsets)
    PhysicsScene              PhysX, TGS solver, GPU dynamics + GPU broadphase, 480 Hz, CCD, gravity -Z 9.81,
                              position iterations 64 scene-wide (min = max clamp; velocity counts as authored),
                              GPU aggregate-pair capacities 65536 / 65536, exowatt:bodyMaxAngularVelocity 1e8 deg/s
                              (the lab server authors it on every rigid body and articulation link: no spin clip)
    Lab       -> @../lab/physical_ai_lab.usda@  (variantSets room = clean, lighting = lab|showcase)
                 Lab/Equipment/<id> (variantSet model = asset|placeholder), Lab/Anchors/<name>
    Robots                    empty Scope: robot threads add their robots here (see docs/README.md "Add a robot")
    Cameras                   hero_*, overview_*, eye_*, top_ortho
No joint, velocity or effort limits, clamps or workspace bounds anywhere (HARD RULE).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "physical_ai_lab_stage.usda"
REPO = HERE.parents[2]
SHELL = json.loads((REPO / "scenes/lab/data/shell.json").read_text())
CAMS = json.loads((HERE / "cameras.json").read_text())
# Lineage-12 world (jane-hegemon L12 lab-rate change; diag/l12-convergence-audit.md option B): 480 Hz = 2 PhysX steps
# per 1/240 s server tick (robots/tools/serve_lab.py steps-per-tick tick); 240 Hz (1 step, the stock path) stays
# reachable by authoring it on a stage. Position iterations scene-wide: every body's and articulation's own solver
# position count is clamped to [min, max] = [64, 64], so a position count a task or asset authors is ignored (per-task
# counts retired). Velocity iterations are NOT clamped: as today (the arms author 1; a body that authors more, e.g. 4,
# keeps it, and the GPU solver runs the scene at the largest). Solver accuracy only: nothing here limits any motion.
HZ = 480
POS_ITERS = 64
# Lineage-12 boundary (jane-hegemon L12 list, diag/maxangvel-audit.md): PhysX clips every rigid body's and articulation
# link's spin at physxRigidBody:maxAngularVelocity, 5729.58 deg/s (100 rad/s) when unset. That is a solver velocity clamp,
# i.e. a limit, and has no place in a model (an 8 g key under an applied moment flattened at I x 100 rad/s x rate). The
# stage states the rule once on its PhysicsScene, `exowatt:bodyMaxAngularVelocity` (deg/s), and the lab server
# (robots/tools/serve_lab.py) authors it on every rigid body and articulation link of the opened stage before play,
# keeping any higher authored value. The task kit copies this PhysicsScene prim into every episode stage, so lab props,
# robot links and the kit's task bodies all get it. 1e8 deg/s (1.7e6 rad/s) is never reached by anything physical.
BODY_MAX_ANG_VEL = 1.0e8
# GPU broadphase aggregate-pair buffers (L12 list; diag/l11-g2-capacity-check.md): PhysX's defaults are 1024 / 1024
# (unauthored). Measured peaks in the lanes' largest scenes: P4a (1515 colliders, 357 dynamic bodies) 50 total / 8
# found-lost aggregate pairs; kit tasks 15-25 (240 Hz, 10 Hz samples). A SET scene overflowed the 1024 default (an overflow
# means MISSED contacts: an apparatus fault). Sized at 65536 each: >1000x the lanes' measured peak and 64x the 1024 default
# a SET scene overflowed; GPU memory per server unchanged within the measurement (jane-hegemon l12-world/boundary-lab.md).
AGG_PAIRS_CAPACITY = 1 << 16
# Exposure for the lab as lit (single 22.5 klm high-bay, ~300 lx on the benches): EV100 = 6.9, i.e. Kit's default
# physical camera (f/5, 1/50 s) at ISO 1250 - what a real camera needs in this room. Histogram auto-exposure OFF.
# Calibrated with tools/isaac/render_still.py --hdr on Isaac 6.1 RTX (median HDR luminance 0.014 at ISO 100 -> 0.18).
# White balance for the 5000 K high-bay (a camera set to 5000 K renders the white walls white): tonemap whitepoint.
EXPOSURE = {"rtx:post:histogram:enabled": False, "rtx:post:tonemap:filmIso": 1250.0,
            "rtx:post:tonemap:cameraShutter": 50.0, "rtx:post:tonemap:fNumber": 5.0, "rtx:post:tonemap:op": 6,
            "rtx:post:tonemap:whitepoint": Gf.Vec3f(1.0, 0.82, 0.63)}

if OUT.exists():
    OUT.unlink()
st = Usd.Stage.CreateNew(str(OUT))
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
st.SetStartTimeCode(0)
st.SetEndTimeCode(1_000_000)
st.SetTimeCodesPerSecond(60)
st.GetRootLayer().customLayerData = {"renderSettings": EXPOSURE,
                                    "exowatt:exposure": {"ev100": 6.9, "film_iso": 1250.0, "f_number": 5.0,
                                                         "shutter_1_over_s": 50.0, "auto_exposure": False,
                                                         "white_balance_k": 5000.0,
                                                         "tonemap_whitepoint": Gf.Vec3f(1.0, 0.82, 0.63)}}
st.GetRootLayer().documentation = ("Physical AI R&D Lab - composed stage (world frame = lab frame). "
                                   "Generated by scenes/stage/tools/build_stage.py - do not hand-edit.")
world = UsdGeom.Xform.Define(st, "/World")
st.SetDefaultPrim(world.GetPrim())
Usd.ModelAPI(world.GetPrim()).SetKind(Kind.Tokens.assembly)
world.GetPrim().SetCustomDataByKey("contract", {
    "world_frame": "lab frame: Z up, metres, floor z=0 (orb/physical-ai-rd-lab capture frame)",
    "lab_prim": "/World/Lab", "equipment": "/World/Lab/Equipment/<id>", "anchors": "/World/Lab/Anchors/<name>",
    "robots": "/World/Robots/<name>", "physics_scene": "/World/PhysicsScene", "physics_hz": HZ,
    "position_iterations": POS_ITERS, "body_max_angular_velocity_deg_s": BODY_MAX_ANG_VEL,
    "no_limits": "no joint/velocity/effort limits, clamps or workspace bounds anywhere"})

# ---------------------------------------------------------------- physics scene
ps = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
ps.CreateGravityMagnitudeAttr(9.81)
p = ps.GetPrim()
for name, typ, val in (("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool, True),
                       ("physxScene:broadphaseType", Sdf.ValueTypeNames.Token, "GPU"),
                       ("physxScene:solverType", Sdf.ValueTypeNames.Token, "TGS"),
                       ("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt, HZ),
                       ("physxScene:enableCCD", Sdf.ValueTypeNames.Bool, True),
                       # OFF: PhysX stabilization damps/tempers gravity on slow bodies (a non-physical solver aid);
                       # counterbalanced parts (furnace_carbolite door ~6 N net heavy, tube-furnace lid on gas struts)
                       # then float up unassisted (door to its 0.36 m stop in 0.5 s; found by lab-equip/lab-robots)
                       ("physxScene:enableStabilization", Sdf.ValueTypeNames.Bool, False),
                       ("physxScene:collisionSystem", Sdf.ValueTypeNames.Token, "PCM"),
                       ("physxScene:frictionType", Sdf.ValueTypeNames.Token, "patch"),
                       ("physxScene:gpuMaxRigidContactCount", Sdf.ValueTypeNames.UInt, 1 << 20),
                       ("physxScene:gpuMaxRigidPatchCount", Sdf.ValueTypeNames.UInt, 1 << 18),
                       # GPU TGS per-body constraint partitions (default 8) overflow on bodies carrying many contacts
                       # (piles of densetone balls in a carton/boat blew up); 32 removes that failure class (lab-equip)
                       ("physxScene:gpuMaxNumPartitions", Sdf.ValueTypeNames.UInt, 32),
                       # scene-wide position iterations (the lanes' GPU solver runs the largest count of any awake
                       # body anyway, so per-body counts were never local): min = max clamps every body's own count
                       ("physxScene:minPositionIterationCount", Sdf.ValueTypeNames.UInt, POS_ITERS),
                       ("physxScene:maxPositionIterationCount", Sdf.ValueTypeNames.UInt, POS_ITERS),
                       # GPU aggregate-pair buffers sized for the scenes (see AGG_PAIRS_CAPACITY): never overflow
                       ("physxScene:gpuTotalAggregatePairsCapacity", Sdf.ValueTypeNames.UInt, AGG_PAIRS_CAPACITY),
                       ("physxScene:gpuFoundLostAggregatePairsCapacity", Sdf.ValueTypeNames.UInt, AGG_PAIRS_CAPACITY),
                       # the body rule (see BODY_MAX_ANG_VEL): applied by the lab server to every body before play
                       ("exowatt:bodyMaxAngularVelocity", Sdf.ValueTypeNames.Float, BODY_MAX_ANG_VEL)):
    p.CreateAttribute(name, typ).Set(val)
p.AddAppliedSchema("PhysxSceneAPI")

# ---------------------------------------------------------------- the lab (identity placement)
lab = UsdGeom.Xform.Define(st, "/World/Lab")
lab.GetPrim().GetReferences().AddReference("../lab/physical_ai_lab.usda")
lab.GetPrim().SetCustomDataByKey("placement", {"world_from_lab": "identity"})

robots = UsdGeom.Scope.Define(st, "/World/Robots")
robots.GetPrim().SetCustomDataByKey("doc", "Robots go here as /World/Robots/<name>; mount frames: "
                                           "/World/Lab/Anchors/robot_bay_* (see docs/README.md)")

# ---------------------------------------------------------------- cameras
UsdGeom.Scope.Define(st, "/World/Cameras")


def look_at_cam(name, eye, target, focal=18.0, ortho=None):
    cam = UsdGeom.Camera.Define(st, f"/World/Cameras/{name}")
    eye, target = Gf.Vec3d(*eye), Gf.Vec3d(*target)
    fwd = (target - eye).GetNormalized()
    up = Gf.Vec3d(0, 0, 1)
    if abs(Gf.Dot(fwd, up)) > 0.999:
        up = Gf.Vec3d(0, 1, 0)
    right = Gf.Cross(fwd, up).GetNormalized()
    u = Gf.Cross(right, fwd)
    m = Gf.Matrix4d(right[0], right[1], right[2], 0, u[0], u[1], u[2], 0, -fwd[0], -fwd[1], -fwd[2], 0,
                    eye[0], eye[1], eye[2], 1)
    cam.AddTransformOp().Set(m)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 200.0))
    if ortho:
        # plan view: the near plane sits at z 3.45, below the deck, girder, ducts, HVAC and the partition tops, so the
        # room is seen from above in section; the lights above still light it (clipping only affects camera rays)
        cam.CreateClippingRangeAttr(Gf.Vec2f(float(eye[2] - 3.45), float(eye[2] + 1.0)))
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        w, h = ortho                            # metres covered; USD aperture is in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(w * 10.0)
        cam.CreateVerticalApertureAttr(h * 10.0)
    else:
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
    for an, v in (("exposure:iso", 1250.0), ("exposure:time", 0.02), ("exposure:fStop", 5.0)):
        cam.GetPrim().CreateAttribute(an, Sdf.ValueTypeNames.Float).Set(v)
    cam.GetPrim().SetCustomDataByKey("look_at", {"eye": Gf.Vec3d(eye), "target": Gf.Vec3d(target)})
    return cam


for c in CAMS["cameras"]:
    look_at_cam(c["name"], c["eye"], c["target"], c.get("focal_mm", 18.0), c.get("ortho"))

st.GetRootLayer().Save()
print(f"wrote {OUT}: {len(CAMS['cameras'])} cameras, physics {HZ} Hz TGS GPU")
