"""Build robots/stages/lab_furnace_bench.usda: the OpenYAM cell working at the Carbolite furnace bench of the
Physical AI R&D Lab (lab-world's composed stage + the cell + the densetone task fixtures).

    .venv/bin/python robots/tools/build_lab_stage.py

Composition (the lab is NOT copied; it is sublayered, so lab-world's and lab-equip's updates flow in):

    subLayer  ../../scenes/stage/physical_ai_lab_stage.usda     /World (lab frame), PhysicsScene, /World/Lab/...
    over /World/PhysicsScene                                     the lab stage's position count, LAB_STAGE_POS_ITERS
                                                                 (min = max; see below): the only scene opinion here
    /World/Bench            -> ../openyam_cell.usda              the cell, at CELL_POSE (the openyam_bench SDK and
                                                                 its Isaac backend address the rig at /World/Bench)
    /World/Props/sample_dish, furnace_tray                       ball fixtures on the bench's staging area
    /World/Props/densetone  -> assets/equipment/densetone        the Denstone 57 ball (d25), in the dish

Placement (see docs/robots.md "Where the cell stands"): the cell stands at the front of bench_mobile_3 (the
furnace bench on the west wall), facing west (yaw 180 deg), on the free floor in front of the bench's staging area
(south of the furnace). The lift base's front edge clears the bench top overhang by 2 cm; the arm bases sit 4 cm in
front of the bench edge and 2 cm above its top (lift at max, 0.842 m). The scanned white ceramic tray
(white_ceramic_tray_small, an alumina setter tray) is the furnace tray: its placeholder is replaced by the tray
fixture at the same pose. lab-equip's sample_dish / furnace_tray assets replace the stand-in fixtures when they land
(FIXTURES below), with no other change.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_standin import dish, material, phys_material, tray  # noqa: E402

ROBOTS = Path(__file__).resolve().parents[1]
REPO = ROBOTS.parent
OUT = ROBOTS / "stages" / "lab_furnace_bench.usda"
LAB_STAGE = "../../scenes/stage/physical_ai_lab_stage.usda"
BENCH_TOP_Z = 0.865  # bench_mobile_3 top (lab-world placeholder top face; inventory 0.86)
CELL_POSE = {"xy": [-2.00, 0.24], "yaw_deg": 180.0, "lift_height": "max"}
FIXTURES = {
    # lab-equip assets at their placement.json poses (stage = lab frame). They are re-homed under /World/Props (lab-world's
    # copies in /World/Lab/Equipment are deactivated in this layer) so the openyam_bench server resets them every trial.
    "sample_dish": {"xy": [-2.44, 0.13], "asset": "assets/equipment/sample_dish/sample_dish.usda"},
    "alumina_boat_crucible": {"xy": [-2.285, -0.041], "asset": "assets/equipment/alumina_boat_crucible/alumina_boat_crucible.usda",
                              "variants": {"cover": "off"}},  # the scan shows the boat open, no cover
}
HIDE = ["/World/Lab/Equipment/furnace_tray", "/World/Lab/Equipment/white_ceramic_tray_small"]  # superseded by the crucible
# The lab stage's solver position count (lineage 12; jane-hegemon l12-world/p4arate.md, p4fix.md). The composed lab stage
# (scenes/stage/tools/build_stage.py) clamps every body to 64 scene-wide (min = max), and the task kit copies THAT
# PhysicsScene into every kit episode stage, which keeps 64. The lab stages built here carry the whole lab, including the
# three caster benches bench_mobile_1/2/3, whose assets author 128 position iterations on all 16 bodies each
# (assets/equipment/bench_mobile_*/bench_mobile_*.usda). Clamped to 64 at 480 Hz the furnace bench (16 bodies, 165 kg
# furnace on top) does not converge: it vibrates ~10 mm/s rms, its island never sleeps, and every item resting on it
# walks ~1.5 mm/s (P4a dish / boat 20.9 / 19.4 mm in one episode). At 128 it is still within 0.73 s and its island
# sleeps; 255 agrees with 128 within 0.12 mm (converged), 96 still vibrates. So the lab stages run the count the bench
# assets author: min = max = 128 on their PhysicsScene, an `over` in this (root) layer, stronger than the sublayered
# lab stage's 64. Solver accuracy only: nothing here limits any motion (no clamp, damping or friction is changed).
# Only the FURNACE-BENCH stages (P4a lab_boat_fill, P4b / P4c / P5 lab_furnace_*: work on bench_mobile_3) carry it. At
# 128 the east bench (bench_mobile_2, the balance's bench: P2 / P7 lab_balance_*) does not sleep and its items creep
# 1-4 mm/s with no robot (bench_scale_ne 3.9 mm in 10 s; at 64 it sleeps and holds within 0.05 mm), a GPU TGS artifact
# of awake bench islands (jane-hegemon l12-world/p4fix.md section 2): the balance, carton and thermal stages keep the
# composed lab stage's 64 / 64 as before.
LAB_STAGE_POS_ITERS = 128


def counted(name: str) -> bool:
    """True for a lab stage file that carries LAB_STAGE_POS_ITERS (the furnace-bench stages), by file name."""
    return name == "lab_boat_fill.usda" or (name.startswith("lab_furnace_") and name.endswith(".usda"))


def lab_stage_count(layer: Sdf.Layer) -> None:
    """Author the lab stage's position count (LAB_STAGE_POS_ITERS, min = max) as an `over "PhysicsScene"` under
    /World in `layer` (a lab stage's root layer). Idempotent. Nothing else in the layer changes."""
    spec = Sdf.CreatePrimInLayer(layer, "/World/PhysicsScene")   # an `over` (the PhysicsScene is the lab stage's)
    for name in ("physxScene:maxPositionIterationCount", "physxScene:minPositionIterationCount"):
        a = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.UInt, Sdf.VariabilityVarying,
                                                            declaresCustom=True)
        a.default = LAB_STAGE_POS_ITERS

# Scenarios. "transfer": the cell at the bench's staging area, ball in the dish (demo 1). "furnace": the cell rolled to
# the front of the Carbolite CWF (robots/tools/furnace_reach.py), the boat with the densetone in it set on the free
# bench spot south of the furnace (the steel fittings and cable bundle from the scan fill the rest), as a person
# would after the transfer.
SCENARIOS = {
    "transfer": {"out": "lab_furnace_bench.usda", "cell": CELL_POSE, "overrides": {}, "ball_in": "sample_dish"},
    # phase 2 of the furnace run: the cart re-positioned for the instrument switch; the boat where phase 1 left it
    # (--boat-xy), the door shut
    "furnace_switch": {"out": "lab_furnace_switch.usda", "cell": {"xy": [-1.78, 1.00], "yaw_deg": 180.0, "lift_height": "max"},
                       "overrides": {"alumina_boat_crucible": {"x": -2.27, "y": 1.0, "z": 1.225, "yaw_deg": 0.0}},
                       "ball_in": "alumina_boat_crucible", "start_q": [0.0, 0.3, 1.0, 0.3, 0.0, 0.0], "rocker_on": False},
    "furnace": {"out": "lab_furnace_load.usda", "cell": {"xy": [-1.78, 1.00], "yaw_deg": 180.0, "lift_height": "max"},
                # y 0.368: between the scan's gray_disc_with_rod (a free rigid body, y <= 0.303) and the steel fittings
                # (y >= 0.429), 5 mm clear of each
                "overrides": {"alumina_boat_crucible": {"x": -2.24, "y": 0.368, "z": BENCH_TOP_Z, "yaw_deg": 0.0}},
                "ball_in": "alumina_boat_crucible",
                # arms tucked (the cell was rolled up like this): at Anvil's home the grippers would be inside the
                # furnace's front. Serve with LAB_START_Q=0,0.3,1.0,0.3,0,0 so the controllers hold it.
                "start_q": [0.0, 0.3, 1.0, 0.3, 0.0, 0.0],
                # the CWF's instrument switch left ON (the lab leaves the 301 powered between runs): its over-centre
                # snap spring aims at the ON side (stop -0.4344 rad - 1 rad, behavior_furnace_carbolite.py), so the
                # paddle settles ON at the start. The rocker sits at the edge of the folded arm's workspace from
                # this cell pose; the robot starts the heat with the 301's setpoint keys.
                "rocker_on": False},
}

# Station scenarios of the materials-testing loop live one file per station in robots/tools/scenarios/*.py (each
# defines SCENARIOS = {name: {...}}), so the station owners never edit this file. Extra keys a scenario may use:
#   "props":  {name: {"asset": "assets/equipment/<a>/<a>.usda", "pose": {"x","y","z","yaw_deg"}, "variants": {...}}}
#             extra free props under /World/Props (lab-world's copy, if any, is deactivated; the server resets them)
#   "ball":   {"x","y","z"} explicit densetone centre (instead of "ball_in": <fixture>), or "ball_in": None (no ball)
#   "ball_variants": {"size": "d25", "shape": "sphere"}
#   "balls":  {name: {"pose": {...}, "variants": {...}}} more densetone instances (e.g. two TPS hemispheres)
#   "start_q": arm start pose (serve with LAB_START_Q=... too)
#   "joint_state": {"/World/Lab/Equipment/<eq>/joints/<j>": ["linear"|"angular", value]} equipment start state
def _load_station_scenarios() -> None:
    import runpy

    d = Path(__file__).resolve().parent / "scenarios"
    for f in sorted(d.glob("*.py")) if d.is_dir() else []:
        if not f.name.startswith("_"):
            SCENARIOS.update(runpy.run_path(str(f)).get("SCENARIOS", {}))


_load_station_scenarios()


def _xform(prim, pose):
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(pose["x"], pose["y"], pose["z"]))
    x.AddRotateZOp().Set(float(pose.get("yaw_deg", 0.0)))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="transfer")
    ap.add_argument("--cell-xy", help="override the cell's lab xy (reach studies), e.g. -1.90,1.05")
    ap.add_argument("--out", help="override the output file name (in robots/stages)")
    ap.add_argument("--boat-xy", help="furnace_switch: the boat's lab xy (where phase 1 left it)")
    ap.add_argument("--count-only", action="store_true",
                    help="author only the lab stage's position count (lab_stage_count) in every furnace-bench robots/stages/*.usda "
                         "(counted()) that sublayers the composed lab stage, in place (no rebuild: every other line of each file unchanged)")
    args = ap.parse_args()
    if args.count_only:
        for f in sorted((ROBOTS / "stages").glob("*.usda")):
            lay = Sdf.Layer.FindOrOpen(str(f))
            if LAB_STAGE in list(lay.subLayerPaths) and counted(f.name):
                lab_stage_count(lay)
                lay.Save()
                print(f"count {LAB_STAGE_POS_ITERS}: {f.relative_to(REPO)}")
        return
    sc = dict(SCENARIOS[args.scenario])
    sc.setdefault("overrides", {})
    if args.cell_xy:
        sc["cell"] = {**sc["cell"], "xy": [float(v) for v in args.cell_xy.split(",")]}
    if args.out:
        sc["out"] = args.out
    if args.boat_xy:
        bx_, by_ = (float(v) for v in args.boat_xy.split(","))
        sc["overrides"] = {**sc["overrides"], "alumina_boat_crucible": {**sc["overrides"]["alumina_boat_crucible"], "x": bx_, "y": by_}}
    global OUT, CELL_POSE
    OUT, CELL_POSE = ROBOTS / "stages" / sc["out"], sc["cell"]
    if OUT.exists():
        OUT.unlink()
    st = Usd.Stage.CreateNew(str(OUT))
    st.GetRootLayer().subLayerPaths.append(LAB_STAGE)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    st.SetDefaultPrim(st.OverridePrim("/World"))
    st.GetRootLayer().documentation = ("OpenYAM cell at the Carbolite furnace bench (bench_mobile_3) of the Physical AI R&D Lab; "
                                       "generated by robots/tools/build_lab_stage.py - do not hand-edit.")

    bench = st.DefinePrim("/World/Bench", "Xform")
    bench.GetReferences().AddReference("../openyam_cell.usda")
    bench.GetVariantSets().GetVariantSet("lift_height").SetVariantSelection(CELL_POSE["lift_height"])
    xf = UsdGeom.Xformable(bench)
    xf.AddTranslateOp().Set(Gf.Vec3d(CELL_POSE["xy"][0], CELL_POSE["xy"][1], 0.0))
    xf.AddRotateZOp().Set(CELL_POSE["yaw_deg"])
    bench.SetCustomDataByKey("placement", {"lab_xy_m": Gf.Vec2d(*CELL_POSE["xy"]), "yaw_deg": CELL_POSE["yaw_deg"],
                                           "why": "front of bench_mobile_3 (furnace bench), staging area within both arms' reach; see docs/robots.md"})

    if sc.get("start_q"):
        for side, tag in (("left", "l"), ("right", "r")):
            for k, qv in enumerate(sc["start_q"], start=1):
                j = st.OverridePrim(f"/World/Bench/{side}_arm/Physics/follower_{tag}_joint{k}")
                for a in ("state:angular:physics:position", "drive:angular:physics:targetPosition"):
                    j.CreateAttribute(a, Sdf.ValueTypeNames.Float).Set(float(math.degrees(qv)))

    for path, xyz in sc.get("xform_translate", {}).items():
        # a body's start pose (e.g. the furnace door left open: it has no articulation root, so a joint state is
        # ignored and the door BODY pose is what places it; furnace README)
        st.OverridePrim(path).CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*xyz))

    for jp, (kind, val) in sc.get("joint_state", {}).items():
        # initial joint state of lab equipment (scenario hand-over between phases, e.g. the furnace door left open)
        j = st.OverridePrim(jp)
        j.AddAppliedSchema(f"PhysicsJointStateAPI:{kind}")
        j.CreateAttribute(f"state:{kind}:physics:position", Sdf.ValueTypeNames.Float).Set(float(val))
        j.CreateAttribute(f"state:{kind}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)

    if sc.get("rocker_on"):
        st.OverridePrim("/World/Lab/Equipment/furnace_carbolite/joints/rocker_pivot").CreateAttribute(
            "drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(float(math.degrees(-0.4344 - 1.0)))

    looks = "/World/RobotTaskLooks"
    alumina = material(st, f"{looks}/alumina", (0.93, 0.92, 0.88), 0.55)
    ph_alumina = phys_material(st, f"{looks}/alumina_phys", 0.5, 0.45)
    UsdGeom.Xform.Define(st, "/World/Props")
    lab_only = Usd.Stage.Open(str((OUT.parent / LAB_STAGE).resolve()))
    for name, f in FIXTURES.items():
        # under /World/Props: the openyam_bench server registers them as props, so each trial's sim.reset puts them
        # back (they are free rigid bodies a stray contact could shove); the planner keeps them in its lab map
        path = f"/World/Props/{name}"
        real = REPO / f["asset"]
        placement = real.parent / "placement.json"
        if lab_only.GetPrimAtPath(f"/World/Lab/Equipment/{name}").IsValid():
            st.OverridePrim(f"/World/Lab/Equipment/{name}").SetActive(False)
        if real.exists():
            pose = json.loads(placement.read_text())["pose"] if placement.exists() else {"x": f["xy"][0], "y": f["xy"][1], "z": BENCH_TOP_Z, "yaw_deg": 0.0}
            pose = sc["overrides"].get(name, pose)
            p = st.DefinePrim(path, "Xform")
            p.GetReferences().AddReference(f"../../{f['asset']}")
            for vs, sel in f.get("variants", {}).items():
                p.GetVariantSets().GetVariantSet(vs).SetVariantSelection(sel)
            x = UsdGeom.Xformable(p)
            x.AddTranslateOp().Set(Gf.Vec3d(pose["x"], pose["y"], pose["z"]))
            x.AddRotateZOp().Set(float(pose.get("yaw_deg", 0.0)))
            f["pose"] = pose
        elif name == "sample_dish":
            dish(st, path, (f["xy"][0], f["xy"][1], BENCH_TOP_Z), alumina, ph_alumina, radius=0.072, wall_h=0.013,
                 base_h=0.002, n=32)
        else:
            tray(st, path, (f["xy"][0], f["xy"][1], BENCH_TOP_Z), alumina, ph_alumina)
        st.GetPrimAtPath(path).SetCustomDataByKey("task", {"standin": not real.exists(), "asset": f["asset"]})
    for h in HIDE:
        if lab_only.GetPrimAtPath(h).IsValid():
            st.OverridePrim(h).SetActive(False)

    for name, pr in sc.get("props", {}).items():
        if lab_only.GetPrimAtPath(f"/World/Lab/Equipment/{name}").IsValid():
            st.OverridePrim(f"/World/Lab/Equipment/{name}").SetActive(False)
        p = st.DefinePrim(f"/World/Props/{name}", "Xform")
        p.GetReferences().AddReference(f"../../{pr['asset']}")
        for vs, sel in pr.get("variants", {}).items():
            p.GetVariantSets().GetVariantSet(vs).SetVariantSelection(sel)
        _xform(p, pr["pose"])
        p.SetCustomDataByKey("task", {"standin": False, "asset": pr["asset"]})

    def densetone(name, centre, variants):
        dt = st.DefinePrim(f"/World/Props/{name}", "Xform")
        dt.GetReferences().AddReference("../../assets/equipment/densetone/densetone.usda")
        for vs, sel in (variants or {}).items():
            dt.GetVariantSets().GetVariantSet(vs).SetVariantSelection(sel)
        x = UsdGeom.Xformable(dt)
        x.AddTranslateOp().Set(Gf.Vec3d(*centre))
        x.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))

    if sc.get("ball"):
        b = sc["ball"]
        densetone("densetone", (b["x"], b["y"], b["z"]), sc.get("ball_variants"))
    elif sc.get("ball_in"):
        holder = FIXTURES[sc["ball_in"]]
        d = sc["overrides"].get(sc["ball_in"]) or holder.get("pose", {"x": holder["xy"][0], "y": holder["xy"][1], "z": BENCH_TOP_Z})
        floor = 0.004 if sc["ball_in"] == "alumina_boat_crucible" else 0.002  # boat floor 4 mm (estimate), dish 2 mm
        densetone("densetone", (d["x"], d["y"], d.get("z", BENCH_TOP_Z) + floor + 0.0145), sc.get("ball_variants"))
    for name, bb in sc.get("balls", {}).items():
        densetone(name, (bb["pose"]["x"], bb["pose"]["y"], bb["pose"]["z"]), bb.get("variants"))

    # Lighting and exposure are lab-world's (the high-bay light, vestibule/corridor lights in the lab layer; the
    # physical-camera exposure lives in the stage layer's customLayerData). A sublayer's customLayerData is not
    # applied by Kit, so the root (this) layer carries a copy of lab-world's renderSettings/exposure.
    lab_layer = Sdf.Layer.FindOrOpen(str((OUT.parent / LAB_STAGE).resolve()))
    cld = dict(st.GetRootLayer().customLayerData)
    for k in ("renderSettings", "exowatt:exposure"):
        if lab_layer is not None and k in lab_layer.customLayerData:
            cld[k] = lab_layer.customLayerData[k]
    st.GetRootLayer().customLayerData = cld

    if counted(OUT.name):
        lab_stage_count(st.GetRootLayer())
    st.GetRootLayer().Save()
    meta = {"cell": CELL_POSE, "bench_top_z": BENCH_TOP_Z, "fixtures": FIXTURES, "scenario": sc}
    OUT.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
