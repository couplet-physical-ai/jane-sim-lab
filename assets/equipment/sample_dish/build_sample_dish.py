#!/usr/bin/env python3
"""Build sample_dish.usda: borosilicate glass Petri dish bottom, Corning PYREX 3160-152 (150 x 20 mm).

The bench station for one densetone on bench_mobile_3 (next to the CWF furnace and the furnace tray).
Single rigid body (prop: the root /sample_dish is the body), Z-up, metres, origin = centre of the dish's
bottom face (on the bench), symmetric about Z.

Collision: floor disc + 32 straight wall segments (convex boxes) = the dish as PhysX sees it. Visual:
one watertight lathe mesh (also gives the mass: borosilicate 2230 kg/m3).

  uv run python assets/equipment/sample_dish/build_sample_dish.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset, Link  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

OD, H = 0.150, 0.020          # Corning PYREX 3160-152: 150 x 20 mm (dish OD x height), catalogue
WALL, FLOOR = 0.0020, 0.0020  # pressed borosilicate wall / floor (estimate; lab-robots stand-in uses 2 mm)
N_SEG = 32
BALL_D, BALL_KG = 0.028, 0.026   # densetone default 28.0 mm, 26.0 g (measured)


def lathe(profile, n=96):
    """Watertight surface of revolution about Z. profile: closed (r, z) polyline, first and last on the
    axis (r = 0), counter-clockwise in the (r, z) half plane seen from +theta."""
    V, F = [], []
    idx = []
    for r, z in profile:
        if r == 0:
            idx.append([len(V)] * n)
            V.append((0.0, 0.0, z))
        else:
            row = []
            for k in range(n):
                a = 2 * math.pi * k / n
                row.append(len(V))
                V.append((r * math.cos(a), r * math.sin(a), z))
            idx.append(row)
    for i in range(len(profile) - 1):
        A, B = idx[i], idx[i + 1]
        for k in range(n):
            k2 = (k + 1) % n
            a0, a1, b0, b1 = A[k], A[k2], B[k], B[k2]
            if a0 != a1:
                F.append((a0, a1, b1) if b0 == b1 else (a0, a1, b0))
            if b0 != b1:
                F.append((a1, b1, b0))
    return np.array(V), np.array(F)


def main():
    a = Asset("sample_dish", name="Petri dish bottom 150 x 20 mm, borosilicate glass (ball bench station)",
              make="Corning", model="PYREX 3160-152 Petri dish, 150 x 20 mm (bottom only)", identified="assumed",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Corning PYREX Petri dishes catalogue: 3160-152 'PYREX 150x20 mm Petri Dish with Cover' "
                       "(ecatalog.corning.com, product 3160-152, fetched 2026-11-11)",
                       "lab-robots stand-in (robots/stages/lab_furnace_bench.usda): 150 x 15 mm, ID 144, 2 mm floor, "
                       "finger clearance 49 x 34 mm per open Anvil finger beside a ball",
                       "borosilicate 3.3 density 2230 kg/m3 (materials.py glass)"],
              notes="no dish of this kind is visible in the 2026-11-11 scan: this is the station chosen for the "
                    "robot cell (real catalogue item, large enough for the open gripper around a ball); wall and "
                    "floor thickness are estimates")
    a.material("glass", color=(0.86, 0.93, 0.93), rough=0.05, opacity=0.35)
    root = a.root
    lk = Link(a, "sample_dish", np.zeros(3), root)
    for nm in ("visual", "collision"):
        a.stage.DefinePrim(f"/sample_dish/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.05)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    a.links["sample_dish"] = lk
    Ro, Ri = OD / 2, OD / 2 - WALL
    # visual + mass: lathe (rounded only by the polygon count)
    prof = [(0.0, 0.0), (Ro, 0.0), (Ro, H), (Ri, H), (Ri, FLOOR), (0.0, FLOOR)]
    V, F = lathe(prof)
    lk.mesh("dish", V, F, "glass", collision=False, mass=True)
    # collision
    lk.cylinder("floor", Ro, FLOOR, (0, 0, FLOOR / 2), "glass", visual=False, mass=False)
    rm = Ro - WALL / 2
    seg = 2 * Ro * math.tan(math.pi / N_SEG)
    for k in range(N_SEG):
        th = 2 * math.pi * k / N_SEG
        lk.box(f"wall{k:02d}", (WALL, seg, H - FLOOR), (rm * math.cos(th), rm * math.sin(th), FLOOR + (H - FLOOR) / 2),
               "glass", rot_deg=(0, 0, math.degrees(th)), visual=False, mass=False)
    a.affordance(lk, "place_centre", pos=(0, 0, FLOOR), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes=f"flat glass floor, ID {Ri*2000:.0f} mm, {H-FLOOR:.3f} m deep: place a densetone at the "
                       "centre (it would roll on the flat floor until it meets the wall if released moving). Open "
                       "gripper footprint (2 x 49 x 34 mm beside the 28 mm default ball) fits inside the ID. NOT for hot "
                       "balls: borosilicate thermal shock limit ~160 C (use furnace_tray for hot balls)")
    for nm, s in (("rim_px", 1), ("rim_nx", -1)):
        a.affordance(lk, nm, pos=(s * rm, 0, H - 0.006), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                     grip_width_m=WALL, grip_depth_m=0.012,
                     notes="pinch the 2 mm glass wall (fingers straddle the rim, closing radially) to slide or "
                           "lift the dish")
    r = a.save(dims_m=(OD, OD, H))
    print(f"mass {r['mass']*1000:.1f} g")


def build_with_ball(out_dir, name, rel=".."):
    """Validation composition (never committed): the dish + one densetone resting at its centre."""
    from pxr import Gf, Usd, UsdGeom
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    st = Usd.Stage.CreateNew(str(out_dir / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    here = Path(__file__).resolve().parent
    st0 = Usd.Stage.Open(str(here / "sample_dish.usda"))
    m = st0.GetDefaultPrim().GetCustomDataByKey("exowatt")["mass_kg"]
    root.SetCustomDataByKey("exowatt", {"id": name, "name": "sample_dish + densetone (composition)",
                                        "mass_kg": float(m) + BALL_KG})
    st.DefinePrim(f"/{name}/sample_dish").GetReferences().AddReference(f"{rel}/sample_dish/sample_dish.usda")
    p = st.DefinePrim(f"/{name}/densetone")
    p.GetReferences().AddReference(f"{rel}/densetone/densetone.usda")
    UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(0.02, 0.0, FLOOR + BALL_D / 2 + 0.0005))
    st.GetRootLayer().Save()


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        build_with_ball(Path(__file__).resolve().parents[1] / sys.argv[1], sys.argv[1])
