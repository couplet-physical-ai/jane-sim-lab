#!/usr/bin/env python3
"""densetone_bag: the Ziploc bag of Denstone 57 balls lying on table_centre (scan: ~40 balls, 1 layer).

Single rigid body (prop; root is the body): 40 x 25.4 mm Denstone balls in one hex layer (the ball
region measured in the scan is ~0.19 x 0.15 m, 7 columns x 6 rows) + the LDPE bag film and its pink
zipper. Collision = the 40 spheres (compound) + a 1 mm film pad under the empty part of the bag.
Origin = centre of the ball layer on the table surface (bottom of the balls), +X = along the zipper.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, Link, _to_vt  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

D = 0.0280         # densetone default: 1 in Denstone 57 as measured (28.0 mm, 26.0 g)
R = D / 2
N_BALLS = 40
BAG_MASS = 0.0095     # 1-gallon zipper freezer bag, ~9-10 g (estimate, LDPE 2.7 mil)
FILM = 0.00007        # 2.7 mil film


def main():
    a = Asset("densetone_bag", name="Ziploc bag of Denstone 57 balls (1 in)", make="SC Johnson Ziploc + NorPro Denstone 57",
              model="1-gallon zipper bag, ~40 x 1 in (28 mm) Denstone 57", identified="likely",
              custom_or_off_the_shelf="custom",
              sources=["Scaniverse scan 2026-11-11: bag on table_centre west end, ball layer ~0.19 x 0.15 m, "
                       "6 rows x 7 columns visible, 'Ziploc' print, pink zipper; bag outline ~0.33 x 0.23 m",
                       "Denstone 57: see densetone/README.md (28.0 mm, 2264 kg/m3 measured by third-party lab -> 26.0 g)"],
              notes="ball count is an estimate from the scan texture (one layer, some hidden): 40")
    a.material("denstone57")
    # clear zipper-bag film: opacity 0.12 (was 0.25: in RTX the two film layers + the flat top film over the empty end
    # read as a frosted white tray hiding the balls; the scanned bag is clear, every ball visible)
    a.material("ldpe_bag", color=(0.88, 0.90, 0.93), rough=0.15, opacity=0.12)
    a.material("ldpe_bag", as_name="zipper", color=(0.85, 0.20, 0.55), rough=0.4)
    root = a.root
    # make the root the rigid body (prop)
    lk = Link(a, "densetone_bag", np.zeros(3), root)
    for nm in ("visual", "collision"):
        a.stage.DefinePrim(f"/densetone_bag/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.05)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    cols, rows = 7, 6
    pitch_x, pitch_y = 0.0285, 0.0247   # hex layer of 28 mm balls
    pts = []
    for j in range(rows):
        for i in range(cols):
            x = (i - (cols - 1) / 2) * pitch_x + (pitch_x / 2 if j % 2 else 0) - pitch_x / 4
            y = (j - (rows - 1) / 2) * pitch_y
            pts.append((x, y))
    pts = pts[:N_BALLS]
    for k, (x, y) in enumerate(pts):
        lk.sphere(f"ball_{k:02d}", R, (x, y, R + FILM), "denstone57")
    # bag film: envelope around the layer (visual), extends 0.14 m beyond the balls on +X (empty part)
    L, W = 0.33, 0.23
    cx = (L - 0.21) / 2
    lk.box("film", (L, W, 0.002), (cx, 0, 0.001), "ldpe_bag", collision=True, mass=False)
    lk.box("film_top", (L - 0.02, W - 0.02, 0.001), (cx, 0, D + 0.0015), "ldpe_bag", collision=False, mass=False)
    lk.box("zipper", (L, 0.006, 0.004), (cx, -W / 2 + 0.01, 0.003), "ldpe_bag", collision=False, mass=False)
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI(a.stage.GetPrimAtPath("/densetone_bag/visual/zipper")).Bind(a.material("zipper"))
    lk.mass_part("bag_film", BAG_MASS, (cx, 0, 0.001), size=(L, W, 0.002))
    a.links["densetone_bag"] = lk
    a.affordance(lk, "flap", pos=(cx + 0.12, 0, 0.002), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                 grip_width_m=0.002, grip_depth_m=0.04, force_n=float((N_BALLS * 0.02602 + BAG_MASS) * 9.81),
                 notes="pinch the empty end of the bag (2 film layers) to lift it; contents are a rigid clump in "
                       "this model (balls do not move inside the bag)")
    a.save()


if __name__ == "__main__":
    main()
