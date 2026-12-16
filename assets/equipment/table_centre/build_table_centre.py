#!/usr/bin/env python3
"""table_centre: the plywood sample table in the middle of the lab (Denstone balls, slag, honeycomb).

Scan (lab frame, final yaw 21.816): board top z = 0.777 m, board x -0.46..0.95, y 1.528..2.114
(1.41 x 0.586 m), colour #b59974. Asset frame: origin = footprint centre on the floor, +X = front =
the south long side (lab -y) -> lab-world yaw -90 deg, +Y = lab +x (west end of the table = -Y).
The supports under the board are hidden by cardboard boxes in the scan; modelled as a generic black
25 mm square-tube steel frame (4 legs + aprons), see README.
Also writes table_centre_with_samples.usda: this table + densetone_bag + the 8 loose densetones at
their scan positions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

TOP_Z = 0.777
BOARD = (0.586, 1.41, 0.019)          # x (depth), y (length), thickness (3/4 in plywood)
LEG = 0.025                           # square tube
WALL = 0.0015
INSET = 0.05
CENTRE_LAB = (0.245, 1.821)           # board centre in the lab frame


def lab_to_table(lx, ly):
    """lab (x, y) -> table frame (x, y): +X = lab -y, +Y = lab +x."""
    return (CENTRE_LAB[1] - ly, lx - CENTRE_LAB[0])


def build_table():
    a = Asset("table_centre", name="Centre sample table (plywood board on steel frame)",
              identified="generic", custom_or_off_the_shelf="custom",
              sources=["Scaniverse scan 2026-11-11 (tools/scanmeasure.py box -0.6,1.45,0.70,1.05,2.2,0.79): "
                       "board 1.41 x 0.586 m, top z 0.777, colour #b59974",
                       "3/4 in (19 mm) softwood plywood, 560 kg/m3 (materials.py plywood)"],
              notes="support frame not visible in the scan (occluded by cardboard boxes): generic")
    a.material("plywood", color=(0.71, 0.60, 0.45))
    a.material("steel_powdercoat", as_name="black_frame", color=(0.04, 0.04, 0.04), rough=0.5)
    body = a.link("body")
    bx, by, bt = BOARD
    body.box("board", (bx, by, bt), (0, 0, TOP_Z - bt / 2), "plywood")
    a.stage.GetPrimAtPath("/table_centre/body/visual/board")
    # legs: hollow square tube (mass of the wall only)
    lh = TOP_Z - bt
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (sx * (bx / 2 - INSET), sy * (by / 2 - INSET), lh / 2)
            body.box(f"leg_{'f' if sx > 0 else 'b'}{'l' if sy > 0 else 'r'}", (LEG, LEG, lh), c,
                     "steel_powdercoat", hollow_wall=WALL)
    # aprons under the board (long and short sides)
    az = TOP_Z - bt - 0.04
    for sx in (-1, 1):
        body.box(f"apron_x{'p' if sx > 0 else 'n'}", (LEG, by - 2 * INSET, 0.04 - 0.002), (sx * (bx / 2 - INSET), 0, az + 0.019),
                 "steel_powdercoat", hollow_wall=WALL)
    for sy in (-1, 1):
        body.box(f"apron_y{'p' if sy > 0 else 'n'}", (bx - 2 * INSET - LEG, LEG, 0.04 - 0.002), (0, sy * (by / 2 - INSET), az + 0.019),
                 "steel_powdercoat", hollow_wall=WALL)
    # rebind frame parts to the black look (visual only)
    from pxr import UsdShade
    blk = a.material("black_frame")
    for p in Usd.PrimRange(a.stage.GetPrimAtPath("/table_centre/body/visual")):
        if p.GetName().startswith(("leg_", "apron_")):
            UsdShade.MaterialBindingAPI(p).Bind(blk)
    for name, (lx, ly) in {"top_centre": (0.245, 1.821), "west_end": (-0.30, 1.76)}.items():
        tx, ty = lab_to_table(lx, ly)
        a.affordance(body, name, pos=(tx, ty, TOP_Z), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                     notes="flat plywood top, z = 0.777 m; balls roll on it: place them in sample_dish or "
                           "against neighbours")
    a.save(dims_m=(bx, by, TOP_Z))
    return a


def build_with_samples():
    """Composition: table + bag + 8 loose balls exactly as in the scan."""
    # loose Denstone balls read off the 4000 px/m top ortho of the west end (lab frame, final yaw)
    # loose Denstone balls read off the 4000 px/m top ortho of the west end (lab frame, final yaw); ball 8 moved
    # off the bag film (lab-world); balls 3-6 nudged <= 2.3 mm apart so 28 mm balls (faceted collider,
    # circumradius 14.3 mm) do not interpenetrate (min centre distance 29.5 mm)
    loose_lab = [(-0.247, 1.819), (-0.213, 1.814), (-0.3308, 1.7892), (-0.3139, 1.765), (-0.2836, 1.7679),
                 (-0.2957, 1.741), (-0.236, 1.767), (-0.121, 1.815)]
    bag_lab = (-0.333, 1.955)     # centre of the bag ball layer (scan: x -0.43..-0.236, y 1.88..2.03)
    st = Usd.Stage.CreateNew(str(HERE / "table_centre_with_samples.usda"))
    UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/table_centre_with_samples").GetPrim()
    st.SetDefaultPrim(root)
    t = st.DefinePrim("/table_centre_with_samples/table_centre")
    t.GetReferences().AddReference("./table_centre.usda")
    _dst = Usd.Stage.Open(str(HERE.parent / "densetone" / "densetone.usda"))
    r = float(_dst.GetDefaultPrim().GetAttribute("exowatt:rest_height_m").Get())     # faceted collider: centre height at rest
    poses = {}
    bx, by = lab_to_table(*bag_lab)
    bag = st.DefinePrim("/table_centre_with_samples/densetone_bag")
    bag.GetReferences().AddReference("../densetone_bag/densetone_bag.usda")
    xf = UsdGeom.Xformable(bag); xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, TOP_Z)); xf.AddRotateZOp().Set(90.0)
    poses["densetone_bag"] = dict(xyz=[round(bx, 4), round(by, 4), TOP_Z], yaw_deg=90.0)
    for i, (lx, ly) in enumerate(loose_lab, 1):
        tx, ty = lab_to_table(lx, ly)
        p = st.DefinePrim(f"/table_centre_with_samples/densetone_{i:02d}")
        p.GetReferences().AddReference("../densetone/densetone.usda")
        UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(tx, ty, TOP_Z + r + 0.0005))
        poses[f"densetone_{i:02d}"] = dict(xyz=[round(tx, 4), round(ty, 4), round(TOP_Z + r + 0.0005, 4)])
    st.GetRootLayer().documentation = ("table_centre with the Denstone 57 samples as scanned (bag of ~40 balls + "
                                       "8 loose balls). Frame = table_centre frame. Generated by build_table_centre.py.")
    root.SetCustomDataByKey("exowatt", {"frame": "table_centre asset frame (+X = lab -y, +Y = lab +x, z=0 floor)",
                                        "poses": json.dumps(poses)})
    st.GetRootLayer().Save()
    (HERE / "scan_layout.json").write_text(json.dumps(dict(
        frame="table_centre asset frame: origin footprint centre on floor, +X = lab -y (south), +Y = lab +x",
        table_centre_lab=dict(x=CENTRE_LAB[0], y=CENTRE_LAB[1], yaw_deg=-90.0, top_z=TOP_Z),
        poses=poses, loose_balls_lab=loose_lab, bag_lab=bag_lab), indent=1))
    print("[table_centre] wrote table_centre_with_samples.usda + scan_layout.json")


if __name__ == "__main__":
    build_table()
    build_with_samples()
