#!/usr/bin/env python3
"""Two stainless vacuum fittings on bench_mobile_3 next to the furnace: a flanged CF nipple standing open-end up (a hollow
cup, OD 110 mm on a 152 mm flange) and a bolted pair of 152 mm CF flanges (blank + half nipple) with 6 bolts.
Scan: cup at (-2.454, 0.542) top z 0.93; flange pair at (-2.266, 0.504) top z 0.936."""
import json
import math
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import propkit  # noqa: E402
from propkit import (Prop, box, combine, cylinder, extrude, lathe, move, rotate, rounded_box,  # noqa: E402,F401
                     torus_arc, tube_path)

# west clutter file: new clutter records + envelope patches (used until lab-world merges them into the inventory)
_CL = json.loads((REPO / "docs/equipment/clutter/west.json").read_text())
_inv0 = propkit.inventory


def _inv():
    d = _inv0()
    for r in _CL.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (_CL.get("patch") or {}).items():
        if k in d:
            d[k] = {**d[k], **{f: v for f, v in pt.items() if f != "notes"}}
    return d


propkit.inventory = _inv
_placed0 = propkit.placed_pose
_MINE = {r["id"] for r in _CL.get("items", [])} | set(_CL.get("patch") or {})


def _placed(item):
    """my clutter/patched items: the clutter-file pose (build_lab re-snaps z later; snapping only moves z)"""
    if item["id"] in _MINE:
        pp = _placed0(item)
        out = dict(item["pose"])
        if abs(pp.get("x", 1e9) - out["x"]) < 1e-4 and abs(pp.get("y", 1e9) - out["y"]) < 1e-4:
            out["z"] = pp["z"]
        return out
    return _placed0(item)


propkit.placed_pose = _placed

p = Prop("steel_fittings_on_bench")
c = p.item["pose"]
cup_xy = (-2.454 - c["x"], 0.542 - c["y"])
fl_xy = (-2.268 - c["x"], 0.504 - c["y"])
R, t = 0.075, 0.020                                  # 6 in CF flange: OD 152, 20 mm thick
# cup: flange + tube, hollow with a floor (open top)
cup = lathe([(0.0, 0.0), (R, 0.0), (R, t), (0.056, t), (0.056, 0.064), (0.051, 0.064), (0.051, 0.006), (0.0, 0.006)])
cup.apply_translation([*cup_xy, 0])
# flange pair: two flanges + a gasket line, a short nipple on top, 6 bolts with hex heads + nuts
pair = combine(cylinder(R, t, 0.0, fl_xy), cylinder(R - 0.002, 0.002, t, fl_xy), cylinder(R, t, t + 0.002, fl_xy),
               lathe([(0.0, 2 * t + 0.002), (0.040, 2 * t + 0.002), (0.040, 0.066), (0.035, 0.066), (0.035, 0.05),
                      (0.0, 0.05)], centre_xy=fl_xy))
bolts = []
for k in range(6):
    a = math.radians(60 * k + 15)
    bx, by = fl_xy[0] + 0.0605 * math.cos(a), fl_xy[1] + 0.0605 * math.sin(a)
    bolts += [cylinder(0.004, 0.052, 0.0 - 0.0, (bx, by), sections=12),
              cylinder(0.0072, 0.006, 2 * t + 0.002, (bx, by), sections=6)]
p.add("cup", cup, "stainless", bake=True, rough=0.3, metal=1.0)
p.add("flanges", pair, "stainless", bake=True, rough=0.3, metal=1.0)
p.add("bolts", combine(*bolts), "steel_bare", color="#6f7275", rough=0.35)
p.collide_cylinder(R, 0.064, 0.0, cup_xy, name="cup_body")
p.collide_cylinder(R, 0.066, 0.0, fl_xy, name="flange_pair")
p.write(px_per_m=900, region_margin=0.01, notes="parametric CF vacuum hardware; colours baked from the scan (stainless)")
