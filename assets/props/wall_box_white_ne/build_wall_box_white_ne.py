#!/usr/bin/env python3
"""White plastic wall-mounted dispenser/cabinet on the west wall near the NW corner, with the partly legible dark
"...CRETCARE" brand text top-left and a round key-lock on its hinged front cover (scan: 0.29 W x 0.355 H x 0.15 D)."""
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

p = Prop("wall_box_white_ne")
sx, sy, sz = p.size
# review A027: the shell's wall outlet box (Architecture/Detail/Electrical/box_west_nw, lab y 3.812..3.888,
# z 1.29..1.41) sits where the scanned dispenser's +y edge (lab y 3.837) is; the item stays put and its +y side is
# trimmed 28 mm (edge at lab y 3.809, 3 mm clear of the outlet's cover plate). -y edge, height, depth unchanged.
TRIM_YP = 0.028
w, yc = sy - TRIM_YP, -TRIM_YP / 2
back = rounded_box((0.02, w - 0.01, sz - 0.01), 0.006, centre=(-sx / 2 + 0.01, yc, 0), z0=0.005)
# hinged front cover: a deep rounded shell, slightly domed to the front, with a small lip at the top
cover = rounded_box((sx - 0.02, w, sz - 0.012), 0.03, centre=(0.01, yc, 0), z0=0.0, segments=3)
lock = cylinder(0.009, 0.006, z0=0.0)
lock.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
lock.apply_translation([sx / 2 - 0.002, 0.066, 0.20])
p.add("cover", combine(back, cover), "plastic", bake=True)
p.add("lock", lock, "chrome", color="#b9bcbe", rough=0.25)
p.collide_box((sx - 0.004, w, sz), centre=(0, yc, None))   # follows the trimmed cover (A027)
p.write(px_per_m=900, region_margin=0.015, notes="parametric wall dispenser cabinet; colour + the ...CRETCARE text "
        "baked from the scan at 900 px/m; static")
