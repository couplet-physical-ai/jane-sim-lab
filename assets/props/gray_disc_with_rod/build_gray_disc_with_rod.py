#!/usr/bin/env python3
"""Light-grey ceramic/stone disc sample (~95 mm dia, ~10 mm thick) on bench_mobile_3 with a bent steel wire handle
(sample-hook) lying across it. Scan: centre (-2.263, 0.256), top z ~0.872."""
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

p = Prop("gray_disc_with_rod")
r = 0.0475
disc = lathe([(0.0, 0.0), (r - 0.002, 0.0), (r, 0.002), (r, 0.008), (r - 0.002, 0.010), (0.0, 0.010)])
# wire sample hook: straight shank across the disc (SW -> NE), a small ball end on the disc, bent tip over the NE rim
d = np.array([math.cos(math.radians(56)), math.sin(math.radians(56))])   # SW -> NE, from the scan top view
a = np.array([-0.020, -0.024])
b = a + 0.080 * d
rod = tube_path([(a[0], a[1], 0.0125), (b[0], b[1], 0.0125), (b[0] + 0.004, b[1] + 0.001, 0.010)], 0.002, sections=10)
ball = trimesh.creation.icosphere(subdivisions=2, radius=0.0045)
ball.apply_translation([a[0], a[1], 0.0125])
# cleanup 2026-11-12 (review: dark smudge on the disc): the scan's own disc surface carries a dark streak (the TC
# leads' shadow / scan seam), so any bake reach shows it; a fired ceramic disc is uniform: fixed colour = the median
# of the old bake (sRGB 160 157 153), matte
p.add("disc", disc, "ceramic", color="#a09d99", rough=0.75)
p.add("rod", combine(rod, ball), "steel_bare", color="#55585b", rough=0.4)
p.collide_cylinder(r, 0.010)
p.write(px_per_m=1200, region_margin=0.008,
        notes="parametric ceramic disc + wire hook; disc a fixed grey (median of the scan bake)")
