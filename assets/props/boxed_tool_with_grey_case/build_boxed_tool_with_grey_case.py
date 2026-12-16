#!/usr/bin/env python3
"""Black/teal printed product box with a grey plastic case and a grey upright block (east end of the centre table).

Scan (lab frame): black box with teal graphics x 0.595..0.915, y 1.835..2.02, top 0.996; grey case in front of it
x 0.60..0.93, y 1.62..1.835, top ~0.93; grey upright block on the case x 0.605..0.78, y 1.625..1.835, top 1.103,
with a square recess in its top. Parts are authored as lab boxes and mapped into the item frame."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import Prop, box, rounded_box, rotate  # noqa: E402

p = Prop("boxed_tool_with_grey_case")
P = p.item["pose"]
Z0 = 0.778


def labbox(x0, x1, y0, y1, z0, z1, r=0.0):
    c = ((x0 + x1) / 2 - P["x"], (y0 + y1) / 2 - P["y"], (z0 + z1) / 2 - Z0)
    s = (x1 - x0, y1 - y0, z1 - z0)
    m = rounded_box(s, r, centre=c) if r else box(s, centre=c)
    return rotate(m, -P["yaw_deg"])


carton = labbox(0.597, 0.915, 1.837, 2.018, 0.778, 0.996, r=0.004)
lid = labbox(0.594, 0.918, 1.834, 2.021, 0.990, 0.998)       # printed lid band (teal/black graphics)
case = labbox(0.602, 0.930, 1.622, 1.833, 0.778, 0.930, r=0.012)
block = labbox(0.607, 0.780, 1.627, 1.831, 0.930, 1.098, r=0.018)
recess = labbox(0.660, 0.725, 1.700, 1.760, 1.096, 1.1015)   # dark square recess rim in the block top
p.add("carton", carton, "cardboard", bake=True, rough=0.6)
p.add("lid", lid, "cardboard", bake=True, rough=0.5)
# the grey case: flat blue-grey (matched to the scan in the preview top view): its bake was a patchwork of dark
# nearest-match fill and lavender smears from the neighbouring bags (review A037); the printed carton keeps its bake
p.add("case", case, "plastic", color="#7f8798")
p.add("block", block, "plastic_matte", bake=True)
p.add("recess", recess, "plastic", color="#55585c")
p.collide_hull(["carton", "lid"], name="carton")
p.collide_hull(["case"], name="case")
p.collide_hull(["block"], name="block")
p.write(source="parametric", px_per_m=500, region_margin=0.01,
        notes="product carton + grey case + grey block; printed graphics and the block baked from the scan, case flat grey")
