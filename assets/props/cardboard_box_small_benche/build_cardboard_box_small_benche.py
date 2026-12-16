#!/usr/bin/env python3
"""Small open corrugated carton on bench_mobile_2, flaps standing up/out (top of flaps ~1.07 m)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("cardboard_box_small_benche")
sx, sy, sz = 0.25, 0.23, 0.115
c = carton((sx, sy, sz), flaps="open", flap_len=0.105, tape=False)
# review: the scan of this open box is melted into the bags / power strip around it, so the bake was a white-grey-
# brown smear; fixed kraft colours (scan median of the box #9a744f, a little less saturated: the warm lab lights render kraft orange; the flaps
# a shade lighter, as on the scan's lit flap faces)
p.add("box", c["box"], "cardboard", color="#9b7a58")
p.add("flaps", c["flaps"], "cardboard", color="#a6835e")
p.add("contents", box((0.16, 0.14, 0.07), (0.01, -0.01, 0), z0=0.004), "plastic", color="#cfcfd2", rough=0.3)
p.collide_mesh(combine(c["box"]), approximation="convexDecomposition")
p.write(px_per_m=500, region_margin=0.05,
        notes="RSC carton, open, flaps folded up/out; a bagged part inside. Fixed kraft colours from the scan median (the bake was smeared by the neighbours).")
