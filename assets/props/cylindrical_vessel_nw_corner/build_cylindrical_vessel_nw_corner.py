#!/usr/bin/env python3
"""Dark cylindrical steel vessel (dewar / resin tank class) in the NW corner: 0.30 m dia x 1.14 m, domed top with a
neck + cap, rolled bands, base ring."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("cylindrical_vessel_nw_corner")
R, H = 0.148, 1.135
prof = [(0.0, 0.0), (R - 0.006, 0.0), (R, 0.012), (R, H - 0.07), (R - 0.02, H - 0.03), (R - 0.06, H - 0.01),
        (0.05, H - 0.004), (0.0, H - 0.004)]
shell = lathe(prof, sections=72)
p.add("shell", shell, "steel_painted", bake=True, rough=0.35)
bands = combine(*[lathe([(R - 0.002, z), (R + 0.003, z + 0.004), (R + 0.003, z + 0.018), (R - 0.002, z + 0.022)],
                        sections=72) for z in (0.06, 0.40, 0.75)])
p.add("bands", bands, "steel_painted", color="#2e2b29", rough=0.3)
neck = lathe([(0.0, H - 0.006), (0.045, H - 0.006), (0.045, H + 0.0), (0.0, H + 0.0)], sections=40)
p.add("neck", neck, "steel_bare", color="#6e6a66")
p.collide_cylinder(R + 0.003, H)
p.write(px_per_m=250, notes="Identity uncertain (survey: LN2 dewar or pressure/filter tank); dark shell colours baked "
                            "from the scan (corner occluded by the open west cabinet doors).")
