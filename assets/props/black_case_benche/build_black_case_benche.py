#!/usr/bin/env python3
"""Black box/case (network device / PSU) on bench_mobile_2 with an RJ45 patch cable plugged into its front."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("black_case_benche")
sx, sy, sz = 0.26, 0.22, 0.13   # depth trimmed to clear bench_scale_ne (lab-world integration)
body = rounded_box((sx, sy, sz), 0.012, z0=0.0)
# review: the scan around this case is a blur of the white bags / balance next to it, so the bake smeared white
# streaks over a black case; fixed colour = the scan's unsmeared case faces (charcoal black, satin)
p.add("body", body, "plastic", color="#2c2b2d", rough=0.45)
feet = combine(*[cylinder(0.012, 0.004, z0=-0.0, centre_xy=(dx * (sx / 2 - 0.03), dy * (sy / 2 - 0.03)))
                 for dx in (-1, 1) for dy in (-1, 1)])
p.add("feet", feet, "rubber", color="#111111")
jack = box((0.012, 0.016, 0.014), (sx / 2 + 0.002, 0.06, 0), z0=0.07)
plug = box((0.022, 0.012, 0.010), (sx / 2 + 0.012, 0.06, 0), z0=0.072)
p.add("jack", jack, "plastic", color="#222222")
p.add("rj45", plug, "plastic_glossy", color="#d9e0e4", opacity=0.8)
cable = tube_path([[sx / 2 + 0.022, 0.06, 0.077], [sx / 2 + 0.024, 0.07, 0.06], [sx / 2 + 0.02, 0.10, 0.004],
                   [0.0, sy / 2 - 0.004, 0.004]], 0.003)
p.add("cable", cable, "plastic", color="#cfd3d6")
p.collide_box((sx, sy, sz))
p.write(px_per_m=500, notes="Black plastic/steel enclosure, fixed charcoal colour (the scan bake was smeared with the neighbours' whites); RJ45 patch lead fixed colour.")
