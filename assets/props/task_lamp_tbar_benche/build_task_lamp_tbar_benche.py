#!/usr/bin/env python3
"""Black clamp-on LED bar lamp at the back of bench_mobile_2: thin post (~0.55 m) with a ~1 m horizontal LED bar."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("task_lamp_tbar_benche")
px, yb = 0.24, -0.005
p.add("clamp", combine(box((0.07, 0.05, 0.03), (px, yb, 0), z0=0.0), box((0.03, 0.05, 0.06), (px, yb, 0), z0=0.0)),
      "steel_painted", color="#1f1f1f")
p.add("post", cylinder(0.014, 0.52, z0=0.03, centre_xy=(px, yb)), "aluminium", color="#262626", metal=0.4, rough=0.5)
p.add("hub", rounded_box((0.05, 0.04, 0.04), 0.008, centre=(px, yb, 0.555)), "plastic", color="#1a1a1a")
bar = rounded_box((1.0, 0.03, 0.02), 0.006, centre=(-0.01, yb, 0.575))
bar.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-1.2), [0, 1, 0], [px, yb, 0.575]))
p.add("bar", bar, "aluminium", color="#242424", metal=0.4, rough=0.45)
diff = box((0.96, 0.02, 0.002), (-0.01, yb, 0.564))
p.add("led_diffuser", diff, "led", color="#f2f2ee")
p.add("cable", tube_path([[px + 0.018, yb + 0.012, 0.54], [px + 0.02, yb + 0.014, 0.2], [px + 0.07, yb + 0.02, 0.004]],
                         0.0025), "rubber", color="#151515")
p.collide_cylinder(0.018, 0.55, z0=0.0, centre_xy=(px, yb))
p.write(notes="Generic clamp-on LED bar lamp (T-bar); thin parts barely in the scan so fixed colours.")
