#!/usr/bin/env python3
"""Compact black gaming keyboard with blue backlight on bench_mobile_2."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("keyboard_benche")
d, w, h = p.size
case = rounded_box((d, w, 0.024), 0.006, z0=0.0)
p.add("case", case, "plastic", color="#18181c")
keys = []
for row in range(5):
    n = 15
    for k in range(n):
        x = -d / 2 + 0.012 + k * (d - 0.024) / (n - 1)
        y = -w / 2 + 0.014 + row * (w - 0.028) / 4
        keys.append(rounded_box((0.016, 0.016, 0.010), 0.002, centre=(x, y, 0), z0=0.022))
p.add("keycaps", combine(*keys), "plastic_matte", color="#202028")
# review A020: the backlight plate sat 0.3 mm above the case top (z-fight); now 1.5 mm proud (z 0.0255..0.0263),
# still under the keycaps (z 0.022..0.032) so only the gaps between the caps glow
p.add("backlight", box((d - 0.014, w - 0.014, 0.0008), (0, 0, 0), z0=0.0255), "led", color="#2a4fd8",
      emissive=("#3a60ff", 3.0))
p.add("cable", tube_path([[-d / 2 + 0.03, w / 2, 0.012], [-d / 2 + 0.025, w / 2 - 0.0, 0.006]], 0.003), "rubber", color="#111111")
p.collide_box((d, w, 0.034))
p.write(notes="Generic 65% mechanical keyboard; fixed colours (scan shows black case + blue backlit keys).")
