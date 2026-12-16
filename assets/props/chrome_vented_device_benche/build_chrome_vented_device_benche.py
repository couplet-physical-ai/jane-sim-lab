#!/usr/bin/env python3
"""Chrome vented device with a black base lying at the front of bench_mobile_2."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("chrome_vented_device_benche")
d, w, h = p.size
base = rounded_box((d, w, 0.03), 0.008, z0=0.0)
hood = rounded_box((d - 0.02, w - 0.03, h - 0.03), 0.025, z0=0.028)
p.add("base", base, "plastic", color="#1d1d1d")
# review: baked under metallic=1 the hood came out near-black (the scan texture there is the case / bench shadow);
# the scan shows bright chrome: fixed chrome tint, reflections come from the room
p.add("hood", hood, "chrome", color="#c3c4c6", rough=0.18)
vents = [box((0.004, w - 0.06, 0.006), (d / 2 - 0.01, 0, 0), z0=0.045 + 0.012 * k) for k in range(5)]
p.add("vents", combine(*vents), "plastic", color="#141414")
p.collide_box((d, w, h))
p.write(px_per_m=600, notes="Identity uncertain (toaster / heat-gun-like); chrome hood fixed chrome tint (the bake read black).")
