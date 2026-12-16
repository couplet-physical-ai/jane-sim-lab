#!/usr/bin/env python3
"""Dark cast elbow/funnel standing on its flange with beige pebble-like pieces in its mouth, bench_mobile_2."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("dark_elbow_pebbles_benche")
d, w, h = p.size
flange = rounded_box((d - 0.01, w - 0.01, 0.014), 0.004, z0=0.0)
a = np.radians(np.linspace(0, 60, 10))
R = 0.12
pts = np.c_[np.zeros_like(a), -(R - R * np.cos(a)) * 0.5 + 0.03, 0.014 + R * np.sin(a) * 1.25]
body = tube_path(pts, 0.052, sections=24)
mouth = lathe([(0.050, 0.0), (0.060, 0.0), (0.060, 0.025), (0.050, 0.025)], sections=36)
mouth = move(mouth, dy=pts[-1][1], dz=h - 0.03)
# review A049: the bake was blotchy (white bag / castings patches on a black part); the scan shows a uniform dark
# grey as-cast elbow, so a fixed colour (scan median of its own faces)
p.add("elbow", combine(flange, body, mouth), "cast_iron", color="#3a393b", rough=0.65)
rng = np.random.default_rng(5)
peb = [move(trimesh.creation.icosphere(1, radius=1.0).apply_scale([0.018, 0.012, 0.010]),
            dx=rng.uniform(-0.025, 0.025), dy=pts[-1][1] + rng.uniform(-0.025, 0.025), dz=h - 0.03 + rng.uniform(0, 0.012))
       for _ in range(7)]
p.add("pebbles", combine(*peb), "ceramic", color="#d9c7a3")
p.collide_box((d - 0.01, w - 0.01, h))
p.write(px_per_m=600, notes="Cast elbow with ceramic/stone pieces; fixed dark grey elbow (the bake was blotchy), pebbles fixed beige.")
