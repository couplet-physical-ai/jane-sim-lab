#!/usr/bin/env python3
"""Yellow/black DeWalt-coloured item at the NW end of bench_mobile_2: in the scan it is a yellow heavy-duty power
strip (black outlet faces) lying flat with ~5 black plugs in it and a pile of grey/black cords."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("tool_case_yellow_black")
L, W, Hs = 0.30, 0.065, 0.042
strip = rounded_box((L, W, Hs), 0.012, centre=(-0.01, 0.0, 0), z0=0.0)
p.add("strip", strip, "plastic", color="#e2b21c", rough=0.45)
ends = combine(rounded_box((0.03, W + 0.008, Hs + 0.006), 0.01, centre=(-0.01 - L / 2 + 0.012, 0, 0), z0=0),
               rounded_box((0.03, W + 0.008, Hs + 0.006), 0.01, centre=(-0.01 + L / 2 - 0.012, 0, 0), z0=0))
p.add("end_caps", ends, "rubber", color="#1d1d1d")
plugs, faces = [], []
for k in range(5):
    x = -0.12 + k * 0.055
    faces.append(box((0.034, 0.040, 0.002), (x, 0, 0), z0=Hs))
    pl = rounded_box((0.030, 0.034, 0.030), 0.006, centre=(x, 0.004 * (-1) ** k, 0), z0=Hs + 0.002)
    plugs.append(rotate(pl, 8 * (-1) ** k, "z", about=(x, 0, 0)))
p.add("outlets", combine(*faces), "plastic", color="#2a2a2a")
p.add("plugs", combine(*plugs), "plastic_matte", color="#151515")
cords = []
rng = np.random.default_rng(7)
for k in range(5):        # cords leave the plugs toward the wall (+y) and the bench back, slack loops
    x = -0.12 + k * 0.055
    pts = [[x, 0.02, Hs + 0.017], [x + 0.01, 0.06, Hs + 0.012], [x + rng.uniform(-0.04, 0.04), 0.085, 0.006],
           [x + rng.uniform(-0.06, 0.06), 0.095, 0.004]]
    cords.append(tube_path(pts, 0.0035))
loop = [[0.12 * np.cos(a) - 0.04, 0.06 * np.sin(a) - 0.035, 0.004 + 0.002 * np.sin(3 * a)]
        for a in np.linspace(0, 2 * np.pi * 1.6, 60)]
loop = [[np.clip(x, -0.18, 0.18), np.clip(y, -0.095, 0.095), z] for x, y, z in loop]
p.add("cords", combine(*cords), "rubber", color="#1e1e1e")
p.add("grey_cord", tube_path(loop, 0.0035), "rubber", color="#8d8f90")
p.add("led", box((0.010, 0.006, 0.002), (0.13, -0.018, 0), z0=Hs), "led", color="#d0352b", emissive=("#ff3020", 30.0))
p.collide_box((L + 0.01, W + 0.01, Hs + 0.032), centre=(-0.01, 0, None))
p.write(notes="DeWalt-yellow heavy-duty power strip with 5 black plugs and cords (identified from close-up scan "
              "renders; the survey called it a tool/tool case). Fixed colours sampled from the scan.")
