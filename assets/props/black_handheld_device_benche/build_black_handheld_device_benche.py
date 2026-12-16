#!/usr/bin/env python3
"""Black flat handheld device lying in front of the orange bucket on bench_mobile_2."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("black_handheld_device_benche")
d, w, h = p.size
p.add("body", rounded_box((d, w, h), 0.008, z0=0.0), "plastic", color="#1b1b1b")
p.add("face", box((d * 0.55, w * 0.7, 0.001), (d * 0.12, 0, 0), z0=h), "screen", color="#2a2d30")
p.collide_box((d, w, h))
p.write(notes="Generic black handheld; fixed colour.")
