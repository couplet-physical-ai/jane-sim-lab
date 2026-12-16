#!/usr/bin/env python3
"""Pink sticky-note pad / papers on bench_mobile_1."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("pink_notepad_benchw")
d, w, h = p.size
p.add("pad", box((d - 0.01, w - 0.005, h - 0.002), (0, 0, 0), z0=0.0), "paper", color="#ec4f93")
p.add("sheet", rotate(box((d - 0.015, w - 0.01, 0.0015), (0, 0, 0), z0=h - 0.002), 9, "z"), "paper", color="#f06aa4")
p.collide_box((d - 0.01, w - 0.005, h))
p.write(notes="Pink notepad; fixed colour sampled from the scan.")
