#!/usr/bin/env python3
"""Small clear jar with a white lid on bench_mobile_1."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("small_jar_benchw")
d, w, h = p.size
r = d / 2 - 0.002
jar = lathe([(0, 0), (r - 0.004, 0), (r, 0.006), (r, h - 0.025), (r - 0.006, h - 0.018), (r - 0.006, h - 0.016), (0, h - 0.016)])
p.add("jar", jar, "glass", color="#d6dde2", opacity=0.45)
p.add("lid", lathe([(0, h - 0.018), (r - 0.003, h - 0.018), (r - 0.003, h), (0, h)]), "plastic", color="#efefea")
p.collide_cylinder(r, h)
p.write(notes="Generic 100 ml jar.")
