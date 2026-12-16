#!/usr/bin/env python3
"""Flat grey lidded box/tray behind the black case on bench_mobile_2."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("grey_tray_benche")
d, w, h = p.size
# review A024: the bake pulled the black case / bench / bags into the sides (52 % of the visible bake > 6 cm from
# the scan); fixed colours sampled from the scan's clean lid / side faces: light grey lid, slightly darker base
p.add("base", rounded_box((d, w, h - 0.012), 0.006, z0=0.0), "plastic", color="#9d9e9c", rough=0.5)
p.add("lid", rounded_box((d + 0.0, w + 0.0, 0.012), 0.004, z0=h - 0.012), "plastic", color="#b6b7b5", rough=0.4)
p.collide_box((d, w, h))
p.write(px_per_m=500, notes="Grey lidded tray; fixed colours from the scan (the bake was smeared).")
