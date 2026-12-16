#!/usr/bin/env python3
"""Group of cast stainless parts along the front of bench_mobile_2 (patched envelope x 1.68..2.36, y 3.60..3.96):
  west: a flanged cast elbow standing on its flange + a second elbow lying in front of it;
  east: a cast base plate with two round flanged ports (short bells angled up toward the front) and bolt studs,
        a white sample bag marked 'UNICORN 8.00' tucked under/behind it and a yellow cloth on top.
(The dark elbow holding beige pebbles at x~1.89 is its own clutter item; the colliders leave room for it.)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("stainless_castings_group")
# item frame: origin = lab (2.02, 3.78); +X = lab +x (east), +Y = north
def elbow(r=0.045, R=0.07, ang=90, flange=0.065):
    a = np.radians(np.linspace(0, ang, 14))
    pts = np.c_[R - R * np.cos(a), np.zeros_like(a), R * np.sin(a)]
    tube = tube_path(pts, r, sections=20)
    f1 = cylinder(flange, 0.012, z0=-0.012)
    f2 = rotate(cylinder(flange * 0.9, 0.012, z0=0.0), -ang, "y")
    f2.apply_translation(pts[-1])
    return combine(tube, f1, f2)
# standing elbow (west), foot flange on the bench, outlet facing south (-y)
e1 = rotate(elbow(0.05, 0.10, 90, 0.07), -90, "z")
e1 = move(e1, dx=-0.27, dy=0.07, dz=0.012)
e1 = combine(e1, box((0.11, 0.035, 0.08), (-0.27, -0.06, 0), z0=0.13))
# lying elbow in front (west), rotated
e2 = rotate(elbow(0.04, 0.08, 75, 0.055), 90, "x")
e2 = move(rotate(e2, 20, "z"), dx=-0.28, dy=-0.075, dz=0.058)
studs = combine(*[cylinder(0.006, 0.03, z0=0.02, centre_xy=(-0.30 + 0.05 * k, -0.155)) for k in range(2)])
# review: the bakes of the elbows / ports / bag picked up the black case, the dark elbow and the bench (dark olive
# parts with white blotches); the scan shows uniform light as-cast stainless (inventory #b4b0a8, the plate's
# #aaa59c) and a white sample bag, so fixed colours
CAST = "#aca89f"
p.add("elbows", combine(e1, e2, studs), "cast_iron", color=CAST, rough=0.55, metal=0.6)
# base plate + two flanged ports (east)
plate = rounded_box((0.30, 0.17, 0.025), 0.006, centre=(0.20, -0.07, 0), z0=0.0)
ports = []
for cxp in (0.13, 0.27):
    bell = lathe([(0.0, 0.0), (0.050, 0.0), (0.050, 0.07), (0.058, 0.10), (0.052, 0.10), (0.044, 0.07),
                  (0.044, 0.006), (0.0, 0.006)], sections=48)
    bell = rotate(bell, 50, "x")                       # tilted toward the front (-y) and up
    ports.append(move(bell, dx=cxp, dy=-0.03, dz=0.045))
    for dx in (-0.02, 0.02):
        ports.append(cylinder(0.006, 0.035, z0=0.02, centre_xy=(cxp + dx, -0.145)))
        ports.append(cylinder(0.009, 0.008, z0=0.035, centre_xy=(cxp + dx, -0.145)))
p.add("plate", plate, "stainless", color="#aaa59c", rough=0.45, metal=0.7)
p.add("ports", combine(*ports), "stainless", color=CAST, rough=0.45, metal=0.65)
bag = rounded_box((0.20, 0.22, 0.03), 0.012, centre=(0.08, 0.05, 0), z0=0.0)
bag = rotate(bag, 8, "z", about=(0.08, 0.05, 0))
p.add("sample_bag", bag, "plastic", color="#dedcd6", rough=0.35)
cloth_pts = []
cloth = combine(*[rounded_box((0.10, 0.07, 0.025), 0.011, centre=(0.24 + 0.025 * k, 0.11 - 0.04 * k, 0), z0=0.03 + 0.012 * k)
                  for k in range(3)])
p.add("yellow_cloth", cloth, "fabric", color="#e0a530")
p.collide_box((0.15, 0.32, 0.21), centre=(-0.27, -0.02, None), name="elbows")
p.collide_box((0.31, 0.20, 0.10), centre=(0.20, -0.06, None), name="plate_ports")
p.collide_box((0.20, 0.16, 0.035), centre=(0.09, 0.09, None), name="bag")
for q in p.parts: print(q["name"], np.round(q["mesh"].bounds, 3).tolist())
p.write(px_per_m=600, region_margin=0.03,
        notes="Loose cast stainless parts grouped as one prop (rigid). Shapes from scan close-ups; fixed colours from the scan (the bakes were smeared by the neighbours).")
