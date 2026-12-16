#!/usr/bin/env python3
"""Pile of clear plastic bags with parts/powder at the back of bench_mobile_2 (soft, static)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("plastic_bags_benche")
d, w, h = p.size
rng = np.random.default_rng(11)
bags = []
for k in range(6):
    sx, sy = rng.uniform(0.14, 0.22), rng.uniform(0.10, 0.16)
    cx = rng.uniform(-d / 2 + sx / 2, d / 2 - sx / 2)
    cy = rng.uniform(-w / 2 + sy / 2, w / 2 - sy / 2)
    hz = rng.uniform(0.025, 0.05)
    b = rounded_box((sx, sy, hz), min(0.012, hz / 2 - 0.001), centre=(cx, cy, 0), z0=rng.uniform(0, h - hz - 0.002))
    bags.append(rotate(b, rng.uniform(-25, 25), "z", about=(cx, cy, 0)))
bags = [m for m in bags]
allv = np.vstack([m.vertices for m in bags])
sc = np.minimum(1.0, np.array([d / 2, w / 2]) / np.abs(allv[:, :2]).max(0))
for m in bags:
    m.vertices[:, :2] *= sc * 0.98
# review A025: the bake smeared the bench / black case greys into the pile (52 % of the visible bake > 6 cm from
# the scan); now a procedural texture with the scan's look: milky clear LDPE (scan #d9d4d8) with the pink print
# patches and a few soft creases, projected from the top (the pillows are flat)
bm = combine(*bags)
lo, hi = bm.vertices.min(0), bm.vertices.max(0)
bm.visual = trimesh.visual.TextureVisuals(uv=(bm.vertices[:, :2] - lo[:2]) / (hi[:2] - lo[:2]))
TW, TH = 512, 320
from scipy import ndimage
rng2 = np.random.default_rng(21)
base = np.array([220, 216, 221], float)
tex = np.tile(base, (TH, TW, 1))
tex *= (1 + ndimage.gaussian_filter(rng2.normal(0, 1, (TH, TW)), 10)[..., None] * 0.6)   # milky density variation
yy, xx = np.mgrid[0:TH, 0:TW]
for _ in range(16):                       # creases: thin soft darker lines
    x0, y0, a = rng2.uniform(0, TW), rng2.uniform(0, TH), rng2.uniform(0, np.pi)
    dist = np.abs((xx - x0) * np.sin(a) - (yy - y0) * np.cos(a))
    seg = np.hypot(xx - x0, yy - y0) < rng2.uniform(30, 90)
    tex *= 1 - 0.10 * (np.exp(-(dist / 1.6) ** 2) * seg)[..., None]
pink = np.array([206, 74, 132], float)
for _ in range(9):                        # print: small pink blocks of short dashes (text-like)
    cx, cy = rng2.uniform(30, TW - 60), rng2.uniform(20, TH - 30)
    for k in range(rng2.integers(2, 4)):
        x1, y1 = int(cx), int(cy + k * 7)
        L = int(rng2.uniform(14, 40))
        tex[y1:y1 + 3, x1:x1 + L] = tex[y1:y1 + 3, x1:x1 + L] * 0.25 + pink * 0.75
tex = np.clip(ndimage.gaussian_filter(tex, (0.6, 0.6, 0)), 0, 255).astype(np.uint8)
p.add("bags", bm, "plastic_glossy", texture=tex, opacity=0.85, rough=0.2)
p.collide_box((d * 0.95, w * 0.95, h * 0.7))
p.write(px_per_m=400, region_margin=0.03, notes="Bag pile approximated by flattened rounded pillows; procedural milky-LDPE texture with pink print (the scan bake was smeared by the bench / case greys).")
