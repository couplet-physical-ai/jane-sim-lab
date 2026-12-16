#!/usr/bin/env python3
"""Crumpled white paper bag / printed sample bag lying flat on bench_mobile_3 (scan: about 0.16 x 0.10 m with dark
printed text). Moved 9 cm north of its scan spot to clear lab-equip's sample_dish; the print is baked at the scan spot."""
import json
import math
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import propkit  # noqa: E402
from propkit import (Prop, box, combine, cylinder, extrude, lathe, move, rotate, rounded_box,  # noqa: E402,F401
                     torus_arc, tube_path)

# west clutter file: new clutter records + envelope patches (used until lab-world merges them into the inventory)
_CL = json.loads((REPO / "docs/equipment/clutter/west.json").read_text())
_inv0 = propkit.inventory


def _inv():
    d = _inv0()
    for r in _CL.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (_CL.get("patch") or {}).items():
        if k in d:
            d[k] = {**d[k], **{f: v for f, v in pt.items() if f != "notes"}}
    return d


propkit.inventory = _inv
_placed0 = propkit.placed_pose
_MINE = {r["id"] for r in _CL.get("items", [])} | set(_CL.get("patch") or {})


def _placed(item):
    """my clutter/patched items: the clutter-file pose (build_lab re-snaps z later; snapping only moves z)"""
    if item["id"] in _MINE:
        pp = _placed0(item)
        out = dict(item["pose"])
        if abs(pp.get("x", 1e9) - out["x"]) < 1e-4 and abs(pp.get("y", 1e9) - out["y"]) < 1e-4:
            out["z"] = pp["z"]
        return out
    return _placed0(item)


propkit.placed_pose = _placed

p = Prop("paper_bag_on_bench_mobile_3")
sx, sy, sz = p.size
# a crumpled sheet: subdivided slab with smooth random bumps
m = box((sx - 0.004, sy - 0.004, 0.003), z0=0.0)
m = m.subdivide_to_size(0.006)
rng = np.random.default_rng(3)
v = m.vertices.copy()
bump = (0.006 * np.sin(v[:, 0] * 60 + 1.3) * np.cos(v[:, 1] * 45) + 0.004 * np.sin(v[:, 0] * 110 + v[:, 1] * 70)
        + 0.008 * np.exp(-((v[:, 0] - 0.03) ** 2 + (v[:, 1] + 0.01) ** 2) / 0.0012))
v[:, 2] += np.clip(bump + 0.009, 0.0, sz - 0.004)
m.vertices = v
# cleanup 2026-11-12 (review: dark smear on the bag): the scan's sheet is merged with the black bench top, the TC
# leads and the white cable around it, so any bake carries dark patches over the paper (the atlas is fragmented).
# Texture drawn instead and projected from above: off-white paper, a dark print block and text lines (the scan's
# layout: print block left of centre, text lines to its right), so the white sheet reads as paper on camera.


def paper_image(W=640, H=400):
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGB", (W, H), (234, 233, 228))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(9)
    d.rectangle((170, 150, 250, 230), fill=(58, 58, 60))
    for k in range(5):
        d.rectangle((182, 160 + k * 14, 238, 166 + k * 14), fill=(230, 230, 226))
    for k in range(6):
        y = 120 + k * 26
        d.rectangle((290, y, 290 + int(rng.uniform(120, 230)), y + 7), fill=(96, 96, 100))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(1.0)))


vv = m.vertices
m.visual = trimesh.visual.TextureVisuals(uv=np.stack([(vv[:, 0] + sx / 2) / sx, (vv[:, 1] + sy / 2) / sy], 1))
p.add("bag", m, "paper", texture=paper_image(), rough=0.8)
p.collide_box((sx - 0.01, sy - 0.01, 0.01))
pose = dict(p.item["pose"])
p.item = dict(p.item, pose={"x": -2.434, "y": 0.217, "z": 0.866, "yaw_deg": pose["yaw_deg"]})   # bake at the scan spot
p.write(px_per_m=900, region_margin=0.02, notes="crumpled paper bag; drawn paper + print (scan bake was the bench "
        "and leads around it); static")
