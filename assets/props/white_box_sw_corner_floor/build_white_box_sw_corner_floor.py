#!/usr/bin/env python3
"""Narrow white object standing on the floor against the west wall at the SW corner, in front of the wall pier: read as
a flat white board/bag (scan is partial: a 4-8 cm thick white bulge off the wall up to z ~0.5). Low confidence."""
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


def soft_bag(size, centre=(0, 0), z0=0.0, r=0.04, seed=0, amp=0.006, sag=0.25):
    """A soft filled bag / pillow: a rounded box, subdivided, with a puffy top, slumped sides and random wrinkles."""
    sx, sy, sz = size
    m = rounded_box((sx, sy, sz), r, z0=0.0, segments=3).subdivide_to_size(0.02)
    v = m.vertices.copy()
    rng = np.random.default_rng(seed)
    u, w = v[:, 0] / (sx / 2), v[:, 1] / (sy / 2)
    top = v[:, 2] / sz
    v[:, 2] *= 1 - sag * (u ** 2 + w ** 2) / 2 * top                 # the top sags toward the edges (pillow)
    wr = np.zeros(len(v))
    for _ in range(14):        # soft random lumps/folds (sum of gaussians), no regular stripes
        c0 = rng.uniform(-0.5, 0.5, 3) * [sx, sy, sz] + [0, 0, sz / 2]
        s = rng.uniform(0.03, 0.07)
        wr += rng.uniform(-1, 1) * np.exp(-np.sum((v - c0) ** 2, axis=1) / (2 * s * s))
    wr *= amp * 1.5
    n = m.vertex_normals
    v += n * (wr * (v[:, 2] > 0.01))[:, None]
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    m.vertices = v
    m.apply_translation([centre[0], centre[1], z0])
    return m

p = Prop("white_box_sw_corner_floor")
sx, sy, sz = p.size
slab = soft_bag((sz, sy, sx - 0.01), (0, 0), 0.0, r=0.015, seed=31, amp=0.002, sag=0.15)
slab = rotate(slab, -90, "y")                      # stand it up: its thickness now along +x
slab.apply_translation([-slab.bounds[0][0] - sx / 2, 0, -slab.bounds[0][2]])
# cleanup 2026-11-12 (review A034 blotchy): the scan has almost no surface of its own here (102 vertices, a thin
# sliver against the wall); the bake filled the board with the black pail lid and floor next to it (black/grey
# blotches on the lower half). Fixed colour = the board's clean scan white (slightly warm, matte).
p.add("slab", slab, "plastic_matte", color="#dfe0dd", rough=0.7)
p.collide_box((sx - 0.01, sy - 0.005, sz - 0.01))
p.write(px_per_m=500, region_margin=0.02, notes="white flat board/bag against the wall; fixed white (scan bake was the neighbouring pail lid)")
