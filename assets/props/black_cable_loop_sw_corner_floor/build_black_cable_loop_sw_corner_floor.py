#!/usr/bin/env python3
"""Black power cord rising from the floor in the SW corner (behind the pail) to an outlet on the west wall, in a loose
arc against the wall. Static."""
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
    m = rounded_box((sx, sy, sz), r, z0=0.0, segments=3).subdivide_to_size(0.012)
    v = m.vertices.copy()
    rng = np.random.default_rng(seed)
    u, w = v[:, 0] / (sx / 2), v[:, 1] / (sy / 2)
    top = v[:, 2] / sz
    v[:, 2] *= 1 - sag * (u ** 2 + w ** 2) / 2 * top                 # the top sags toward the edges (pillow)
    ph = rng.uniform(0, 6.3, 4)
    wr = amp * (np.sin(v[:, 0] * 70 + ph[0]) * np.sin(v[:, 1] * 55 + ph[1])
                + 0.6 * np.sin(v[:, 0] * 130 + v[:, 1] * 90 + ph[2]))
    n = m.vertex_normals
    v += n * (wr * (v[:, 2] > 0.01))[:, None]
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    m.vertices = v
    m.apply_translation([centre[0], centre[1], z0])
    return m

p = Prop("black_cable_loop_sw_corner_floor")
c = p.item["pose"]
# cleanup 2026-11-12: the cord used to end 13 mm inside outlet_west_low (review A031), swept a 180 deg hairpin with
# a sub-radius turn at the loop top (folded tube = back faces on camera) and its loop top went 4 mm into
# white_box_sw_corner_floor's board (review A013). Same scan arc: the loop top opened into a round turn (min bend
# radius 11 mm > the 4.5 mm cord, top z 0.356 inside the envelope) and held 7 mm north of the board (y >= -0.7875),
# corner-cut smoothing, the cord ends 6 mm short of the outlet cover (y -0.638). Item pose unchanged.
lab = [(-3.005, -0.783, 0.006), (-2.995, -0.74, 0.006), (-2.99, -0.68, 0.03), (-2.99, -0.64, 0.12), (-2.995, -0.66, 0.24),
       (-3.0, -0.705, 0.30), (-3.002, -0.758, 0.305), (-3.003, -0.783, 0.328), (-3.004, -0.758, 0.352), (-3.004, -0.70, 0.35),
       (-3.005, -0.668, 0.335), (-3.006, -0.6485, 0.318)]


def chaikin(P, it=4):
    P = np.asarray(P, float)
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1])
        P = np.array(Q)
    return P


P = chaikin(lab) - [c["x"], c["y"], c["z"]]
cord = combine(tube_path(P, 0.0045, sections=10), tube_path(P + [0.006, 0.0, 0.0], 0.0045, sections=10))
p.add("cord", cord, "rubber", color="#1d1e20", rough=0.6)
p.collide_box((0.015, 0.10, 0.01), centre=(0.0, 0.04, 0.005))   # clear of the white board at y < -0.80
p.write(notes="two black cords swept along the arc seen in the scan; static")
