#!/usr/bin/env python3
"""Silver braided-sleeve cable bundle (furnace / thermocouple extension leads) coming down the west wall onto
bench_mobile_3, running east across the bench top and hanging in a slack loop down the bench front. Static."""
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

p = Prop("braided_cable_bundle_on_bench_mobile_3")
c = p.item["pose"]
Z = 0.866   # bench top (lab)
route = [(-3.005, 0.36, 1.12), (-3.0, 0.355, 0.98), (-2.985, 0.35, 0.90), (-2.95, 0.34, Z + 0.006),
         (-2.80, 0.325, Z + 0.006), (-2.62, 0.305, Z + 0.008), (-2.52, 0.30, Z + 0.03), (-2.42, 0.31, Z + 0.03),
         (-2.33, 0.34, Z + 0.008), (-2.22, 0.375, Z + 0.006), (-2.18, 0.39, Z + 0.0), (-2.166, 0.395, Z - 0.04),
         (-2.162, 0.40, Z - 0.12), (-2.163, 0.385, Z - 0.20), (-2.166, 0.36, Z - 0.235), (-2.168, 0.33, Z - 0.20),
         (-2.172, 0.31, Z - 0.10), (-2.174, 0.30, Z - 0.03)]
route = np.array(route) - [c["x"], c["y"], c["z"]]
# densify (Catmull-Rom) so the sweep is smooth
def smooth(P, n=6):
    P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)
S = smooth(route)
tang = np.gradient(S, axis=0)
tang /= np.linalg.norm(tang, axis=1)[:, None]
side = np.cross(tang, [0, 0, 1.0])
bad = np.linalg.norm(side, axis=1) < 0.3
side[bad] = np.cross(tang[bad], [1.0, 0, 0])
side /= np.linalg.norm(side, axis=1)[:, None]
up = np.cross(side, tang)
leads_a, leads_b = [], []
offs = [(-0.012, 0.0), (-0.004, 0.0), (0.004, 0.0), (0.012, 0.0), (-0.008, 0.007), (0.0, 0.007), (0.008, 0.007)]
for i, (o1, o2) in enumerate(offs):
    tw = 0.002 * np.sin(np.linspace(0, 40, len(S)) + i)
    P = S + side * (o1 + tw)[:, None] + up * (o2 + 0.004)
    (leads_a if i % 2 == 0 else leads_b).append(tube_path(P, 0.0035, sections=8))
p.add("braid_a", combine(*leads_a), "fabric", color="#cfd0d0", rough=0.55)
p.add("braid_b", combine(*leads_b), "fabric", color="#a9abac", rough=0.55)
p.collide_box((0.20, 0.05, 0.012), centre=(-2.85 - c["x"], 0.33 - c["y"], Z + 0.007 - c["z"]))
p.write(notes="parametric bundle of 7 braided leads swept along the route traced from the scan; fixed colours; static")
