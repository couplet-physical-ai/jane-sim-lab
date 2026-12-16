#!/usr/bin/env python3
"""Translucent natural-HDPE rounded-square jug (~15 L) on the flammable cabinet top (scan x 2.68-2.94, y -0.10-0.17,
top 1.46): rounded body, sloped shoulder, offset neck with a white screw cap, moulded grip, small paper label on the south side."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import propkit  # noqa: E402
from propkit import *  # noqa: E402,F401,F403

# east-zone clutter/patch records (scan clutter list) are visible to Prop()/preview before they are merged into
# the scan inventory (propkit.inventory() only reads the merged inventory)
_inv0, _pp0 = propkit.inventory, propkit.placed_pose
_CL = propkit.REPO / "docs/equipment/clutter/east.json"


def _inv():
    d = _inv0()
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    for r in cl.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (cl.get("patch") or {}).items():
        if k in d:
            d[k] = dict(d[k])
            for a, b in pt.items():
                d[k][a] = {**(d[k].get(a) or {}), **b} if isinstance(b, dict) else b
    return d


def _pp(item):
    p = dict(_pp0(item))
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    pt = (cl.get("patch") or {}).get(item["id"], {}).get("pose")
    if pt:
        p.update({k: v for k, v in pt.items() if k != "z"})
    return p


propkit.inventory, propkit.placed_pose = _inv, _pp


def loft(rings, n=48, cap=True):
    """Loft closed rings: each ring = (z, cx, cy, a, b, yaw_deg, folds) with semi-axes a (along the ring's local x) and b,
    folds = list of (amplitude_m, count, phase_rad) radial ripples (drapery). Returns a watertight trimesh."""
    import numpy as _np
    import trimesh as _tm
    t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
    V = []
    for z, cx, cy, a, b, yaw, folds in rings:
        r = _np.ones_like(t)
        x, y = a * _np.cos(t), b * _np.sin(t)
        rad = _np.hypot(x, y)
        for amp, cnt, ph in folds:
            rad = rad + amp * _np.sin(cnt * t + ph)
        ang = _np.arctan2(y, x)
        x, y = rad * _np.cos(ang), rad * _np.sin(ang)
        c, s = _np.cos(_np.radians(yaw)), _np.sin(_np.radians(yaw))
        V.append(_np.c_[cx + c * x - s * y, cy + s * x + c * y, _np.full(n, z)])
    V = _np.vstack(V)
    F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            F += [[a0, a1, b1], [a0, b1, b0]]
    if cap:
        V = _np.vstack([V, V[:n].mean(0), V[-n:].mean(0)])
        c0, c1 = len(V) - 2, len(V) - 1
        k = (len(rings) - 1) * n
        for j in range(n):
            F.append([c0, (j + 1) % n, j])
            F.append([c1, k + j, k + (j + 1) % n])
    m = _tm.Trimesh(V, _np.asarray(F), process=True)
    m.fix_normals()
    return m

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

p = Prop("container_white_on_flammable_cabinet")
sx, sy, sz = p.size
W, D = sx - 0.01, sy - 0.01
H_BODY = sz - 0.045
body = rounded_box((W, D, H_BODY), 0.075, z0=0.0, segments=3)
neck_xy = (-0.06, 0.0)                  # neck towards the room (west = -X at yaw 0)
neck = cylinder(0.026, 0.03, z0=H_BODY - 0.012, centre_xy=neck_xy)
cap = cylinder(0.033, 0.026, z0=sz - 0.026, centre_xy=neck_xy, sections=40)
handle = tube_path([(0.02, 0.0, H_BODY - 0.02), (0.045, 0.0, H_BODY + 0.012), (0.085, 0.0, H_BODY + 0.012),
                    (0.105, 0.0, H_BODY - 0.025)], 0.013)
label = box((0.10, 0.001, 0.07), (0.02, -D / 2 + 0.006, 0), z0=0.12)
p.add("jug", combine(body, neck, handle), "hdpe", color="#d9d5c4", rough=0.4, opacity=0.8)
p.add("cap", cap, "plastic", color="#efede6")
p.add("label", label, "paper", color="#e7e2d8")
p.collide_hull()
p.write(source="parametric", px_per_m=700, notes="15 L rounded-square HDPE jug; natural translucent colour sampled from the scan (bake picked up the wall shadow)")
