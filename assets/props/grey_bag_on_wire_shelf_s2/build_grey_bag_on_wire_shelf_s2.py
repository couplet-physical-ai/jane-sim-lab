#!/usr/bin/env python3
"""Grey plastic bag lying on a carton on the wire shelf (static)."""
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

p = Prop("grey_bag_on_wire_shelf_s2")
sx, sy, sz = p.size
# Review (cleanup east): the old 5-ring loft (12 mm ripples on a peaked top) rendered as a black faceted lump with
# sharp spikes; the scan shows a soft, glossy mid-grey bag. Now a pillow: 9 rings, gentle 3-5 mm ripples, a
# rounded crown, scan grey (#4a4c50 inventory median, lifted a touch for the shelf's shade) and glossy.
bag = loft([(0.000, 0.000, 0.000, sx / 2 - 0.035, sy / 2 - 0.035, 0, [(0.003, 5, 0.0)]),
            (0.020, 0.000, 0.000, sx / 2 - 0.015, sy / 2 - 0.015, 0, [(0.004, 5, 0.3)]),
            (0.060, 0.000, 0.000, sx / 2 - 0.006, sy / 2 - 0.006, 3, [(0.005, 6, 0.6), (0.002, 11, 0.2)]),
            (0.105, 0.004, 0.002, sx / 2 - 0.010, sy / 2 - 0.010, 6, [(0.005, 5, 1.0), (0.002, 11, 0.5)]),
            (0.145, 0.008, 0.006, sx / 2 - 0.030, sy / 2 - 0.030, 9, [(0.004, 5, 1.3)]),
            (0.172, 0.012, 0.010, sx / 2 - 0.065, sy / 2 - 0.065, 12, [(0.004, 4, 0.8)]),
            (0.189, 0.016, 0.014, sx / 2 - 0.105, sy / 2 - 0.105, 15, [(0.003, 4, 0.4)]),
            (0.197, 0.020, 0.018, 0.035, 0.030, 18, []),
            (sz, 0.022, 0.020, 0.008, 0.007, 20, [])], n=64)
p.add("bag", bag, "plastic_glossy", color="#505359", rough=0.3)
p.collide_box((sx - 0.02, sy - 0.02, sz * 0.7))
p.write(source="parametric", px_per_m=400, notes="soft plastic bag; colours baked from the scan")
