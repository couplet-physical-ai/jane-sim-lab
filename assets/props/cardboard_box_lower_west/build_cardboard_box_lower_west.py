#!/usr/bin/env python3
"""Floor stack north of worktable_east: printed shipping cartons (scan x 1.90-2.40, y 2.86-3.26): two stacked on the south
side, one tall on the north side, with black tape bands and white shipping labels; colours and print baked from the scan."""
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

# Review (cleanup east, A019): lab-world moved this stack +25 mm north (to clear worktable_east's top) after the
# scan, so the bake sampled the scan 25 mm off: the table leg and floor smeared onto the south faces. The bake (and
# the preview) now sample the scan where the cartons really stand; the item pose is unchanged.
SCAN_SHIFT = (0.0, -0.025, 0.0)          # lab-frame offset from the placed pose back to the scanned stack
_item_to_lab0 = propkit.item_to_lab


def _item_to_lab_scan(item):
    T = _item_to_lab0(item).copy()
    if item.get("id") == "cardboard_box_lower_west":
        T[:3, 3] += SCAN_SHIFT
    return T


propkit.item_to_lab = _item_to_lab_scan

p = Prop("cardboard_box_lower_west")
sx, sy, sz = p.size
h = (sz - 0.004) / 2
boxes, flaps, tapes, cols = [], [], [], []
# south column (-y): two cartons; north column (+y): one tall carton with a printed band at mid height (scan)
for yc, d, w, layers in ((-sy / 4, sx, sy / 2 - 0.006, ((0.0, h), (h + 0.002, h))),
                         (sy / 4, sx - 0.02, sy / 2 - 0.006, ((0.0, sz - 0.002),))):
    for z0, hh in layers:
        c = carton((d, w, hh - 0.004), z0=z0, flaps="closed", tape_w=0.05)
        boxes.append(move(c["box"], dy=yc))
        flaps.append(move(c["flaps"], dy=yc))
        tapes.append(move(c["tape"], dy=yc))
p.add("boxes", combine(*boxes), "cardboard", bake=True)
p.add("flaps", combine(*flaps), "cardboard", bake=True)
p.add("tape", combine(*tapes), "tape", color="#b49a6a", rough=0.3)
p.collide_box((sx, sy, sz))
p.write(source="parametric", px_per_m=500, notes="2 x 2 stack of small RSC cartons, taped; print/labels baked from the scan")
