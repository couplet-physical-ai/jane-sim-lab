#!/usr/bin/env python3
"""Stack of white ceramic-fibre paper / blanket sheets wrapped in clear film on worktable_east (scan x 1.94-2.53,
y 2.20-2.73, top 1.07): slightly offset layers, pillowy film-wrapped top, colours baked from the scan."""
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

p = Prop("folded_sheet_stack_on_table")
sx, sy, sz = p.size
rng = np.random.default_rng(7)
layers = []
n = 5
h = (sz - 0.01) / n
for k in range(n):
    dx, dy = rng.uniform(-0.008, 0.008, 2)
    layers.append(rounded_box((sx - 0.02 - abs(dx) * 2, sy - 0.02 - abs(dy) * 2, h + 0.002), 0.012,
                              centre=(dx, dy, 0), z0=k * h))
# film-wrapped top: a soft pillow
top = rounded_box((sx - 0.03, sy - 0.03, 0.012), 0.006, z0=sz - 0.012)
p.add("sheets", combine(*layers, top), "paper", bake=True)
p.collide_box((sx - 0.01, sy - 0.01, sz))
p.write(source="parametric", px_per_m=500, preview=False,
        notes="film-wrapped stack of ceramic-fibre sheets; colours baked from the scan (black cable streaks cleaned)")

# Review (cleanup east): the black cables that lie against the stack's front in the scan baked as dark streaks on
# the sheet edges (the cables are their own prop, cable_coil_on_worktable_east): texels much darker than any sheet
# surface (luma < 85; the film-wrapped sheets are 100-240) take the colour of the nearest clean texel.
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
_tex = p.dir / "textures" / f"{p.id}_albedo.jpg"
_a = np.asarray(Image.open(_tex).convert("RGB"))
_dark = _a.astype(float).mean(2) < 85
if _dark.any() and not _dark.all():
    _idx = ndimage.distance_transform_edt(_dark, return_distances=False, return_indices=True)
    _a = _a[_idx[0], _idx[1]]
    Image.fromarray(_a).save(_tex, quality=90)
print(f"[{p.id}] cleaned {_dark.mean() * 100:.1f}% dark texels")
propkit.preview_prop(p.id)
