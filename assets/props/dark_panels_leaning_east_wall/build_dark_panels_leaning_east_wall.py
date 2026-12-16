#!/usr/bin/env python3
"""Two black padded, finely ribbed fabric panels (cushion/covers) leaning on the east wall behind worktable_east.
Scan: front face x 2.73 at z 0.1 -> 2.89 at z 0.95 (~10 deg from vertical); back panel y 1.55-3.60 top 1.07, front panel
shorter and lower. Colours (black fabric with fine light ribs) baked from the scan."""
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
import math  # noqa: E402

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

p = Prop("dark_panels_leaning_east_wall")
PX, PY = 2.81, 2.575


def panel(y0, y1, x_base, z_top, t, lean_deg):
    """slab in LAB coords: bottom front edge at x_base, leaning back (+x) by lean_deg, length along y."""
    L = z_top / math.cos(math.radians(lean_deg))
    m = rounded_box((t, y1 - y0, L), 0.018, centre=(0, 0, 0), z0=0.0, segments=2)
    m = rotate(m, lean_deg, "y")           # top moves towards +x
    m = move(m, dx=x_base + t / 2 - PX, dy=(y0 + y1) / 2 - PY)
    lo = m.vertices[:, 2].min()
    m = move(m, dz=-lo)
    return rotate(m, 180.0)                # lab offset -> item frame (yaw -180)


back = panel(1.56, 3.565, 2.785, 1.065, 0.055, 9.0)
front = panel(1.62, 3.42, 2.725, 0.985, 0.055, 8.5)
# the scan's texture there is shadowed by the table and boxes in front: use a procedural ribbed black fabric instead
# (fine light horizontal ribs every ~6 mm, faint vertical quilting seams every ~0.25 m), planar UVs in (y, z)
H_PX, W_PX = 1024, 1024
zz = np.arange(H_PX)[:, None] / H_PX * 1.1          # metres
yy = np.arange(W_PX)[None, :] / W_PX * 2.1
rib = (np.sin(zz * 2 * np.pi / 0.014) > 0.8).astype(float) * (np.sin(yy * 2 * np.pi / 0.02) > -0.3)
seam = (np.abs(((yy + 0.02) % 0.255) - 0.1275) > 0.123).astype(float)
v = 28 + 70 * rib - 10 * seam + np.random.default_rng(3).normal(0, 2.5, (H_PX, W_PX))
img = np.clip(np.stack([v, v + 1, v + 5], -1), 0, 255).astype(np.uint8)[::-1]
panels = combine(back, front)
uv = np.c_[(panels.vertices[:, 1] + 1.05) / 2.1, panels.vertices[:, 2] / 1.1]
panels.visual = trimesh.visual.TextureVisuals(uv=uv)
p.add("panels", panels, "fabric", texture=img)
p.collide_hull(["panels"])
p.write(source="parametric", px_per_m=300, notes="two padded ribbed fabric panels leaning on the wall; procedural ribbed black fabric texture (scan texture is shadowed there)")
