#!/usr/bin/env python3
"""Clear plastic storage bin on the wire shelf."""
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

from shapely.geometry import Polygon  # noqa: E402

p = Prop("clear_bin_on_wire_shelf_s2")
sx, sy, sz = p.size
outer = Polygon([(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]).buffer(-0.02).buffer(0.02)
inner = outer.buffer(-0.003)
wall = extrude(outer.difference(inner), sz - 0.003, z0=0.003)
floor = extrude(outer, 0.003)
lid = extrude(outer, 0.006, z0=sz - 0.006)
# Review (cleanup east): rendered as an opaque, EMPTY white box: the RTX fractional cutout opacity stacks over the
# bin's 4 wall surfaces + floor + lid (4 x 0.35 -> ~82 % cover), and nothing was inside, while the scan shows a
# clear bin with blue-grey contents behind a white label. Per-surface opacity lowered (4 layers of 0.12 -> ~40 %),
# and the contents are a soft block (scan colour), so the bin reads as clear plastic with things in it.
# (A bake of the walls was tried: the scan's bin surface is too thin/blended - yellow cabinet + shelf blotches.)
p.add("bin", combine(wall, floor), "plastic_glossy", color="#dfe3e4", opacity=0.12, rough=0.08)
p.add("lid", lid, "plastic_glossy", color="#e6e8e8", opacity=0.22, rough=0.08)
contents = rounded_box((sx - 0.05, sy - 0.04, 0.24), 0.02, z0=0.004)
p.add("contents", contents, "plastic", color="#5f6b7d", rough=0.6)
p.collide_box((sx, sy, sz))
p.write(source="parametric", notes="clear PP bin with lid (low per-surface opacity: 4 stacked wall layers) and its blue-grey contents")
