#!/usr/bin/env python3
"""Small white indoor camera clipped to the flammables cabinet door + its white cable to the floor (visual only)."""
import json
import sys

import numpy as np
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

p = Prop("camera_on_flammables_cabinet_door")
sx, sy, sz = p.size
Z0 = 1.03 - 0.02                    # camera bottom above the item origin (item origin z 0.02 lab)
cam = rounded_box((0.035, 0.05, 0.075), 0.02, centre=(0.0, 0, 0), z0=Z0 + 0.03)
lens = move(rotate(cylinder(0.012, 0.004, sections=24), 90, "y"), dx=0.0175, dz=Z0 + 0.07)
clip = box((0.02, 0.03, 0.04), (-0.015, 0, 0), z0=Z0 + 0.005)
# cable (review A018 + east QA): it used to stop at item z 0.004 (24 mm above the floor) and drop straight over
# the door's paddle-handle pocket. The scan shows it running down past the SOUTH edge of the handle and on to the
# floor; it now does that (local +y = lab south: the handle bezel ends at lab y -0.505 = local +0.037) and its end
# lies on the floor (item origin is lab z 0.02, so the floor is local z -0.020). Lateral run kept inside the
# envelope tolerance (the scan's cable drifts further south, to lab y ~-0.69 at the floor).
R_CABLE = 0.0018
FLOOR = -0.020 + R_CABLE


def smooth(ctrl, n=10):
    """Catmull-Rom through the control points (no kinks in the swept tube)."""
    P = np.asarray(ctrl, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    out = np.asarray(out)
    out[:, 2] = np.maximum(out[:, 2], FLOOR)     # no spline overshoot into the floor
    return out


cable = tube_path(smooth([(-0.012, 0.0, Z0 + 0.03), (-0.018, 0.004, Z0 - 0.15), (-0.019, 0.020, 0.72 - 0.02),
                          (-0.019, 0.046, 0.62 - 0.02), (-0.019, 0.048, 0.30), (-0.018, 0.048, 0.04),
                          (-0.008, 0.048, FLOOR), (0.030, 0.046, FLOOR)]), R_CABLE, sections=6)
p.add("camera", combine(cam, clip), "plastic_glossy", color="#f1f1ef")
p.add("lens", lens, "glass", color="#1a1a1c")
p.add("cable", cable, "plastic", color="#ededeb")
p.write(source="parametric", notes="generic compact indoor camera; visual only (collider stripped)")

# visual only: propkit.write() always authors a collider - strip it from the written layer
from pxr import Usd  # noqa: E402
_st = Usd.Stage.Open(str(p.dir / f"{p.id}.usda"))
for _pr in list(_st.Traverse()):
    if _pr.GetName() == "collision":
        _st.RemovePrim(_pr.GetPath())
        break
_st.GetRootLayer().Save()
