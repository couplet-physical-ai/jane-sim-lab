#!/usr/bin/env python3
"""Coiled white thermocouple leads with yellow mini connectors on the test-rig deck (visual only)."""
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

def rig_top():
    """Height of the test rig's top (its visual meshes at their inventory pose: deck, cover plate, rails, end
    plates) above this prop's base, as a function of item-frame xy (the leads drape over the rails instead of
    running through them: review support check, cover_rail_1 / rail_endplate_10)."""
    import trimesh
    from pxr import Usd, UsdGeom
    rig = propkit.inventory()["test_rig"]["pose"]
    a = math.radians(rig.get("yaw_deg", 0.0))
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:3, 3] = [rig["x"], rig["y"], rig["z"]]
    st = Usd.Stage.Open(str(propkit.REPO / "assets/equipment/test_rig/test_rig.usda"))
    xc = UsdGeom.XformCache()
    ms = []
    for pr in st.Traverse():
        if "/visual/" not in str(pr.GetPath()):
            continue
        M = np.array(xc.GetLocalToWorldTransform(pr)).T
        if pr.IsA(UsdGeom.Cube):
            sz_ = UsdGeom.Cube(pr).GetSizeAttr().Get()
            m = trimesh.creation.box(extents=(sz_, sz_, sz_))
        elif pr.IsA(UsdGeom.Mesh):
            g = UsdGeom.Mesh(pr)
            V = np.array(g.GetPointsAttr().Get(), float)
            cnt, idx = np.array(g.GetFaceVertexCountsAttr().Get()), np.array(g.GetFaceVertexIndicesAttr().Get())
            F, k = [], 0
            for c in cnt:
                F += [[idx[k], idx[k + j], idx[k + j + 1]] for j in range(1, c - 1)]
                k += c
            m = trimesh.Trimesh(V, np.array(F), process=False)
        else:
            continue
        m.apply_transform(M)
        m.apply_transform(T)
        if m.bounds[1][2] > P["z"] - 0.01 and m.bounds[0][2] < P["z"] + 0.1:
            ms.append(m)
    Pi = item_to_lab(p.item)

    def h(xy):
        xy = np.atleast_2d(xy)
        lab = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ Pi.T
        out = np.zeros(len(xy))
        org = np.c_[lab[:, :2], np.full(len(xy), P["z"] + 0.2)]
        d = np.tile([0.0, 0.0, -1.0], (len(xy), 1))
        for m in ms:
            loc, ri, _ = trimesh.ray.ray_triangle.RayMeshIntersector(m).intersects_location(org, d)
            for q, i in zip(loc, ri):
                out[i] = max(out[i], q[2] - P["z"])
        return out
    return h


p = Prop("tc_leads_on_test_rig")
P = p.item["pose"]
TOP = rig_top()
sx, sy, sz = p.size
rng = np.random.default_rng(11)
wires, plugs = [], []
RW = 0.0018
for k in range(9):
    cx, cy = rng.uniform(-sx / 2 + 0.09, sx / 2 - 0.09), rng.uniform(-sy / 2 + 0.09, sy / 2 - 0.09)
    r = rng.uniform(0.05, 0.085)
    a0 = rng.uniform(0, 2 * math.pi)
    n = 50
    pts = np.array([(cx + r * math.cos(a0 + 2.3 * math.pi * i / n), cy + 0.8 * r * math.sin(a0 + 2.3 * math.pi * i / n),
                     0.003 + 0.02 * (i / n) * (1 - i / n) * 4 * rng.uniform(0.3, 1.0)) for i in range(n + 1)])
    # over the rails: the wire lies on the highest surface under it (+-RW sideways), leaving an edge at <= ~40 deg
    hs = np.max([TOP(pts[:, :2] + d) for d in ((0, 0), (RW, 0), (-RW, 0), (0, RW), (0, -RW))], axis=0)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    env = np.max(hs[None, :] - 0.85 * np.abs(t[:, None] - t[None, :]), axis=1)
    pts[:, 2] = np.maximum(pts[:, 2], env + RW + 0.001)
    wires.append(tube_path(pts, RW, sections=6))
    ex, ey, ez = pts[-1]
    zc = float(np.max(TOP(np.array([[ex + dx, ey + dy] for dx in (-0.015, 0.0, 0.015, 0.023) for dy in (-0.01, 0.0, 0.01)]))))
    plugs.append(box((0.03, 0.02, 0.008), (ex, ey, 0), z0=zc))
    plugs.append(box((0.008, 0.012, 0.004), (ex + 0.019, ey, 0), z0=zc + 0.002))
p.add("leads", combine(*wires), "fabric", color="#dcdcd6")
p.add("connectors", combine(*plugs), "plastic_glossy", color="#e8c21a")
p.write(source="parametric", notes="TC leads, visual only (collider stripped)")

# visual only: propkit.write() always authors a collider - strip it from the written layer
from pxr import Usd  # noqa: E402
_st = Usd.Stage.Open(str(p.dir / f"{p.id}.usda"))
for _pr in list(_st.Traverse()):
    if _pr.GetName() == "collision":
        _st.RemovePrim(_pr.GetPath())
        break
_st.GetRootLayer().Save()
