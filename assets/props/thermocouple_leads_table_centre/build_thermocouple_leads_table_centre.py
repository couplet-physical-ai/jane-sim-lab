#!/usr/bin/env python3
"""Thermocouple / signal leads on the centre table: a 3-lead bundle along the front (east of the finned tube's
fitting) and 5 leads fanning out of the blue bag over the labelled sample bag. Static (thin flexible cables): one
tiny collider where the leads lie on the bare board.

Draping: the leads lie on what the camera sees, i.e. the MODELLED neighbours (read from their generated .usda at
their inventory pose) and the bare board, not on the raw scan surface. Draped on the scan they ran 27 mm inside the
tan-stones bag and 10 mm inside the labelled bag (review A012 / A026) and arched ~9 cm up in the air where the scan's
blue bag is bigger than the modelled one. Each neighbour is draped over by its visual mesh and, where the visual is
an open shell (labelled bag, blue bag), also by its colliders (so the leads never sit inside a collider): the fan
comes out of the blue bag's low south-west lobe and lies across the labelled bag. The
profile is a slope envelope (leads leave an edge at <= ~35 deg, not straight down), smoothed so it does not copy the
5-10 mm steps of the collider strips."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import trimesh

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
import propkit  # noqa: E402
from propkit import Prop, combine, tube_path  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
NEIGHBOURS = {"sample_bag_tan_stones_table_centre": ("visual",), "sample_bag_labelled_table_centre": ("visual", "collision"),
              "blue_bag_on_table": ("visual", "collision"), "sample_bag_steel_table_centre": ("visual",),
              "finned_tube_coil_table_centre": ("visual",), "probe_rods_table_centre": ("visual",)}
CLEAR = 0.0015                       # gap between the lead and the surface it lies on
SLOPE = 0.7                          # steepest lead slope off an edge (dz/ds)
SMOOTH = 0.012                       # lead profile smoothing (gaussian sigma, m along the lead)


def _pose(item):
    P = item["pose"]
    a = math.radians(P.get("yaw_deg", 0.0))
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:3, 3] = [P["x"], P["y"], P["z"]]
    return T


def neighbour_meshes(inv):
    """The neighbouring props' surfaces the leads rest on (visual meshes and/or collider boxes), lab frame."""
    out = []
    for pid, scopes in NEIGHBOURS.items():
        usd = ROOT / f"assets/props/{pid}/{pid}.usda"
        if not usd.exists() or pid not in inv:
            continue
        T = _pose(inv[pid])
        st = Usd.Stage.Open(str(usd))
        xc = UsdGeom.XformCache()
        for prim in st.Traverse():
            if not any(f"/{sc}/" in str(prim.GetPath()) for sc in scopes):
                continue
            M = np.array(xc.GetLocalToWorldTransform(prim)).T
            if prim.IsA(UsdGeom.Mesh):
                m = UsdGeom.Mesh(prim)
                V = np.array(m.GetPointsAttr().Get(), float)
                cnt = np.array(m.GetFaceVertexCountsAttr().Get())
                idx = np.array(m.GetFaceVertexIndicesAttr().Get())
                F, k = [], 0
                for c in cnt:
                    F += [[idx[k], idx[k + j], idx[k + j + 1]] for j in range(1, c - 1)]
                    k += c
                mesh = trimesh.Trimesh(V, np.array(F), process=False)
            elif prim.IsA(UsdGeom.Cube):
                s = UsdGeom.Cube(prim).GetSizeAttr().Get()
                mesh = trimesh.creation.box(extents=(s, s, s))
            else:
                continue
            mesh.apply_transform(M)
            mesh.apply_transform(T)
            out.append(mesh)
    return out


def top_height(meshes, xy, z_table):
    """Highest modelled surface (lab z) straight below z 1.2 at lab xy points; the board where nothing is hit."""
    h = np.full(len(xy), z_table)
    org = np.c_[xy, np.full(len(xy), 1.2)]
    d = np.tile([0.0, 0.0, -1.0], (len(xy), 1))
    for m in meshes:
        lo, hi = m.bounds
        sel = np.where((xy[:, 0] >= lo[0] - 1e-4) & (xy[:, 0] <= hi[0] + 1e-4) &
                       (xy[:, 1] >= lo[1] - 1e-4) & (xy[:, 1] <= hi[1] + 1e-4))[0]
        if not len(sel):
            continue
        loc, ri, _ = trimesh.ray.ray_triangle.RayMeshIntersector(m).intersects_location(org[sel], d[sel])
        for p, r in zip(loc, ri):
            i = sel[r]
            if p[2] < 1.0:
                h[i] = max(h[i], p[2])
    return h


def drape(meshes, lab_xy, r, P, n=40, tuck=0.0):
    """Lead centreline through lab xy waypoints, resting on the modelled surfaces (item frame)."""
    lab_xy = np.asarray(lab_xy, dtype=float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lab_xy, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    xy = np.c_[np.interp(t, d, lab_xy[:, 0]), np.interp(t, d, lab_xy[:, 1])]
    # support under the lead's whole width: the highest surface under its centre and +-r sideways
    tang = np.gradient(xy, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    side = np.c_[-tang[:, 1], tang[:, 0]] * r
    h = np.max([top_height(meshes, xy + s * side, P["z"]) for s in (-1, 0, 1)], axis=0)
    # a lead is a stiff-ish cable: it spans dips and leaves an edge at <= ~35 deg, not straight down (slope envelope),
    # and does not follow the collider strips' 5-10 mm steps (smoothed, then lifted back over anything it would cut)
    env = np.max(h[None, :] - SLOPE * np.abs(t[:, None] - t[None, :]), axis=1)
    ds = t[1] - t[0]
    zs = _smooth(env, SMOOTH / ds)
    lift = _smooth(np.max(np.lib.stride_tricks.sliding_window_view(np.pad(np.maximum(h - zs, 0), 3, mode="edge"), 7),
                          axis=1), SMOOTH / ds)
    z = np.maximum(zs + lift, h) - P["z"] + r + CLEAR
    if tuck:                         # the start end disappears into the bag the lead comes out of
        z[0] -= r + CLEAR + tuck
    return np.c_[ck.lab_xy_to_item(xy, P), z]


def _smooth(v, sigma):
    """Gaussian smoothing (sigma in samples), edge-padded."""
    k = int(3 * sigma) + 1
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    return np.convolve(np.pad(v, k, mode="edge"), w / w.sum(), mode="valid")


p = Prop("thermocouple_leads_table_centre")
P = p.item["pose"]
inv = propkit.inventory()   # the merged scan inventory
nb = neighbour_meshes(inv)
r = 0.0022
front = [[(-0.03, 1.652 + dy), (0.06, 1.645 + dy), (0.14, 1.618 + dy), (0.205, 1.585 + dy)] for dy in (-0.006, 0.0, 0.006)]
fan_ends = [(0.27, 1.865), (0.292, 1.795), (0.395, 1.725), (0.46, 1.775), (0.355, 1.84)]   # 2nd: on the board W of the
# labelled bag (its west-edge colliders stand ~6 cm above the sloping visual: a lead ending there floated)
# fan starts: ~1 cm inside the blue bag's low south-west lobe (clear of its colliders), spread along its edge, each
# start end tucked 5 mm into the bag: the leads come out of the bag instead of meeting in one point in the air
F0 = [(0.375, 1.965), (0.385, 1.955), (0.395, 1.945), (0.405, 1.935), (0.415, 1.925)]
fan = [[f0, (f0[0] + 0.4 * (ex - f0[0]), f0[1] + 0.4 * (ey - f0[1])), (ex, ey)]
       for f0, (ex, ey) in zip([F0[0], F0[1], F0[2], F0[4], F0[3]], fan_ends)]
leads = [tube_path(drape(nb, wp, r, P), r, sections=8) for wp in front]
leads += [tube_path(drape(nb, wp, r, P, tuck=0.005), r, sections=8) for wp in fan]
p.add("leads", combine(*leads[:3]), "rubber", color="#2a2b2d", rough=0.6)
p.add("fan", combine(*leads[3:]), "rubber", color="#3a3533", rough=0.6)
xy = ck.lab_xy_to_item([(0.30, 1.93)], P)[0]
p.collide_box((0.012, 0.012, 0.004), centre=(xy[0], xy[1], 0.002))
p.write(source="parametric", notes="thin PVC/fibreglass thermocouple leads draped over the modelled bags (static visual)")
