"""clutterkit: lab-frame authoring helpers for the centre_south clutter builders (author in lab coordinates, map
into the item frame; small per-segment hull colliders so the static overlap check sees thin parts tightly)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import rotate  # noqa: E402

_s = importlib.util.spec_from_file_location("softkit", Path(__file__).resolve().parent / "softkit.py")
sk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sk)


def to_item(m, P, z0):
    m = m.copy()
    m.apply_translation([-P["x"], -P["y"], -z0])
    return rotate(m, -P["yaw_deg"])


def lab_xy_to_item(pts, P):
    a = math.radians(-P["yaw_deg"])
    q = np.asarray(pts, dtype=float) - [P["x"], P["y"]]
    return np.c_[q[:, 0] * math.cos(a) - q[:, 1] * math.sin(a), q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a)]


def seg_hulls(p, mesh_pts_list, name="seg", cls=None):
    """One convex-hull collider per point cloud (e.g. per path segment)."""
    for i, pts in enumerate(mesh_pts_list):
        h = trimesh.convex.convex_hull(np.asarray(pts))
        p.colliders.append((f"{name}{i}", "hull", h, cls))


def path_hulls(p, path, radius, n_per=4, name="seg", cls=None):
    """Hull colliders along a polyline (item frame), each covering n_per consecutive points, swollen by radius."""
    path = np.asarray(path)
    clouds = []
    for s in range(0, len(path) - 1, n_per):
        seg = path[s:s + n_per + 1]
        off = np.array([[dx, dy, dz] for dx in (-radius, radius) for dy in (-radius, radius) for dz in (-radius, radius)])
        clouds.append((seg[:, None, :] + off[None]).reshape(-1, 3))
    seg_hulls(p, clouds, name, cls)


def draped_path(item, lab_xy, radius, z_table=0.778, n=40, lift=0.0, P=None):
    """Polyline through lab xy waypoints, resampled, with z on top of the scan surface (cables over bags), item frame."""
    lab_xy = np.asarray(lab_xy, dtype=float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lab_xy, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    xy = np.c_[np.interp(t, d, lab_xy[:, 0]), np.interp(t, d, lab_xy[:, 1])]
    ixy = lab_xy_to_item(xy, P)
    h = sk.scan_height(item, ixy, z_lo=0.002, z_hi=0.2)
    h = np.convolve(np.pad(h, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return np.c_[ixy, np.maximum(h, 0) + radius + lift]
