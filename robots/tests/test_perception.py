"""Perception unit tests on synthetic RGB-D frames (CPU, no simulator)."""
from types import SimpleNamespace

import numpy as np
from openyam_bench.geometry import Pose

from lab_autonomy import perception as P

R = 0.0127


def _frame(table_z=0.0, balls=(), walls=(), eye=(0.0, 0.0, 0.6), W=640, H=480, f=368.0):
    """Ray-cast a pinhole camera looking straight down at a table plane with spheres and box walls."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # optical +Z down, +X = world +X, +Y = world -Y
    T[:3, 3] = eye
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T[:3, :3].T
    o = np.asarray(eye, float)
    t = (table_z - o[2]) / d[..., 2]
    for c in balls:
        c = np.asarray(c, float)
        oc = o - c
        b = np.einsum("hwk,k->hw", d, oc)
        a = np.einsum("hwk,hwk->hw", d, d)
        disc = b * b - a * (oc @ oc - R * R)
        tt = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
        t = np.minimum(t, tt)
    for lo, hi in walls:  # axis-aligned boxes
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tn <= tf) & (tf > 0)
        t = np.where(hit, np.minimum(t, tn), t)
    depth = t  # distance along the optical axis (d has optical z = 1 per unit t)
    rgb = np.full((H, W, 3), 128, np.uint8)
    return SimpleNamespace(rgb=rgb, depth=depth.astype(np.float32), K=K, pose=Pose.from_matrix(T))


def test_plane_and_sphere():
    c = np.array([0.03, -0.02, R])
    fr = _frame(balls=[c])
    pts, _ = P.deproject(fr)
    pl = P.fit_plane(pts[np.abs(pts[:, 2]) < 0.01])
    assert abs(pl.z_at) < 1e-3 and pl.normal[2] > 0.999
    dets = P.detect_spheres(pts, R, support=pl)
    assert len(dets) == 1
    assert np.linalg.norm(dets[0].center - c) < 1e-3


def test_no_false_sphere_on_flat_plateau():
    # a raised flat plate (like a dish base) must not produce a sphere detection
    fr = _frame(walls=[((-0.05, -0.05, 0.0), (0.05, 0.05, 0.004))])
    pts, _ = P.deproject(fr)
    pl = P.fit_plane(pts[np.abs(pts[:, 2]) < 0.002])
    assert P.detect_spheres(pts, R, support=pl) == []


def test_place_spots_in_pockets():
    # tray: base 4 mm, 3 pockets 32 x 32 mm separated by 8 mm ribs, walls 12 mm above the base
    base = ((-0.024, -0.064, 0.0), (0.024, 0.064, 0.004))
    walls = [((-0.024, -0.064, 0.0), (-0.016, 0.064, 0.016)), ((0.016, -0.064, 0.0), (0.024, 0.064, 0.016))]
    for y in (-0.062, -0.02, 0.02, 0.062):
        walls.append(((-0.016, y - 0.004, 0.0), (0.016, y + 0.004, 0.016)))
    fr = _frame(walls=[base] + walls, eye=(0.0, 0.0, 0.25))
    pts, _ = P.deproject(fr)
    hm = P.height_map(pts, (0.0, 0.0), 0.08, res=0.002)
    spots = P.find_place_spots(hm, floor_z=0.004, radius=R)
    ys = sorted(round(float(s["xy"][1]), 3) for s in spots)
    assert len(spots) == 3, spots
    assert np.allclose(ys, [-0.041, 0.0, 0.041], atol=0.003)
    assert all(abs(s["xy"][0]) < 0.003 for s in spots)


def test_find_pockets_furnace_tray():
    # lab-equip furnace_tray: 240 x 100 x 6 mm plate, 4 square 13 mm pockets 4 mm deep at x = -100, -50, 50, 100 mm,
    # an 8 x 90 x 22 mm rib at x = 0; table at z = 0.5
    res = 0.001
    hm = P.HeightMap(np.full((321, 161), 0.5), np.array([-0.16, -0.08]), res)
    X, Y = np.meshgrid(hm.origin[0] + np.arange(321) * res, hm.origin[1] + np.arange(161) * res, indexing="ij")
    plate = (np.abs(X) <= 0.12) & (np.abs(Y) <= 0.05)
    hm.z[plate] = 0.506
    for px in (-0.1, -0.05, 0.05, 0.1):
        hm.z[(np.abs(X - px) < 0.0065) & (np.abs(Y) < 0.0065)] = 0.502
    hm.z[(np.abs(X) <= 0.004) & (np.abs(Y) <= 0.045)] = 0.528
    hm.z[np.random.default_rng(0).random(hm.z.shape) < 0.03] = np.nan  # sampling gaps
    spots, top = P.find_pockets(hm, table_z=0.5, radius=R)
    assert abs(top - 0.506) < 0.0006
    xs = sorted(round(float(s["xy"][0]), 3) for s in spots)
    assert xs == [-0.1, -0.05, 0.05, 0.1], xs
    assert all(abs(s["xy"][1]) < 0.002 for s in spots)
    assert all(abs(s["seat_z"] - (0.506 + np.sqrt(R**2 - 0.0065**2))) < 0.0015 for s in spots)


def test_find_box_rim_with_clutter():
    """A 100 mm open boat (4 mm walls, 30 mm high) yawed 7 deg, half its rim unseen, a ball top and a clutter blob at
    rim height beside it: the square ring fit recovers centre and yaw."""
    res = 0.002
    hm = P.HeightMap(np.full((141, 141), 0.0), np.array([-0.14, -0.14]), res)
    yaw, c = np.radians(7.0), np.array([0.012, -0.008])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for i in range(141):
        for j in range(141):
            u = R.T @ (hm.xy(i, j) - c)
            d = np.max(np.abs(u))
            if 0.046 <= d <= 0.05 and not (u[0] > 0.02 and u[1] > -0.03):  # a third of the ring hidden
                hm.z[i, j] = 0.030
            if np.linalg.norm(u - [0.0, 0.0]) < 0.01:
                hm.z[i, j] = 0.032  # the ball's top
            if np.linalg.norm(hm.xy(i, j) - [0.10, 0.10]) < 0.012:
                hm.z[i, j] = 0.031  # clutter
    box = P.find_box(hm, table_z=0.0, size=0.1, height=0.03)
    assert box is not None
    assert np.linalg.norm(box["xy"] - c) < 0.003
    assert abs(np.degrees(box["yaw"]) - 7.0) < 2.0
