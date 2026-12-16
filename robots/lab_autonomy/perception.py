"""Perception from the robot's own cameras (OpenYAM top/pole camera + wrist cameras).

Everything here works on :class:`openyam_bench.CameraFrame` objects (``rgb`` HxWx3 uint8, ``depth`` HxW metres along
the optical axis, ``K`` 3x3, ``pose`` = optical frame in the bench frame ``world``: +Z forward, +X right, +Y down).
Ground truth is never read here; the task runner uses simulator ground truth ONLY to score.

Two depth sources:

- ``rgbd``: the twin's depth image (``distance_to_image_plane``). The real Anvil camera modules are RGB-only MJPEG,
  so this is a simulator convenience.
- ``rgb``: true to the real hardware. The densetone ball is found as a bright blob in the RGB image and placed in 3D
  by intersecting its pixel ray with the horizontal plane ``z = support + r`` (support height from the station map /
  a previous plane estimate). Used as a cross-check and in the RGB-only mode of the task runner.

What is estimated:

- support planes (station table tops, fixture floors) by RANSAC on deprojected points;
- the densetone sphere centre by RANSAC sphere fitting with the KNOWN radius (Denstone 57 nominal size);
- placement spots inside a fixture (dish / pocketed tray) from a height map: floor cells far enough from any wall
  (2-D distance transform) and not occupied by a ball.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

__all__ = ["deproject", "Plane", "fit_plane", "SphereDetection", "detect_spheres", "HeightMap", "height_map",
           "find_place_spots", "find_pockets", "detect_sphere_rgb", "merge_points"]


def deproject(frame, stride: int = 1, max_depth: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Depth image -> (points (N,3) in world, colours (N,3) uint8). Invalid / far pixels dropped."""
    d = np.asarray(frame.depth, dtype=np.float64)[::stride, ::stride]
    H, W = frame.depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    ok = np.isfinite(d) & (d > 0.02) & (d < max_depth)
    K = np.asarray(frame.K, dtype=np.float64)
    x = (u[ok] - K[0, 2]) / K[0, 0] * d[ok]
    y = (v[ok] - K[1, 2]) / K[1, 1] * d[ok]
    pc = np.stack([x, y, d[ok]], axis=1)
    T = frame.pose.matrix
    pw = pc @ T[:3, :3].T + T[:3, 3]
    rgb = np.asarray(frame.rgb)[::stride, ::stride][ok]
    return pw, rgb


def merge_points(*clouds: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pts = [c[0] for c in clouds if len(c[0])]
    cols = [c[1] for c in clouds if len(c[0])]
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    return np.concatenate(pts), np.concatenate(cols)


@dataclass
class Plane:
    normal: np.ndarray  # unit, world, pointing up
    d: float  # n . p + d = 0
    inliers: int
    z_at: float  # plane height at the region centre

    def height(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        n = self.normal
        return -(self.d + n[0] * xy[:, 0] + n[1] * xy[:, 1]) / n[2]


def fit_plane(points: np.ndarray, *, iters: int = 300, tol: float = 0.003, max_tilt_deg: float = 10.0,
              rng: np.random.Generator | None = None) -> Plane | None:
    """RANSAC plane with a near-vertical normal (a horizontal surface), refined by least squares on inliers.

    Among good hypotheses, prefers the one with the most inliers."""
    if len(points) < 50:
        return None
    rng = rng or np.random.default_rng(0)
    best, best_n = None, 0
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if n[2] < cos_max:
            continue
        d = -n @ p[0]
        cnt = int(np.count_nonzero(np.abs(points @ n + d) < tol))
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:
        return None
    n, d = best
    inl = points[np.abs(points @ n + d) < tol]
    c = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    d = -n @ c
    return Plane(n, float(d), len(inl), float(c[2]))


@dataclass
class SphereDetection:
    center: np.ndarray  # world, m
    radius: float  # m (the known radius used for the fit)
    inliers: int
    rms: float  # m, residual of inliers
    support_z: float = float("nan")  # height of the surface it rests on (if known)
    source: str = "rgbd"
    extra: dict = field(default_factory=dict)


def _sphere_from_3_known_r(p: np.ndarray, r: float, up: np.ndarray) -> np.ndarray | None:
    """Centre of the sphere of radius r through 3 points, the solution on the `up` side (camera-visible cap)."""
    a, b, c = p
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None
    # circumcentre of the triangle
    cc = a + (np.cross(n, ab) * (ac @ ac) + np.cross(ac, n) * (ab @ ab)) / (2 * nn * nn)
    rc2 = float(np.sum((cc - a) ** 2))
    if rc2 > r * r:
        return None
    h = np.sqrt(r * r - rc2)
    nu = n / nn
    s = 1.0 if nu @ up >= 0 else -1.0
    return cc - s * h * nu  # centre lies below the visible cap (opposite to the outward/up direction)


def detect_spheres(points: np.ndarray, radius: float, *, support: Plane | None = None, min_height: float = 0.004,
                   tol: float = 0.0015, iters: int = 400, min_inliers: int = 12, max_spheres: int = 8,
                   rng: np.random.Generator | None = None) -> list[SphereDetection]:
    """Find balls of known radius in a point cloud.

    Only points above the support plane by ``min_height`` are considered. Repeated RANSAC: fit the best sphere,
    remove its inliers, repeat. A detection must sit on (or within a few mm above) the support when one is given.
    """
    rng = rng or np.random.default_rng(1)
    P = points
    if support is not None:
        h = P @ support.normal + support.d
        P = P[(h > min_height) & (h < 2.2 * radius + 0.01)]
    out: list[SphereDetection] = []
    up = np.array([0.0, 0.0, 1.0])
    remaining = P.copy()
    rounds = 0
    while len(remaining) >= min_inliers and len(out) < max_spheres and rounds < 4 * max_spheres:
        rounds += 1
        best_c, best_cnt = None, 0
        # sample triplets from a local neighbourhood so the hypotheses come from one object
        for _ in range(iters):
            i = rng.integers(len(remaining))
            near = np.flatnonzero(np.sum((remaining - remaining[i]) ** 2, axis=1) < (1.6 * radius) ** 2)
            if len(near) < 3:
                continue
            tri = remaining[rng.choice(near, 3, replace=False)]
            c = _sphere_from_3_known_r(tri, radius, up)
            if c is None:
                continue
            res = np.abs(np.linalg.norm(remaining - c, axis=1) - radius)
            cnt = int(np.count_nonzero(res < tol))
            if cnt > best_cnt:
                best_c, best_cnt = c, cnt
        if best_c is None or best_cnt < min_inliers:
            break
        # refine centre (known radius) by Gauss-Newton on inliers
        c = best_c.copy()
        for _ in range(10):
            inl = remaining[np.abs(np.linalg.norm(remaining - c, axis=1) - radius) < 2 * tol]
            v = inl - c
            dist = np.linalg.norm(v, axis=1)
            J = -v / dist[:, None]
            r_ = dist - radius
            step = np.linalg.lstsq(J, -r_, rcond=None)[0]
            c = c + step
            if np.linalg.norm(step) < 1e-6:
                break
        res = np.abs(np.linalg.norm(remaining - c, axis=1) - radius)
        inl_mask = res < tol
        inl = remaining[inl_mask]
        remaining = remaining[np.linalg.norm(remaining - c, axis=1) > radius + 3 * tol]
        # a real ball shows a cap: inliers must reach well above the centre and span a good part of the radius
        # (a flat patch also matches a known-radius sphere touching it from below, within tol, over a small disc)
        if len(inl) < min_inliers or inl[:, 2].max() - c[2] < 0.6 * radius or np.ptp(inl[:, 2]) < 0.4 * radius:
            continue
        det = SphereDetection(c, radius, int(len(inl)), float(np.sqrt(np.mean(res[inl_mask] ** 2))))
        if support is not None:
            det.support_z = float(support.height(c[None, :2])[0])
            if c[2] - det.support_z < radius - 0.003:  # the ball must rest on (or above) the support, not sink into it
                continue
        out.append(det)
    return out


@dataclass
class HeightMap:
    z: np.ndarray  # (nx, ny) max height per cell, nan = unobserved
    origin: np.ndarray  # world xy of cell (0, 0) centre
    res: float

    def xy(self, i, j) -> np.ndarray:
        return self.origin + np.array([i, j], dtype=float) * self.res

    def ij(self, xy) -> tuple[int, int]:
        k = np.round((np.asarray(xy) - self.origin) / self.res).astype(int)
        return int(k[0]), int(k[1])


def height_map(points: np.ndarray, center_xy, half_size, res: float = 0.002) -> HeightMap:
    """Max-z height map of the points within the square ``center +- half_size`` (world xy)."""
    c = np.asarray(center_xy, float)
    hs = np.asarray(half_size, float) * np.ones(2)
    lo = c - hs
    n = np.ceil(2 * hs / res).astype(int) + 1
    k = np.round((points[:, :2] - lo) / res).astype(int)
    ok = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < n[0]) & (k[:, 1] < n[1])
    z = np.full(n, -np.inf)
    np.maximum.at(z, (k[ok, 0], k[ok, 1]), points[ok, 2])
    z[np.isinf(z)] = np.nan
    return HeightMap(z, lo, res)


def fixture_interior(hm: HeightMap, *, floor_z: float, wall_tol: float = 0.0025) -> np.ndarray:
    """Cells enclosed by a fixture's walls (anything above ``floor_z`` + ``wall_tol``), walls and contents included."""
    z = hm.z
    obs = np.isfinite(z)
    high = obs & (np.where(obs, z, -np.inf) > floor_z + wall_tol)
    walls = ndimage.binary_closing(high, structure=np.ones((3, 3)), iterations=2)
    return ndimage.binary_fill_holes(walls)


def find_place_spots(hm: HeightMap, *, floor_z: float, radius: float, clearance: float = 0.001, floor_tol: float = 0.0025,
                     balls: list[SphereDetection] = (), wall_tol: float = 0.0025, enclosed: bool = True) -> list[dict]:
    """Free spots where a ball of ``radius`` can rest on the floor at ``floor_z`` (a dish base or a tray pocket).

    Candidate centres are observed floor cells (within ``floor_tol`` of ``floor_z``). Anything higher than the floor
    by ``wall_tol`` is a wall/rim/other object; a resting ball touches a wall of height h at horizontal distance d only
    if h > r - sqrt(r^2 - d^2), which for walls taller than a few mm means d < r, so a spot needs every high cell at
    least ``radius + clearance`` away (2-D distance transform). Unobserved cells (camera sampling gaps, grazing
    occlusion) count as neither floor nor wall. With ``enclosed`` only floor enclosed by the fixture's walls counts.
    Detected balls block one diameter around them. Returns one spot per
    connected free region (its point of maximal clearance), best clearance first.
    """
    z = hm.z
    obs = np.isfinite(z)
    floor = obs & (np.abs(np.where(obs, z, 0) - floor_z) < floor_tol)
    high = obs & (np.where(obs, z, -np.inf) > floor_z + wall_tol)
    dist = ndimage.distance_transform_edt(~high) * hm.res
    ok = floor & (dist >= radius + clearance)
    if enclosed:  # only floor the fixture's walls enclose (not a stretch of table that happens to match the level)
        walls = ndimage.binary_closing(high, structure=np.ones((3, 3)), iterations=2)
        ok &= ndimage.binary_fill_holes(walls) & ~walls
    ii, jj = np.ogrid[: z.shape[0], : z.shape[1]]
    for b in balls:
        i, j = hm.ij(b.center[:2])
        rr = 2 * radius / hm.res
        ok &= (ii - i) ** 2 + (jj - j) ** 2 > rr * rr
    lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
    spots = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 2:
            continue
        dm = np.where(m, dist, -1.0)
        best = dm.max()
        plateau = m & (dist >= best - 0.6 * hm.res)
        ci, cj = np.argwhere(plateau).mean(axis=0)
        spots.append({"xy": hm.xy(ci, cj), "clearance": float(best), "cells": int(m.sum()), "floor_z": float(floor_z)})
    spots.sort(key=lambda s: -s["clearance"])
    return spots


def find_pockets(hm: HeightMap, *, table_z: float, radius: float, balls: list[SphereDetection] = (), min_plate: float = 0.003,
                 max_plate: float = 0.015, depth_tol: float = 0.0015, min_side: float = 0.008, max_side: float = 0.022) -> tuple[list[dict], float | None]:
    """Ball seats of a pocketed tray (e.g. lab-equip's alumina furnace tray: 13 mm square pockets in a 6 mm plate).

    The plate top is the dominant height ``min_plate``..``max_plate`` above the table; pockets are holes in it: cells
    at least ``depth_tol`` below the plate top that the plate encloses (binary hole filling), of side
    ``min_side``..``max_side`` (equivalent square). A ball resting on a square pocket of half-side w sits on the 4 edge
    midpoints, its centre sqrt(r^2 - w^2) above the plate top: that is the seat height returned (``seat_z``, ball
    centre). Pockets with a detected ball over them are dropped. Returns (spots, plate_top_z); spots sorted by
    distance to the tray centre's far end first is NOT assumed: callers choose."""
    z = hm.z
    obs = np.isfinite(z)
    h = np.where(obs, z - table_z, np.nan)
    lv = h[obs & (h > min_plate) & (h < max_plate)]
    if len(lv) < 30:
        return [], None
    hist, edges = np.histogram(lv, bins=np.arange(min_plate, max_plate + 1e-9, 0.0005))
    k = int(np.argmax(hist))
    top = float(0.5 * (edges[k] + edges[k + 1]))
    plate = obs & (np.abs(np.where(obs, h, 0.0) - top) < 0.0015)
    plate = ndimage.binary_closing(plate, structure=np.ones((2, 2)))
    filled = ndimage.binary_fill_holes(plate)
    holes = filled & ~plate
    lab, n = ndimage.label(holes)
    spots = []
    for c in range(1, n + 1):
        m = lab == c
        cells = np.argwhere(m)
        area = len(cells) * hm.res ** 2
        side = float(np.sqrt(area))
        if not (min_side <= side <= max_side):
            continue
        hh = h[m]
        hh = hh[np.isfinite(hh)]
        if len(hh) and np.nanmin(hh) > top - depth_tol:
            continue  # a shallow dent / sampling gap, not a pocket
        ci, cj = cells.mean(axis=0)
        xy = hm.xy(ci, cj)
        if any(np.linalg.norm(b.center[:2] - xy) < radius for b in balls):
            continue
        w = 0.5 * side
        seat = table_z + top + float(np.sqrt(max(radius ** 2 - w ** 2, 0.0)))
        spots.append({"xy": xy, "side": side, "cells": int(m.sum()), "seat_z": seat, "floor_z": seat - radius,
                      "clearance": radius})
    return spots, table_z + top


def detect_sphere_rgb(frame, radius: float, support_z: float, *, roi=None, min_value: int = 175, max_sat: float = 0.25,
                      min_px: int = 12) -> SphereDetection | None:
    """RGB-only ball detection (true to the real RGB-only Anvil cameras).

    Bright, low-saturation blob (the off-white ceramic) -> its pixel centroid -> ray from the camera optical centre,
    intersected with the plane ``z = support_z + radius`` (the ball centre height when it rests on that support).
    ``roi`` = (u0, v0, u1, v1) limits the search. Picks the blob closest to circular among sufficiently large ones.
    """
    rgb = np.asarray(frame.rgb).astype(np.float32) / 255.0
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    mask = (mx * 255 >= min_value) & (sat <= max_sat)
    if roi is not None:
        u0, v0, u1, v1 = roi
        m2 = np.zeros_like(mask)
        m2[v0:v1, u0:u1] = mask[v0:v1, u0:u1]
        mask = m2
    lab, n = ndimage.label(mask)
    best, best_score = None, -1.0
    for k in range(1, n + 1):
        vs, us = np.nonzero(lab == k)
        if len(us) < min_px:
            continue
        w, h = us.max() - us.min() + 1, vs.max() - vs.min() + 1
        fill = len(us) / (w * h)
        roundness = min(w, h) / max(w, h)
        score = roundness * min(1.0, fill / 0.7)
        if score > best_score:
            best, best_score = (us.mean(), vs.mean(), len(us)), score
    if best is None:
        return None
    u, v, npx = best
    K = np.asarray(frame.K, float)
    ray_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    T = frame.pose.matrix
    o, dirw = T[:3, 3], T[:3, :3] @ ray_c
    zc = support_z + radius
    if abs(dirw[2]) < 1e-6:
        return None
    t = (zc - o[2]) / dirw[2]
    if t <= 0:
        return None
    c = o + t * dirw
    return SphereDetection(c, radius, npx, float("nan"), support_z, "rgb", {"pixel": (float(u), float(v)), "score": best_score})


def project(frame, pts_world: np.ndarray) -> np.ndarray:
    """World points (N,3) -> pixel (N,2) and depth (N,) through the frame's pose and K."""
    T = np.linalg.inv(frame.pose.matrix)
    pc = pts_world @ T[:3, :3].T + T[:3, 3]
    K = np.asarray(frame.K, float)
    uv = (pc[:, :2] / pc[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, pc[:, 2]


def detect_spheres_rgb(frame, radius: float, support_z: float, center_xy, half_size: float, *, max_balls: int = 8) -> list[SphereDetection]:
    """RGB-only ball detection, true to the real RGB-only Anvil cameras (no depth used).

    Known geometry does the work: the ball rests on a support of known height (station map / earlier estimate), so
    its centre lies on the plane z = support_z + radius and its image is a circle of predictable pixel radius
    (f * r / distance). Circles of that size are found with a Hough transform on the grey image inside the
    projection of the station region; each circle centre's pixel ray is intersected with that plane.
    """
    import cv2

    zc = support_z + radius
    c = np.asarray(center_xy, float)
    corners = np.array([[c[0] + sx * half_size, c[1] + sy * half_size, zc] for sx in (-1, 1) for sy in (-1, 1)])
    uv, depth = project(frame, corners)
    if np.any(depth <= 0):
        return []
    H, W = frame.rgb.shape[:2]
    u0, v0 = np.clip(np.floor(uv.min(axis=0)).astype(int) - 4, 0, [W, H])
    u1, v1 = np.clip(np.ceil(uv.max(axis=0)).astype(int) + 4, 0, [W, H])
    if u1 - u0 < 8 or v1 - v0 < 8:
        return []
    K = np.asarray(frame.K, float)
    _, dc = project(frame, np.array([[c[0], c[1], zc]]))
    r_px = K[0, 0] * radius / float(dc[0])
    gray = cv2.cvtColor(np.ascontiguousarray(frame.rgb[v0:v1, u0:u1]), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.0, minDist=max(4.0, 1.6 * r_px), param1=60, param2=max(6, int(1.4 * r_px)),
                               minRadius=max(2, int(0.7 * r_px)), maxRadius=int(np.ceil(1.35 * r_px)) + 1)
    out = []
    if circles is None:
        return out
    T = frame.pose.matrix
    for (u, v, rr) in circles[0][:max_balls]:
        u, v = u + u0, v + v0
        ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if abs(ray[2]) < 1e-6:
            continue
        t = (zc - T[2, 3]) / ray[2]
        if t <= 0:
            continue
        p = T[:3, 3] + t * ray
        if np.any(np.abs(p[:2] - c) > half_size):
            continue
        out.append(SphereDetection(p, radius, 0, float("nan"), support_z, "rgb", {"pixel": (float(u), float(v)), "r_px": float(rr), "r_px_expected": r_px}))
    return out


def find_box(hm: HeightMap, *, table_z: float, size: float, height: float, wall: float = 0.004, tol: float = 0.006) -> dict | None:
    """An open square box (a boat crucible) seen from above: its rim is the ring of cells ``height`` above the table.
    A square ring of the known size is matched to the rim cells (yaw 0..90 deg, centre on a 2 mm grid): the pose
    with the most rim cells on the ring wins, so other things at rim height (the ball's top, clutter) do not pull
    it. Returns centre xy, yaw (rad), rim top z, the fraction of the ring seen and the number of rim cells on it."""
    z = hm.z
    obs = np.isfinite(z)
    rim = obs & (np.abs(np.where(obs, z, -1.0) - (table_z + height)) < tol)
    ij = np.argwhere(rim)
    if len(ij) < 30:
        return None
    xy = np.array([hm.xy(i, j) for i, j in ij])
    med = np.median(xy, axis=0)
    h = 0.5 * size
    lo_r, hi_r = h - wall - 0.003, h + 0.003
    g = np.arange(-0.04, 0.0401, 0.002)
    C = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)  # centre offsets in the box frame
    best = None
    for a in np.radians(np.arange(0.0, 90.0, 1.0)):
        c, s_ = np.cos(a), np.sin(a)
        u = (xy - med) @ np.array([[c, -s_], [s_, c]])  # rim cells in the candidate box axes
        d = np.max(np.abs(u[None, :, :] - C[:, None, :]), axis=2)  # Chebyshev distance to each centre
        n = np.sum((d >= lo_r) & (d <= hi_r), axis=1)
        k = int(np.argmax(n))
        if best is None or n[k] > best[0]:
            best = (int(n[k]), a, C[k])
    # refine: a narrow band (the wall itself +- 1 mm), 0.25 deg / 0.5 mm steps around the coarse fit
    n0, a0, ck0 = best
    g2 = np.arange(-0.004, 0.00401, 0.0005)
    C2 = ck0 + np.stack(np.meshgrid(g2, g2, indexing="ij"), -1).reshape(-1, 2)
    fine = None
    for a in a0 + np.radians(np.arange(-3.0, 3.01, 0.25)):
        c, s_ = np.cos(a), np.sin(a)
        u = (xy - med) @ np.array([[c, -s_], [s_, c]])
        d = np.max(np.abs(u[None, :, :] - C2[:, None, :]), axis=2)
        sc = np.sum(np.exp(-0.5 * ((d - (h - 0.5 * wall)) / (0.5 * wall + 0.001)) ** 2), axis=1)
        k = int(np.argmax(sc))
        if fine is None or sc[k] > fine[0]:
            fine = (float(sc[k]), a, C2[k])
    _, a, ck = fine
    n = n0
    c, s_ = np.cos(a), np.sin(a)
    R = np.array([[c, -s_], [s_, c]])
    centre = med + R @ ck
    ring_cells = 4 * size / hm.res * (wall + 0.006) / hm.res  # cells in the ring band
    if n < 0.15 * ring_cells or n < 30:
        return None
    u = (xy - centre) @ R
    on = np.abs(np.max(np.abs(u), axis=1) - (h - 0.5 * wall)) < 0.5 * wall + 0.003
    top = float(np.nanmedian(z[ij[on, 0], ij[on, 1]]))
    return {"xy": centre, "yaw": float(a), "rim_z": top, "sides": np.array([size, size]), "cells": n, "seen": round(n / ring_cells, 2)}
