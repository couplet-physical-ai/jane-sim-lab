"""Collision checking for OpenYAM planning: voxel SDF of the lab, USD rasterizer, sphere checker.

What
    - :class:`VoxelSDF`: occupancy grid over an axis-aligned box in ``world`` turned into a signed
      distance field (``scipy.ndimage.distance_transform_edt``) with trilinear lookup.
    - :func:`environment_from_usd`: rasterize every collider of a USD stage (cubes, spheres,
      cylinders, capsules, cones, planes, meshes - including instance proxies) into a VoxelSDF.
    - :class:`CollisionChecker`: one arm's collision spheres vs the environment SDF, the other arm's
      spheres, per-query dynamic spheres, itself (non-adjacent link groups) and an optional attached
      object; scalar and numpy-batched versions.

Units and frames
    Metres. Everything is in the openyam_bench bench frame ``world`` (z up, origin = bracket bottom
    face). The USD stage frame differs (stage = world + lift height); ``world_from_stage`` is taken from
    the ``/World/Bench/bracket`` prim unless given.

Distance convention
    Grid nodes sit at ``region_min + index * resolution``; a node is occupied if its centre lies inside
    an obstacle (primitives/hulls) or a mesh surface sample rounds to it. The SDF is the EDT between
    node centres minus half a voxel (positive outside, negative inside), so it is accurate to about
    half a voxel; use a margin >= resolution/2. Points outside the grid report :data:`FAR` (free).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from .robot_model import sample_triangles

if TYPE_CHECKING:
    from .robot_model import ArmModel

__all__ = ["FAR", "VoxelSDF", "environment_from_usd", "CollisionChecker", "SphereSet"]

log = logging.getLogger(__name__)
FAR = 1.0e3  # distance reported outside the grid / with no obstacles (m)

SphereSet = tuple  # (centers (K,3), radii (K,)) in world (or in the TCP frame for ``attached``)


# ---------------------------------------------------------------------------------------------
# voxel SDF
# ---------------------------------------------------------------------------------------------
class VoxelSDF:
    """Occupancy grid + signed distance field over ``[region_min, region_max]`` (world, m).

    Fill it with :meth:`add_box`, :meth:`add_sphere`, :meth:`add_points`, :meth:`fill_local` or by
    writing :attr:`occupancy`; the field is (re)computed lazily on the next :meth:`distance` call.
    """

    def __init__(self, region_min: Sequence[float], region_max: Sequence[float], resolution: float = 0.01):
        self.resolution = float(resolution)
        self.origin = np.asarray(region_min, dtype=np.float64).reshape(3)
        hi = np.asarray(region_max, dtype=np.float64).reshape(3)
        if np.any(hi <= self.origin):
            raise ValueError("region_max must exceed region_min on every axis")
        self.shape = tuple(int(np.floor((hi[k] - self.origin[k]) / self.resolution + 1e-9)) + 1 for k in range(3))
        self.region_max = self.origin + (np.array(self.shape) - 1) * self.resolution
        self.occupancy = np.zeros(self.shape, dtype=bool)
        self._sdf: np.ndarray | None = None
        self.report: dict = {}

    # -- grid helpers -----------------------------------------------------------------------
    def node_coords(self, lo_idx: np.ndarray, hi_idx: np.ndarray) -> np.ndarray:
        """(nx,ny,nz,3) world coordinates of nodes ``lo_idx..hi_idx`` (inclusive)."""
        ax = [self.origin[k] + self.resolution * np.arange(lo_idx[k], hi_idx[k] + 1) for k in range(3)]
        return np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)

    def _index_box(self, lo: np.ndarray, hi: np.ndarray):
        """Inclusive node index range covering the world box ``[lo, hi]`` (None if outside)."""
        a = np.ceil((np.asarray(lo) - self.origin) / self.resolution - 1e-9).astype(np.int64)
        b = np.floor((np.asarray(hi) - self.origin) / self.resolution + 1e-9).astype(np.int64)
        a = np.maximum(a, 0)
        b = np.minimum(b, np.array(self.shape) - 1)
        if np.any(b < a):
            return None
        return a, b

    def _touch(self) -> None:
        self._sdf = None

    # -- rasterization ------------------------------------------------------------------------
    def fill_local(
        self,
        world_from_local: np.ndarray,
        local_min: Sequence[float] | None,
        local_max: Sequence[float] | None,
        inside: Callable[[np.ndarray], np.ndarray],
        chunk: int = 2_000_000,
    ) -> int:
        """Mark nodes whose centre, mapped into the local frame, satisfies ``inside(local (K,3))``.

        ``local_min/max`` bound the solid in its local frame (None = unbounded: test the whole grid).
        ``world_from_local`` may contain scale/shear (it is inverted as an affine map). Returns the
        number of nodes marked.
        """
        T = np.asarray(world_from_local, dtype=np.float64)
        if local_min is None or local_max is None:
            rng = (np.zeros(3, np.int64), np.array(self.shape) - 1)
        else:
            lmin, lmax = np.asarray(local_min, float), np.asarray(local_max, float)
            corners = np.array([[x, y, z] for x in (lmin[0], lmax[0]) for y in (lmin[1], lmax[1]) for z in (lmin[2], lmax[2])])
            w = corners @ T[:3, :3].T + T[:3, 3]
            rng = self._index_box(w.min(0), w.max(0))
            if rng is None:
                return 0
        a, b = rng
        Tinv = np.linalg.inv(T)
        n = 0
        # chunk along x to bound memory
        nyz = (b[1] - a[1] + 1) * (b[2] - a[2] + 1)
        step = max(1, chunk // max(1, nyz))
        for x0 in range(a[0], b[0] + 1, step):
            x1 = min(b[0], x0 + step - 1)
            lo = np.array([x0, a[1], a[2]])
            hi = np.array([x1, b[1], b[2]])
            P = self.node_coords(lo, hi)
            L = P.reshape(-1, 3) @ Tinv[:3, :3].T + Tinv[:3, 3]
            m = np.asarray(inside(L), dtype=bool).reshape(P.shape[:3])
            if m.any():
                self.occupancy[x0 : x1 + 1, a[1] : b[1] + 1, a[2] : b[2] + 1] |= m
                n += int(m.sum())
        self._touch()
        return n

    def add_box(self, center: Sequence[float], size: Sequence[float], rotation: np.ndarray | None = None) -> int:
        """Solid box (full edge lengths ``size``) centred at ``center`` with optional 3x3 ``rotation``."""
        T = np.eye(4)
        T[:3, 3] = center
        if rotation is not None:
            T[:3, :3] = rotation
        h = 0.5 * np.asarray(size, dtype=np.float64)
        return self.fill_local(T, -h, h, lambda L: np.all(np.abs(L) <= h + 1e-12, axis=1))

    def add_sphere(self, center: Sequence[float], radius: float) -> int:
        T = np.eye(4)
        T[:3, 3] = center
        r = float(radius)
        return self.fill_local(T, [-r] * 3, [r] * 3, lambda L: np.einsum("ij,ij->i", L, L) <= r * r)

    def add_points(self, points: np.ndarray) -> int:
        """Mark the node nearest to each world point inside the grid (surface rasterization)."""
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        idx = np.rint((P - self.origin) / self.resolution).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        idx = idx[ok]
        if len(idx):
            self.occupancy[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            self._touch()
        return int(ok.sum())

    def add_triangles(self, tris_world: np.ndarray) -> int:
        """Rasterize triangle surfaces (T,3,3): cull to the grid, sample at <= half a voxel."""
        tris = np.asarray(tris_world, dtype=np.float64).reshape(-1, 3, 3)
        lo = tris.min(axis=1)
        hi = tris.max(axis=1)
        pad = self.resolution
        keep = np.all((hi >= self.origin - pad) & (lo <= self.region_max + pad), axis=1)
        tris = tris[keep]
        n = 0
        for pts in sample_triangles(tris, 0.5 * self.resolution):
            n += self.add_points(pts)
        return int(keep.sum())

    def add_convex_hull(self, points_world: np.ndarray) -> int:
        """Solid convex hull of ``points_world`` (falls back to surface points if degenerate)."""
        P = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        try:
            hull = ConvexHull(P)
        except Exception:
            return self.add_points(P)
        eq = hull.equations
        tol = 1e-9
        return self.fill_local(np.eye(4), P.min(0), P.max(0), lambda L: np.all(L @ eq[:, :3].T + eq[:, 3] <= tol, axis=1))

    # -- field --------------------------------------------------------------------------------
    def __getstate__(self) -> dict:  # pickled (planner.LAB_PLAN_DUMP) without the field: rebuilt from occupancy on use
        d = dict(self.__dict__)
        d["_sdf"] = None
        return d

    @property
    def sdf(self) -> np.ndarray:
        """Signed distance per node (float32, m): > 0 free, < 0 inside."""
        if self._sdf is None:
            self._compute()
        return self._sdf

    def _compute(self) -> None:
        t0 = time.perf_counter()
        occ = self.occupancy
        h = self.resolution
        if not occ.any():
            self._sdf = np.full(self.shape, FAR, dtype=np.float32)
        else:
            out = ndimage.distance_transform_edt(~occ, sampling=h).astype(np.float32)
            sdf = out - 0.5 * h
            if (~occ).any():
                inn = ndimage.distance_transform_edt(occ, sampling=h).astype(np.float32)
                sdf[occ] = -(inn[occ] - 0.5 * h)
            else:
                sdf[:] = -FAR
            self._sdf = sdf
        self.report["edt_s"] = time.perf_counter() - t0

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Trilinear signed distance (m) at world ``points`` (..., 3); :data:`FAR` outside the grid."""
        P = np.asarray(points, dtype=np.float64)
        shp = P.shape[:-1]
        P = P.reshape(-1, 3)
        sdf = self.sdf
        g = (P - self.origin) / self.resolution
        nx, ny, nz = self.shape
        inside = np.all((g >= 0) & (g <= np.array([nx - 1, ny - 1, nz - 1])), axis=1)
        out = np.full(len(P), FAR, dtype=np.float64)
        if inside.any():
            gi = g[inside]
            i0 = np.minimum(np.floor(gi).astype(np.int64), np.array([max(nx - 2, 0), max(ny - 2, 0), max(nz - 2, 0)]))
            f = gi - i0
            i1 = np.minimum(i0 + 1, np.array([nx - 1, ny - 1, nz - 1]))
            flat = sdf.reshape(-1)
            sy, sx = nz, ny * nz
            x0, y0, z0 = i0[:, 0] * sx, i0[:, 1] * sy, i0[:, 2]
            x1, y1, z1 = i1[:, 0] * sx, i1[:, 1] * sy, i1[:, 2]
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            c00 = flat[x0 + y0 + z0] * (1 - fx) + flat[x1 + y0 + z0] * fx
            c10 = flat[x0 + y1 + z0] * (1 - fx) + flat[x1 + y1 + z0] * fx
            c01 = flat[x0 + y0 + z1] * (1 - fx) + flat[x1 + y0 + z1] * fx
            c11 = flat[x0 + y1 + z1] * (1 - fx) + flat[x1 + y1 + z1] * fx
            out[inside] = (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
        return out.reshape(shp)

    def occupied(self, points: np.ndarray) -> np.ndarray:
        """Nearest-node occupancy at world ``points`` (False outside the grid)."""
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        idx = np.rint((P - self.origin) / self.resolution).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        out = np.zeros(len(P), bool)
        out[ok] = self.occupancy[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out


# ---------------------------------------------------------------------------------------------
# USD -> VoxelSDF
# ---------------------------------------------------------------------------------------------
def _gf_to_np(m) -> np.ndarray:
    """Gf.Matrix4d (row-vector convention) -> 4x4 numpy (column-vector convention)."""
    return np.array(m, dtype=np.float64).T


_AXIS = {"X": 0, "Y": 1, "Z": 2}


def _cyl_inside(axis: int, radius: float, half_h: float):
    o = [k for k in range(3) if k != axis]

    def f(L):
        return (np.abs(L[:, axis]) <= half_h) & (L[:, o[0]] ** 2 + L[:, o[1]] ** 2 <= radius * radius)

    return f


def _capsule_inside(axis: int, radius: float, half_h: float):
    def f(L):
        a = np.clip(L[:, axis], -half_h, half_h)
        d = L.copy()
        d[:, axis] -= a
        return np.einsum("ij,ij->i", d, d) <= radius * radius

    return f


def _cone_inside(axis: int, radius: float, half_h: float):
    o = [k for k in range(3) if k != axis]

    def f(L):
        t = (half_h - L[:, axis]) / (2 * half_h)  # 0 at apex (+h/2), 1 at base (-h/2)
        rr = radius * t
        return (t >= 0) & (t <= 1) & (L[:, o[0]] ** 2 + L[:, o[1]] ** 2 <= rr * rr)

    return f


def _triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate polygon faces -> (T,3) vertex indices (vectorized)."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if len(counts) == 0:
        return np.zeros((0, 3), np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)  # 0..ntri-1 within face
    s = starts[face]
    return np.stack([indices[s], indices[s + 1 + k], indices[s + 2 + k]], axis=1)


def _is_convex_point_set(P: np.ndarray) -> bool:
    """True if every point lies on the boundary of its convex hull (a convex surface mesh)."""
    try:
        hull = ConvexHull(P)
    except Exception:
        return False
    ext = float(np.max(P.max(0) - P.min(0)))
    tol = 1e-5 * max(ext, 1e-3) + 1e-7
    d = P @ hull.equations[:, :3].T + hull.equations[:, 3]  # <= 0 inside
    return bool(np.all(d.max(axis=1) >= -tol))


def environment_from_usd(
    stage_path,
    region_min: Sequence[float],
    region_max: Sequence[float],
    resolution: float = 0.01,
    exclude_prefixes: Iterable[str] = ("/World/Bench/left_arm", "/World/Bench/right_arm", "/World/Props"),
    world_from_stage: np.ndarray | None = None,
    *,
    bracket_path: str = "/World/Bench/bracket",
    convex_fill_max_points: int = 5000,
    verbose: bool = False,
) -> VoxelSDF:
    """Rasterize every ``UsdPhysics.CollisionAPI`` prim of a stage into a :class:`VoxelSDF` (world).

    ``stage_path`` is a path or an already open ``Usd.Stage``. ``world_from_stage`` (4x4) defaults to
    the inverse of ``bracket_path``'s local-to-world transform (= the bench ``world`` frame). Prims
    under ``exclude_prefixes`` and prims with ``physics:collisionEnabled = false`` are skipped;
    instance proxies are traversed. Primitives (Cube/Sphere/Cylinder/Capsule/Cone) fill solid with
    their full local-to-world transform (incl. scale); a Plane fills its infinite back half-space.
    Meshes fill their convex hull when ``physics:approximation`` is convexHull (boundingCube /
    boundingSphere fill those bounds), or when small (<= ``convex_fill_max_points``) and convex;
    otherwise their triangles are culled to the region and their surfaces sampled at <= half a voxel.

    The returned grid has its SDF computed; ``sdf.report`` holds counts and timings.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    t0 = time.perf_counter()
    stage = stage_path if isinstance(stage_path, Usd.Stage) else Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise FileNotFoundError(stage_path)
    t_open = time.perf_counter() - t0
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    if world_from_stage is None:
        br = stage.GetPrimAtPath(bracket_path)
        if not br.IsValid():
            raise ValueError(f"{bracket_path} not found; pass world_from_stage explicitly")
        world_from_stage = np.linalg.inv(_gf_to_np(cache.GetLocalToWorldTransform(br)))
    W = np.asarray(world_from_stage, dtype=np.float64)
    excl = tuple(exclude_prefixes)
    grid = VoxelSDF(region_min, region_max, resolution)
    counts: dict[str, int] = {}
    skipped = {"excluded": 0, "disabled": 0, "unsupported": 0, "outside": 0}
    tri_total = tri_kept = 0
    t1 = time.perf_counter()

    def bump(k):
        counts[k] = counts.get(k, 0) + 1

    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = prim.GetPath().pathString
        if any(path == e or path.startswith(e.rstrip("/") + "/") for e in excl):
            skipped["excluded"] += 1
            continue
        en = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if en is not None and not en:
            skipped["disabled"] += 1
            continue
        if not prim.IsA(UsdGeom.Gprim):
            skipped["unsupported"] += 1
            continue
        T = W @ _gf_to_np(cache.GetLocalToWorldTransform(prim))
        n = -1
        if prim.IsA(UsdGeom.Cube):
            h = 0.5 * float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
            n = grid.fill_local(T, [-h] * 3, [h] * 3, lambda L, h=h: np.all(np.abs(L) <= h, axis=1))
            bump("Cube")
        elif prim.IsA(UsdGeom.Sphere):
            r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
            n = grid.fill_local(T, [-r] * 3, [r] * 3, lambda L, r=r: np.einsum("ij,ij->i", L, L) <= r * r)
            bump("Sphere")
        elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cone):
            g = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else (UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cone(prim))
            ax = _AXIS[str(g.GetAxisAttr().Get() or "Z")]
            r = float(g.GetRadiusAttr().Get() or 1.0)
            hh = 0.5 * float(g.GetHeightAttr().Get() or 2.0)
            ext = np.full(3, r)
            if prim.IsA(UsdGeom.Capsule):
                ext[ax] = hh + r
                fn = _capsule_inside(ax, r, hh)
                bump("Capsule")
            else:
                ext[ax] = hh
                fn = _cyl_inside(ax, r, hh) if prim.IsA(UsdGeom.Cylinder) else _cone_inside(ax, r, hh)
                bump("Cylinder" if prim.IsA(UsdGeom.Cylinder) else "Cone")
            n = grid.fill_local(T, -ext, ext, fn)
        elif hasattr(UsdGeom, "Plane") and prim.IsA(UsdGeom.Plane):
            ax = _AXIS[str(UsdGeom.Plane(prim).GetAxisAttr().Get() or "Z")]
            n = grid.fill_local(T, None, None, lambda L, ax=ax: L[:, ax] <= 0.0)
            bump("Plane")
        elif prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            if pts is None or len(pts) == 0:
                skipped["unsupported"] += 1
                continue
            P = np.asarray(pts, dtype=np.float64)
            Pw = P @ T[:3, :3].T + T[:3, 3]
            approx = None
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none")
            lo, hi = Pw.min(0), Pw.max(0)
            if np.any(hi < grid.origin - resolution) or np.any(lo > grid.region_max + resolution):
                skipped["outside"] += 1
                bump("Mesh")
                continue
            if approx == "boundingCube":
                plo, phi = P.min(0), P.max(0)
                n = grid.fill_local(T, plo, phi, lambda L, a=plo, b=phi: np.all((L >= a) & (L <= b), axis=1))
                bump("Mesh(boundingCube)")
            elif approx == "boundingSphere":
                c = 0.5 * (lo + hi)
                n = grid.add_sphere(c, float(np.linalg.norm(Pw - c, axis=1).max()))
                bump("Mesh(boundingSphere)")
            elif approx == "convexHull" or (len(P) <= convex_fill_max_points and _is_convex_point_set(Pw)):
                n = grid.add_convex_hull(Pw)
                bump("Mesh(hull)")
            else:
                tri = _triangulate(mesh.GetFaceVertexCountsAttr().Get() or [], mesh.GetFaceVertexIndicesAttr().Get() or [])
                tri_total += len(tri)
                tri_kept += grid.add_triangles(Pw[tri])
                bump("Mesh(surface)")
        else:
            skipped["unsupported"] += 1
            log.warning("environment_from_usd: unsupported collider type %s at %s", prim.GetTypeName(), path)
            continue
        if n == 0:
            skipped["outside"] += 1
    t_raster = time.perf_counter() - t1
    _ = grid.sdf  # compute now so the timing is reported
    grid.report.update(
        {
            "prims": counts,
            "skipped": skipped,
            "triangles_total": tri_total,
            "triangles_in_region": tri_kept,
            "occupied_nodes": int(grid.occupancy.sum()),
            "grid_shape": grid.shape,
            "open_s": t_open,
            "raster_s": t_raster,
            "total_s": time.perf_counter() - t0,
            "world_from_stage": W.tolist(),
        }
    )
    msg = (
        f"environment_from_usd: {sum(counts.values())} colliders {counts}, skipped {skipped}, "
        f"{tri_kept}/{tri_total} mesh triangles in region, {grid.report['occupied_nodes']} occupied of "
        f"{np.prod(grid.shape)} nodes {grid.shape}; open {t_open:.2f} s, raster {t_raster:.2f} s, "
        f"EDT {grid.report['edt_s']:.2f} s, total {grid.report['total_s']:.2f} s"
    )
    log.info(msg)
    if verbose:
        print(msg)
    return grid


# ---------------------------------------------------------------------------------------------
# sphere collision checker
# ---------------------------------------------------------------------------------------------
def _as_spheres(s) -> tuple[np.ndarray, np.ndarray] | None:
    if s is None:
        return None
    c, r = s
    c = np.asarray(c, dtype=np.float64).reshape(-1, 3)
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), (len(c),)).astype(np.float64)
    if len(c) == 0:
        return None
    return c, r


def _min_pair_distance(A: np.ndarray, ra: np.ndarray, B: np.ndarray, rb: np.ndarray, cull: float = 0.05) -> np.ndarray:
    """min over (a, b) of |A_a - B_b| - ra - rb; A (M,Ka,3), B (Kb,3) or (M,Kb,3) -> (M,).

    Static ``B`` (Kb,3) is first culled to the spheres within ``cull`` of the batch's bounding box
    (exact for any distance below ``cull``; larger distances are reported as ``cull`` or more)."""
    if B.ndim == 2:
        lo = (A - ra[None, :, None]).reshape(-1, 3).min(0)
        hi = (A + ra[None, :, None]).reshape(-1, 3).max(0)
        gap = np.maximum(np.maximum(lo - B, B - hi), 0.0)
        keep = np.linalg.norm(gap, axis=1) - rb < cull
        if not keep.any():
            return np.full(A.shape[0], max(cull, float((np.linalg.norm(gap, axis=1) - rb).min())))
        B, rb = B[keep], rb[keep]
        B = B[None]
    # |a-b|^2 = |a|^2 + |b|^2 - 2 a.b (BLAS matmul instead of an (M,Ka,Kb,3) difference array)
    d2 = np.einsum("mki,mki->mk", A, A)[:, :, None] + np.einsum("mki,mki->mk", B, B)[:, None, :] - 2.0 * (A @ np.swapaxes(B, 1, 2))
    d = np.sqrt(np.maximum(d2, 0.0)) - ra[None, :, None] - rb[None, None, :]
    return d.reshape(d.shape[0], -1).min(axis=1)


@dataclass
class CollisionChecker:
    """Sphere-model collision checks for one arm (all positions in world, metres).

    - ``margin``: required clearance (m) against the environment, ``other_spheres`` and ``dynamic``.
    - ``self_margin``: required clearance between non-adjacent link groups of this arm and between the
      attached object and links ``attach_check_links`` (spheres already over-approximate the links).
    - The fixed base ``link0`` is not checked against the environment (it is bolted to the bracket).
    - Self-collision pairs: link groups (links joined by fixed joints form one group) at least two
      movable joints apart, except the two fingers vs each other and ``allowed_pairs``. The default
      ``allowed_pairs`` are the structurally constant-gap pairs across one bearing (link0-link2 at
      joint2, link3-link5 at joint4, link4-hand at the wrist: 10-17 mm mesh gap in every configuration,
      which the conservative spheres always overlap).

    Per-query arguments (all optional): ``finger_q`` (m, per-finger travel), ``other_spheres`` =
    ``(centers (K,3), radii (K,))`` of the other arm (static during a plan), ``dynamic`` = the same
    for extra world obstacles (e.g. the perceived object to avoid), ``attached`` = ``(centers (K,3) in
    the hand_tcp frame, radii (K,))`` for a grasped object (checked vs env, other, dynamic and links
    up to link4), ``ignore_env`` to skip the SDF.
    """

    arm: "ArmModel"
    env: VoxelSDF | None = None
    margin: float = 0.01
    self_margin: float = 0.0
    allowed_pairs: Sequence[tuple[str, str]] = (("link0", "link2"), ("link3", "link5"), ("link4", "hand"))
    attach_check_links: Sequence[str] = ("link0", "link1", "link2", "link3", "link4")
    check_base_vs_env: bool = False
    _pairs: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        arm = self.arm
        L = len(arm.link_names)
        # movable-joint distance between links (fixed joints weigh 0)
        adj = [[] for _ in range(L)]
        for jt in arm.joints:
            w = 0 if jt.type == "fixed" else 1
            adj[jt.parent].append((jt.child, w))
            adj[jt.child].append((jt.parent, w))
        dist = np.full((L, L), 10**6, dtype=np.int64)
        for s in range(L):
            dist[s, s] = 0
            todo = [s]
            while todo:
                u = todo.pop()
                for v, w in adj[u]:
                    if dist[s, u] + w < dist[s, v]:
                        dist[s, v] = dist[s, u] + w
                        todo.append(v)
        self.link_distance = dist
        fingers = {arm.link_index[n] for n in ("left_finger", "right_finger") if n in arm.link_index}
        allowed = {frozenset((arm.link_index[a], arm.link_index[b])) for a, b in self.allowed_pairs}
        sl = arm.sphere_link
        ia, ib = np.triu_indices(len(sl), k=1)
        la, lb = sl[ia], sl[ib]
        ok = dist[la, lb] >= 2
        ok &= ~(np.isin(la, list(fingers)) & np.isin(lb, list(fingers)))
        if allowed:
            ok &= np.array([frozenset((a, b)) not in allowed for a, b in zip(la, lb)], dtype=bool)
        self._pairs = np.stack([ia[ok], ib[ok]], axis=1)
        self.self_link_pairs = sorted({(arm.link_names[a], arm.link_names[b]) for a, b in zip(la[ok], lb[ok])})
        self._env_idx = np.arange(len(sl)) if self.check_base_vs_env else np.nonzero(sl != 0)[0]
        # contact phases (ignore_env="fingers"): the fingers (and a held object) work inside a fixture, cleared by the
        # caller from the perceived height map; every other link is still checked against the lab map
        fl = [arm.link_index[n] for n in ("left_finger", "right_finger") if n in arm.link_index]
        self._env_idx_contact = self._env_idx[~np.isin(sl[self._env_idx], fl)]
        att = {arm.link_index[n] for n in self.attach_check_links if n in arm.link_index}
        self._attach_idx = np.nonzero(np.isin(sl, list(att)))[0]

    # -- core ---------------------------------------------------------------------------------
    def terms_batch(self, Q, finger_q=0.04, other_spheres=None, attached=None, dynamic=None, ignore_env=False) -> dict[str, np.ndarray]:
        """Per-term minimum surface distances (m) for configurations ``Q`` (M,6): keys ``env``,
        ``other``, ``dynamic``, ``self``, ``attached_env``, ``attached_other``, ``attached_dynamic``,
        ``attached_self`` (only the terms that apply). ``ignore_env``: True = no lab-map terms at all; "fingers" =
        contact phase: the lab map is checked for every link but the two fingers, and not for the held object."""
        arm = self.arm
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 6)
        T = arm.link_transforms(Q, finger_q)
        C = arm.spheres_world_batch(Q, T=T)
        r = arm.sphere_radii
        out: dict[str, np.ndarray] = {}
        contact = ignore_env == "fingers"
        if self.env is not None and (contact or not ignore_env):
            e = self._env_idx_contact if contact else self._env_idx
            out["env"] = (self.env.distance(C[:, e]) - r[e][None]).min(axis=1)
        other = _as_spheres(other_spheres)
        dyn = _as_spheres(dynamic)
        if other is not None:
            out["other"] = _min_pair_distance(C, r, *other)
        if dyn is not None:
            out["dynamic"] = _min_pair_distance(C, r, *dyn)
        if len(self._pairs):
            pa, pb = self._pairs[:, 0], self._pairs[:, 1]
            out["self"] = (np.linalg.norm(C[:, pa] - C[:, pb], axis=-1) - (r[pa] + r[pb])[None]).min(axis=1)
        att = _as_spheres(attached)
        if att is not None:
            ac, ar = att
            Tt = T[:, arm.tcp_index]
            A = np.einsum("mij,kj->mki", Tt[:, :3, :3], ac) + Tt[:, None, :3, 3]
            if self.env is not None and not ignore_env:  # contact phases: the held object meets its fixture
                out["attached_env"] = (self.env.distance(A) - ar[None]).min(axis=1)
            if other is not None:
                out["attached_other"] = _min_pair_distance(A, ar, *other)
            if dyn is not None:
                out["attached_dynamic"] = _min_pair_distance(A, ar, *dyn)
            if len(self._attach_idx):
                k = self._attach_idx
                out["attached_self"] = _min_pair_distance(A, ar, C[:, k], r[k])
        return out

    def in_collision_batch(self, Q, finger_q=0.04, other_spheres=None, attached=None, ignore_env=False, dynamic=None) -> np.ndarray:
        """(M,) bool: configuration violates ``margin`` (``self_margin`` for self/attached-self)."""
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 6)
        terms = self.terms_batch(Q, finger_q, other_spheres, attached, dynamic, ignore_env)
        hit = np.zeros(len(Q), dtype=bool)
        for k, v in terms.items():
            hit |= v < (self.self_margin if k in ("self", "attached_self") else self.margin)
        return hit

    def clearance_batch(self, Q, finger_q=0.04, other_spheres=None, attached=None, ignore_env=False, dynamic=None) -> np.ndarray:
        """(M,) smallest surface distance (m) over all applicable terms (FAR if none apply)."""
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 6)
        terms = self.terms_batch(Q, finger_q, other_spheres, attached, dynamic, ignore_env)
        out = np.full(len(Q), FAR)
        for v in terms.values():
            out = np.minimum(out, v)
        return out

    def in_collision(self, q, finger_q=0.04, other_spheres=None, attached=None, ignore_env=False, dynamic=None) -> bool:
        return bool(self.in_collision_batch(np.asarray(q, dtype=np.float64).reshape(1, 6), finger_q, other_spheres, attached, ignore_env, dynamic)[0])

    def clearance(self, q, finger_q=0.04, other_spheres=None, attached=None, ignore_env=False, dynamic=None) -> float:
        return float(self.clearance_batch(np.asarray(q, dtype=np.float64).reshape(1, 6), finger_q, other_spheres, attached, ignore_env, dynamic)[0])
