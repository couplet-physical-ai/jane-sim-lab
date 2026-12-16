"""Dual-arm coordination helpers (numpy only): the synchronized arm-arm check and swept volumes.

What
    - :func:`sample_traj`: positions of a :class:`~openyam_bench.control.trajectory.Trajectory` at many times
      (vectorized cubic Hermite, the same interpolation the server streams), clamped to its ends.
    - :class:`ArmTimeline`: one arm's collision spheres (links + an attached/carried object) along its trajectory,
      sampled on a fixed time grid ``h``.
    - :func:`sync_clearance`: arm-arm clearance over the synchronized timeline of two :class:`ArmTimeline` (the
      second one started ``delay_steps`` grid steps later); :func:`find_delay` scans start delays for the first
      one that keeps the arms ``margin`` apart over the whole timeline.
    - :func:`swept_sdf` + :class:`UnionSDF`: the union of an arm's spheres along its path as a voxel SDF, merged with
      the lab map so the other arm can be re-planned around it (the checker only calls ``env.distance``).

Units and frames
    Metres, seconds, bench ``world`` frame (as :mod:`lab_autonomy.collision`).

No limits
    Nothing here clamps or rejects a motion by itself: it reports clearances; the caller (Transfer.parallel)
    decides to delay, re-plan or run sequentially.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .collision import FAR, VoxelSDF

__all__ = ["sample_traj", "ArmTimeline", "sync_clearance", "find_delay", "swept_spheres", "swept_sdf", "UnionSDF",
           "delayed", "grid_step"]


def sample_traj(traj, t) -> np.ndarray:
    """(len(t), dof) positions of ``traj`` at times ``t`` (cubic Hermite on its knots; clamped to the ends)."""
    t = np.atleast_1d(np.asarray(t, float))
    ts = np.asarray(traj.times, float)
    P = np.asarray(traj.positions, float)
    if len(ts) == 1:
        return np.repeat(P[:1], len(t), axis=0)
    V = np.asarray(traj.velocities, float)
    tc = np.clip(t, ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, tc, side="right") - 1, 0, len(ts) - 2)
    h = (ts[i + 1] - ts[i])[:, None]
    s = (tc[:, None] - ts[i][:, None]) / h
    s2, s3 = s * s, s * s * s
    q = (2 * s3 - 3 * s2 + 1) * P[i] + (s3 - 2 * s2 + s) * V[i] * h + (-2 * s3 + 3 * s2) * P[i + 1] + (s3 - s2) * V[i + 1] * h
    return q


def delayed(traj, delay: float):
    """``traj`` started ``delay`` seconds later: the arm holds its start configuration until then."""
    from openyam_bench.control.trajectory import Trajectory

    if delay <= 1e-9:
        return traj
    t = np.concatenate([[0.0], np.asarray(traj.times, float) - traj.times[0] + delay])
    P = np.vstack([traj.positions[:1], traj.positions])
    V = np.vstack([np.zeros((1, traj.positions.shape[1])), traj.velocities])
    return Trajectory(t, P, V)


def grid_step(trajs, lever: np.ndarray, res: float = 0.003, frame_dt: float = 1.0 / 30.0) -> float:
    """Time step on which no collision sphere of any arm moves more than ``res`` (at most one executor frame).
    ``lever`` (6,): metres of sphere travel per rad of each joint (ArmPlanner._lever)."""
    speed = 0.0
    for tr in trajs:
        if tr is None:
            continue
        v = np.max(np.abs(np.asarray(tr.velocities, float)), axis=0) if len(tr.times) > 1 else np.zeros(6)
        # the knots' finite-difference speed bounds the Hermite segments' too (dense trajectories)
        if len(tr.times) > 1:
            fd = np.max(np.abs(np.diff(tr.positions, axis=0)) / np.diff(tr.times)[:, None], axis=0)
            v = np.maximum(v, fd)
        speed = max(speed, float(np.sum(lever * v)))
    if speed <= 1e-9:
        return frame_dt
    return float(min(frame_dt, res / speed))


@dataclass
class ArmTimeline:
    """Collision spheres of one arm along a trajectory, on the grid ``k * h`` (k = 0..n-1, the last = at rest)."""

    centers: np.ndarray  # (n, K, 3)
    radii: np.ndarray  # (K,)
    h: float
    q: np.ndarray  # (n, 6)

    @classmethod
    def build(cls, model, traj, h: float, *, finger_q: float = 0.04, attached=None, delay: float = 0.0) -> "ArmTimeline":
        T = float(traj.duration) + delay
        n = int(np.ceil(T / h - 1e-9)) + 1
        t = np.arange(n) * h - delay
        Q = sample_traj(traj, t)
        return cls.from_q(model, Q, h, finger_q=finger_q, attached=attached)

    @classmethod
    def from_q(cls, model, Q, h: float, *, finger_q: float = 0.04, attached=None) -> "ArmTimeline":
        Q = np.asarray(Q, float).reshape(-1, 6)
        Tl = model.link_transforms(Q, finger_q)
        C = model.spheres_world_batch(Q, finger_q, T=Tl)
        r = np.asarray(model.sphere_radii, float)
        if attached is not None:
            ac, ar = attached
            ac = np.asarray(ac, float).reshape(-1, 3)
            ar = np.broadcast_to(np.asarray(ar, float), (len(ac),))
            if len(ac):
                Tt = Tl[:, model.tcp_index]
                A = np.einsum("mij,kj->mki", Tt[:, :3, :3], ac) + Tt[:, None, :3, 3]
                C = np.concatenate([C, A], axis=1)
                r = np.concatenate([r, ar])
        return cls(C, r, float(h), Q)

    @property
    def n(self) -> int:
        return int(self.centers.shape[0])

    @property
    def boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-sample bounding box (lo (n,3), hi (n,3)) of all spheres (cached)."""
        if getattr(self, "_boxes", None) is None:
            self._boxes = ((self.centers - self.radii[None, :, None]).min(1), (self.centers + self.radii[None, :, None]).max(1))
        return self._boxes

    def at(self, k: np.ndarray) -> np.ndarray:
        """Spheres at grid indices ``k`` (clamped: before the start = start, after the end = at rest)."""
        return self.centers[np.clip(k, 0, self.n - 1)]


def _pair_min(a: ArmTimeline, ia: np.ndarray, b: ArmTimeline, ib: np.ndarray, *, stop_below: float | None = None,
              chunk: int = 128, cull: float = 0.05) -> np.ndarray:
    """(M,) min surface distance between ``a``'s spheres at samples ``ia`` and ``b``'s at ``ib`` (clamped indices).
    Pairs whose bounding boxes are >= ``cull`` apart report the box gap (a lower bound). ``stop_below``: return as
    soon as a value below it is found (the rest stays at +FAR)."""
    ia = np.clip(ia, 0, a.n - 1)
    ib = np.clip(ib, 0, b.n - 1)
    (alo, ahi), (blo, bhi) = a.boxes, b.boxes
    gap = np.linalg.norm(np.maximum(np.maximum(alo[ia] - bhi[ib], blo[ib] - ahi[ia]), 0.0), axis=1)
    out = gap.copy()
    close = np.nonzero(gap < cull)[0]
    ra, rb = a.radii, b.radii
    for s in range(0, len(close), chunk):
        k = close[s:s + chunk]
        A, B = a.centers[ia[k]], b.centers[ib[k]]
        d2 = np.einsum("mki,mki->mk", A, A)[:, :, None] + np.einsum("mki,mki->mk", B, B)[:, None, :] - 2.0 * (A @ np.swapaxes(B, 1, 2))
        d = np.sqrt(np.maximum(d2, 0.0)) - ra[None, :, None] - rb[None, None, :]
        out[k] = d.reshape(len(k), -1).min(axis=1)
        if stop_below is not None and out[k].min() < stop_below:
            out[close[s + chunk:]] = FAR
            break
    return out


def sync_clearance(a: ArmTimeline, b: ArmTimeline, delay_steps: int = 0, *, stop_below: float | None = None, stride: int = 1) -> np.ndarray:
    """Arm-arm clearance (m) at every ``stride``-th grid step of the joint timeline, ``b`` started ``delay_steps``
    steps after ``a`` (both hold their start before they start and their end after they finish)."""
    n = max(a.n, delay_steps + b.n)
    k = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    return _pair_min(a, k, b, k - delay_steps, stop_below=stop_below)


def find_delay(a: ArmTimeline, b: ArmTimeline, margin: float, *, step_s: float = 1.0 / 30.0, max_s: float | None = None):
    """Smallest start delay of ``b`` (multiples of ``step_s``, up to ``max_s`` = a's duration by default) that keeps
    the arms ``margin`` apart over the whole timeline: ``(delay_s, min_clearance)`` or ``(None, best_seen)``.
    Each candidate is first screened on every 4th sample (a subset: any value below the margin rejects it), then
    checked on every sample."""
    h = a.h
    stride = max(1, int(round(step_s / h)))
    kmax = int(np.ceil(((a.n - 1) * h if max_s is None else max_s) / h))
    best = -FAR
    for k in list(range(stride, kmax + 1, stride)) + ([kmax] if kmax % stride else []):
        d = float(sync_clearance(a, b, k, stop_below=margin, stride=4).min())
        if d >= margin:
            d = float(sync_clearance(a, b, k, stop_below=margin).min())
            if d >= margin:
                return k * h, d
        best = max(best, d)
    return None, best


def swept_spheres(model, traj, h: float, *, finger_q: float = 0.04, attached=None, inflate: float = 0.0):
    """All of an arm's spheres along ``traj`` sampled every ``h`` s: ``(centers (N,3), radii (N,))``."""
    tl = ArmTimeline.build(model, traj, h, finger_q=finger_q, attached=attached)
    C = tl.centers.reshape(-1, 3)
    r = np.tile(tl.radii, tl.n) + inflate
    return C, r


def swept_sdf(centers: np.ndarray, radii: np.ndarray, *, res: float = 0.01, pad: float = 0.05) -> VoxelSDF:
    """Voxel SDF of the union of spheres (each inflated by half a voxel, so the field never under-reports)."""
    C = np.asarray(centers, float).reshape(-1, 3)
    r = np.asarray(radii, float).reshape(-1) + 0.5 * res
    # de-duplicate near-identical spheres (the arm at rest, slow segments)
    key = np.c_[np.round(C / (0.25 * res)), np.round(r / (0.25 * res))]
    _, u = np.unique(key, axis=0, return_index=True)
    C, r = C[u], r[u]
    lo = (C - r[:, None]).min(0) - pad
    hi = (C + r[:, None]).max(0) + pad
    g = VoxelSDF(lo, hi, res)
    occ = g.occupancy
    for c, rr in zip(C, r):
        a = np.maximum(np.ceil((c - rr - g.origin) / res - 1e-9).astype(int), 0)
        b = np.minimum(np.floor((c + rr - g.origin) / res + 1e-9).astype(int), np.array(g.shape) - 1)
        if np.any(b < a):
            continue
        xs = g.origin[0] + res * np.arange(a[0], b[0] + 1) - c[0]
        ys = g.origin[1] + res * np.arange(a[1], b[1] + 1) - c[1]
        zs = g.origin[2] + res * np.arange(a[2], b[2] + 1) - c[2]
        m = xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2 <= rr * rr
        occ[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] |= m
    g._touch()
    return g


class UnionSDF:
    """Signed distance to the union of several fields (``distance`` = elementwise min): the lab map + a swept volume."""

    def __init__(self, *fields):
        self.fields = [f for f in fields if f is not None]

    def distance(self, points: np.ndarray) -> np.ndarray:
        out = None
        for f in self.fields:
            d = f.distance(points)
            out = d if out is None else np.minimum(out, d)
        return out if out is not None else np.full(np.asarray(points).shape[:-1], FAR)
