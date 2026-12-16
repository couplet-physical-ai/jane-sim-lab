"""Collision-free joint-space planning for one OpenYAM arm.

What
    :class:`ArmPlanner` wraps a :class:`~lab_autonomy.collision.CollisionChecker` and the
    openyam_bench :class:`~openyam_bench.control.kinematics.Chain` (``link0`` -> ``hand_tcp``):

    - :meth:`ArmPlanner.plan`: straight joint segment if free, else RRT-Connect in R^6, then randomized
      shortcutting and redundant-node pruning. Deterministic: the same inputs and ``seed`` give the same path on any
      machine and any load. The budget is counted in iterations (``timeout`` x :data:`ITERS_PER_S`) and shortcut tries,
      never in wall time (wall time is only a 10x safety net, see :data:`WALL_SAFETY`).
    - :meth:`ArmPlanner.ik`: collision-free IK closest to a seed (several seeds / restarts).
    - :meth:`ArmPlanner.cartesian`: straight TCP line (lerp + slerp) by seeded IK, collision-checked.
    - :meth:`ArmPlanner.time_parameterize`: rest-to-rest quintic (min-jerk) time scaling of every
      straight joint segment, respecting the caller's ``vmax``/``amax`` exactly, sampled at 100 Hz.
      The joint path is followed exactly (no corner cutting), so the collision-checked path stays valid.
    - :func:`blended_path` + :func:`time_optimal` (:meth:`ArmPlanner.retime`): no stop at the waypoints. Each
      corner of the planned path is rounded by a circular arc in joint space (tangent to both segments, its
      deviation from the corner <= ``max_dev`` rad), then the speed along that C1 path is the time-optimal one
      under per-joint ``vmax``/``amax`` (TOPP by reachability: backward pass of the largest controllable
      ``sdot^2`` at each grid point, forward pass taking the largest feasible ``sddot``; numpy, no toppra).
      :meth:`ArmPlanner.retime` re-checks every arc at the planner's collision resolution and shrinks (then
      drops: stop at the corner) the blends that collide.

Units and frames
    Joint angles in rad, poses in the bench ``world`` frame (``base_pose`` = ``link0`` in world), metres.

No limits
    The model has no joint limits; sampling is confined to +-pi boxes around start and goal (or the
    caller's ``sample_bounds``). Velocity/acceleration caps are inputs from the controls layer.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import time
from typing import Sequence

import numpy as np

from openyam_bench.control.kinematics import Chain
from openyam_bench.control.trajectory import Trajectory
from openyam_bench.geometry import Pose

from .collision import CollisionChecker

__all__ = ["ArmPlanner", "blended_path", "time_optimal", "BlendedPath", "ITERS_PER_S", "MIN_ITERS_PER_S", "WALL_SAFETY",
           "nearest_turn_goal", "GOAL_TURN_RULE", "GOAL_TURN_THRESHOLD", "GOAL_TURN_EVENT"]

log = logging.getLogger(__name__)

#: RRT-Connect iterations per second of the caller's ``timeout``. ``ArmPlanner.plan(timeout=T)`` runs at most
#: ``ceil(T * ITERS_PER_S)`` iterations: ``timeout`` stays the caller's unit of planning effort (idle-box seconds), but
#: the budget is a count, so a plan no longer depends on CPU speed or box load. Until 2026-11-14 the RRT stopped after
#: ``timeout`` WALL seconds, so the same seeded search failed on loaded recording boxes and succeeded on idle ones
#: (lab-day P1 900021: "no path within 12.0 s (1172 iterations)" on a 6-lane box; P5 "boat: over the side wall: no
#: path within 75.0 s (~10,200 iterations)" on a 7-server box). Calibrated on an idle g7.8xlarge (vla-data-8, one Isaac
#: server, teacher plans of P1 / P5 / P4b episodes; learning/data/DATASETS.md "Planner budget"): the fastest
#: bare-arm P1 plans ran 95-104 it/s, boat-context P4b / P5 plans 42-56 it/s, and the P5 side-wall plan 136 it/s even on a
#: loaded box, so this cap is above what the old wall budget reached on an idle box for every plan type seen.
ITERS_PER_S = 300.0
#: The slowest RRT iteration rate of a lab plan on the idle calibration box (heavy collision context: the boat carried,
#: the other arm's spheres; P4b boat plans: 42 it/s). Only the wall-clock safety net uses it.
MIN_ITERS_PER_S = 40.0
#: Wall-clock safety net: a call stops after WALL_SAFETY x (max_iters / MIN_ITERS_PER_S + shortcut_time) seconds, i.e.
#: 10x what its whole budget takes the slowest kind of lab plan on an idle box. Never meant to bind: if it does, the plan
#: depends on the machine again, so ``last_status`` says "WALL-TIME SAFETY CAP" and a warning is logged.
WALL_SAFETY = 10.0
_PLAN_LOG = "LAB_PLAN_LOG"  # env: append one JSON line per ArmPlanner.plan call to this file (debug / audit)
_PLAN_DUMP = "LAB_PLAN_DUMP"  # env: pickle every RRT plan (planner + arguments + stats) here (robots/tools/plan_replay.py)
_DUMPS = itertools.count()


def _digest(h, x, depth: int = 0) -> None:
    """Feed a stable, content-only description of ``x`` (arrays, numbers, strings, containers, SDF objects) into ``h``."""
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        h.update(f"nd{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    elif x is None or isinstance(x, (bool, int, float, str, np.generic)):
        h.update(repr(x).encode())
    elif isinstance(x, dict):
        h.update(b"{")
        for k in sorted(x, key=str):
            h.update(str(k).encode())
            _digest(h, x[k], depth + 1)
        h.update(b"}")
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            _digest(h, v, depth + 1)
        h.update(b"]")
    else:  # an SDF or another object: its type and its array / scalar / nested state (2 levels)
        h.update(type(x).__name__.encode())
        if depth < 3 and hasattr(x, "__dict__"):
            for k in sorted(vars(x)):
                v = vars(x)[k]
                if k.startswith("_sdf") or k == "report" or callable(v):
                    continue  # lazy caches / timings / functions: not part of the field's content
                h.update(k.encode())
                _digest(h, v, depth + 1)


def _sha(*xs) -> str:
    h = hashlib.sha1()
    for x in xs:
        _digest(h, x)
    return h.hexdigest()[:16]

_QV = 1.875  # peak velocity of the unit quintic 10s^3-15s^4+6s^5
_QA = 5.773502691896258  # peak acceleration of the unit quintic


def _wrap_to(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Equivalent angles closest to ``ref`` (same pose, smallest motion; not a limit)."""
    return ref + (q - ref + np.pi) % (2 * np.pi) - np.pi


#: Nearest-turn goal rule (:func:`nearest_turn_goal`): a fixed joint goal more than this far (rad) from the arm's start
#: on some joint is planned to the same angle a whole number of turns nearer. Since BAKEOFF A20 the sim's arm joints
#: are continuous, so a learned policy can leave a joint wound (|q| > 2 pi: DAgger 98_p4a_wound, left j6 6.619 rad);
#: the expert taking over must not then plan a stored goal (home, a taught pose) the long way, spinning a held object
#: through a full turn. Same pose, shorter motion: not a joint limit. Recorded per episode as ``goal_turn_rule``.
#: 2 pi - 0.35, not pi: the teacher's own plans swing the wrist roll up to 2.8 rad (P4a s6 'transport', 0.32 rad
#: short of pi) and its recordings move it over 4.2-4.6 rad (P2, P5), so a pi rule could change a teacher plan; at
#: 2 pi - 0.35 (Transfer.plan_and_go's one-turn rule since the carton fix) no teacher plan engages it (audited per
#: task and site, learning/data/dagger/README.md) and no planned joint motion is ever more than 2 pi - 0.35.
GOAL_TURN_THRESHOLD = 2 * math.pi - 0.35
GOAL_TURN_RULE = {"rule": "nearest_turn", "threshold_rad": GOAL_TURN_THRESHOLD, "version": 1}
GOAL_TURN_EVENT = "goal_nearest_turn"  # the routine's note when the rule changes a goal (count = ``goal_turn_engaged``)
_GOAL_TURN_LOG = "LAB_GOAL_TURN_LOG"  # env: append one JSON line per rule call (site, exact q0 / goal bits) to this file


def nearest_turn_goal(q_goal, q0, threshold: float | None = None) -> tuple[np.ndarray, list[int], list[int]]:
    """The joint goal to plan to from ``q0``: ``(q_goal', joints, turns)``.

    Every joint whose goal is more than ``threshold`` (default :data:`GOAL_TURN_THRESHOLD`) from ``q0`` gets the
    2 pi-equivalent angle nearest ``q0``: ``q_goal[j] - k 2 pi`` with ``k = round((q_goal[j] - q0[j]) / 2 pi)`` (any
    number of turns, either sign); ``joints`` / ``turns`` list those joints and their ``k``. When no joint is that far
    the goal comes back bit for bit (``np.asarray(q_goal, float)``, the input itself if it is already a float64 array)
    and ``joints == []``. The input is never modified. A pure function of (``q_goal``, ``q0``): same pose, never a
    limit (no clamp, no bound)."""
    thr = GOAL_TURN_THRESHOLD if threshold is None else float(threshold)
    qg = np.asarray(q_goal, dtype=np.float64)
    d = qg - np.asarray(q0, dtype=np.float64)
    far = np.abs(d) > thr
    if not far.any():
        return qg, [], []
    k = np.round(d / (2 * np.pi))
    far &= k != 0  # (only with a threshold below pi: a joint less than half a turn away is already nearest)
    if not far.any():
        return qg, [], []
    out = qg.copy()
    out[far] = qg[far] - k[far] * (2 * np.pi)
    return out, np.flatnonzero(far).tolist(), [int(v) for v in k[far]]


def log_goal_turn(site: str, side: str, label: str, q0, q_goal, joints) -> None:
    """``LAB_GOAL_TURN_LOG=<file>``: one JSON line per call of the rule at a planning call site, with the exact bits of
    ``q0`` / ``q_goal`` (float.hex) so the rule can be re-evaluated offline (determinism audit). Logging only."""
    fn = os.environ.get(_GOAL_TURN_LOG)
    if not fn:
        return
    try:
        a0 = np.asarray(q0, dtype=np.float64).reshape(-1)
        ag = np.asarray(q_goal, dtype=np.float64).reshape(-1)
        row = {"t": round(time.time(), 3), "pid": os.getpid(), "site": site, "side": side, "label": str(label),
               "q0": [float(v).hex() for v in a0], "q_goal": [float(v).hex() for v in ag],
               "absd": [round(float(v), 6) for v in np.abs(ag - a0)], "engaged": list(joints)}
        with open(fn, "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:  # noqa: BLE001 - a debug log never fails a plan
        log.warning("%s %s: %s", _GOAL_TURN_LOG, fn, e)


# ---------------------------------------------------------------------------------------------
# blended, time-optimal retiming
# ---------------------------------------------------------------------------------------------
class BlendedPath:
    """A C1 joint path: the straight segments of a waypoint path with every corner replaced by a circular arc
    (in R^6, tangent to both segments). Arc-length parametrized: ``eval(s)`` -> q, q' (unit), q'' (curvature)."""

    def __init__(self, W: np.ndarray, max_dev):
        W = np.asarray(W, float).reshape(-1, 6)
        dev_all = np.broadcast_to(np.asarray(max_dev, float), (len(W),))
        keep = [0]
        for i in range(1, len(W)):
            if np.linalg.norm(W[i] - W[keep[-1]]) > 1e-9:
                keep.append(i)
        self.index = np.asarray(keep)  # original waypoint index of each kept waypoint
        W = W[keep]
        dev = dev_all[keep]
        self.W = W
        n = len(W)
        self.pieces: list[tuple] = []  # ("line", p0, u, L) | ("arc", C, r, u1, w, alpha)
        self.stops: list[float] = []  # arc lengths where the path has a sharp corner (speed 0 there)
        self.corner_piece: dict[int, int] = {}  # waypoint index -> its arc's piece index
        if n < 2:
            self.S = np.array([0.0])
            self.length = 0.0
            return
        seg = np.diff(W, axis=0)
        L = np.linalg.norm(seg, axis=1)
        U = seg / L[:, None]
        ell = np.zeros(n)
        alpha = np.zeros(n)
        for i in range(1, n - 1):
            c = float(np.clip(U[i - 1] @ U[i], -1.0, 1.0))
            a = float(np.arccos(c))
            alpha[i] = a
            if a < 1e-7 or a > np.pi - 1e-3 or dev[i] <= 0:
                continue
            lim_in = L[i - 1] * (0.9 if i - 1 == 0 else 0.5)
            lim_out = L[i] * (0.9 if i == n - 2 else 0.5)
            ell[i] = min(lim_in, lim_out, dev[i] / np.tan(a / 4.0))
        S = [0.0]
        for i in range(n - 1):
            p0 = W[i] + ell[i] * U[i]
            Ll = L[i] - ell[i] - ell[i + 1]
            if Ll > 1e-12:
                self.pieces.append(("line", p0, U[i], Ll))
                S.append(S[-1] + Ll)
            j = i + 1
            if j < n - 1:
                if ell[j] > 0:
                    a = alpha[j]
                    r = ell[j] / np.tan(a / 2.0)
                    w = U[j] - np.cos(a) * U[i]
                    w /= np.linalg.norm(w)
                    P1 = W[j] - ell[j] * U[i]
                    self.corner_piece[int(self.index[j])] = len(self.pieces)
                    self.pieces.append(("arc", P1 + r * w, r, U[i], w, a))
                    S.append(S[-1] + r * a)
                elif alpha[j] >= 1e-7:
                    self.stops.append(S[-1])
        self.S = np.asarray(S)
        self.length = float(S[-1])

    def eval(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        q = np.zeros((len(s), 6))
        d1 = np.zeros_like(q)
        d2 = np.zeros_like(q)
        if not self.pieces:
            q[:] = self.W[-1]
            return q, d1, d2
        k = np.clip(np.searchsorted(self.S, s, side="right") - 1, 0, len(self.pieces) - 1)
        for i in np.unique(k):
            m = k == i
            t = np.clip(s[m] - self.S[i], 0.0, self.S[i + 1] - self.S[i])[:, None]
            pc = self.pieces[i]
            if pc[0] == "line":
                _, p0, u, _ = pc
                q[m] = p0 + t * u
                d1[m] = u
            else:
                _, C, r, u1, w, _ = pc
                ph = t / r
                c, sn = np.cos(ph), np.sin(ph)
                q[m] = C - r * w * c + r * u1 * sn
                d1[m] = w * sn + u1 * c
                d2[m] = (w * c - u1 * sn) / r
        return q, d1, d2

    def arc_span(self, piece: int) -> tuple[float, float]:
        return float(self.S[piece]), float(self.S[piece + 1])


def blended_path(path, max_dev=0.1) -> BlendedPath:
    """Round every corner of the joint ``path`` with an arc whose deviation from the corner is <= ``max_dev``
    rad (scalar or one value per waypoint; 0 = keep the sharp corner and stop there)."""
    return BlendedPath(np.asarray(path, float), max_dev)


def _max_x(rows: np.ndarray, xv: float) -> float:
    """Largest x in [0, xv] for which some u satisfies every row ``a u + b x <= c`` (2-variable LP by
    Fourier-Motzkin elimination of u). x = 0, u = 0 is always feasible here."""
    a, b, c = rows[:, 0], rows[:, 1], rows[:, 2]
    eps = 1e-12
    lo, hi = 0.0, xv
    z = np.abs(a) <= eps
    if z.any():
        bz, cz = b[z], c[z]
        up = bz > eps
        if up.any():
            hi = min(hi, float(np.min(cz[up] / bz[up])))
        dn = bz < -eps
        if dn.any():
            lo = max(lo, float(np.max(cz[dn] / bz[dn])))
    p, n_ = a > eps, a < -eps
    if p.any() and n_.any():
        k = (b[n_] / a[n_])[:, None] - (b[p] / a[p])[None, :]
        r = (c[n_] / a[n_])[:, None] - (c[p] / a[p])[None, :]
        neg = k < -eps
        if neg.any():
            hi = min(hi, float(np.min(r[neg] / k[neg])))
        pos = k > eps
        if pos.any():
            lo = max(lo, float(np.max(r[pos] / k[pos])))
    return max(0.0, hi) if hi >= lo - 1e-12 else 0.0


def time_optimal(bp: BlendedPath, vmax, amax, *, ds: float = 0.01, rate_hz: float = 100.0, smooth: float = 0.0):
    """Time-optimal rest-to-rest timing of the C1 path ``bp`` under per-joint |dq| <= vmax, |ddq| <= amax.

    ``amax``: (6,) or a callable ``amax(Q (M,6)) -> (M,6)`` (configuration-dependent caps, evaluated on the grid).
    Reachability TOPP on a grid in arc length (step <= ``ds``, piece boundaries and sharp corners included):
    x = sdot^2, u = sddot constant per stage; joint acceleration q' u + q'' x is bounded at both ends of every
    stage. ``smooth`` > 0: the speed profile sdot(t) of every rest-to-rest section (split at sharp corners) is
    averaged over a ``smooth``-second window (jerk-limited, acceleration never larger, +``smooth`` s per section,
    same path), then the whole timing is stretched uniformly if any joint cap is exceeded by more than 1 %.
    Returns a :class:`Trajectory` sampled at ``rate_hz`` (exact positions on the path, analytic velocities)."""
    vmax = np.broadcast_to(np.asarray(vmax, float), (6,))
    if bp.length <= 1e-9:
        q = bp.W[-1]
        return Trajectory(np.array([0.0, 1.0 / rate_hz]), np.vstack([q, q]), np.zeros((2, 6)))
    n = max(int(np.ceil(bp.length / ds)), 20)
    grid = np.unique(np.concatenate([np.linspace(0.0, bp.length, n + 1), bp.S, bp.stops]))
    grid = grid[(grid >= 0) & (grid <= bp.length)]
    Qg, d1, _ = bp.eval(grid)
    mid = 0.5 * (grid[:-1] + grid[1:])
    _, _, d2m = bp.eval(mid)
    N = len(grid) - 1
    amax_fn = amax if callable(amax) else None
    A = np.asarray(amax_fn(Qg), float) if amax_fn else np.broadcast_to(np.asarray(amax, float), (N + 1, 6))
    with np.errstate(divide="ignore"):
        xv = np.min(np.where(np.abs(d1) > 1e-12, (vmax / np.maximum(np.abs(d1), 1e-12)) ** 2, np.inf), axis=1)
    stop_idx = sorted({int(np.argmin(np.abs(grid - sc))) for sc in bp.stops})
    xv[stop_idx] = 0.0
    xv[0] = xv[-1] = 0.0
    dsg = np.diff(grid)

    def rows(i: int, K: float) -> np.ndarray:
        D = dsg[i]
        a0, b0 = d1[i], d2m[i]
        a1 = d1[i + 1] + 2.0 * D * d2m[i]
        R = [np.c_[a0, b0, A[i]], np.c_[-a0, -b0, A[i]], np.c_[a1, b0, A[i + 1]], np.c_[-a1, -b0, A[i + 1]],
             np.array([[2.0 * D, 1.0, K], [-2.0 * D, -1.0, 0.0]])]
        return np.vstack(R)

    K = np.zeros(N + 1)
    for i in range(N - 1, -1, -1):
        K[i] = _max_x(rows(i, K[i + 1]), xv[i])
    x = np.zeros(N + 1)
    for i in range(N):
        R = rows(i, K[i + 1])
        a, rhs = R[:, 0], R[:, 2] - R[:, 1] * x[i]
        up = a > 1e-12
        u = float(np.min(rhs[up] / a[up])) if up.any() else 0.0
        x[i + 1] = float(np.clip(x[i] + 2.0 * dsg[i] * u, 0.0, K[i + 1]))
    sd = np.sqrt(x)
    dt = 2.0 * dsg / np.maximum(sd[:-1] + sd[1:], 1e-9)
    tg = np.concatenate([[0.0], np.cumsum(dt)])
    u = (x[1:] - x[:-1]) / (2.0 * dsg)
    T = float(tg[-1])
    if smooth <= 0:
        ts = np.unique(np.concatenate([np.arange(0.0, T, 1.0 / rate_hz), [T]]))
        k = np.clip(np.searchsorted(tg, ts, side="right") - 1, 0, N - 1)
        tau = ts - tg[k]
        s = np.minimum(grid[k] + sd[k] * tau + 0.5 * u[k] * tau**2, grid[k + 1])
        sdot = np.maximum(sd[k] + u[k] * tau, 0.0)
        s[-1], sdot[-1] = bp.length, 0.0
        Q, D1, _ = bp.eval(s)
        return Trajectory(ts, Q, D1 * sdot[:, None])
    # jerk-limited: moving average of sdot(t) per rest-to-rest section (path and section end points unchanged)
    h = 0.001
    w = max(1, int(round(smooth / h)))
    bounds = [0, *[i for i in stop_idx if 0 < i < N], N]
    ts_all, s_all, v_all = [np.array([0.0])], [np.array([0.0])], [np.array([0.0])]
    t_off = 0.0
    for a_, b_ in zip(bounds[:-1], bounds[1:]):
        if b_ <= a_:
            continue
        tt = np.arange(tg[a_], tg[b_], h)
        k = np.clip(np.searchsorted(tg, tt, side="right") - 1, a_, b_ - 1)
        v = np.concatenate([np.maximum(sd[k] + u[k] * (tt - tg[k]), 0.0), np.zeros(w)])
        c = np.concatenate([[0.0], np.cumsum(v)])
        i1 = np.arange(1, len(v) + 1)
        vf = (c[i1] - c[np.maximum(0, i1 - w)]) / w  # trailing window mean (zeros before the section start)
        L = grid[b_] - grid[a_]
        tot = float(np.sum(vf) * h)
        if tot > 1e-12:
            vf = vf * (L / tot)  # the section's travel exactly (rectangle rule)
        ts_all.append(t_off + h * i1)
        s_all.append(grid[a_] + np.cumsum(vf) * h)
        v_all.append(vf)
        t_off = float(ts_all[-1][-1])
    tf = np.concatenate(ts_all)
    sf = np.concatenate(s_all)
    vf = np.concatenate(v_all)
    Tf = float(tf[-1])
    ts = np.unique(np.concatenate([np.arange(0.0, Tf, 1.0 / rate_hz), [Tf]]))
    s = np.clip(np.interp(ts, tf, sf), 0.0, bp.length)
    sdot = np.interp(ts, tf, vf)
    s[-1], sdot[0], sdot[-1] = bp.length, 0.0, 0.0
    Q, D1, _ = bp.eval(s)
    V = D1 * sdot[:, None]
    # verify the caps on the smoothed timing; stretch time uniformly if needed (speeds / f, accelerations / f^2)
    Acc = np.gradient(V, ts, axis=0)
    Aq = np.asarray(amax_fn(Q), float) if amax_fn else np.broadcast_to(np.asarray(amax, float), Q.shape)
    f = max(1.0, float(np.max(np.abs(V) / vmax)), float(np.sqrt(np.max(np.abs(Acc) / Aq))))
    if f > 1.01:
        ts, V = ts * f, V / f
    return Trajectory(ts, Q, V)


class ArmPlanner:
    """Planner for one arm. ``collision_kwargs`` everywhere = the checker's per-query arguments:
    ``finger_q``, ``other_spheres``, ``attached``, ``dynamic``, ``ignore_env``."""

    def __init__(self, checker: CollisionChecker, chain: Chain | None = None, base_pose: Pose | None = None, *, check_resolution: float = 0.005):
        self.checker = checker
        self.arm = checker.arm
        self.chain = chain if chain is not None else Chain.from_urdf(self.arm.urdf_path, "link0", "hand_tcp")
        self.base_pose = base_pose if base_pose is not None else self.arm.base_pose
        self._base_inv = self.base_pose.inverse()
        self.check_resolution = float(check_resolution)
        self.last_status = ""
        self._lever = self._lever_arms()

    # -- edge discretization ------------------------------------------------------------------
    def _lever_arms(self) -> np.ndarray:
        """(6,) upper bound (m) of how far any sphere surface moves per rad of each joint."""
        arm = self.arm
        rng = np.random.default_rng(12345)
        Q = rng.uniform(-np.pi, np.pi, (512, 6))
        T = arm.link_transforms(Q, 0.05)
        C = arm.spheres_world_batch(Q, T=T)
        R = np.zeros(6)
        for i, k in enumerate(arm.arm_joint_ids):
            jt = arm.joints[k]
            sub = np.isin(arm.sphere_link, arm._subtree[i])
            p = T[:, jt.child, :3, 3]
            d = np.linalg.norm(C[:, sub] - p[:, None], axis=-1) + arm.sphere_radii[sub][None]
            d_tcp = np.linalg.norm(T[:, arm.tcp_index, :3, 3] - p, axis=-1)
            R[i] = max(float(d.max()), float(d_tcp.max()))
        return 1.05 * R

    def _n_steps(self, qa: np.ndarray, qb: np.ndarray, extra_reach: float) -> int:
        move = float(np.sum((self._lever + extra_reach) * np.abs(qb - qa)))
        return max(1, int(np.ceil(move / self.check_resolution)))

    @staticmethod
    def _extra_reach(ck: dict) -> float:
        att = ck.get("attached")
        if att is None:
            return 0.0
        c, r = att
        c = np.asarray(c, float).reshape(-1, 3)
        r = np.broadcast_to(np.asarray(r, float), (len(c),))
        return float(np.max(np.linalg.norm(c, axis=1) + r)) if len(c) else 0.0

    def segment_configs(self, qa, qb, **ck) -> np.ndarray:
        """Configurations checked along ``qa -> qb`` (excluding ``qa``, including ``qb``): no sphere
        moves more than ``check_resolution`` between consecutive ones."""
        qa = np.asarray(qa, float)
        qb = np.asarray(qb, float)
        n = self._n_steps(qa, qb, self._extra_reach(ck))
        s = np.arange(1, n + 1)[:, None] / n
        return qa + s * (qb - qa)

    def edge_free(self, qa, qb, **ck) -> bool:
        """True if the straight joint segment (``qb`` included, ``qa`` assumed checked) is free."""
        return not bool(self.checker.in_collision_batch(self.segment_configs(qa, qb, **ck), **ck).any())

    def _first_hit(self, qa, qb, ck) -> tuple[int, np.ndarray]:
        Qs = self.segment_configs(qa, qb, **ck)
        hit = self.checker.in_collision_batch(Qs, **ck)
        return (int(np.argmax(hit)) if hit.any() else -1), Qs

    def path_free(self, path: Sequence[np.ndarray], **ck) -> bool:
        """Every waypoint and every interpolated segment of ``path`` is collision-free."""
        if self.checker.in_collision(path[0], **ck):
            return False
        return all(self.edge_free(a, b, **ck) for a, b in zip(path[:-1], path[1:]))

    # -- planning -----------------------------------------------------------------------------
    def plan(
        self,
        q_start,
        q_goal,
        *,
        timeout: float = 3.0,
        seed: int = 0,
        sample_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
        max_step: float = 0.4,
        shortcut_tries: int = 100,
        shortcut_time: float = 0.5,
        max_iters: int | None = None,
        **collision_kwargs,
    ) -> list[np.ndarray] | None:
        """Collision-free joint path ``[q_start, ..., q_goal]`` (straight segments) or None.

        RRT-Connect samples uniformly in one of the two boxes ``q_start +- pi`` / ``q_goal +- pi``
        (or in ``sample_bounds = (lo (6,), hi (6,))``). ``self.last_status`` explains a None.

        Budget (deterministic): at most ``max_iters`` RRT-Connect iterations (default ``ceil(timeout * ITERS_PER_S)``;
        ``timeout`` is the caller's effort in idle-box seconds, not a wall-clock limit), then exactly
        ``shortcut_tries`` shortcut attempts. The same inputs and ``seed`` give the same path whatever the machine or
        its load. Wall time is only a safety net: the whole call stops after :data:`WALL_SAFETY` x
        (``max_iters / MIN_ITERS_PER_S`` + ``shortcut_time``) seconds (``shortcut_time``: the shortcutting's nominal
        time; 100 tries take ~2-8 s on a lab plan); if it binds, the result depends on the machine again, so
        ``last_status`` says "WALL-TIME SAFETY CAP" and a warning is logged. ``self.last_stats``: iterations, budget,
        nodes, wall times, input / path hashes (env ``LAB_PLAN_LOG=<file>``: one JSON line per call).
        """
        ck = collision_kwargs
        qs = np.asarray(q_start, dtype=np.float64).reshape(6)
        qg = np.asarray(q_goal, dtype=np.float64).reshape(6)
        if max_iters is None:
            max_iters = int(math.ceil(float(timeout) * ITERS_PER_S - 1e-9))
        max_iters = max(0, int(max_iters))
        wall_cap = WALL_SAFETY * (max_iters / MIN_ITERS_PER_S + float(shortcut_time))
        st = self.last_stats = {"seed": int(seed), "timeout": round(float(timeout), 3), "max_iters": max_iters, "it": 0, "nodes": 0}
        logf = os.environ.get(_PLAN_LOG)
        if logf:
            # every input but the budget (max_iters, logged on its own: it only matters to a search that reaches it)
            st["in_sha"] = _sha(qs, qg, int(seed), sample_bounds, float(max_step), int(shortcut_tries), ck, self.checker.env,
                                float(self.checker.margin), float(self.checker.self_margin))
            st["in_parts"] = {"q": _sha(qs, qg), "ck": _sha(ck), "env": _sha(self.checker.env)}  # which input differs
        t0 = time.perf_counter()
        path = self._plan(qs, qg, seed, sample_bounds, max_step, shortcut_tries, shortcut_time, max_iters, wall_cap, t0, ck)
        st["status"] = self.last_status
        st["ok"] = path is not None
        st["wall_s"] = round(time.perf_counter() - t0, 4)
        if path is not None:
            st["waypoints"] = len(path)
            st["path_sha"] = _sha(np.asarray(path, dtype=np.float64))
        if logf:
            try:
                with open(logf, "a") as f:
                    f.write(json.dumps({"t": round(time.time(), 3), "pid": os.getpid(), "arm": getattr(self.arm, "name", None), **st}) + "\n")
            except OSError as e:  # a debug log never fails a plan
                log.warning("LAB_PLAN_LOG %s: %s", logf, e)
        dump = os.environ.get(_PLAN_DUMP)
        if dump and st["it"] > 0:  # the RRT ran: keep its exact inputs for an offline replay (calibration, determinism)
            import pickle

            args = dict(q_start=qs, q_goal=qg, timeout=timeout, seed=seed, sample_bounds=sample_bounds, max_step=max_step,
                        shortcut_tries=shortcut_tries, shortcut_time=shortcut_time, max_iters=max_iters, **ck)
            try:
                os.makedirs(dump, exist_ok=True)
                fn = os.path.join(dump, f"plan_{os.getpid()}_{next(_DUMPS):04d}.pkl")
                with open(fn, "wb") as f:
                    pickle.dump({"planner": self, "args": args, "stats": dict(st), "iters_per_s": ITERS_PER_S}, f, protocol=5)
            except Exception as e:  # noqa: BLE001 - a debug dump never fails a plan
                log.warning("LAB_PLAN_DUMP %s: %s", dump, e)
        return path

    def _plan(self, qs, qg, seed, sample_bounds, max_step, shortcut_tries, shortcut_time, max_iters, wall_cap, t0, ck):
        st = self.last_stats
        if self.checker.in_collision(qs, **ck):
            self.last_status = "start in collision"
            return None
        if self.checker.in_collision(qg, **ck):
            self.last_status = "goal in collision"
            return None
        if self.edge_free(qs, qg, **ck):
            self.last_status = "direct"
            return [qs.copy(), qg.copy()]
        rng = np.random.default_rng(seed)
        if sample_bounds is not None:
            boxes = [(np.asarray(sample_bounds[0], float), np.asarray(sample_bounds[1], float))]
        else:
            boxes = [(qs - np.pi, qs + np.pi), (qg - np.pi, qg + np.pi)]
        trees = [([qs.copy()], [-1]), ([qg.copy()], [-1])]  # (nodes, parents)
        arrs = [np.array([qs]), np.array([qg])]
        path = None
        it = 0
        wall_hit = False
        while it < max_iters:
            if time.perf_counter() - t0 > wall_cap:  # safety net only (see WALL_SAFETY)
                wall_hit = True
                break
            it += 1
            lo, hi = boxes[int(rng.integers(len(boxes)))]
            q_rand = rng.uniform(lo, hi)
            ia, ib = (0, 1) if it % 2 == 1 else (1, 0)  # alternate which tree extends
            # EXTEND tree ia toward q_rand
            na, pa = trees[ia]
            k = int(np.argmin(np.sum((arrs[ia] - q_rand) ** 2, axis=1)))
            d = q_rand - na[k]
            dist = float(np.linalg.norm(d))
            q_new = q_rand if dist <= max_step else na[k] + d * (max_step / dist)
            hit, Qs = self._first_hit(na[k], q_new, ck)
            if hit == 0:
                continue
            if hit > 0:
                q_new = Qs[hit - 1]
            na.append(q_new)
            pa.append(k)
            arrs[ia] = np.vstack([arrs[ia], q_new])
            new_a = len(na) - 1
            # CONNECT tree ib toward q_new (greedy, max_step chunks)
            nb, pb = trees[ib]
            kb = int(np.argmin(np.sum((arrs[ib] - q_new) ** 2, axis=1)))
            cur = kb
            connected = False
            while True:
                d = q_new - nb[cur]
                dist = float(np.linalg.norm(d))
                tgt = q_new if dist <= max_step else nb[cur] + d * (max_step / dist)
                hit, Qs = self._first_hit(nb[cur], tgt, ck)
                if hit == 0:
                    break
                q_add = tgt if hit < 0 else Qs[hit - 1]
                nb.append(q_add)
                pb.append(cur)
                arrs[ib] = np.vstack([arrs[ib], q_add])
                cur = len(nb) - 1
                if hit >= 0:
                    break
                if dist <= max_step:
                    connected = True
                    break
            if connected:
                pa_path = self._trace(trees[ia], new_a)
                pb_path = self._trace(trees[ib], cur)
                half_a = pa_path[::-1]  # root(ia) .. q_new
                half_b = pb_path  # q_new(dup) .. root(ib)
                full = half_a + half_b[1:]
                path = full if ia == 0 else full[::-1]
                break
        nodes = sum(len(t[0]) for t in trees)
        st.update(it=it, nodes=nodes, rrt_s=round(time.perf_counter() - t0, 4))
        if path is None:
            budget = f"{st['timeout']:.1f} s budget = {max_iters} iterations"
            if wall_hit:
                st["wall_cap"] = "rrt"
                self.last_status = (f"no path within {budget}: WALL-TIME SAFETY CAP {wall_cap:.0f} s hit after {it} iterations "
                                    f"({nodes} nodes; nondeterministic)")
                log.warning("planner: %s", self.last_status)
            else:
                self.last_status = f"no path within {budget} ({it} iterations, {nodes} nodes, {time.perf_counter() - t0:.1f} s wall)"
            return None
        t1 = time.perf_counter()
        path, tries, sc_hit = self._shortcut(path, rng, shortcut_tries, t0 + wall_cap, ck)
        st.update(shortcut_tries=tries, shortcut_s=round(time.perf_counter() - t1, 4))
        path = self._prune(path, ck)
        self.last_status = f"rrt-connect: {it} iterations, {len(path)} waypoints, {time.perf_counter() - t0:.3f} s"
        if sc_hit:
            st["wall_cap"] = "shortcut"
            self.last_status += f" (WALL-TIME SAFETY CAP: shortcutting stopped after {tries}/{shortcut_tries} tries; nondeterministic)"
            log.warning("planner: %s", self.last_status)
        return [np.asarray(p, dtype=np.float64).copy() for p in path]

    @staticmethod
    def _trace(tree, k: int) -> list[np.ndarray]:
        nodes, parents = tree
        out = []
        while k >= 0:
            out.append(nodes[k])
            k = parents[k]
        return out  # node .. root

    def _shortcut(self, path, rng, tries, t_stop, ck):
        """``tries`` random shortcut attempts (deterministic: the count, not the time, bounds it; the wall clock
        ``t_stop`` (perf_counter) is the safety net). Returns (path, tries done, safety cap hit)."""
        path = [np.asarray(p, float) for p in path]
        done, hit = 0, False
        for _ in range(tries):
            if len(path) < 3:
                break
            if time.perf_counter() > t_stop:
                hit = True
                break
            done += 1
            seg = np.linalg.norm(np.diff(np.array(path), axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            if cum[-1] <= 0:
                break
            t1, t2 = np.sort(rng.uniform(0.0, cum[-1], 2))
            i = min(int(np.searchsorted(cum, t1, side="right") - 1), len(seg) - 1)
            j = min(int(np.searchsorted(cum, t2, side="right") - 1), len(seg) - 1)
            if i == j:
                continue
            p1 = path[i] + (t1 - cum[i]) / max(seg[i], 1e-12) * (path[i + 1] - path[i])
            p2 = path[j] + (t2 - cum[j]) / max(seg[j], 1e-12) * (path[j + 1] - path[j])
            if self.edge_free(p1, p2, **ck):
                path = path[: i + 1] + [p1, p2] + path[j + 1 :]
        return path, done, hit

    def _prune(self, path, ck):
        path = [np.asarray(p, float) for p in path]
        dedup = [path[0]]
        for p in path[1:]:
            if np.max(np.abs(p - dedup[-1])) > 1e-9:
                dedup.append(p)
        path = dedup
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.edge_free(path[i], path[j], **ck):
                j -= 1
            out.append(path[j])
            i = j
        return out

    # -- IK -----------------------------------------------------------------------------------
    def ik(
        self,
        target_pose_world: Pose,
        seed_q,
        *,
        restarts: int = 8,
        collision_kwargs: dict | None = None,
        tol_m: float = 1e-3,
        tol_rad: float = float(np.radians(1.0)),
        seed: int = 0,
    ) -> np.ndarray | None:
        """Collision-free IK solution closest to ``seed_q`` (angles unwrapped toward the seed) or None.

        Tries the seed, then ``restarts`` seeds perturbed around it (+-0.5 rad) and ``restarts`` random
        seeds in ``seed +- pi``; every converged (``tol_m``/``tol_rad``) collision-free solution
        competes on joint distance to ``seed_q``.
        """
        ck = collision_kwargs or {}
        seed_q = np.asarray(seed_q, dtype=np.float64).reshape(6)
        target = self._base_inv @ target_pose_world
        rng = np.random.default_rng(seed)
        seeds = [seed_q]
        seeds += [seed_q + rng.uniform(-0.5, 0.5, 6) for _ in range(restarts)]
        seeds += [seed_q + rng.uniform(-np.pi, np.pi, 6) for _ in range(restarts)]
        sols = []
        for s in seeds:
            r = self.chain.ik(target, s, restarts=0, tol_m=tol_m, tol_rad=tol_rad, max_iters=200)
            if not r.success:
                continue
            q = _wrap_to(r.q, seed_q)
            if any(np.max(np.abs(q - p)) < 1e-4 for p in sols):
                continue
            sols.append(q)
            if s is seeds[0] and not self.checker.in_collision(q, **ck):
                return q  # converged from the user's seed: continuity
        if not sols:
            self.last_status = "ik: no converged solution"
            return None
        S = np.array(sols)
        free = ~self.checker.in_collision_batch(S, **ck)
        if not free.any():
            self.last_status = f"ik: {len(S)} solutions, all in collision"
            return None
        S = S[free]
        return S[int(np.argmin(np.linalg.norm(S - seed_q, axis=1)))].copy()

    # -- Cartesian line -----------------------------------------------------------------------
    def cartesian(
        self,
        q_start,
        target_pose_world: Pose,
        *,
        step: float = 0.005,
        rot_step: float = 0.05,
        max_joint_jump: float = 0.1,
        tol_m: float = 1e-4,
        tol_rad: float = 1e-3,
        **collision_kwargs,
    ) -> list[np.ndarray] | None:
        """Joint waypoints tracing a straight TCP line from ``fk(q_start)`` to ``target_pose_world``
        (position lerp + orientation slerp, at most ``step`` m / ``rot_step`` rad apart), or None if IK
        fails, a joint jumps more than ``max_joint_jump`` rad between steps, or anything collides."""
        ck = collision_kwargs
        q0 = np.asarray(q_start, dtype=np.float64).reshape(6)
        start = self.base_pose @ self.chain.fk(q0)
        dp, dr = start.distance(target_pose_world)
        n = max(1, int(np.ceil(max(dp / step, dr / rot_step))))
        qs = [q0]
        for k in range(1, n + 1):
            pose = self._base_inv @ start.interpolate(target_pose_world, k / n)
            r = self.chain.ik(pose, qs[-1], restarts=0, max_iters=100, tol_m=tol_m, tol_rad=tol_rad)
            if not r.success:
                self.last_status = f"cartesian: IK failed at {100 * k / n:.0f}%"
                return None
            q = _wrap_to(r.q, qs[-1])
            if np.max(np.abs(q - qs[-1])) > max_joint_jump:
                self.last_status = f"cartesian: joint jump {np.max(np.abs(q - qs[-1])):.3f} rad at {100 * k / n:.0f}%"
                return None
            qs.append(q)
        if not self.path_free(qs, **ck):
            self.last_status = "cartesian: collision along the line"
            return None
        self.last_status = f"cartesian: {len(qs)} waypoints"
        return qs

    # -- timing -------------------------------------------------------------------------------
    def retime(self, path: Sequence[np.ndarray], vmax, amax, *, max_dev: float = 0.12, rate_hz: float = 100.0,
               tries: int = 3, smooth: float = 0.0, **collision_kwargs) -> Trajectory:
        """Blended, time-optimal timing of a collision-free waypoint ``path`` (see :func:`time_optimal`; ``amax`` may
        be a callable of the configurations).

        Every corner arc is re-checked against the collision context (``collision_kwargs``; no check if empty)
        at ``check_resolution`` (no sphere moves more than that between checked configurations); an arc that
        collides is shrunk 4x and re-checked, and after ``tries`` its corner is kept sharp (the arm stops there,
        exactly on the checked path). The straight pieces are sub-segments of the checked path.
        ``self.last_retime`` reports the blends kept / shrunk / dropped."""
        W = np.asarray(path, float).reshape(-1, 6)
        dev = np.full(len(W), float(max_dev))
        dev[0] = dev[-1] = 0.0
        lever = float(np.linalg.norm(self._lever + self._extra_reach(collision_kwargs)))
        shrunk: set = set()
        for attempt in range(tries + 1):
            bp = BlendedPath(W, dev)
            if not collision_kwargs:
                break
            bad = []
            for corner, piece in bp.corner_piece.items():
                s0, s1 = bp.arc_span(piece)
                m = max(2, int(np.ceil((s1 - s0) * lever / self.check_resolution)) + 1)
                Q, _, _ = bp.eval(np.linspace(s0, s1, m))
                if self.checker.in_collision_batch(Q, **collision_kwargs).any():
                    bad.append(corner)
            if not bad:
                break
            for c in bad:
                shrunk.add(c)
                dev[c] = 0.0 if attempt >= tries - 1 else 0.25 * dev[c]
        else:
            bp = BlendedPath(W, dev)
        traj = time_optimal(bp, vmax, amax, rate_hz=rate_hz, smooth=smooth)
        self.last_retime = {"corners": max(0, len(W) - 2), "blended": len(bp.corner_piece), "shrunk": len(shrunk),
                            "stops": len(bp.stops), "path_len_rad": round(bp.length, 3), "duration": round(traj.duration, 3)}
        return traj

    @staticmethod
    def time_parameterize(path: Sequence[np.ndarray], vmax: Sequence[float], amax: Sequence[float], rate_hz: float = 100.0) -> Trajectory:
        """Rest-to-rest quintic time scaling of every straight segment of ``path``.

        Segment duration ``T = max_j max(1.875 |dq_j| / vmax_j, sqrt(5.7735 |dq_j| / amax_j))`` so peak
        joint speed/acceleration never exceed ``vmax``/``amax`` (rad/s, rad/s^2; from the caller). The
        trajectory stops at every waypoint (exact path following), is C2, starts/ends at rest and is
        sampled at ``rate_hz`` plus the exact waypoint arrival times, with analytic velocities.
        """
        W = np.asarray(path, dtype=np.float64).reshape(-1, 6)
        vmax = np.broadcast_to(np.asarray(vmax, dtype=np.float64), (6,))
        amax = np.broadcast_to(np.asarray(amax, dtype=np.float64), (6,))
        if np.any(vmax <= 0) or np.any(amax <= 0):
            raise ValueError("vmax and amax must be > 0")
        if len(W) == 1:
            W = np.vstack([W, W])
        D = np.diff(W, axis=0)
        durs = np.array([max(float(np.max(np.maximum(_QV * np.abs(d) / vmax, np.sqrt(_QA * np.abs(d) / amax)))), 0.0) for d in D])
        keep = durs > 1e-9
        if not keep.any():
            return Trajectory(np.array([0.0, 1.0 / rate_hz]), np.vstack([W[0], W[0]]), np.zeros((2, 6)))
        starts = np.concatenate([[0.0], np.cumsum(durs)])
        total = float(starts[-1])
        n = int(np.floor(total * rate_hz + 1e-9))
        grid = np.arange(n + 1) / rate_hz
        bounds = starts[1:]  # exact waypoint arrival times (incl. the end)
        near = np.min(np.abs(grid[:, None] - bounds[None]), axis=1) < 1e-4
        ts = np.unique(np.concatenate([grid[~near], bounds, [0.0]]))
        seg = np.clip(np.searchsorted(starts, ts, side="right") - 1, 0, len(D) - 1)
        # skip zero-length segments by moving to the next non-empty one
        Tseg = durs[seg]
        s = np.where(Tseg > 0, (ts - starts[seg]) / np.where(Tseg > 0, Tseg, 1.0), 1.0)
        s = np.clip(s, 0.0, 1.0)
        pos = 10 * s**3 - 15 * s**4 + 6 * s**5
        vel = np.where(Tseg > 0, (30 * s**2 - 60 * s**3 + 30 * s**4) / np.where(Tseg > 0, Tseg, 1.0), 0.0)
        Q = W[seg] + pos[:, None] * D[seg]
        V = vel[:, None] * D[seg]
        V[0] = 0.0
        V[-1] = 0.0
        return Trajectory(ts, Q, V)
