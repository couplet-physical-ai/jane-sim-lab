"""Surface coverage from the real contact trace (jane-hegemon D99 Era 2, family 6 wiping and cleaning): MEASUREMENT ONLY.
Nothing here clamps, bounds or limits anything; it reads the physics engine's contact reports and counts cells.

What it measures. A *wiper* (a sponge, a pad, a squeegee: a rigid body, usually with compliant contact) is pressed and
slid over a *surface* (a bench top, a panel). Every physics step the engine reports the contact points between the
wiper's colliders and the surface's colliders (position, normal, impulse, separation). From them, per step:

- the patch force F = sum over the pair's points of |impulse . normal| / h (N, the normal force of the wiper on the
  surface in that step), h = the PHYSICS step the impulses were integrated over (``physics_step``: the backend's
  ``physics_dt``, 1/timeStepsPerSecond). The plugin reads the report once per server tick; with n PhysX steps per
  1/240 s tick (serve_lab's steps-per-tick tick, the lineage-12 lab rate 480 Hz = 2 steps) the report holds the
  tick's LAST step only, so dividing its impulses by the 1/240 s tick read 1/n of the force (jane-hegemon L12
  convergence audit: T965's 5 N press 5.52 N at 240 Hz, 2.68 N at 480 Hz). At one step per tick h = dt: unchanged;
- the contact patch = the convex hull of the points, in the surface's own frame (projected on its face plane), clipped
  to where the separation, interpolated linearly over the hull, is <= SEP_TOL (a tilted pad's lifted side is not in
  contact; a compliant pad pressed flat sinks in over its whole face). Fewer than 3 points = a line or a point,
  widened by half a cell.

The patch is rasterised onto a grid over a marked region of the surface (cells of ``cell`` m, ~5 mm), and each cell
keeps, for every force level L in LEVELS (0.25 N steps), how many physics steps it lay inside a patch whose force was
at least L, plus the highest such force and the first and last time it did. ``coverage(min_force_n, min_steps)`` =
the share of the region's cells that were inside a patch of at least ``min_force_n`` for at least ``min_steps``
steps (default 2: a single step's spike of the GPU contact does not wipe a cell). A "step" here is one sampled report,
one per server tick (1/240 s at every physics rate), so ``min_steps`` keeps its meaning in time.

Gate (the particle_world pattern). Everything is active only when the opened stage marks a wiper and a surface:
``customData["exowatt:wipe"] = {"role": "wiper"}`` on the wiper body, ``{"role": "surface", "regions": {name:
{"center": [x, y], "half": [hx, hy]}}, "cell": 0.005, "face": "+z"}`` on the surface prim (center/half in the
surface prim's own frame, on its +Z face at the face height ``z`` (default: the top of its colliders' local bounds)).
On a marked stage, before play: the wiper gets PhysxContactReportAPI (threshold 0) if it has none (a reporting schema:
no physics change), and ``/physics/disableContactProcessing`` is set False (contact reports are processed; recorded).
Any other stage (lineage 8's): nothing is touched, no setting, no schema, no per-tick work.

Op (``WipeCoverPlugin``, installed by robots/tools/serve_lab.py for every stage; on an unmarked stage it answers
``{"wipe_scene": false}``):

    world.wiped(surface=None, region=None, min_force_n=1.0, min_steps=2, clear=False, trace=False, cells=False)
        -> {t, wipe_scene, wipers, surfaces: {name: {path, regions: {rname: {coverage, cells, wiped_cells, cell,
            half, center, max_force_n}}}}, steps, contact_steps, dt, physx_hz, trace?, grid?}
    ``clear``: the grids and the trace start over (time going backwards, a sim reset, clears them too).
    ``trace``: per contact step [t, force_n, patch_area_m2, cx, cy] (surface frame), thinned to <= 4000 rows.
    ``cells``: the per-cell step counts at min_force_n (row-major, region frame) and the cell centres' axes.

GT kind (pure, for the task kit): ``wiped(reply, surface, region, min_coverage)``.
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

log = logging.getLogger("lab_robots.wipe_cover")

OP = "world.wiped"
KEY = "exowatt:wipe"
LEVEL_STEP = 0.25                                    # N between force levels
LEVELS = np.arange(1, 241) * LEVEL_STEP              # 0.25 .. 60 N
SEP_TOL = 0.0005                                     # m: a point within this separation is touching
CELL = 0.005                                         # m: default cell size
TRACE_MAX = 4000


def physics_step(be) -> float:
    """The physics step (s) one contact report covers: the backend's ``physics_dt`` (serve_lab: tick / steps per tick)
    when it has one, else its tick ``dt`` (one PhysX step per tick, the stock openyam-bench server)."""
    h = getattr(be, "physics_dt", None)
    return float(h) if h else float(be.dt)


# ------------------------------------------------------------------------------------------------ geometry (pure)
def hull2d(P: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise, no repeated end) of 2-D points; fewer than 3 distinct points come back as they
    are (deduplicated)."""
    P = np.unique(np.round(np.asarray(P, float).reshape(-1, 2), 7), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 1e-12:
            lo.pop()
        lo.append(tuple(p))
    for p in P[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 1e-12:
            up.pop()
        up.append(tuple(p))
    h = np.array(lo[:-1] + up[:-1], float)
    return h


def plane_fit(P: np.ndarray, s: np.ndarray):
    """Least-squares s = a.x + b over 2-D points (the separation over the patch); None when degenerate."""
    A = np.c_[np.asarray(P, float), np.ones(len(P))]
    if len(P) < 3 or np.linalg.matrix_rank(A) < 3:
        return None
    return np.linalg.lstsq(A, np.asarray(s, float), rcond=None)[0]


def clip_linear(poly: np.ndarray, coef, tol: float = SEP_TOL) -> np.ndarray:
    """The part of a convex polygon where coef[0] x + coef[1] y + coef[2] <= tol (Sutherland-Hodgman, one plane)."""
    if coef is None or len(poly) < 3:
        return poly
    f = poly @ np.asarray(coef[:2], float) + float(coef[2]) - tol
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        fa, fb = f[i], f[(i + 1) % n]
        if fa <= 0:
            out.append(a)
        if (fa <= 0) != (fb <= 0):
            t = fa / (fa - fb)
            out.append(a + t * (b - a))
    return np.array(out, float).reshape(-1, 2)


def poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def patch_of(P2: np.ndarray, sep: np.ndarray, tol: float = SEP_TOL) -> np.ndarray:
    """The contact patch (2-D polygon, or <3 points for a line/point contact) from one step's points of one pair."""
    P2 = np.asarray(P2, float).reshape(-1, 2)
    sep = np.asarray(sep, float).reshape(-1)
    touch = sep <= tol
    if not touch.any():
        return np.zeros((0, 2))
    h = hull2d(P2)
    if len(h) < 3:
        return hull2d(P2[touch])
    if touch.all():
        return h
    coef = plane_fit(P2, sep)
    return clip_linear(h, coef, tol) if coef is not None else hull2d(P2[touch])


class Grid:
    """A coverage grid over a rectangle of the surface's face (surface frame: centre (x, y), half sizes (hx, hy))."""

    def __init__(self, center, half, cell: float = CELL):
        self.center = np.asarray(center, float)[:2]
        self.half = np.asarray(half, float)[:2]
        self.cell = float(cell)
        self.nx = max(1, int(round(2 * self.half[0] / self.cell)))
        self.ny = max(1, int(round(2 * self.half[1] / self.cell)))
        ax = self.center[0] - self.half[0] + (np.arange(self.nx) + 0.5) * (2 * self.half[0] / self.nx)
        ay = self.center[1] - self.half[1] + (np.arange(self.ny) + 0.5) * (2 * self.half[1] / self.ny)
        self.ax, self.ay = ax, ay
        X, Y = np.meshgrid(ax, ay, indexing="xy")
        self.xy = np.c_[X.ravel(), Y.ravel()]           # row-major: y rows, x columns
        self.clear()

    def clear(self) -> None:
        n = len(self.xy)
        self.counts = np.zeros((n, len(LEVELS)), np.int32)
        self.fmax = np.zeros(n)
        self.t_first = np.full(n, np.nan)
        self.t_last = np.full(n, np.nan)

    def cells_in(self, patch: np.ndarray) -> np.ndarray:
        """Indices of the cells whose centre lies in the patch (a line or point patch: within half a cell of it)."""
        patch = np.asarray(patch, float).reshape(-1, 2)
        if len(patch) == 0:
            return np.zeros(0, int)
        lo, hi = patch.min(0) - self.cell, patch.max(0) + self.cell
        sel = np.nonzero(np.all((self.xy >= lo) & (self.xy <= hi), axis=1))[0]
        if not len(sel):
            return sel
        Q = self.xy[sel]
        if len(patch) >= 3 and poly_area(patch) > 1e-10:
            inside = np.ones(len(Q), bool)
            n = len(patch)
            sgn = np.sign(sum((patch[i, 0] * patch[(i + 1) % n, 1] - patch[(i + 1) % n, 0] * patch[i, 1]) for i in range(n)))
            for i in range(n):
                a, b = patch[i], patch[(i + 1) % n]
                cr = (b[0] - a[0]) * (Q[:, 1] - a[1]) - (b[1] - a[1]) * (Q[:, 0] - a[0])
                inside &= sgn * cr >= -1e-12
            return sel[inside]
        # a point or a segment: distance to it within half a cell
        a, b = patch[0], patch[-1]
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((Q - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(Q))
        d = np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)
        return sel[d <= 0.5 * self.cell + 1e-12]

    def add(self, patch: np.ndarray, force: float, t: float) -> int:
        idx = self.cells_in(patch)
        if not len(idx):
            return 0
        k = int(np.searchsorted(LEVELS, float(force) + 1e-9, side="right"))   # levels <= force
        if k:
            self.counts[idx, :k] += 1
        self.fmax[idx] = np.maximum(self.fmax[idx], float(force))
        first = np.isnan(self.t_first[idx])
        self.t_first[idx[first]] = t
        self.t_last[idx] = t
        return int(len(idx))

    def level_index(self, min_force_n: float) -> int:
        """The column of the smallest level >= min_force_n (a force between levels rounds up: conservative)."""
        return int(min(len(LEVELS) - 1, max(0, np.searchsorted(LEVELS, float(min_force_n) - 1e-9, side="left"))))

    def wiped_mask(self, min_force_n: float = 1.0, min_steps: int = 2) -> np.ndarray:
        return self.counts[:, self.level_index(min_force_n)] >= int(min_steps)

    def coverage(self, min_force_n: float = 1.0, min_steps: int = 2) -> float:
        return float(self.wiped_mask(min_force_n, min_steps).mean())


def wiped(reply: dict, surface: str, region: str, min_coverage: float) -> bool:
    """GT kind: the share of the region wiped (as the reply was asked: its min_force_n / min_steps) >= min_coverage."""
    r = reply["surfaces"][surface]["regions"][region]
    return float(r["coverage"]) >= float(min_coverage)


# ------------------------------------------------------------------------------------------------ the gate (USD)
def _mark(prim) -> dict | None:
    v = prim.GetCustomDataByKey(KEY)
    if v is None:
        return None
    return dict(v) if hasattr(v, "keys") else None


def scene_marks(stage) -> dict:
    """{wipers: {name: path}, surfaces: {name: {path, regions, cell, z?}}}: the marked prims. Empty = not a wipe scene."""
    out = {"wipers": {}, "surfaces": {}}
    for prim in stage.Traverse():
        m = _mark(prim)
        if not m:
            continue
        name, path = prim.GetName(), prim.GetPath().pathString
        if m.get("role") == "wiper":
            out["wipers"][name] = path
        elif m.get("role") == "surface":
            regs = {}
            for rn, rv in dict(m.get("regions") or {}).items():
                rv = dict(rv)
                regs[str(rn)] = {"center": [float(x) for x in rv["center"]][:2], "half": [float(x) for x in rv["half"]][:2]}
            out["surfaces"][name] = {"path": path, "regions": regs, "cell": float(m.get("cell", CELL)),
                                     "z": None if m.get("z") is None else float(m["z"])}
    return out


def is_wipe_scene(marks: dict) -> bool:
    return bool(marks["wipers"]) and bool(marks["surfaces"])


def _M(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom

    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def _face_z(prim) -> float:
    """Top of the prim's colliders in its own frame (the +Z face)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide], useExtentsHint=False)
    Minv = np.linalg.inv(_M(prim))
    top = -math.inf
    for q in Usd.PrimRange(prim):
        if not q.HasAPI(UsdPhysics.CollisionAPI):
            continue
        r = cache.ComputeWorldBound(q).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        for c in np.array(np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]])).T.reshape(-1, 3):
            top = max(top, float((Minv @ np.r_[c, 1.0])[2]))
    return top if math.isfinite(top) else 0.0


class WipeWorld:
    """Per marked stage: the grids, the contact pairing and the per-step update. Built by ``gate`` (backend)."""

    def __init__(self, be, marks: dict):
        self.be = be
        self.marks = marks
        self.wiper_paths = sorted(marks["wipers"].values())
        self.surfaces: dict[str, dict] = {}
        self.steps = 0
        self.contact_steps = 0
        self.trace: list[list[float]] = []
        self.t_last = None
        self.prepared: dict = {}
        self.errors = 0

    # before play
    def prepare(self) -> None:
        """PhysxContactReportAPI (threshold 0) on each wiper that has none; contact processing on. Reporting only."""
        from pxr import PhysxSchema

        st = self.be.stage
        added = []
        for p in self.wiper_paths:
            prim = st.GetPrimAtPath(p)
            if not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                api.CreateThresholdAttr().Set(0.0)
                added.append(p)
        import carb

        s = carb.settings.get_settings()
        before = s.get("/physics/disableContactProcessing")
        s.set_bool("/physics/disableContactProcessing", False)
        self.prepared = {"report_api_added": added, "disableContactProcessing_was": before}
        for name, sv in self.marks["surfaces"].items():
            prim = st.GetPrimAtPath(sv["path"])
            z = sv["z"] if sv["z"] is not None else _face_z(prim)
            regs = sv["regions"] or {}
            if not regs:   # the whole face
                regs = {"all": self._whole_face(prim)}
            self.surfaces[name] = {"path": sv["path"], "z": float(z), "M": _M(prim),
                                   "grids": {rn: Grid(rv["center"], rv["half"], sv["cell"]) for rn, rv in regs.items()}}
        log.info("wipe scene: wipers %s surfaces %s %s", self.wiper_paths, list(self.surfaces), self.prepared)

    def _whole_face(self, prim) -> dict:
        from pxr import Usd, UsdGeom

        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeLocalBound(prim).ComputeAlignedRange()
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        return {"center": ((lo + hi) / 2)[:2].tolist(), "half": ((hi - lo) / 2)[:2].tolist()}

    def clear(self) -> None:
        for s in self.surfaces.values():
            for g in s["grids"].values():
                g.clear()
        self.trace = []
        self.steps = self.contact_steps = 0

    def _owner(self, path: str, roots) -> str | None:
        for r in roots:
            if path == r or path.startswith(r + "/"):
                return r
        return None

    def step(self) -> None:
        """After each physics step: this step's contact report, wiper x surface pairs only."""
        t = float(self.be.now())
        if self.t_last is not None and t < self.t_last - 1e-9:   # a sim reset: start over
            self.clear()
        self.t_last = t
        self.steps += 1
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        headers, data = get_physx_simulation_interface().get_contact_report()
        if not headers:
            return
        to_path = PhysicsSchemaTools.intToSdfPath
        spaths = {s["path"]: n for n, s in self.surfaces.items()}
        per: dict[str, list] = {}
        wipers_of: dict[str, set] = {}
        guard = self._guard()
        partners: dict[str, list] = {}
        if guard is not None:   # the read-out guard's validity (contact report HEADERS only): who touches whom
            for h in headers:
                if "LOST" in str(h.type).upper():
                    continue
                a0, a1 = str(to_path(h.actor0)), str(to_path(h.actor1))
                c0, c1 = str(to_path(h.collider0)), str(to_path(h.collider1))
                partners.setdefault(a0, []).append((a1, c1))
                partners.setdefault(a1, []).append((a0, c0))
        for h in headers:
            c0, c1 = str(to_path(h.collider0)), str(to_path(h.collider1))
            a0, a1 = str(to_path(h.actor0)), str(to_path(h.actor1))
            w = self._owner(c0, self.wiper_paths) or self._owner(a0, self.wiper_paths)
            other = c1 if w else c0
            if not w:
                w = self._owner(c1, self.wiper_paths) or self._owner(a1, self.wiper_paths)
                other = c0
            if not w:
                continue
            sroot = self._owner(other, spaths) or self._owner(a1 if other == c1 else a0, spaths)
            if not sroot:
                continue
            o, n = int(h.contact_data_offset), int(h.num_contact_data)
            per.setdefault(spaths[sroot], []).extend(data[i] for i in range(o, o + n))
            if n:
                wipers_of.setdefault(spaths[sroot], set()).add(w)
        if not per:
            return
        h = physics_step(self.be)   # the step the report's impulses cover (not the 1/240 s tick: 1/n of the force)
        for sname, pts in per.items():
            if not pts:   # a pair's header with no contact points this step (lost or just separated)
                continue
            s = self.surfaces[sname]
            P = np.array([[d.position[0], d.position[1], d.position[2]] for d in pts], float).reshape(-1, 3)
            N = np.array([[d.normal[0], d.normal[1], d.normal[2]] for d in pts], float).reshape(-1, 3)
            J = np.array([[d.impulse[0], d.impulse[1], d.impulse[2]] for d in pts], float).reshape(-1, 3)
            sep = np.array([float(d.separation) for d in pts], float)
            F = float(np.abs(np.einsum("ij,ij->i", J, N)).sum() / h)
            if guard is not None:   # live read-out guard (lab_autonomy/wrist_guard.py WipeGuard): F or the hand estimate
                if guard.xn != 1.0:   # TEST HOOK ONLY (LAB_WRIST_GUARD_TEST_XN): PhysX's xN report fault, simulated
                    F *= guard.xn
                ws = wipers_of.get(sname) or set()
                if len(ws) == 1:
                    F = guard.check(sname, F, np.asarray(s["M"], float)[:3, 2], next(iter(ws)), partners, t)
                else:
                    guard.count_unchecked(sname, t, "two_wipers" if ws else "no_wiper")
            Minv = np.linalg.inv(s["M"])
            L = P @ Minv[:3, :3].T + Minv[:3, 3]
            patch = patch_of(L[:, :2], sep)
            self.contact_steps += 1
            for g in s["grids"].values():
                g.add(patch, F, t)
            if len(self.trace) < 4 * TRACE_MAX:
                c = patch.mean(0) if len(patch) else L[:, :2].mean(0)
                self.trace.append([round(t, 5), round(F, 4), round(poly_area(patch), 7), round(float(c[0]), 5),
                                   round(float(c[1]), 5)])

    def _guard(self):
        """The wipe read-out guard (lab_autonomy/wrist_guard.py WipeGuard), None when off or unavailable."""
        g = getattr(self, "_wipe_guard", None)
        if g is None:
            try:
                from lab_autonomy import wrist_guard as WG

                g = WG.WipeGuard(self.be) if WG.guard_mode() != "off" else False
            except Exception:  # noqa: BLE001
                g = False
            self._wipe_guard = g
        return g or None

    def read(self, surface=None, region=None, min_force_n=1.0, min_steps=2, clear=False, trace=False,
             cells=False) -> dict:
        out: dict[str, Any] = {"t": float(self.be.now()), "wipe_scene": True, "wipers": self.wiper_paths,
                               "steps": self.steps, "contact_steps": self.contact_steps, "dt": float(self.be.dt),
                               "min_force_n": float(min_force_n), "min_steps": int(min_steps), "surfaces": {},
                               "prepared": self.prepared, "errors": self.errors}
        if physics_step(self.be) != float(self.be.dt):   # n > 1 steps per tick only: a 240 Hz answer is unchanged
            out["physics_dt"] = physics_step(self.be)
        for sn, s in self.surfaces.items():
            if surface and sn != surface:
                continue
            regs = {}
            for rn, g in s["grids"].items():
                if region and rn != region:
                    continue
                m = g.wiped_mask(min_force_n, min_steps)
                r = {"coverage": float(m.mean()), "cells": int(len(m)), "wiped_cells": int(m.sum()), "cell": g.cell,
                     "center": g.center.tolist(), "half": g.half.tolist(), "nx": g.nx, "ny": g.ny,
                     "max_force_n": float(g.fmax.max()) if len(g.fmax) else 0.0,
                     "touched_cells": int((g.counts[:, 0] > 0).sum())}
                if cells:
                    r["counts"] = g.counts[:, g.level_index(min_force_n)].tolist()
                    r["ax"] = np.round(g.ax, 5).tolist()
                    r["ay"] = np.round(g.ay, 5).tolist()
                regs[rn] = r
            out["surfaces"][sn] = {"path": s["path"], "face_z": s["z"], "regions": regs}
        if trace:
            tr = self.trace
            k = max(1, int(math.ceil(len(tr) / TRACE_MAX)))
            out["trace"] = tr[::k]
        if clear:
            self.clear()
        return out


def gate(be) -> WipeWorld | None:
    """Called by serve_lab's LabIsaacBackend right after the stage opens. None (and nothing touched) unless the stage
    marks a wiper and a surface."""
    marks = scene_marks(be.stage)
    if not is_wipe_scene(marks):
        return None
    return WipeWorld(be, marks)


class WipeCoverPlugin:
    """openyam_bench server plugin: the ``world.wiped`` op; per-tick work only on a marked stage."""

    def __init__(self):
        self.server = None

    def start(self, server) -> None:
        self.server = server
        server.extra_ops[OP] = self._op

    def close(self) -> None:
        pass

    def _ww(self):
        return getattr(self.server.backend, "_wipe_world", None) if self.server is not None else None

    def on_tick(self, server, state, commands) -> None:
        ww = self._ww()
        if ww is None:
            return
        try:
            ww.step()
        except Exception:  # noqa: BLE001 - recorded in the answer; never stops the server
            ww.errors += 1
            if ww.errors <= 5:
                log.exception("wipe coverage step failed")

    async def _op(self, net, conn, surface=None, region=None, min_force_n=1.0, min_steps=2, clear=False, trace=False,
                  cells=False, **_):
        def go():
            ww = self._ww()
            if ww is None:
                return {"t": float(self.server.backend.now()), "wipe_scene": False, "surfaces": {}}
            return ww.read(surface, region, float(min_force_n), int(min_steps), bool(clear), bool(trace), bool(cells))

        return await net._call(go)


def query(bench, **kw) -> dict:
    """Client side: one world.wiped call through an openyam_bench client (the wrist.read pattern)."""
    return bench._l.run(bench.aio._t.request(OP, **kw))
