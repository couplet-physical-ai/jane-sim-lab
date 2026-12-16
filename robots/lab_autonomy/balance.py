"""Station 'balance' of the materials-testing loop, fully autonomous: weigh the Denstone ball on the Sartorius
Entris II (P2, P7) and measure it with the digital caliper (P3).

The cell stands in front of the east bench (robots/tools/scenarios/balance.py, robots/tools/balance_cell_check.py:
lab (1.62, 3.42), facing north, lift at max). The balance stands at the front of the bench, its left draft-shield
door (door_l) toward the cell; the sample dish with the ball in front of it.

P2 weigh (technician's step 3, lab procedure), both arms at once wherever a technician uses both hands:
1. Look: pole camera -> the ball in its dish; the balance's own display (exowatt:reading_g / stable) -> zero.
2. Tare if the empty pan does not read 0.000 g: a fingertip pushes the Tare key down (contact press).
3. CONCURRENTLY: the LEFT arm slides the draft door open (fingertip on the door's grip strip, pushed back 150 mm)
   while the RIGHT arm looks at the dish with its wrist camera and picks the ball (Anvil gripper law, gentle close).
4. The right arm carries the ball in through the open side (hand tilted <= 20 deg, the 116 mm rack housing fits the
   146 mm opening: checked against the balance's exact collider boxes and the hand's real collision meshes), sets it
   on the pan, lets go and backs out; then it slides the door shut (fingertip on the strip's back face) while the left
   arm parks.
5. Wait for the balance to report a stable reading; read it (the display = exowatt:reading_g).
6. CONCURRENTLY: the left arm opens the door again while the right arm comes to the opening; the right arm takes
   the ball off the pan and back to the dish (Transfer.place into the perceived dish), the left arm closes the door.

What the robot is told vs what it senses: taught points = the balance's affordance frames (machine.list) and the
dish's station prior; sensed = the ball (pole + wrist RGB-D), the door and key positions (the balance's joints, read
like a door switch), the reading (the balance's display). Simulator ground truth only scores (score()).

    python -m lab_autonomy.balance weigh --target ws://127.0.0.1:8771 --video
"""
from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
from openyam_bench.geometry import Pose

from . import perception as P
from .capacity import CAPS, GRIPPER, check_trajectory, grip_check
from .dualarm import UnionSDF
from .executor import Executor, StepResult
from openyam_bench.control.trajectory import Trajectory

from .transfer import (GRIP_PRELOAD, GRIP_SPEED, PAD_X, TCP_IN_HAND, TIP_BELOW_TCP, Grip, JointGoal, JointPath, LineTo, Scene,
                       Transfer, _pose, _rot_down, smooth_path_time)

log = logging.getLogger("lab_autonomy.balance")
REPO = Path(__file__).resolve().parents[2]
_DEBUG = bool(int(__import__("os").environ.get("LAB_DEBUG_GT", "0")))


# ---------------------------------------------------------------------------------------------- small helpers
def frame(X, Z, p) -> Pose:
    """Pose with axes X (orthogonalised against Z), Y = Z x X, Z at ``p``."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    Z = Z / np.linalg.norm(Z)
    X = X - np.dot(X, Z) * Z
    X /= np.linalg.norm(X)
    return _pose(np.stack([X, np.cross(Z, X), Z], axis=1), p)


def _shift(M, d) -> np.ndarray:
    M = np.array(M.matrix if isinstance(M, Pose) else M, float)
    M[:3, 3] += np.asarray(d, float)
    return M


def fit_ball_in_hand(pts, T, cam_p, r: float, exp, *, y_gap: float = 0.0105, seed: int = 3):
    """Known-radius sphere fit of a HELD ball in the hand's TCP frame from wrist RGB-D points (world): the points between
    the pads (|y| < ``y_gap``: the pad faces sit at |y| ~ r - preload) within r + 6 mm of the expected centre ``exp``.
    perception.detect_spheres assumes a ball seen from ABOVE (+z up: the centre below the visible cap); in the TCP frame
    the camera looks along +z, so the fit runs in a frame whose z points from the ball toward the camera (``cam_p``).
    (Fitting raw TCP-frame points put every cap on the wrong side: Caliper's 'horizontal hand' check never saw the
    ball.) Returns (centre (TCP frame), rms, inliers, crop points) or (None, None, 0, crop points)."""
    T = np.asarray(T, float)
    loc = (np.asarray(pts, float) - T[:3, 3]) @ T[:3, :3]
    exp = np.asarray(exp, float)
    crop = loc[(np.linalg.norm(loc - exp, axis=1) < r + 0.006) & (np.abs(loc[:, 1]) < y_gap)]
    if len(crop) < 60:
        return None, None, 0, int(len(crop))
    u = (np.asarray(cam_p, float) - T[:3, 3]) @ T[:3, :3] - exp
    u /= np.linalg.norm(u)
    a = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, u)
    e1 /= np.linalg.norm(e1)
    R = np.stack([e1, np.cross(u, e1), u], axis=1)  # fit frame axes in the TCP frame, z toward the camera
    dets = P.detect_spheres(crop @ R, r, support=None, min_inliers=40, max_spheres=3, rng=np.random.default_rng(seed))
    best = None
    for d in dets:
        c = R @ d.center
        if abs(c[1]) < 0.006 and np.linalg.norm(c - exp) < 0.012 and (best is None or d.inliers > best[2]):
            best = (c, float(d.rms), int(d.inliers))
    if best is None:
        return None, None, 0, int(len(crop))
    return best[0], best[1], best[2], int(len(crop))


class _Margin:
    """Temporarily set a collision checker's margin."""

    def __init__(self, ck, margin):
        self.ck, self.m = ck, margin

    def __enter__(self):
        self.old, self.ck.margin = self.ck.margin, self.m

    def __exit__(self, *a):
        self.ck.margin = self.old


# ---------------------------------------------------------------------------------------------- exact geometry
class BalanceGeom:
    """The balance's colliders as exact oriented boxes (USD Cube colliders; the few mesh colliders by their local
    bounding box), grouped per rigid body, in the bench ``world`` frame. ``distance(points)`` is the exact signed
    distance to their union (the voxel lab map is 1 cm: too coarse for a 146 mm door opening and a 4.5 mm strip).
    Bodies that move (the side door) are shifted along the balance's X by their current slide (``set_slide``)."""

    def __init__(self, stage_path, root: str, world_T_stage: np.ndarray):
        from pxr import Usd, UsdGeom, UsdPhysics

        st = Usd.Stage.Open(str(stage_path))
        prim = st.GetPrimAtPath(root)
        cache = UsdGeom.XformCache()
        self.T_lab_B = np.array(cache.GetLocalToWorldTransform(prim)).T
        self.T_lab_B[:3, :3] /= np.linalg.norm(self.T_lab_B[:3, :3], axis=0)
        self.W = np.asarray(world_T_stage, float)
        self.T_w_B = self.W @ self.T_lab_B  # balance frame in bench world
        self.geometry = dict((prim.GetCustomDataByKey("exowatt") or {}).get("geometry", {}) or {})
        C, A, H, body, names = [], [], [], [], []
        for p in Usd.PrimRange(prim):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            T = np.array(cache.GetLocalToWorldTransform(p)).T
            if p.IsA(UsdGeom.Cube):
                s = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0)
                lo, hi = -np.full(3, s / 2), np.full(3, s / 2)
            else:
                ext = UsdGeom.Boundable(p).GetExtentAttr().Get()
                if ext is None:
                    pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
                    lo, hi = pts.min(0), pts.max(0)
                else:
                    lo, hi = np.array(ext[0], float), np.array(ext[1], float)
            Tw = self.W @ T
            sc = np.linalg.norm(Tw[:3, :3], axis=0)
            R = Tw[:3, :3] / sc
            c = Tw[:3, :3] @ ((lo + hi) / 2) + Tw[:3, 3]
            C.append(c)
            A.append(R)
            H.append(np.abs(sc * (hi - lo) / 2))
            rel = str(p.GetPath())[len(root) + 1:]
            body.append(rel.split("/")[0])
            names.append(rel)
        self.c0, self.R, self.h = np.array(C), np.array(A), np.array(H)
        self.body, self.names = np.array(body), names
        self.slide = {}
        self.xB = self.T_w_B[:3, 0]

    def __getstate__(self) -> dict:  # pickled with the planner (LAB_PLAN_DUMP): USD custom-data values (Vt arrays) as plain lists
        def plain(v):
            if v is None or isinstance(v, (bool, int, float, str)):
                return v
            if hasattr(v, "items"):
                return {str(k): plain(x) for k, x in v.items()}
            try:
                return [plain(x) for x in v]
            except TypeError:
                return repr(v)

        d = dict(self.__dict__)
        d["geometry"] = plain(self.geometry)
        return d

    def set_slide(self, body: str, q: float) -> None:
        self.slide[body] = float(q)

    def centers(self) -> np.ndarray:
        c = self.c0.copy()
        for b, q in self.slide.items():
            c[self.body == b] += q * self.xB
        return c

    def box(self, name: str):
        """(centre, R, half) of the collider whose path ends with ``name`` (current slide applied)."""
        i = next(k for k, n in enumerate(self.names) if n.endswith(name))
        return self.centers()[i], self.R[i], self.h[i]

    def distance(self, points, skip: tuple[str, ...] = ()) -> np.ndarray:
        P_ = np.asarray(points, float)
        shp = P_.shape[:-1]
        P_ = P_.reshape(-1, 3)
        out = np.full(len(P_), 10.0)
        lo, hi = P_.min(0) - 0.05, P_.max(0) + 0.05
        C = self.centers()
        rad = np.linalg.norm(self.h, axis=1)
        for i in range(len(C)):
            if skip and any(s in self.names[i] for s in skip):
                continue
            if np.any(C[i] + rad[i] < lo) or np.any(C[i] - rad[i] > hi):
                continue
            q = (P_ - C[i]) @ self.R[i]
            d = np.abs(q) - self.h[i]
            outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
            inside = np.minimum(np.max(d, axis=1), 0.0)
            out = np.minimum(out, outside + inside)
        return out.reshape(shp)

    def B(self, x, y, z) -> np.ndarray:
        """Balance-frame point -> bench world."""
        return (self.T_w_B @ np.array([x, y, z, 1.0]))[:3]

    def to_B(self, p) -> np.ndarray:
        return (np.linalg.inv(self.T_w_B) @ np.array([*p, 1.0]))[:3]

    def dir(self, v) -> np.ndarray:
        return self.T_w_B[:3, :3] @ np.asarray(v, float)


class _Credit:
    """The balance's exact SDF plus a fixed credit, for the SPHERE checker only: the arm's collision spheres
    over-cover its links by up to 22 mm (hand: 153 mm sphere width vs the 116 mm housing), so near the draft shield
    they would forbid poses the real hand clears by centimetres. Every motion near the balance is therefore also
    checked with the real link meshes against the exact boxes (BalanceStation.mesh_clear), which is the arbiter."""

    def __init__(self, geom: BalanceGeom, credit: float):
        self.g, self.credit = geom, float(credit)

    def distance(self, points):
        return self.g.distance(points) + self.credit


class _SkipSDF:
    """The balance's exact SDF without some colliders (contact with the strip / pan / keys is intended)."""

    def __init__(self, geom: BalanceGeom, skip):
        self.g, self.skip = geom, tuple(skip)

    def distance(self, points):
        return self.g.distance(points, skip=self.skip)


class MeshPoints:
    """Surface samples (~3 mm) of an arm's real collision meshes (links link3..fingers), for exact clearance checks
    where the conservative sphere model is too fat (the hand's spheres are 153 mm wide, its housing is 116 mm)."""

    LINKS = ("link3", "link4", "link5", "link6", "hand", "left_finger", "right_finger")

    def __init__(self, model, spacing: float = 0.003):
        from .robot_model import sample_triangles

        self.m = model
        self.pts = {}
        for ln in self.LINKS:
            if ln not in model.link_index:
                continue
            P_ = []
            for V, F in model.collision_meshes(ln):
                tri = np.asarray(V)[np.asarray(F)]
                P_ += [np.asarray(s).reshape(-1, 3) for s in sample_triangles(tri, spacing)]
                P_.append(np.asarray(V).reshape(-1, 3))
            if P_:
                A = np.concatenate(P_)
                _, u = np.unique(np.round(A / (0.5 * spacing)), axis=0, return_index=True)
                self.pts[ln] = A[np.sort(u)]

    def world(self, q, finger_q: float, links=None) -> np.ndarray:
        T = self.m.link_transforms(np.asarray(q, float).reshape(1, 6), finger_q)[0]
        out = []
        for ln, P_ in self.pts.items():
            if links is not None and ln not in links:
                continue
            Tl = T[self.m.link_index[ln]]
            out.append(P_ @ Tl[:3, :3].T + Tl[:3, 3])
        return np.concatenate(out)



# ---------------------------------------------------------------------------------------------- the station
class BalanceStation(Transfer):
    """The cell at the balance: machine interface (affordances, joints, display), exact draft-shield geometry, door
    pushes, key presses, ball onto / off the pan through the open side door, dish pick / place (Transfer)."""

    DOOR = "door_l"

    def __init__(self, bench, cfg: dict, *, stage_path):
        self.bc = cfg["balance"]
        root = f"/World/Props/{self.bc['prop']}"
        super().__init__(bench, cfg, stage_path=stage_path, env_exclude=(root,))
        self.geom = BalanceGeom(stage_path, root, self.world_T_stage)
        self.env_lab = self.env
        self.env = UnionSDF(self.env_lab, _Credit(self.geom, float(self.bc.get("sphere_credit", 0.014))))
        self.env_tight = UnionSDF(self.env_lab, self.geom)  # free-space transfers: the sphere model's full margin
        for s in ("left", "right"):
            self.checkers[s].env = self.env
        self.home = np.asarray(cfg["cell"]["start_q"], float)
        self.mesh = {s: MeshPoints(self.models[s]) for s in ("left", "right")}
        self.door_arm = self.bc.get("door_arm", "left")
        self.ball_arm = self.bc.get("ball_arm", "right")
        self.pan_top = float(self.geom.geometry.get("pan_top", 0.093))
        self.dry: dict | None = None  # offline checks: {"joints": {...}, "state": {...}} instead of the server
        self.released_at = None  # where the ball was let go on the pan (world)
        self.bih = None  # the held ball's centre in the TCP frame as MEASURED by the wrist camera (None: nominal)
        self._tip_cache = {}
        self._why, self._clear = "", 0.0

    # ------------------------------------------------------------------ the held ball (planning model)
    def ball_in_tcp(self) -> np.ndarray:
        """Where the held ball sits in the TCP frame for planning: the wrist camera's measurement after the lift
        (Weigh.check_ball_in_hand), else the nominal grasp spot (PAD_X ahead of the TCP axis, between the pads). The GPU
        grasp aims the ball 3.5 mm deeper on the pads (Transfer.aim_deeper), so the nominal spot is ~3.5 mm off: with the
        hand horizontal in the side opening that put the real ball 3.5 mm LOWER than planned (P7 s2: it hit the pan's
        edge and was stripped from the hand)."""
        if self.bih is not None:
            return np.asarray(self.bih, float)
        return np.array([PAD_X, 0.0, self._ball_below_tcp()])

    def _ck(self, side: str, *, holding: bool = False, avoid_balls: bool = True, finger_q: float | None = None) -> dict:
        kw = super()._ck(side, holding=holding, avoid_balls=avoid_balls, finger_q=finger_q)
        if holding and self.bih is not None:
            kw["attached"] = (self.ball_in_tcp()[None], np.array([self.r]))
        return kw

    # ------------------------------------------------------------------ the other arm, for planning ahead
    _other_q = None

    def _other_spheres(self, side: str):
        """The other arm as an obstacle: where it is, or (planning ahead, ``other_at``) where it will be."""
        if self._other_q is not None:
            q, fq = self._other_q
            o = "right" if side == "left" else "left"
            c, r, _ = self.models[o].spheres_world(q, fq)
            return (c, r)
        return super()._other_spheres(side)

    class _OtherAt:
        def __init__(self, st, q, fq):
            self.st, self.v = st, (np.asarray(q, float), float(fq))

        def __enter__(self):
            self.st._other_q = self.v

        def __exit__(self, *a):
            self.st._other_q = None

    def other_at(self, q, finger_q: float = 0.0):
        return self._OtherAt(self, q, finger_q)

    # ------------------------------------------------------------------ machine interface (as FurnaceLoad's)
    def _req(self, op, **kw):
        return self.bench._l.run(self.bench.aio._t.request(op, **kw))

    def machine(self) -> dict:
        if self.dry is not None:
            return {"id": self.bc["machine"], "state": dict(self.dry["state"]), "joints": dict(self.dry["joints"]), "affordances": {}}
        return next(m for m in self._req("machine.list") if m["id"] == self.bc["machine"])

    def joint(self, name: str, m: dict | None = None) -> float:
        m = m or self.machine()
        j = m["joints"]
        return float((j if isinstance(j, dict) else dict((x[0], x[1]) for x in j))[name])

    def state(self, m: dict | None = None) -> dict:
        return (m or self.machine())["state"]

    def aff(self, name: str, m: dict | None = None) -> np.ndarray:
        if self.dry is not None:  # offline: the collider of the part instead of its affordance frame
            T = np.eye(4)
            body = {"key_tare": "key_tare/collision/cap", "key_onoff": "key_onoff/collision/cap", "pan": "pan/collision/disc"}[name.split("/")[0]]
            c, R, h = self.geom.box(body)
            T[:3, 3] = c + self.geom.dir([0, 0, 1]) * float(np.abs(np.linalg.inv(self.geom.T_w_B[:3, :3]) @ R @ np.diag(h))[2].sum())
            return T
        m = m or self.machine()
        A = m["affordances"]
        k = next((k for k in A if k.endswith(name)), None) or next(k for k in A if name.split("/")[0] in k)
        return np.array(A[k]["T_world"], float)

    def sync_door(self, m: dict | None = None) -> float:
        """The door's slide (m, 0 = closed, -0.150 = open stop) from the balance's door joint; updates the exact
        geometry the planners check against."""
        q = self.joint(f"{self.DOOR}_slide", m)
        self.geom.set_slide(self.DOOR, q)
        return q

    def lab(self, xyz) -> np.ndarray:
        return (self.world_T_stage @ np.array([*xyz, 1.0]))[:3]

    # ------------------------------------------------------------------ exact checks
    def tip_box(self, side: str, finger_q: float, depth: float) -> dict:
        """Extent of the two fingers' real meshes within ``depth`` of the fingertip plane, in the TCP frame."""
        key = (side, round(finger_q, 4), round(depth, 4))
        if key not in self._tip_cache:
            m = self.models[side]
            q = np.zeros(6)
            Tt = m.tcp_pose(q).matrix
            P_ = self.mesh[side].world(q, finger_q, links=("left_finger", "right_finger"))
            L = (P_ - Tt[:3, 3]) @ Tt[:3, :3]
            zt = float(L[:, 2].max())
            s = L[L[:, 2] >= zt - depth]
            self._tip_cache[key] = {"z_tip": zt, "x": (float(s[:, 0].min()), float(s[:, 0].max())),
                                    "y": (float(s[:, 1].min()), float(s[:, 1].max()))}
        return self._tip_cache[key]

    def mesh_clear(self, side: str, path, finger_q: float, *, skip=(), links=None, ball: bool = False, ball_pan: bool = False) -> float:
        """Smallest distance (m) of the arm's real link meshes (and the held ball) to the balance's exact boxes (minus
        ``skip``) and the lab map, over the joint ``path``. The ball is checked against the pan only with
        ``ball_pan`` (it is set down ON the pan at the end of the set-down line, nowhere else)."""
        best = 10.0
        sdf = _SkipSDF(self.geom, skip)
        for q in path:
            P_ = self.mesh[side].world(q, finger_q, links=links)
            d = min(float(sdf.distance(P_).min()), float(self.env_lab.distance(P_).min()))
            if ball:  # the held ball (where the wrist camera measured it in the hand)
                T = self.models[side].tcp_pose(q).matrix
                c = T[:3, 3] + T[:3, :3] @ self.ball_in_tcp()
                d = min(d, float(self.geom.distance(c[None], skip=tuple(skip) + (() if ball_pan else ("pan/",)))[0]) - self.r)
            best = min(best, d)
        return best

    def ik_checked(self, side: str, pose: Pose, seed, *, finger_q: float, holding: bool = False, margin: float = 0.004, skip=(),
                   ck: dict | None = None, tries: int = 4):
        """Collision-free IK (sphere model, balance credit) whose real meshes also clear the exact geometry by
        ``margin``; several IK seeds (the current q, the tucked start, Anvil's home)."""
        ck = ck if ck is not None else self._ck(side, holding=holding, avoid_balls=False, finger_q=finger_q)
        pl = self.planners[side]
        seeds = [np.asarray(seed, float), self.home, np.asarray(self.desc.arms[side].home, float)]
        for k, sd in enumerate(seeds[:tries]):
            q = pl.ik(pose, sd, collision_kwargs=ck, seed=k)
            if q is None:
                self._why = f"IK: {pl.last_status}"
                continue
            d = self.mesh_clear(side, [q], finger_q, skip=skip, ball=holding)
            if d >= margin:
                return q
            self._why = f"IK: real meshes {1e3 * d:.1f} mm from the balance"
        return None

    def plan_traj(self, side: str, q_goal, *, finger_q: float, holding: bool = False, ck: dict | None = None, margin: float = 0.003,
                  skip=(), timeout: float = 6.0, label: str = "move"):
        """RRT plan (sphere model, balance credit) + time-optimal retiming, then the executed trajectory sampled every
        ~1 cm of motion with the real meshes against the exact draft shield (>= ``margin``). Trajectory or None."""
        from .dualarm import sample_traj

        pl = self.planners[side]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = ck if ck is not None else self._ck(side, holding=holding, avoid_balls=False, finger_q=finger_q)
        ckr = self.checkers[side]
        # a fixed joint goal: the angles nearest the start (goal_nearest_turn; bit for bit unchanged unless more than planner.GOAL_TURN_THRESHOLD away)
        qg = self.goal_nearest_turn(side, q0, np.asarray(q_goal, float), label=label, site="balance.plan_traj")
        env0 = ckr.env
        ckr.env = self.env_tight  # transfers keep the sphere model's full margin from the balance where they can
        try:
            T0 = {k: float(v[0]) for k, v in ckr.terms_batch(q0[None], **ck).items()}
            T1 = {k: float(v[0]) for k, v in ckr.terms_batch(qg[None], **ck).items()}
            m_env = min([T[k] for T in (T0, T1) for k in T if k not in ("self", "attached_self")] + [ckr.margin + 0.002]) - 0.002
            m_self = min([T[k] for T in (T0, T1) for k in T if k in ("self", "attached_self")] + [ckr.self_margin + 0.002]) - 0.002
            if m_env < ckr.margin or m_self < ckr.self_margin:  # an end inside the margin (a contact phase): plan out of it
                self.note("plan_in_margin", side=side, label=label, start_mm={k: round(1e3 * v, 1) for k, v in T0.items()},
                          goal_mm={k: round(1e3 * v, 1) for k, v in T1.items()})
            old_m, old_s = ckr.margin, ckr.self_margin
            ckr.margin, ckr.self_margin = min(old_m, m_env), min(old_s, m_self)
            # real meshes: >= 10 mm from the balance / lab along the way, or what the ends allow
            d_ends = min(self.mesh_clear(side, [q0], finger_q, skip=skip, ball=holding), self.mesh_clear(side, [qg], finger_q, skip=skip, ball=holding))
            margin = max(min(0.010, d_ends - 0.002), min(margin, d_ends - 0.002), -0.002)
            slow = d_ends < 0.08  # moves that start or end near the balance: contact caps (small tracking error)
            try:
                return self._plan_traj(side, q0, qg, ck, finger_q, holding, margin, skip, timeout, label, slow)
            finally:
                ckr.margin, ckr.self_margin = old_m, old_s
        finally:
            ckr.env = env0

    #: Shortcut budgets (ArmPlanner.plan ``shortcut_tries``) per plan_traj attempt: the first is the planner's default;
    #: the next ones re-plan the SAME seed (identical RRT; k tries = the first k of the 100-try sequence, then pruned)
    #: only when the timed path fails the real-mesh check. Near the balance the sphere model's margin is relaxed to what
    #: a contact-phase end allows (plan_traj: ~0 mm for 'to the dish'), so the 100 tries of the deterministic budget
    #: (planner since 2026-11-15) pull the path tight against the sphere model, and the real meshes come within the
    #: 10 mm free-space margin (vla-bench P2/P7: 7 of 9 hold-out rows failed 'to the dish' on all 6 attempts); the old
    #: wall-clock planner shortcut for 0.5 s (~10-20 tries in this collision context on a loaded GPU box) and passed.
    #: DATASETS.md "Planner budget" (tools/balance_plan_replay.py). A plan that passes with the default budget is unchanged.
    SHORTCUT_RETRY = (100, 25, 8)

    def _attempt_path(self, side, attempt, q0, qg, ck, timeout, tries):
        """Joint path of _plan_traj's ``attempt`` (0-1: straight RRT, 2-4: to a point over the goal + straight down,
        5: via the tucked start pose) with ``tries`` shortcut tries per RRT plan, or None (pl.last_status)."""
        pl = self.planners[side]
        if attempt < 2:
            return pl.plan(q0, qg, timeout=timeout, seed=len(self.events) + 17 * attempt, shortcut_tries=tries, **ck)
        if attempt < 5:  # from above: plan to a point 10-25 cm over the goal, then straight down onto it
            up = (0.10, 0.18, 0.25)[attempt - 2]
            Tg = self.models[side].tcp_pose(qg).matrix
            Tg[2, 3] += up
            q_up = pl.ik(Pose.from_matrix(Tg), qg, collision_kwargs=ck)
            if q_up is None:
                return None
            down = pl.cartesian(q_up, self.models[side].tcp_pose(qg), step=0.005, **{**ck, "ignore_env": True})
            p1 = pl.plan(q0, q_up, timeout=timeout, seed=31 + attempt, shortcut_tries=tries, **ck) if down is not None else None
            if p1 is None:
                return None
            path = list(p1) + list(down)[1:]
            if np.max(np.abs(np.asarray(path[-1]) - qg)) > 1e-3:
                path.append(qg)
            return path
        # last resort: via the tucked start pose (two plans), each to the angles nearest its start (goal_nearest_turn;
        # unchanged unless more than planner.GOAL_TURN_THRESHOLD away)
        via = self.goal_nearest_turn(side, q0, self.home, label="plan_traj: via the tucked start", site="balance._attempt_path:via")
        p1 = pl.plan(q0, via, timeout=timeout, seed=7, shortcut_tries=tries, **ck)
        if p1 is None:
            return None
        qg = self.goal_nearest_turn(side, via, qg, label="plan_traj: from the tucked start", site="balance._attempt_path:from_via")
        p2 = pl.plan(via, qg, timeout=timeout, seed=11, shortcut_tries=tries, **ck)
        return None if p2 is None else list(p1) + list(p2)[1:]

    def _plan_traj(self, side, q0, q_goal, ck, finger_q, holding, margin, skip, timeout, label, slow=False):
        from .dualarm import sample_traj

        pl = self.planners[side]
        qg = np.asarray(q_goal, float)
        tight = []  # (attempt, shortcut tries, real-mesh mm) of every timed path that failed the real-mesh check
        for attempt in range(6):
            for tries in self.SHORTCUT_RETRY:  # fewer tries only after a real-mesh failure (see SHORTCUT_RETRY)
                path = self._attempt_path(side, attempt, q0, qg, ck, timeout, tries)
                if path is None:  # no path: fewer shortcut tries cannot help (same RRT)
                    self._why = f"{label}: {pl.last_status}"
                    break
                traj = self.time_path(side, path, slow=slow, ck=ck, payload=self.mass if holding else 0.0)
                n = max(10, int(np.ceil(float(traj.duration) / 0.04)))
                Q = sample_traj(traj, np.linspace(0.0, float(traj.duration), n))
                d = self.mesh_clear(side, Q, finger_q, skip=skip, ball=holding)
                if d >= margin:
                    if tight:  # (noted only here: _attempt_path seeds by len(self.events))
                        self.note("plan_shortcut_retry", side=side, label=label, margin_mm=round(1e3 * margin, 1), ok=[attempt, tries, round(1e3 * d, 1)],
                                  tight=tight)
                    return traj
                self._why = f"{label}: planned path's real meshes {1e3 * d:.1f} mm from the balance"
                tight.append([attempt, tries, round(1e3 * d, 1)])
                log.info("plan_traj %s: attempt %d, %d shortcut tries: real meshes %.1f mm < %.1f mm", label, attempt, tries, 1e3 * d, 1e3 * margin)
        if tight:
            self.note("plan_shortcut_retry", side=side, label=label, margin_mm=round(1e3 * margin, 1), ok=None, tight=tight)
        return None

    def exact_line(self, side: str, q0, target: Pose, finger_q: float, *, skip=(), margin: float = 0.002, ball: bool = False,
                   step: float = 0.003, label: str = "line", ball_pan: bool = False):
        """Straight TCP line q0 -> target: IK continuity + the sphere model's self / other-arm checks (no lab map), then
        the real meshes against the exact balance geometry and the lab map (>= ``margin``). Joint path or None."""
        pl = self.planners[side]
        ck = {"finger_q": finger_q, "ignore_env": True, "other_spheres": self._other_spheres(side)}
        if ball:
            ck["attached"] = (self.ball_in_tcp()[None], np.array([self.r]))
        path = pl.cartesian(np.asarray(q0, float), target, step=step, **ck)
        if path is None and "joint jump" in pl.last_status:
            path = pl.cartesian(np.asarray(q0, float), target, step=0.0015, **ck)
        if path is None:
            self._why = f"{label}: {pl.last_status}"
            return None
        d = self.mesh_clear(side, path, finger_q, skip=skip, ball=ball, ball_pan=ball_pan)
        if d < margin:
            self._why = f"{label}: real meshes {1e3 * d:.1f} mm from the balance / lab"
            return None
        self._clear = d
        return path

    # ------------------------------------------------------------------ door
    def strip(self) -> dict:
        """The door's grip strip and the front post in the balance frame (current slide)."""
        def ext(name):
            c, R, h = self.geom.box(name)
            cB = self.geom.to_B(c)
            e = np.abs(np.linalg.inv(self.geom.T_w_B[:3, :3]) @ R) @ h
            return cB - e, cB + e

        s_lo, s_hi = ext(f"{self.DOOR}/collision/grip")
        p_lo, p_hi = ext("front_post_l")
        g_lo, g_hi = ext(f"{self.DOOR}/collision/glass")
        return {"x_front": s_hi[0], "x_back": s_lo[0], "y_out": s_hi[1], "y_glass": g_hi[1], "z": 0.5 * (s_lo[2] + s_hi[2]),
                "post_y": p_hi[1], "glass_x_rear": g_lo[0]}

    def hand_points(self, side: str, finger_q: float = 0.0) -> np.ndarray:
        """The hand's and fingers' real mesh points in the TCP frame (rigid w.r.t. the TCP)."""
        key = ("hand", side, round(finger_q, 4))
        if key not in self._tip_cache:
            q = np.zeros(6)
            Tt = self.models[side].tcp_pose(q).matrix
            P_ = self.mesh[side].world(q, finger_q, links=("hand", "left_finger", "right_finger"))
            self._tip_cache[key] = (P_ - Tt[:3, 3]) @ Tt[:3, :3]
        return self._tip_cache[key]

    def door_poses(self, side: str, mode: str, q_slide: float, target_slide: float):
        """Candidate pushes for the door, each (pre, start, end, out) TCP poses. The closed hand points at the door
        (yawed 0..+-40 deg about the vertical, several rolls); it is placed from its REAL mesh points so that every
        point stays outside the front post (open) / the glass (close) by the configured gap, and the points that
        overlap the strip's protruding depth touch its front face (open: pushed back toward -B_x) or its back face
        (close: pushed forward toward +B_x), 3 mm before contact at the start."""
        s = self.strip()
        Lh = self.hand_points(side, 0.0)
        gx = self.geom.dir
        Rb = self.geom.T_w_B[:3, :3]
        if mode == "open":
            y_min = s["post_y"] + self.bc.get("open_tip_gap", 0.0015)
            dx = target_slide - q_slide - 0.003
        else:
            y_min = s["y_glass"] + self.bc.get("close_tip_gap", 0.0015)
            dx = target_slide - q_slide + 0.003
        orients = []
        # per-arm candidates first (door_pitch_close_right ...), else the mode's
        pitches = self.bc.get(f"door_pitch_{mode}_{side}", self.bc.get(f"door_pitch_{mode}", [90, 0]))
        yaws = self.bc.get(f"door_yaw_{mode}_{side}", self.bc.get(f"door_yaw_{mode}", self.bc.get("door_yaw_deg", [0, 25, -25, 45, -45])))
        for p_deg in pitches:  # 90: fingertips straight down beside the shield
            for a_deg in ([0] if p_deg == 90 else yaws):
                orients.append((p_deg, a_deg))
        for p_deg, a_deg in orients:
            a, pt = math.radians(a_deg), math.radians(p_deg)
            # +a: the hand points toward +B_x (the balance's front); pitch tilts the pointing down
            ZB = np.array([math.sin(a) * math.cos(pt), -math.cos(a) * math.cos(pt), -math.sin(pt)])
            U = np.array([0, 0, 1.0]) if p_deg < 89 else np.array([1.0, 0, 0])
            X1 = U - np.dot(U, ZB) * ZB
            X1 /= np.linalg.norm(X1)
            X2 = np.cross(ZB, X1)
            a_deg = (p_deg, a_deg)
            for XB in (X1, -X1, X2, -X2):
                RB = np.stack([XB, np.cross(ZB, XB), ZB], axis=1)  # hand axes in the balance frame
                W = Lh @ RB.T  # hand points relative to the TCP, balance frame
                py = y_min - W[:, 1].min()
                over = W[W[:, 1] + py <= s["y_out"] - 0.0005]  # the part that overlaps the strip's depth
                if len(over) < 5:
                    continue
                if mode == "open":
                    px = s["x_front"] + 0.003 - over[:, 0].min()
                else:
                    px = s["x_back"] - 0.003 - over[:, 0].max()
                pz = s["z"] - 0.5 * (over[:, 2].min() + over[:, 2].max())
                R = Rb @ RB
                start = _pose(R, self.geom.B(px, py, pz))
                pre = Pose.from_matrix(_shift(start, gx([0, 0.05, 0])))
                end = Pose.from_matrix(_shift(start, gx([dx, 0, 0])))
                out = Pose.from_matrix(_shift(end, gx([0, 0.06, 0])))
                yield (a_deg, pre, start, end, out)

    def plan_door(self, side: str, mode: str, q_from=None, max_s: float = 40.0) -> dict | None:
        """IK + exact checks for a door push: joint q at the pre-pose, the approach line, the push line, the let-go.
        Returns {"q_pre", "approach", "push", "away"} (joint paths) or None (self._why). The candidate list is finite
        (door_poses), so the search is deterministic; ``max_s`` x planner.WALL_SAFETY wall seconds is only a safety net
        (until 2026-11-14 ``max_s`` itself cut the search, so a loaded box tried fewer candidates)."""
        from .planner import WALL_SAFETY

        q_slide = self.sync_door()
        target = -float(self.bc.get("open_slide", 0.147)) if mode == "open" else 0.0015
        q_from = np.asarray(getattr(self.bench.refresh(), side).q if q_from is None else q_from, float)
        skip = (f"{self.DOOR}/collision/grip",)
        t0 = time.monotonic()
        whys = []
        cands = []
        for a_deg, pre, start, end, out in self.door_poses(side, mode, q_slide, target):
            if time.monotonic() - t0 > WALL_SAFETY * max_s:
                log.warning("plan_door: WALL-TIME SAFETY CAP %.0f s hit after %d candidates (nondeterministic)", WALL_SAFETY * max_s, len(cands))
                self.note("wall_cap", where="plan_door", side=side, mode=mode, candidates=len(cands))
                break
            q_pre = self.ik_checked(side, pre, q_from, finger_q=0.0, margin=0.005)
            if q_pre is None:
                whys.append(f"yaw {a_deg}: pre {self._why}")
                continue
            # joint-space distance from where the arm is (the shoulder / J1 swing counts double: a pre-pose on the far
            # IK branch means swinging the whole arm around past the balance)
            dq = np.abs(q_pre - q_from)
            cands.append((float(2 * dq[0] + dq[1:].sum()), a_deg, q_pre, start, end, out))
            if len(cands) >= int(self.bc.get("door_candidates", 6)):
                break
        cands.sort(key=lambda c: c[0])
        for cost, a_deg, q_pre, start, end, out in cands:
            gap = float(self.bc.get("open_tip_gap" if mode == "open" else "close_tip_gap", 0.0015))
            mg = min(0.0008, 0.6 * gap)
            a = self.exact_line(side, q_pre, start, 0.0, skip=skip, margin=mg, label="approach")
            p = a and self.exact_line(side, a[-1], end, 0.0, skip=skip, margin=mg, label="push")
            w = p and self.exact_line(side, p[-1], out, 0.0, skip=skip, margin=mg, label="away")
            if not w:
                whys.append(f"yaw {a_deg}: {self._why}")
                continue
            return {"q_pre": q_pre, "approach": a, "push": p, "away": w, "slide_from": q_slide, "slide_to": target, "yaw": a_deg}
        self._why = f"door {mode}: " + "; ".join(whys[-4:])
        return None

    # ------------------------------------------------------------------ keys
    def tip_points(self, side: str, finger_q: float = 0.0, depth: float = 0.008) -> np.ndarray:
        """The closed fingertips' real mesh points within ``depth`` of the tip plane, in the TCP frame."""
        key = ("pts", side, round(finger_q, 4), round(depth, 4))
        if key not in self._tip_cache:
            q = np.zeros(6)
            Tt = self.models[side].tcp_pose(q).matrix
            L = (self.mesh[side].world(q, finger_q, links=("left_finger", "right_finger")) - Tt[:3, 3]) @ Tt[:3, :3]
            self._tip_cache[key] = L[L[:, 2] >= L[:, 2].max() - depth]
        return self._tip_cache[key]

    def press_frames(self, side: str, top):
        """Fingertip press poses on a control whose top surface centre is ``top`` (world): the hand pitched 0-50 deg
        away from the draft shield (fingertips toward the balance, the hand body in front of it), several rolls. For
        each orientation the lowest fingertip patch (points within 0.8 mm of the lowest) is centred on ``top``.
        Yields (R, p_touch) where p_touch puts the patch on the surface."""
        L = self.tip_points(side)
        for phi in np.radians(self.bc.get("key_pitch_deg", [35, 20, 50, 0])):
            Z = self.geom.dir([-math.sin(phi), 0.0, -math.cos(phi)])
            for X in (self.geom.dir([math.cos(phi), 0.0, -math.sin(phi)]), self.geom.dir([0, 1.0, 0]), self.geom.dir([0, -1.0, 0]),
                      self.geom.dir([-math.cos(phi), 0.0, math.sin(phi)])):
                R = np.stack([X, np.cross(Z, X), Z], axis=1)
                W = L @ R.T
                zmin = W[:, 2].min()
                patch = W[W[:, 2] <= zmin + 0.0008]
                c = patch.mean(axis=0)
                p = np.asarray(top, float) - np.array([c[0], c[1], zmin])
                yield float(phi), R, p

    def plan_key(self, side: str, key: str, depth: float | None = None, q_from=None) -> dict | None:
        """Fingertip press on a key cap, straight down ``depth`` past the cap top (the cap bottoms 0.5 mm down, the
        fingertips then rest on the bezel). Returns {"q_pre", "down", "up"} joint paths or None."""
        T = self.aff(key)
        top = T[:3, 3]
        depth = float(self.bc.get("key_depth", 0.0015)) if depth is None else depth
        q_from = np.asarray(getattr(self.bench.refresh(), side).q if q_from is None else q_from, float)
        skip = (f"{key}/", f"bezel_{key.split('_')[1]}")
        for phi, R, p in self.press_frames(side, top):
            pre = _pose(R, p + np.array([0, 0, 0.05]))
            press = _pose(R, p - np.array([0, 0, depth]))
            q_pre = self.ik_checked(side, pre, q_from, finger_q=0.0, margin=0.006)
            if q_pre is None:
                continue
            down = self.exact_line(side, q_pre, press, 0.0, skip=skip, margin=0.0005, label=f"{key} press")
            if down is None:
                continue
            return {"q_pre": q_pre, "down": down, "pitch": phi, "touch_z": float(p[2])}
        self._why = f"{key}: no press pose ({getattr(self, '_why', '')})"
        return None

    # ------------------------------------------------------------------ the pan
    def pan_pose(self, ball_B, theta: float, ex_yaw: float = 0.0) -> Pose:
        """TCP pose holding the ball at balance-frame ``ball_B``: the hand tilted ``theta`` from vertical with its back
        toward the open side (Z = (0, -sin, -cos) in the balance frame), the pad axis X outward-down, the fingers
        closing along the door's slide axis (the 116 mm rack housing along the 146 mm opening)."""
        s, c = math.sin(theta), math.cos(theta)
        Z = self.geom.dir([math.sin(ex_yaw) * s, -s * math.cos(ex_yaw), -c])
        X = self.geom.dir([-math.sin(ex_yaw) * c, c * math.cos(ex_yaw), -s])
        ball = self.geom.B(*ball_B)
        R = np.stack([X, np.cross(Z, X), Z], axis=1)
        return _pose(R, ball - R @ self.ball_in_tcp())

    def plan_pan(self, side: str, *, holding: bool, ball_B=None, q_from=None) -> dict | None:
        """Ball onto (holding) / off (not holding) the pan through the open side door: the release / grasp pose, a
        point 10 cm straight out of the opening, the line between (real meshes vs the exact draft shield, the door at
        its current slide). Returns {"q_out", "in", "pose", "theta", "ball_B", ...} or None.
        Holding: the ball goes in ``pan_above_m`` above its release spot, with the PAN counted as an obstacle for it
        (P7 s2: a ball 3.5 mm low in the hand hit the pan's edge), then straight down onto the pan ("down").
        Not holding (the grasp on the pan): after the close the ball is raised ``pan_lift_m`` ("up") and taken out on a
        line that high ("out_hi", pan counted), instead of dragging it over the pan's edge."""
        self.sync_door()
        q_from = np.asarray(getattr(self.bench.refresh(), side).q if q_from is None else q_from, float)
        fq = self.r - GRIP_PRELOAD if holding else min(GRIPPER.max_opening_per_finger, self.r + 0.008)
        cands = []
        if ball_B is not None:
            cands = [np.asarray(ball_B, float)]
        else:
            zc = self.pan_top + self.r + 0.001
            cands = [np.array([x, y, zc]) for y in self.bc.get("pan_y", [0.03, 0.022, 0.038]) for x in self.bc.get("pan_x", [0.004, -0.004, 0.012])]
        tried = []
        above = float(self.bc.get("pan_above_m", 0.006)) if holding else 0.0
        lift = 0.0 if holding else float(self.bc.get("pan_lift_m", 0.004))
        fq_held = self.r - GRIP_PRELOAD
        for bB in cands:
            for th in np.radians(self.bc.get("pan_theta_deg", [12, 8, 16, 4, 20])):
                for ey in np.radians([0, 10, -10]):
                    pose = self.pan_pose(bB, float(th), float(ey))
                    hi = Pose.from_matrix(_shift(pose, [0.0, 0.0, above]))
                    out = Pose.from_matrix(_shift(hi, self.geom.dir([0, 0.10, 0])))
                    q_out = self.ik_checked(side, out, q_from, finger_q=fq, holding=holding, margin=0.006)
                    if q_out is None:
                        tried.append((round(float(np.degrees(th))), "out " + self._why))
                        continue
                    line = self.exact_line(side, q_out, hi, fq, margin=0.002, ball=holding, ball_pan=holding, label="into the chamber")
                    if line is None:
                        tried.append((round(float(np.degrees(th))), self._why))
                        continue
                    clear = self._clear
                    res = {"q_out": q_out, "in": line, "pose": pose, "out": out, "theta": float(th), "ex_yaw": float(ey),
                           "ball_B": bB, "clear_mm": round(1e3 * clear, 1), "finger_q": fq, "down": [line[-1]], "up": None, "out_hi": None}
                    if above > 0:  # straight down onto the pan
                        down = self.exact_line(side, line[-1], pose, fq, margin=0.002, ball=True, step=0.001, label="onto the pan")
                        if down is None:
                            tried.append((round(float(np.degrees(th))), self._why))
                            continue
                        res["down"] = down
                    if lift > 0:  # the ball held after the close: raised off the pan, out on a line that high
                        pu = Pose.from_matrix(_shift(pose, [0.0, 0.0, lift]))
                        up = self.exact_line(side, line[-1], pu, fq_held, margin=0.002, ball=True, step=0.001, label="off the pan")
                        oh = up and self.exact_line(side, up[-1], Pose.from_matrix(_shift(pu, self.geom.dir([0, 0.10, 0]))), fq_held, margin=0.002,
                                                    ball=True, ball_pan=True, label="out with the ball")
                        if not oh:
                            tried.append((round(float(np.degrees(th))), self._why))
                            continue
                        res["up"], res["out_hi"] = up, oh
                        res["out_clear_mm"] = round(1e3 * self._clear, 1)
                    return res
        self.note("pan_tries", tries=tried[:20])
        self._why = f"no way onto the pan ({tried[-1] if tried else ''})"
        return None


# ---------------------------------------------------------------------------------------------- P2 / P7: weigh
class PlanFail(Exception):
    """A motion that cannot be planned collision-free: the phase stops there (arms parked), with the reason."""


class Weigh(BalanceStation):
    """P2 (and P7): the ball from its dish onto the pan through the draft door, a stable reading, back to the dish."""

    phase_name = "P2_weigh"

    def bench_top(self):
        """The mobile bench's top (bench_mobile_2: machine.list aff_top, a physics view) - scoring only: under GPU
        dynamics the mobile benches can creep once disturbed (their caster brakes read from USD), so the score reports
        how far the bench moved during the run."""
        try:
            mid = self.bc.get("bench_machine", "bench_mobile_2")
            m = next((m for m in self._req("machine.list") if mid in str(m.get("id", ""))), None)
            A = (m or {}).get("affordances", {}) or {}
            k = next((k for k in A if k.endswith("aff_top")), None) or next(iter(A), None)
            return None if k is None else np.array(A[k]["T_world"], float)[:3, 3]
        except Exception:  # noqa: BLE001
            return None

    def bench_moved_mm(self):
        b1 = self.bench_top()
        b0 = getattr(self, "bench_start", None)
        return None if b0 is None or b1 is None else round(1e3 * float(np.linalg.norm(b1 - b0)), 1)

    def _start(self, ex):
        self.bench_start = self.bench_top() if self.bench.simulated else None
        self.ex, self.events = ex, []
        self.note("bench_top_start", p=None if self.bench_start is None else np.round(self.bench_start, 4).tolist())
        self.scene = Scene()
        self.v = {"success": False, "steps": {}, "reason": ""}
        self.readings = {}
        self.gt_on_pan = None
        if int(__import__("os").environ.get("LAB_BAL_TRACE", "0")):  # debugging: door slide + door-arm TCP every 0.1 s
            f0, n = ex.frame, [0]

            def frame(*a, **k):
                out = f0(*a, **k)
                n[0] += 1
                if n[0] % 6 == 0:
                    try:
                        st = out["state"]
                        q = np.asarray(getattr(st, self.door_arm).q, float)
                        tB = self.geom.to_B(self.models[self.door_arm].tcp_pose(q).position)
                        self.events.append({"t": round(ex.t, 3), "event": "trace", "door": round(self.joint(f"{self.DOOR}_slide"), 4),
                                            "tcp_B_mm": np.round(1e3 * tB, 1).tolist()})
                    except Exception:  # noqa: BLE001
                        pass
                return out

            ex.frame = frame
        return self.v

    # ------------------------------------------------------------------ step plumbing
    def step(self, name: str, r) -> bool:
        ok = bool(r.ok) if hasattr(r, "ok") else bool(r)
        reason = getattr(r, "reason", "" if ok else (self._why or "failed"))
        info = getattr(r, "info", None) or {}
        row = {"ok": ok, "reason": reason}
        for k in ("mode", "overlap_s", "min_arm_clearance", "measured_arm_clearance"):
            if k in info:
                row[k] = info[k] if not isinstance(info[k], float) else round(info[k], 3)
        self.v["steps"][name] = row
        self.note("step", name=name, **row)
        if not ok and not self.v["reason"]:
            self.v["reason"] = f"{name}: {reason}"
        return ok

    def stroke(self, side: str, path, *, payload: float, label: str, contact_tail: float = 0.0) -> Trajectory:
        """A GRIPPED stroke along a dense joint path (carry of the ball / the caliper, a slide once in contact) at the
        stroke timing (Transfer.time_stroke: the faster of the stroke caps (TCP <= CAPS.stroke_tcp_speed) and the
        contact caps that passes check_trajectory with ``payload`` kg); the last ``contact_tail`` m of TCP travel (into
        contact: onto the pan / the dish floor / between the jaws) keeps the contact caps. Starts at path[0]."""
        P_ = np.asarray(path, float)
        m = self.models[side]
        k = 0
        if contact_tail > 0 and len(P_) >= 3:
            X = m.link_transforms(P_)[:, m.tcp_index, :3, 3]
            rem = np.linalg.norm(X - X[-1], axis=1)
            inside = np.flatnonzero(rem <= contact_tail)
            k = int(inside[0]) if len(inside) else len(P_) - 1
        if contact_tail > 0 and k <= 1:  # the whole stroke is the approach into contact
            tr = smooth_path_time(P_, CAPS.vmax_slow, CAPS.amax_slow)
            self.note("stroke", label=label, side=side, timing="contact", duration=round(float(tr.duration), 2))
            return tr
        head = P_[: k + 1] if k > 0 else P_
        tr, rep, mode, v = self.time_stroke(side, head, payload=payload, label=label)
        dur_head = float(tr.duration)
        if k > 0 and k < len(P_) - 1:
            tail = smooth_path_time(P_[k:], CAPS.vmax_slow, CAPS.amax_slow)
            tr = Trajectory(np.concatenate([np.asarray(tr.times, float), np.asarray(tail.times, float)[1:] + dur_head]),
                            np.concatenate([np.asarray(tr.positions, float), np.asarray(tail.positions, float)[1:]]))
        self.note("stroke", label=label, side=side, timing=mode, tcp_mps=v, duration=round(float(tr.duration), 2), stroke_s=round(dur_head, 2),
                  contact_tail_mm=round(1e3 * contact_tail, 1), capacity_ok=bool(rep.ok) if rep is not None else None)
        return tr

    def go(self, name: str, left=None, right=None, first=None):
        specs = {"left": left, "right": right}
        for s_, m in specs.items():  # a contact line must start where the arm is (else it is not that line)
            if isinstance(m, JointPath):
                d = float(np.max(np.abs(np.asarray(m.waypoints, float)[0] - self.q(s_))))
                if d > 0.06:
                    return self.step(name, StepResult(False, f"{s_} arm is {d:.2f} rad off the start of '{m.label or name}'"))
        r = self.parallel(left=left, right=right, label=name, first=first)
        mc = (r.info or {}).get("measured_arm_clearance")
        if r.ok and mc is not None and mc < 0.0:  # sphere model (over-covers the links): an honest flag, not a crash
            r = StepResult(False, f"arms closer than the sphere model allows ({1e3 * mc:.0f} mm)", r.t_start, r.t_end, r.info)
        if r.ok:
            for s_, m in specs.items():
                end = None
                if isinstance(m, Trajectory):
                    end = np.asarray(m.positions, float)[-1]
                elif isinstance(m, JointPath):
                    end = np.asarray(m.waypoints, float)[-1]
                if end is not None:
                    d = float(np.max(np.abs(end - self.q(s_))))
                    if d > 0.04:  # still settling onto the end (tracking lag), or blocked?
                        self.ex.settle(0.4)
                        d = float(np.max(np.abs(end - self.q(s_))))
                    if d > 0.06:
                        r = StepResult(False, f"{s_} arm stopped {d:.2f} rad short of the end (blocked?)", r.t_start, r.t_end, r.info)
        return self.step(name, r)

    def q(self, side: str) -> np.ndarray:
        return np.asarray(getattr(self.bench.refresh(), side).q, float)

    def fq(self, side: str) -> float:
        return float(getattr(self.bench.refresh(), side).gripper.position)

    def traj_to(self, side: str, q_goal, *, finger_q: float | None = None, holding: bool = False, other: bool = False, other_q=None,
                label: str = "move"):
        """Planned trajectory (exact mesh post-check) from the arm's current q; ``other``: the other arm's current
        pose is an obstacle; ``other_q``: the other arm's GOAL is (it moves at the same time: parallel() checks the
        pair on the shared timeline); neither: the other arm is ignored here."""
        fq = self.fq(side) if finger_q is None else finger_q
        if other_q is not None:
            with self.other_at(other_q, 0.0):
                ck = self._ck(side, holding=holding, avoid_balls=False, finger_q=max(fq, 0.0))
        else:
            ck = self._ck(side, holding=holding, avoid_balls=False, finger_q=max(fq, 0.0))
            if not other:
                ck.pop("other_spheres", None)
        if np.max(np.abs(self.q(side) - np.asarray(q_goal, float))) < 1e-3:
            return None
        t = self.plan_traj(side, q_goal, finger_q=max(fq, 0.0), holding=holding, ck=ck, label=label)
        if t is None:
            raise PlanFail(self._why or label)
        return t

    def path(self, waypoints, *, slow: bool = True, label: str = ""):
        W = np.asarray(waypoints, float)
        return JointPath(waypoints=W[1:] if len(W) > 1 else W, slow=slow, label=label)

    # ------------------------------------------------------------------ machine
    def wait_stable(self, timeout: float, *, want_zero: bool = False) -> dict:
        t_end = self.ex.t + timeout
        st = self.state()
        while self.ex.t < t_end:
            st = self.state()
            if st.get("power") and st.get("stable") and (not want_zero or abs(float(st.get("reading_g", 1))) <= 0.0005):
                break
            self.ex.settle(0.2)
        return st

    def press_key(self, side: str, key: str, label: str) -> bool:
        k = self.plan_key(side, key)
        if k is None:
            return self.step(label, False)
        t = self.traj_to(side, k["q_pre"], finger_q=0.0, other=True, label=f"{label}: to the key")
        self.grip(side, 0.0, max_time=0.6)
        if t is not None and not self.go(f"{label}: to the key", **{side: t}):
            return False
        j0 = self.joint(key)
        if not self.go(f"{label}: press", **{side: self.path(k["down"], label="press")}):
            return False
        self.ex.settle(0.3)
        j1 = self.joint(key)
        ok = self.go(f"{label}: release", **{side: self.path(k["down"][::-1], label="release")})
        self.note("key_press", key=key, joint_before=round(j0, 5), joint_pressed=round(j1, 5))
        return ok

    def ensure_ready(self) -> bool:
        """Balance on and reading zero with the empty pan; else key presses (on/off, tare) by the door arm."""
        st = self.state()
        self.note("display", **{k: st.get(k) for k in ("power", "reading_g", "stable", "tare_g", "doors_closed")})
        if not st.get("power"):
            self.caption("balance off: press the on/off key", cam=f"wrist_{self.door_arm[0]}")
            if not self.press_key(self.door_arm, "key_onoff", "power on"):
                return False
            st = self.wait_stable(3.0)
        st = self.wait_stable(2.0)
        if abs(float(st.get("reading_g", 0.0))) > 0.0005:
            self.caption(f"empty pan reads {float(st['reading_g']):.3f} g: tare", cam=f"wrist_{self.door_arm[0]}")
            if not self.press_key(self.door_arm, "key_tare", "tare"):
                return False
            st = self.wait_stable(3.0, want_zero=True)
        self.note("display", **{k: st.get(k) for k in ("power", "reading_g", "stable", "tare_g")})
        return bool(st.get("power")) and abs(float(st.get("reading_g", 1.0))) <= 0.0005

    # ------------------------------------------------------------------ perception
    def find_ball(self) -> object | None:
        sc = self.observe_top()
        stn = self.stations["pick"]
        balls = sorted([b for b in sc.balls if b.extra.get("station") == "pick" and np.max(np.abs(b.center[:2] - stn.center[:2])) < stn.half_size],
                       key=lambda b: float(np.linalg.norm(b.center[:2] - stn.center[:2])))
        return balls[0] if balls else None

    def look_plan(self, side: str, target):
        q0 = self.q(side)
        poses = [self.tcp_for_cam_look(target, 0.20, yaw) for yaw in np.radians([180, 150, 210, 120, 240, 90, 270, 0])]
        ck = self._ck(side, avoid_balls=False)
        ck.pop("other_spheres", None)
        q, _ = self.ik_any(side, poses, q0, **ck)
        return q

    def wrist_ball(self, side: str, near) -> object | None:
        fr = self.read_fresh(f"wrist_{side[0]}")
        keep = self.scene
        sc = self._update_scene(fr, f"wrist_{side[0]}", Scene(planes=dict(keep.planes), floor_z=dict(keep.floor_z)))
        sc.hmaps = {**keep.hmaps, **sc.hmaps}
        bs = [b for b in sc.balls if np.linalg.norm(b.center[:2] - near[:2]) < 0.03]
        return min(bs, key=lambda b: float(np.linalg.norm(b.center[:2] - near[:2]))) if bs else None

    # ------------------------------------------------------------------ grasp planning (dish)
    def lift_clear(self, side: str, q_g, p_g, dz: float = 0.08):
        """Sphere-model clearance (lab map + the exact draft shield, no credit: what the carry planner checks its start
        against) of the pose ``dz`` above a grasp, with the ball held, or None (no IK)."""
        ck = self._ck(side, holding=True, avoid_balls=False, finger_q=self.r - GRIP_PRELOAD)
        ck.pop("other_spheres", None)
        q_l = self.planners[side].ik(p_g.translated(dz=dz), q_g, collision_kwargs={**ck, "ignore_env": True})
        if q_l is None:
            return None
        ckr = self.checkers[side]
        env0, ckr.env = ckr.env, self.env_tight
        try:
            T = ckr.terms_batch(np.asarray(q_l, float)[None], **ck)
        finally:
            ckr.env = env0
        return float(min(T["env"][0], T.get("attached_env", [10.0])[0]))

    def plan_grasp(self, side: str, ball, *, door_open: bool = False) -> dict | None:
        """Top-down dish grasp. ``door_open``: the draft door will be open (slid toward the dish) while the hand lifts the
        ball: grasp yaws whose lift pose sits inside the planner's margin from the open door's glass are passed over
        (the GPU P7 clip attempt: yaw ~180 put the hand's camera side 2 mm into the margin there, and no carry from that
        start passed the real-mesh check)."""
        open_q = min(GRIPPER.max_opening_per_finger, self.r + 0.010)
        q0 = self.q(side)
        ck = self._ck(side, avoid_balls=False, finger_q=open_q)
        ck.pop("other_spheres", None)
        ck_g = {**ck, "ignore_env": "fingers"}
        hm = self.scene.hmaps.get("pick")
        floor = self.scene.floor_z.get("pick", ball.center[2] - self.r)
        scored = []
        for pose, yaw in self.grasp_candidates(ball.center):
            if hm is not None and self.finger_top(ball.center[:2], yaw, open_q, hm) > floor + self.tip_clear - 0.0015:
                continue
            q = self.planners[side].ik(pose, q0, collision_kwargs=ck_g)
            if q is not None:
                scored.append((float(np.sum(np.abs(q - q0))), yaw, q, pose))
        scored.sort(key=lambda s_: s_[0])
        if door_open and scored:  # the lift's clearance with the door where it will be (open), best first if none passes
            s0 = self.geom.slide.get(self.DOOR, 0.0)
            self.geom.set_slide(self.DOOR, -float(self.bc.get("open_slide", 0.147)))
            try:
                lc = [self.lift_clear(side, q_g, p_g) for _, _, q_g, p_g in scored]
            finally:
                self.geom.set_slide(self.DOOR, s0)
            m = self.checkers[side].margin
            ok = [s_ for s_, c in zip(scored, lc) if c is not None and c >= m]
            self.note("grasp_lift_check", margin_mm=round(1e3 * m, 1), yaws_ok=[int(round(np.degrees(s_[1]))) for s_ in ok],
                      first_yaw=int(round(np.degrees(scored[0][1]))), first_clear_mm=None if lc[0] is None else round(1e3 * lc[0], 1))
            scored = ok + [s_ for s_ in scored if not any(s_ is o for o in ok)]
        for _, yaw, q_g, p_g in scored:
            pre = p_g.translated(dz=0.07)
            q_pre = self.planners[side].ik(pre, q_g, collision_kwargs=ck)
            if q_pre is None:
                continue
            down = self.planners[side].cartesian(q_pre, p_g, step=0.004, **ck_g)
            if down is None:
                continue
            # the wrist camera re-centres the descent by a few mm: the shifted lines must exist too (P2 s3: at yaw 195
            # the planned descent passed but a 1 mm side-shift of it ran into the sphere model's self-collision)
            if any(self.planners[side].cartesian(q_pre, p_g.translated(dx=dx, dy=dy, dz=0.02), step=0.004, **ck_g) is None
                   for dx, dy in ((0.003, 0.003), (-0.003, -0.003), (0.003, -0.003), (-0.003, 0.003))):
                continue
            return {"yaw": yaw, "q_g": q_g, "p_g": p_g, "pre": pre, "q_pre": q_pre, "down": down, "open_q": open_q}
        self._why = "no collision-free grasp of the ball in the dish"
        return None

    def grip(self, side: str, position: float, **kw):
        """Gripper open / close (Executor.gripper), logged with its duration (the film plays it at 1x)."""
        g = self.ex.gripper(side, position, **kw)
        self.note("gripper", side=side, target=round(float(position), 4), finger=round(float(g.info["position"]), 4),
                  duration=round(g.t_end - g.t_start, 2))
        return g

    def descend_recentred(self, side: str, g: dict, ball, *, other: dict | None = None, label: str = "descend") -> bool:
        """The dish grasp's last 7 cm with the GPU lessons of Transfer.pick: the soft position loop leaves
        the hand 3-6 mm off its target, so the wrist camera measures the ball in the hand frame at the pre-grasp, 2 cm
        above the grasp and at grasp height, and the target is shifted each time (Transfer._recentre: aim PAD_X + 2.5
        mm, between the pads). ``other``: the other arm's spec for the first segment (it moves at the same time).
        Updates g['p_g'] (the lift starts from it)."""
        ck = self._ck(side, avoid_balls=False, finger_q=g["open_q"])
        ck.pop("other_spheres", None)
        ck_g = {**ck, "ignore_env": "fingers"}
        pl = self.planners[side]

        def line(target, q_alt=None):
            # from the measured joints, else from the commanded ones (the soft loop's sag can put the measured start
            # inside the 8 mm margin: P2 s3 'all in collision'), finer steps near a wrist singularity; last resort the
            # bare line (no lab map) between two checked poses (the pre-grasp: full check; the grasp: fingers ignored)
            for q0 in [self.q(side)] + ([np.asarray(q_alt, float)] if q_alt is not None else []):
                for st_ in (0.004, 0.0015):
                    path = pl.cartesian(q0, target, step=st_, **ck_g)
                    if path is not None:
                        return path
            path = pl.cartesian(self.q(side), target, step=0.003, **{**ck_g, "ignore_env": True})
            if path is None:  # a joint-space line to the nearby IK solution (a few mm / 2 cm: nearly straight)
                q0 = self.q(side)
                qt = pl.ik(target, q0)
                if qt is not None and float(np.max(np.abs(qt - q0))) < 0.4:
                    n = max(2, int(np.ceil(float(np.max(np.abs(qt - q0))) / 0.01)) + 1)
                    path = list(np.linspace(q0, qt, n))
            self.note("descent_line_fallback", side=side, status=pl.last_status, ok=path is not None)
            return path

        p_g = self._recentre(side, g["p_g"], ball, label="pre-grasp")
        hover = line(p_g.translated(dz=0.02), g.get("q_pre"))
        if hover is None:
            return self.step("plan: descend to hover", False)
        if not self.go(f"{label} to 2 cm above the ball", **{side: self.path(hover, label="descend to hover"), **(other or {})}):
            return False
        p_g = self._recentre(side, p_g, ball, label="hover")
        down = line(p_g)
        if down is None:
            return self.step("plan: descend", False)
        if not self.go(label, **{side: self.path(down, label="descend")}):
            return False
        for k in range(3):  # the soft arm overshoots short steps: measure again after each side-step (settled)
            p_c = self._recentre(side, p_g, ball, label="grasp height")
            if np.linalg.norm(p_c.position - p_g.position) <= 0.001:
                break
            sidestep = line(p_c)
            if sidestep is None or not self.go("centre on the ball", **{side: self.path(sidestep, label="centre on the ball")}):
                break
            p_g = p_c
            self.ex.settle(0.3)
        g["p_g"] = p_g
        self.ex.settle(0.1)
        return True

    def close_on_ball(self, side: str) -> bool:
        self.caption("grasp: slow, gentle close (Anvil gripper law, streamed target)")
        g = self.ex.gripper(side, self.r - GRIP_PRELOAD, torque=GRIPPER.feedforward_torque, max_time=2.5, speed=GRIP_SPEED)
        pos = g.info["position"]
        tq = abs(float(g.info["effort"]))  # motor torque, N*m: grip force within Anvil's rating (capacity.grip_check)
        gc = grip_check(self.mass, self.mu, torque=tq)
        self.note("close", side=side, finger=round(pos, 4), effort=round(g.info["effort"], 3), squeeze_N=round(gc["squeeze_N"], 2),
                  duration=round(g.t_end - g.t_start, 2),
                  required_N=round(gc["required_N"], 2), within_rating=bool(tq <= GRIPPER.safe_torque and tq <= GRIPPER.feedforward_torque + 1e-6))
        if pos < self.r - 0.004:
            self._why = f"grasp missed: fingers closed to {pos * 2e3:.1f} mm"
            return False
        return True

    # ------------------------------------------------------------------ the phase
    def open_door_with_pick(self) -> bool:
        """Door arm opens the draft door WHILE the ball arm looks at the dish and picks the ball."""
        D_, B_ = self.door_arm, self.ball_arm
        ball = self.find_ball()
        if ball is None:
            return self.step("find the ball", False)
        self.note("ball_top", center=np.round(ball.center, 4).tolist())
        door = self.plan_door(D_, "open")
        if door is None:
            return self.step("plan: open the door", False)
        q_look = self.look_plan(B_, ball.center)
        if q_look is None:
            return self.step("plan: wrist look", False)
        tD = self.traj_to(D_, door["q_pre"], finger_q=0.0, other_q=q_look, label="door arm to the door")
        tB = self.traj_to(B_, q_look, other_q=door["q_pre"], label="look at the dish")
        self.caption("both arms: to the draft door / wrist camera over the dish", cam=f"wrist_{B_[0]}")
        if not self.go("door arm to the door + look at the dish", **{D_: tD, B_: tB}):
            return False
        self.ex.settle(0.15)
        b2 = self.wrist_ball(B_, ball.center)
        if b2 is not None:
            self.note("ball_wrist", center=np.round(b2.center, 4).tolist(), shift_mm=round(1e3 * float(np.linalg.norm(b2.center - ball.center)), 1),
                      fit_rms_mm=round(1e3 * float(b2.rms), 2), inliers=int(b2.inliers))
            ball = b2
            self.wrist_det = b2
            self.on_wrist_look(b2)
        g = self.plan_grasp(B_, ball, door_open=True)
        if g is None:
            return self.step("plan: grasp", False)
        self.ball = ball
        tPre = self.traj_to(B_, g["q_pre"], finger_q=g["open_q"], label="pre-grasp")
        self.caption("door arm: fingertip on the door's grip strip / ball arm opens its gripper", cam=f"wrist_{D_[0]}")
        if not self.go("approach the strip + open the gripper", **{D_: self.path(door["approach"], label="approach strip"), B_: Grip(g["open_q"], max_time=0.8)}):
            return False
        self.caption("one arm slides the draft door open while the other reaches for the ball", cam="top")
        if not self.go("push the door open + pre-grasp", **{D_: self.path(door["push"], label="push open"), B_: tPre}):
            return False
        self.note("door", slide=round(self.sync_door(), 4))
        self.caption("let go of the door / descend to the ball", cam=f"wrist_{B_[0]}")
        if not self.descend_recentred(B_, g, ball, other={D_: self.path(door["away"], label="away")}, label="door arm lets go + descend"):
            return False
        if not self.step("close on the ball", self.close_on_ball(B_)):
            return False
        lift = self.planners[B_].cartesian(self.q(B_), g["p_g"].translated(dz=0.08), step=0.004,
                                           **{**self._ck(B_, holding=True, avoid_balls=False), "ignore_env": "fingers"})
        tPark = self.traj_to(D_, self.home, finger_q=0.0, label="door arm parks")
        if lift is None:
            return self.step("plan: lift", False)
        self.caption("lift the ball; the door arm steps back")
        # a gripped stroke (TCP <= 0.30 m/s): the rated-speed lift (8 cm in 0.22 s) spiked the arm's tracking error to
        # 0.067 rad right after the close (P7 s2)
        if not self.go("lift + door arm parks", **{B_: self.stroke(B_, lift, payload=self.mass, label="lift"), D_: tPark}):
            return False
        held, n_ball, _ = self.holding(B_)
        self.note("hold_check", held=held, ball_px=n_ball, finger=round(self.fq(B_), 4))
        if not self.step("holding the ball (wrist camera)", StepResult(held, "" if held else f"wrist camera: no ball between the fingers ({n_ball} px)")):
            return False
        return self.check_ball_in_hand(B_, g)

    # ------------------------------------------------------------------ the ball in the hand (wrist camera)
    last_recentre = None

    def _recentre(self, side: str, p_target, ball, *, label: str, max_shift: float = 0.012):
        out = super()._recentre(side, p_target, ball, label=label, max_shift=max_shift)
        e = self.events[-1] if self.events else {}
        if e.get("event") == "recentre" and e.get("seen"):
            sh = np.asarray(e.get("shift_mm", [0, 0, 0]), float) / 1e3
            self.last_recentre = {"label": label, "loc": np.asarray(e["ball_in_hand_mm"], float) / 1e3, "shift": float(np.linalg.norm(sh))}
        return out

    def aim_in_tcp(self) -> np.ndarray:
        """Where the GPU grasp aims the ball in the hand (Transfer._recentre: PAD_X + aim_deeper, between the pads)."""
        return np.array([PAD_X + float(getattr(self, "aim_deeper", 0.0035)), 0.0, self._ball_below_tcp()])

    def measure_ball_in_hand_cam(self, side: str, label: str):
        """The held ball's centre in the TCP frame from the wrist camera (fit_ball_in_hand), or None."""
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.6)
        T = self.models[side].tcp_pose(self.q(side)).matrix  # FK of the measured joints (as the camera's extrinsics)
        exp = self.aim_in_tcp()
        c, rms, inl, n = fit_ball_in_hand(pts, T, fr.pose.position, self.r, exp)
        if c is not None and (rms > 0.0008 or inl < 100):  # a poor fit (few points / not a sphere): not trusted
            self.note("ball_in_hand", side=side, label=label, seen=False, poor_fit_mm=np.round(1e3 * c, 1).tolist(), fit_rms_mm=round(1e3 * rms, 2),
                      inliers=inl, crop_pts=n)
            return None
        if c is None:
            self.note("ball_in_hand", side=side, label=label, seen=False, crop_pts=n)
            return None
        self.note("ball_in_hand", side=side, label=label, seen=True, mm=np.round(1e3 * c, 1).tolist(), off_aim_mm=round(1e3 * float(np.linalg.norm(c - exp)), 1),
                  fit_rms_mm=round(1e3 * rms, 2), inliers=inl, crop_pts=n)
        return c

    def check_ball_in_hand(self, side: str, g: dict, retry: bool = True) -> bool:
        """After the lift: measure where the ball sits in the hand (wrist camera) and plan every move with the ball from
        that (ball_in_tcp: attached sphere, real-mesh checks, the pan poses). More than ``bih_tol_m`` off the aimed spot
        -> set it back in the dish and grasp it again (once)."""
        tol = float(self.bc.get("bih_tol_m", 0.003))
        c = self.measure_ball_in_hand_cam(side, "after the lift")
        src = "wrist camera after the lift"
        if c is None:  # not seen: the last wrist-camera measurement before the close (the ball at grasp height)
            lr = self.last_recentre
            if lr is not None and lr["label"] == "grasp height" and lr["shift"] <= 0.0015:
                c, src = np.array([lr["loc"][0], 0.0, lr["loc"][2]]), "wrist camera at grasp height (before the close)"
            else:
                c, src = self.aim_in_tcp(), "aimed spot (not measured)"
        off = float(np.linalg.norm(c - self.aim_in_tcp()))
        self.note("ball_in_hand_plan", mm=np.round(1e3 * c, 1).tolist(), source=src, off_aim_mm=round(1e3 * off, 1), tol_mm=round(1e3 * tol, 1))
        if off > tol and retry:
            if not self.regrasp(side, g, c):
                return False
            return self.check_ball_in_hand(side, g, retry=False)
        self.bih = c
        self.caption(f"wrist camera: the ball sits {1e3 * off:.1f} mm from its spot in the hand (planning uses where it is)", cam=f"wrist_{side[0]}")
        return True

    def regrasp(self, side: str, g: dict, c) -> bool:
        """The ball sits too far off its spot in the hand: set it back in the dish (the lift reversed), let go, and pick
        it again (wrist-camera re-centred descent, gentle close, stroke lift)."""
        self.caption("the ball sits off its spot in the hand: set it back and grasp it again", cam=f"wrist_{side[0]}")
        ck_h = {**self._ck(side, holding=True, avoid_balls=False), "ignore_env": "fingers"}
        ck_h.pop("other_spheres", None)
        # back down to the grasp height (+2 mm, + however much deeper along the fingers the ball now sits)
        dz = 0.002 + max(0.0, float(np.asarray(c, float)[2] - self.aim_in_tcp()[2]))
        down = self.planners[side].cartesian(self.q(side), g["p_g"].translated(dz=dz), step=0.004, **ck_h)
        if down is None:
            return self.step("plan: set the ball back", False)
        if not self.go("set the ball back in the dish", **{side: self.stroke(side, down, payload=self.mass, label="ball back down", contact_tail=0.015)}):
            return False
        self.grip(side, g["open_q"], max_time=1.0, speed=float(self.bc.get("release_speed", 0.01)))
        self.ex.settle(0.3)
        self.bih = None
        ck_o = {**self._ck(side, avoid_balls=False, finger_q=g["open_q"]), "ignore_env": "fingers"}
        ck_o.pop("other_spheres", None)
        up = self.planners[side].cartesian(self.q(side), g["pre"], step=0.004, **ck_o)
        if up is None or not self.go("up to the pre-grasp", **{side: self.path(up, label="up")}):
            return self.step("plan: up to the pre-grasp", False) if up is None else False
        ball = self.ball
        g2 = self.plan_grasp(side, ball, door_open=True)
        if g2 is None:
            return self.step("plan: grasp again", False)
        t = self.traj_to(side, g2["q_pre"], finger_q=g2["open_q"], label="pre-grasp again")
        if t is not None and not self.go("pre-grasp again", **{side: t}):
            return False
        if not self.descend_recentred(side, g2, ball, label="descend again"):
            return False
        if not self.step("close on the ball again", self.close_on_ball(side)):
            return False
        lift = self.planners[side].cartesian(self.q(side), g2["p_g"].translated(dz=0.08), step=0.004, **ck_h)
        if lift is None:
            return self.step("plan: lift again", False)
        if not self.go("lift again", **{side: self.stroke(side, lift, payload=self.mass, label="lift again")}):
            return False
        g.update(g2)
        held, n_ball, _ = self.holding(side)
        self.note("hold_check", held=held, ball_px=n_ball, finger=round(self.fq(side), 4))
        return self.step("holding the ball again (wrist camera)", StepResult(held, "" if held else f"wrist camera: no ball between the fingers ({n_ball} px)"))

    def plan_via(self, side: str, pp: dict) -> dict | None:
        """A via pose ``via_m`` further out of the opening than pp['out'] (same hand orientation), from which the hand
        squares up in front of the opening on a straight line. The free-space carry then only has to reach a pose well
        clear of the draft shield (the GPU clip attempt: every RRT path straight to the 10 cm pose passed 2.2 mm from
        the balance against the 10 mm the free-space moves keep). {"q_via", "line"} or None."""
        fq = pp["finger_q"]
        for dv, dz in [(float(v), float(z)) for v in self.bc.get("via_m", [0.05, 0.04, 0.03, 0.08]) for z in (0.0, 0.03)]:
            via = Pose.from_matrix(_shift(pp["out"], self.geom.dir([0, dv, 0]) + np.array([0.0, 0.0, dz])))
            q_via = self.ik_checked(side, via, pp["q_out"], finger_q=fq, holding=True, margin=0.012)
            if q_via is None:
                continue
            line = self.exact_line(side, q_via, pp["out"], fq, margin=0.006, ball=True, ball_pan=True, label="square up")
            if line is None or float(np.max(np.abs(np.asarray(line[-1]) - pp["q_out"]))) > 0.02:
                continue
            return {"q_via": q_via, "line": line, "via_m": dv, "up_m": dz, "clear_mm": round(1e3 * self._clear, 1)}
        return None

    def carry_traj(self, side: str, q_goal, fq: float, label: str):
        """traj_to with the ball; on a plan failure, the real-mesh clearances of the start are noted (which link, how near
        to what) and the plan is retried after a straight 4 cm escape up (exact line, executed)."""
        try:
            return self.traj_to(side, q_goal, finger_q=fq, holding=True, other=True, label=label)
        except PlanFail as e:
            q0 = self.q(side)
            per = {}
            for ln in self.mesh[side].pts:
                P_ = self.mesh[side].world(q0, fq, links=(ln,))
                per[ln] = [round(1e3 * float(self.geom.distance(P_).min()), 1), round(1e3 * float(self.env_lab.distance(P_).min()), 1)]
            self.note("carry_plan_fail", side=side, label=label, why=str(e), q0=np.round(q0, 3).tolist(), mesh_mm_balance_lab=per)
            T = self.models[side].tcp_pose(q0).matrix
            up = self.exact_line(side, q0, Pose.from_matrix(_shift(T, [0.0, 0.0, 0.04])), fq, margin=0.003, ball=True, label="escape up")
            if up is None or not self.go(f"{label}: up first", **{side: self.stroke(side, up, payload=self.mass, label="up first")}):
                raise
            return self.traj_to(side, q_goal, finger_q=fq, holding=True, other=True, label=label)

    def sag_correct(self, side: str, q_goal, *, label: str, tol: float = 0.001, rounds: int = 2) -> np.ndarray:
        """The soft position loop sags the stretched arm a few mm off its command (GPU: 3-6 mm). Settled at ``q_goal``:
        read the joints (encoders, as on the real arm), and re-command q_goal + bias until the MEASURED TCP is within
        ``tol`` of q_goal's. The same joint bias is then added to the short exact lines that follow (into the chamber,
        onto the pan, out), so the hand and the ball follow the PLANNED lines through the opening. Returns the bias."""
        q_goal = np.asarray(q_goal, float)
        bias = np.zeros(6)
        m = self.models[side]
        for k in range(rounds + 1):
            self.ex.settle(0.3)
            q_m = self.q(side)
            e = m.tcp_pose(q_goal).position - m.tcp_pose(q_m).position
            self.note("sag", side=side, label=label, round=k, err_mm=np.round(1e3 * e, 2).tolist(), bias_mrad=np.round(1e3 * bias, 1).tolist())
            if np.linalg.norm(e) <= tol or k == rounds:
                break
            nb = bias + (q_goal - q_m)
            if float(np.max(np.abs(nb))) > 0.05:
                break
            if not self.go(f"{label}: hold the hand on the line ({k + 1})", **{side: JointPath(waypoints=(q_goal + nb)[None], slow=True, label="sag correction")}):
                break
            bias = nb
        return bias

    def track_note(self, side: str, label: str, bias=None) -> None:
        """How closely the hand followed the planned line in the last move: max TCP deviation (FK of the measured joints
        vs FK of the plan, the bias taken out), mm."""
        try:
            from .dualarm import sample_traj

            lp = getattr(self, "last_parallel", None) or {}
            tj = (lp.get("trajs") or {}).get(side)
            fr = [f for f in self.ex.trace[lp.get("i0", 0):] if isinstance(f, dict) and f"{side}_q" in f]
            if tj is None or not fr:
                return
            qp = sample_traj(tj, np.array([f["t"] for f in fr]) - lp["t0"]) - (0.0 if bias is None else np.asarray(bias, float))
            m = self.models[side]
            Xm = m.link_transforms(np.array([f[f"{side}_q"] for f in fr]))[:, m.tcp_index, :3, 3]
            Xp = m.link_transforms(qp)[:, m.tcp_index, :3, 3]
            e = np.linalg.norm(Xm - Xp, axis=1)
            dz = (Xm - Xp)[:, 2]
            self.note("line_tracking", side=side, label=label, max_mm=round(1e3 * float(e.max()), 2), end_mm=round(1e3 * float(e[-1]), 2),
                      z_min_mm=round(1e3 * float(dz.min()), 2), z_max_mm=round(1e3 * float(dz.max()), 2))
        except Exception as ex_:  # noqa: BLE001  (diagnostics only)
            self.note("line_tracking", side=side, label=label, error=str(ex_)[:120])

    def ball_onto_pan(self) -> bool:
        B_ = self.ball_arm
        pp = self.plan_pan(B_, holding=True)
        if pp is None:
            return self.step("plan: onto the pan", False)
        self.pan_plan = pp
        via = self.plan_via(B_, pp)
        self.note("pan_plan", theta_deg=round(float(np.degrees(pp["theta"]))), ex_yaw_deg=round(float(np.degrees(pp["ex_yaw"]))), ball_B=np.round(pp["ball_B"], 4).tolist(),
                  in_clear_mm=pp["clear_mm"], ball_in_tcp_mm=np.round(1e3 * self.ball_in_tcp(), 1).tolist(),
                  via=None if via is None else {k: via[k] for k in ("via_m", "up_m", "clear_mm")})
        t = self.carry_traj(B_, via["q_via"] if via else pp["q_out"], pp["finger_q"], "to the open side")
        self.caption("carry the ball to the open side of the draft shield", cam=f"wrist_{B_[0]}")
        if not self.go("carry to the open side", **{B_: t}):
            return False
        if via is not None:  # straight in front of the opening; its last 2 cm at contact timing (the arm settles on the line)
            sq = self.stroke(B_, via["line"], payload=self.mass, label="square up in front of the opening", contact_tail=0.02)
            if not self.go("square up in front of the opening", **{B_: sq}):
                return False
        bias = self.sag_correct(B_, pp["q_out"], label="in front of the opening")
        self.caption("in through the open door, onto the pan")
        # through the 146 mm side opening with mm to spare: contact timing (exact tracking). At stroke timing the soft arm's
        # lag swung the hand off the line: P2 s3 knocked the ball out of the hand on the way out of the chamber
        if not self.go("into the chamber", **{B_: self.path(np.asarray(pp["in"]) + bias, label="in")}):
            return False
        self.track_note(B_, "into the chamber", bias)
        if len(pp["down"]) > 1:
            if not self.go("set the ball down on the pan", **{B_: self.path(np.asarray(pp["down"]) + bias, label="down onto the pan")}):
                return False
        self.ex.settle(0.2)
        open_q = self.r + 0.006
        self.caption("release on the pan (slow opening: the ball must not be flicked)")
        self.grip(B_, open_q, max_time=1.5, speed=float(self.bc.get("release_speed", 0.01)))
        self.ex.settle(0.5)
        self.bih = None  # let go: the hand is empty
        out = list(pp["down"])[::-1] + list(pp["in"])[::-1][1:]
        d = self.mesh_clear(B_, out, open_q)
        self.note("release_on_pan", out_clear_mm=round(1e3 * d, 1))
        if d < 0.001:
            self.grip(B_, self.r + 0.002, max_time=0.6)
        return self.go("out of the chamber", **{B_: self.path(np.asarray(out) + bias, label="out")})

    def close_door(self, side: str, other_to=None, label: str = "close the door") -> bool:
        """``side`` slides the door shut (fingertip on the strip's back face) while the other arm goes to ``other_to``
        (planned ahead with the other arm at ``other_to``; parallel() checks the pair on the shared timeline)."""
        o = "right" if side == "left" else "left"
        if other_to is not None:
            with self.other_at(other_to, 0.0):
                door = self.plan_door(side, "close")
        else:
            door = self.plan_door(side, "close")
        if door is None:
            return self.step(f"plan: {label}", False)
        t = self.traj_to(side, door["q_pre"], finger_q=0.0, label="to the door")
        tO = self.traj_to(o, other_to, label="other arm") if other_to is not None else None
        self.grip(side, 0.0, max_time=0.6)
        self.caption("slide the draft door shut (fingertip on the strip's back face)", cam=f"wrist_{side[0]}")
        if (t is not None or tO is not None) and not self.go(f"{label}: to the door", **{side: t, o: tO}):
            return False
        if not self.go(f"{label}: approach", **{side: self.path(door["approach"])}):
            return False
        if not self.go(f"{label}: push shut", **{side: self.path(door["push"])}):
            return False
        self.note("door", slide=round(self.sync_door(), 4))
        return self.go(f"{label}: let go", **{side: self.path(door["away"])})

    def read_mass(self) -> float | None:
        self.caption("draft shield closed: waiting for a stable reading", cam="top")
        st = self.wait_stable(float(self.bc.get("stable_timeout_s", 8.0)))
        self.ex.settle(0.3)
        st = self.state()
        if self.bench.simulated:  # scoring only (score()): where the ball really is while the balance reads it
            try:
                self.gt_on_pan = np.round(self.lab_pose_ball(), 4).tolist()
            except Exception:  # noqa: BLE001
                pass
        val = float(st.get("reading_g", float("nan")))
        self.note("display", reading_g=val, stable=st.get("stable"), doors_closed=st.get("doors_closed"))
        from . import phase as _ph

        _ph.reading(self, "mass", round(val, 3), "g", stable=bool(st.get("stable")), doors_closed=bool(st.get("doors_closed")))
        self.caption(f"balance reads {val:.3f} g (stable)")
        self.readings["mass_g"] = val
        ok = bool(st.get("stable")) and 5.0 < val < 100.0
        self.step("stable reading", ok)
        return val if ok else None

    def lab_pose_ball(self) -> np.ndarray:
        p = self.bench.world[self.cfg["densetone"]["prop"]].pose.position
        return (self.stage_T_world @ np.array([*p, 1.0]))[:3]

    def ball_back_to_dish(self) -> bool:
        """Door arm opens the door; ball arm takes the ball off the pan; ball arm sets it in the dish WHILE the door arm
        slides the door shut."""
        D_, B_ = self.door_arm, self.ball_arm
        self.caption("observe: pole camera (the dish)", cam="top")
        sc = self.observe_top()
        spot = None
        if sc.spots:
            spot = min(sc.spots, key=lambda s_: float(np.linalg.norm(s_["xy"] - self.ball.center[:2])))
        if spot is None:
            spot = {"xy": self.ball.center[:2].copy()}
        floor = sc.floor_z.get("place", self.stations["place"].surface_z + 0.002)
        hmap = sc.hmaps.get("place")
        if self.sync_door() > -0.12:  # the door was slid shut for the reading: open it again
            door = self.plan_door(D_, "open")
            if door is None:
                return self.step("plan: open the door again", False)
            tD = self.traj_to(D_, door["q_pre"], finger_q=0.0, label="door arm to the door")
            self.grip(D_, 0.0, max_time=0.6)
            self.caption("open the draft door", cam=f"wrist_{D_[0]}")
            if not self.go("door arm to the door", **{D_: tD}):
                return False
            if not self.go("approach the strip", **{D_: self.path(door["approach"])}):
                return False
            if not self.go("push the door open", **{D_: self.path(door["push"])}):
                return False
            self.note("door", slide=round(self.sync_door(), 4))
            if not self.go("door arm lets go", **{D_: self.path(door["away"])}):
                return False
        with self.other_at(self.home, 0.0):
            pp = self.plan_pan(B_, holding=False, ball_B=self.ball_on_pan_B())
        if pp is None:
            return self.step("plan: grasp on the pan", False)
        tB = self.traj_to(B_, pp["q_out"], finger_q=pp["finger_q"], label="ball arm to the open side")
        tD = self.traj_to(D_, self.home, finger_q=0.0, label="door arm steps back")
        self.caption("the door arm steps back / the ball arm comes to the open side", cam=f"wrist_{B_[0]}")
        if not self.go("door arm steps back + ball arm to the opening", **{D_: tD, B_: tB}):
            return False
        self.grip(B_, pp["finger_q"], max_time=0.6)
        if not self.go("into the chamber (open fingers)", **{B_: self.path(pp["in"])}):
            return False
        self.ex.settle(0.1)
        if not self.step("close on the ball (pan)", self.close_on_ball(B_)):
            return False
        if pp.get("up") is not None and pp.get("out_hi") is not None:  # raised off the pan first: not dragged over its edge
            if not self.go("raise the ball off the pan", **{B_: self.path(pp["up"], label="off the pan")}):
                return False
            out = pp["out_hi"]
        else:
            out = list(pp["in"])[::-1]
        if not self.go("out of the chamber with the ball", **{B_: self.path(out)}):  # contact timing: see ball_onto_pan
            return False
        # the dish: release plan (Transfer.place_plan); the door arm slides the door shut while the ball goes down
        pl = self.place_plan(B_, spot, floor, hmap, self.q(B_)) if hmap is not None else None
        if pl is None:
            return self.step("plan: release in the dish", False)
        yaw, q_rel, p_rel, pre, q_pre = pl
        t_pre = self.traj_to(B_, q_pre, holding=True, other=True, label="to the dish")
        self.caption("ball back to its dish", cam=f"wrist_{B_[0]}")
        if not self.go("carry to the dish", **{B_: t_pre}):
            return False
        ck_rel = {**self._ck(B_, holding=True), "ignore_env": "fingers"}
        ck_rel.pop("other_spheres", None)
        down = self.planners[B_].cartesian(self.q(B_), p_rel, step=0.004, **ck_rel)
        if down is None:
            return self.step("plan: descend into the dish", False)
        close = bool(self.bc.get("close_at_end", False))
        # who slides the door shut: with the 1 N rail friction the left arm's slanted fingertip (pitch
        # 35, yaw -15: the only pose it reaches) rides over the strip (GPU P7 s1g / P2 s2g: 1.5 mm in 5 pushes); the ball
        # arm, done at the dish, pushes the strip's back face square, fingertips straight down (its natural inward sweep)
        C_ = self.bc.get("close_arm", D_)
        if close and C_ == B_:
            tDp = self.traj_to(D_, self.home, finger_q=0.0, label="door arm parks")
            self.caption("set the ball down in its dish while the other arm steps back", cam="top")
            if not self.go("descend into the dish + door arm parks", **{B_: self.stroke(B_, down, payload=self.mass, label="down into the dish", contact_tail=0.015), D_: tDp}):
                return False
            self.grip(B_, self.r + 0.006, max_time=0.8)
            self.ex.settle(0.3)
            self.note("released_in_dish")
            self.place_spot = spot
            up = self.planners[B_].cartesian(self.q(B_), pre, step=0.004, **{**self._ck(B_, avoid_balls=False, finger_q=self.r + 0.006), "ignore_env": "fingers"})
            if up is None or not self.go("retreat", **{B_: self.path(up)}):
                return self.step("retreat from the dish", False) if up is None else False
            dc = self.plan_door(B_, "close")
            if dc is None:
                return self.step("plan: close the door", False)
            t = self.traj_to(B_, dc["q_pre"], finger_q=0.0, label="ball arm to the door")
            self.grip(B_, 0.0, max_time=0.6)
            self.caption("the free arm goes to the draft door", cam="top")
            if t is not None and not self.go("ball arm to the door", **{B_: t}):
                return False
            if not self.go("approach the strip", **{B_: self.path(dc["approach"])}):
                return False
            return self.push_door_shut(B_, dc)
        dc = self.plan_door(D_, "close") if close else None
        if close and dc is None:
            return self.step("plan: close the door", False)
        tDc = self.traj_to(D_, dc["q_pre"], finger_q=0.0, label="door arm to the door") if dc is not None else None
        self.caption("set the ball down in its dish while the other arm reaches the draft door" if dc is not None else
                     "set the ball down in its dish (the draft door stays open)", cam="top")
        if not self.go("descend into the dish + door arm to the door", **{B_: self.stroke(B_, down, payload=self.mass, label="down into the dish", contact_tail=0.015), D_: tDc}):
            return False
        self.grip(B_, self.r + 0.006, max_time=0.8)
        self.ex.settle(0.3)
        self.note("released_in_dish")
        up = self.planners[B_].cartesian(self.q(B_), pre, step=0.004, **{**self._ck(B_, avoid_balls=False, finger_q=self.r + 0.006), "ignore_env": "fingers"})
        if dc is not None:
            ok = self.go("retreat + approach the strip", **{B_: self.path(up) if up is not None else None, D_: self.path(dc["approach"])})
            ok = ok and self.push_door_shut(D_, dc)
        else:
            ok = up is not None and self.go("retreat", **{B_: self.path(up)})
        self.place_spot = spot
        return ok

    def door_shut(self) -> tuple[bool, float, object]:
        """The robot's own reading of the draft door: its slide joint (read like a door switch) and the balance's
        doors_closed flag. Shut = within ``shut_tol_m`` of the closed stop."""
        m = self.machine()
        q = self.sync_door(m)
        flag = self.state(m).get("doors_closed")
        try:  # all three doors (the balance's doors_closed flag wants each > -3 mm)
            self.note("doors", **{j: round(self.joint(j, m), 4) for j in ("door_l_slide", "door_r_slide", "door_top_slide")})
        except Exception:  # noqa: BLE001
            pass
        return bool(q > -float(self.bc.get("shut_tol_m", 0.002))), q, flag

    def push_door_shut(self, side: str, dc: dict) -> bool:
        """Fingertip on the strip's back face (approach done): the soft-loop sag at the push start is read from the
        encoders and corrected (sag_correct), the push runs 147 mm to the closed stop (+1.5 mm) at contact timing with
        that joint bias (the strip engages only 6 mm of the fingertip: a sagging hand rode over it on CPU), the hand lets
        go, and the door's own slide reading must say shut; one more push from where the door stopped otherwise."""
        n_try = int(self.bc.get("close_pushes", 5))
        for attempt in range(n_try):
            bias = self.sag_correct(side, dc["push"][0], label="on the door strip")
            # the fingertip pressed lightly against the glass while it pushes (commanded close_press_m past the planned
            # 1.5 mm gap, the soft loop's spring gives the preload): the strip's corner then cannot wedge it outward
            # (s1d: a 45-deg hand rode over the strip after 11 mm, twice)
            press = float(self.bc.get("close_press_m", 0.0))
            dq = np.zeros(6)
            if press > 0:
                T0 = self.models[side].tcp_pose(dc["push"][0]).matrix
                T0[:3, 3] -= press * self.geom.dir([0.0, 1.0, 0.0])
                # (an IK of a pose 1.5 mm INTO the glass: the lab / balance map is not checked for this offset)
                q_in = self.planners[side].ik(Pose.from_matrix(T0), np.asarray(dc["push"][0], float),
                                              collision_kwargs={"finger_q": 0.0, "ignore_env": True})
                if q_in is None or float(np.max(np.abs(q_in - dc["push"][0]))) >= 0.05:  # resolved rate: one damped least-squares step
                    q0_ = np.asarray(dc["push"][0], float)
                    J = np.stack([(self.models[side].tcp_pose(q0_ + 1e-4 * np.eye(6)[i]).position - self.models[side].tcp_pose(q0_).position) / 1e-4
                                  for i in range(6)], axis=1)
                    dx = T0[:3, 3] - self.models[side].tcp_pose(q0_).position
                    q_in = q0_ + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), dx)
                if q_in is not None and float(np.max(np.abs(q_in - dc["push"][0]))) < 0.05:
                    dq = q_in - np.asarray(dc["push"][0], float)
                self.note("door_press", side=side, press_mm=round(1e3 * press, 1), dq_mrad=np.round(1e3 * dq, 1).tolist())
            self.caption("slide the draft door shut (fingertip on the strip's back face)", cam=f"wrist_{side[0]}")
            if not self.go("push the door shut" if attempt == 0 else "push the door shut again", **{side: self.path(np.asarray(dc["push"]) + bias + dq, label="push shut")}):
                return False
            self.track_note(side, "push the door shut", bias)
            self.ex.settle(0.3)
            self.note("door", slide=round(self.sync_door(), 4))
            if not self.go("door arm lets go", **{side: self.path(np.asarray(dc["away"]) + bias, label="away")}):
                return False
            self.ex.settle(0.3)
            shut, q, flag = self.door_shut()
            self.note("door_shut_check", attempt=attempt, slide=round(q, 4), doors_closed=flag, shut=shut)
            if shut:
                self.caption(f"draft door shut: its slide reads {1e3 * q:+.1f} mm from the closed stop", cam="top")
                return self.step("draft door shut (door slide reading)", True)
            if attempt < n_try - 1:  # again from where the door stopped
                dc = self.plan_door(side, "close")
                try:
                    t = self.traj_to(side, dc["q_pre"], finger_q=0.0, label="door arm back to the door") if dc is not None else None
                except PlanFail as e:
                    self.note("door_retry_plan_fail", why=str(e))
                    break
                if dc is None or (t is not None and not self.go("door arm back to the door", **{side: t})):
                    break
                if not self.go("approach the strip again", **{side: self.path(dc["approach"])}):
                    break
        _, q, _ = self.door_shut()
        return self.step("draft door shut (door slide reading)", StepResult(False, f"door slide {1e3 * q:+.1f} mm: not shut"))

    def on_wrist_look(self, det) -> None:
        """Hook: the ball seen straight down by the ball arm's wrist camera (P7 adds the crack / fines check)."""

    def ball_on_pan_B(self):
        """Ball centre on the pan in the balance frame: where it was released (planned) - the pan is flat and the
        ball does not roll on it (the release lets it down 1 mm); refined by the wrist camera if it sees it."""
        bB = np.array(self.pan_plan["ball_B"], float)
        bB[2] = self.pan_top + self.r + 0.0005
        return bB

    def park_both(self) -> bool:
        tl = self.traj_to("left", self.home, label="park left")
        tr = self.traj_to("right", self.home, label="park right")
        if tl is None and tr is None:
            return True
        return self.go("park", left=tl, right=tr)

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.caption("weigh the densetone: Sartorius Entris II", cam="top")
        ok = False
        try:
            ok = self.step("balance ready (on, zero)", self.ensure_ready())
            ok = ok and self.open_door_with_pick()
            ok = ok and self.ball_onto_pan()
            if self.bc.get("close_for_reading", False):
                ok = ok and self.close_door(self.door_arm, other_to=self.home, label="close the door")
            else:
                self.caption("door left open: the twin has no air drafts, the reading settles without the shield", cam="top")
            ok = ok and self.park_both()
            mass = self.read_mass() if ok else None
            ok = ok and mass is not None
            ok = ok and self.ball_back_to_dish()
        except PlanFail as e:
            ok = self.step("plan", False) if False else False
            self.v["steps"]["plan"] = {"ok": False, "reason": str(e)}
            self.v["reason"] = self.v["reason"] or f"plan: {e}"
            self.note("plan_fail", reason=str(e))
        try:
            self.park_both()
        except PlanFail as e:
            self.note("park_fail", reason=str(e))
        if ok:
            sc = self.observe_top()
            stn = self.stations["place"]
            back = [b for b in sc.balls if np.linalg.norm(b.center[:2] - stn.center[:2]) < stn.half_size - self.r]
            ok = self.step("ball back in the dish (pole camera)", bool(back))
        st = self.state()
        v.update(success=bool(ok), mass_g=self.readings.get("mass_g"), final_display={k: st.get(k) for k in ("reading_g", "stable", "doors_closed")},
                 door_slide=round(self.sync_door(), 4))
        self.caption(f"done: {self.readings.get('mass_g', float('nan')):.3f} g" if ok else f"stopped: {v['reason']}")
        return v

    def score(self) -> dict:
        true_g = float(self.bc.get("true_mass_g", 26.023))
        m = self.readings.get("mass_g")
        ball = self.lab_pose_ball()
        dish = np.array(self.cfg["place"]["center"], float)
        in_dish = bool(np.linalg.norm(ball[:2] - dish) < 0.073 - self.r and ball[2] < 0.85 + 0.03)
        on_pan = None
        if self.gt_on_pan is not None:
            pB = self.geom.to_B((self.world_T_stage @ np.array([*self.gt_on_pan, 1.0]))[:3])
            on_pan = bool(abs(pB[2] - (self.pan_top + self.r)) < 0.004 and np.hypot(pB[0] + 0.028, pB[1]) < 0.06)
        err = None if m is None else round(m - true_g, 4)
        door_end = round(self.joint(f"{self.DOOR}_slide"), 4)  # the simulator's door joint (PhysX articulation view)
        shut_req = bool(self.bc.get("close_at_end", False))
        door_shut = bool(door_end > -float(self.bc.get("shut_tol_m", 0.002)))
        return {"reading_g": m, "true_g": true_g, "error_g": err, "ball_on_pan_at_reading": on_pan, "ball_lab_end": np.round(ball, 4).tolist(),
                "bench_moved_mm": self.bench_moved_mm(),
                "ball_in_dish_end": in_dish, "door_slide_end": door_end, "door_shut_end": door_shut, "door_shut_required": shut_req,
                "success": bool(m is not None and abs(m - true_g) <= float(self.bc.get("gt_tol_g", 0.15)) and on_pan and in_dish
                                and (door_shut or not shut_req))}


class Reweigh(Weigh):
    """P7: the fired ball back from the furnace, in its dish: the same weighing as P2, plus a wrist-camera check of
    the ball's surface (RGB-D known-radius sphere fit: residual RMS and inlier count of the visible cap). Honest scope:
    the fit flags chips / flat spots / missing material larger than ~1 mm on the visible side only; it is not a crack
    inspection (hairline cracks are far below the depth noise), and fines are judged as loose points around the ball
    in the dish, not measured."""

    phase_name = "P7_reweigh"

    def caption(self, text: str, *a, **kw):
        """P7 wording for the two captions Weigh.run shares with P2 (intro, result vs the P2 reading)."""
        rw = self.cfg.get("reweigh", {})
        if text.startswith("weigh the densetone"):
            text = "re-weigh the fired ball (back from the furnace, in its dish): Sartorius Entris II"
        elif text.startswith("done: ") and "mass_g" in self.readings and rw.get("before_g") is not None:
            m, b = float(self.readings["mass_g"]), float(rw["before_g"])
            text = (f"done: {m:.3f} g after firing vs {b:.3f} g before (P2), change {m - b:+.3f} g "
                    "(the twin's ball keeps its mass: no firing loss is modelled)")
        return super().caption(text, *a, **kw)

    def wrist_ball(self, side: str, near) -> object | None:
        """The ball in the wrist view, fitted only on the points within 35 mm (xy) of the pole-camera estimate: over the
        whole station region the draft shield's edges give the sphere RANSAC 8 stronger (false) fits first and the ball
        is never reached (P2 run: 16 detections, none on the ball)."""
        b0 = super().wrist_ball(side, near)  # as P2: also refreshes the scene (dish floor + height map) from this view
        cam = f"wrist_{side[0]}"
        fr = self.read_fresh(cam)
        pts, _ = P.deproject(fr)
        stn = self.stations["pick"]
        rng = np.random.default_rng(int(self.ex.t * 1000) % 2**31)
        near = np.asarray(near, float)
        tab = pts[(np.abs(pts[:, 0] - stn.center[0]) < stn.half_size + 0.08) & (np.abs(pts[:, 1] - stn.center[1]) < stn.half_size + 0.08)
                  & (np.abs(pts[:, 2] - stn.surface_z) < 0.03)]
        pl = P.fit_plane(tab, rng=rng) if len(tab) >= 100 else None
        pl = pl or self.scene.planes.get("pick")
        sp = pts[(np.hypot(pts[:, 0] - near[0], pts[:, 1] - near[1]) < 0.035) & (np.abs(pts[:, 2] - stn.surface_z) < 0.08)]
        dets = P.detect_spheres(sp, self.r, support=pl, rng=rng) if pl is not None and len(sp) >= 12 else []
        dets = [d_ for d_ in dets if d_.inliers >= 12 and np.linalg.norm(d_.center[:2] - near[:2]) < 0.03]
        self.note("perceive", camera=cam, crop_mm=35, crop_pts=int(len(sp)), balls=[np.round(d_.center, 4).tolist() for d_ in dets],
                  fit_rms_mm=[round(1e3 * float(d_.rms), 2) for d_ in dets], inliers=[int(d_.inliers) for d_ in dets])
        if dets:
            return min(dets, key=lambda d_: float(np.linalg.norm(d_.center[:2] - near[:2])))
        return b0

    def on_wrist_look(self, det) -> None:
        rms_mm = 1e3 * float(det.rms)
        lim = float(self.cfg.get("crack", {}).get("rms_limit_mm", 1.0))
        ok = rms_mm <= lim
        self.readings["sphere_fit_rms_mm"] = round(rms_mm, 2)
        from . import phase as _ph

        _ph.reading(self, "sphere_fit_rms", round(rms_mm, 2), "mm", inliers=int(det.inliers), limit_mm=lim)
        self.caption(f"wrist-camera surface check: sphere fit residual {rms_mm:.2f} mm ({int(det.inliers)} pts) - "
                     + ("no chip or flat spot above ~1 mm seen on the visible side" if ok else "deviation above the limit: flag for a closer look"),
                     cam=f"wrist_{self.ball_arm[0]}")
        self.ex.settle(1.0)
        self.note("crack_check", rms_mm=round(rms_mm, 2), inliers=int(det.inliers), within_limit=ok)
        self.crack = {"sphere_fit_rms_mm": round(rms_mm, 2), "inliers": int(det.inliers), "limit_mm": lim, "flagged": not ok,
                      "method": "wrist RGB-D known-radius sphere fit residual (visible cap only)"}

    def run(self, ex) -> dict:
        self.crack = None
        v = super().run(ex)
        v["crack_check"] = self.crack
        done = self.step("crack check (wrist camera sphere fit)", StepResult(self.crack is not None, "" if self.crack else "no wrist-camera ball fit"))
        v["success"] = bool(v.get("success")) and done
        return v

    def score(self) -> dict:
        s = super().score()
        s["crack_check"] = self.crack
        s["crack_gt"] = "intact (the twin's ball mesh has no chips or cracks): expected not flagged"
        s["crack_check_correct"] = None if self.crack is None else (not self.crack["flagged"])
        return s


class Caliper(Weigh):
    """P3: measure the ball's diameter with the digital caliper (Uline H-7352, assets/equipment/digital_caliper), the
    way a technician does it with the caliper in one hand and the part in the other: both arms at once.

    1. CONCURRENTLY: the LEFT arm pinches the caliper's slider housing on the bench (top-down, 38 mm across) while the
       RIGHT arm looks at the dish with its wrist camera and picks the ball (GPU grasp: wrist-camera re-centring at the
       pre-grasp, 2 cm above and at grasp height, 2 mm preload).
    2. CONCURRENTLY: the left lifts the caliper by its slider (the beam hangs in the housing) and carries it level to a
       spot between the arms, jaws toward the right arm; the right turns its hand horizontal (pads above and below the
       ball, so both fingers clear the 3.5 mm jaw plane) and holds the ball 6 cm in front of the jaws.
    3. Open the jaws by gravity: the left tilts the caliper far end up until the display reads > 40 mm (the beam
       slides back in the housing), then levels it.
    4. The right puts the ball between the open outside jaws, equator on the jaw mid-plane, 4 mm from the slider's
       measuring face. Closed loop: the ball's place in the right hand is measured by its wrist camera (sphere fit),
       the caliper's place in the left hand is known from the pinch (taught slider frame + the hand's FK then); the
       arms' soft position loops leave both hands mm off their targets, so after the move both hands' REAL poses (FK
       of the measured joints) give the ball's offset in the caliper frame and the right arm is corrected
       (joint-space offset correction, <= 3 rounds) until the ball sits within 1 mm of its spot.
    5. The left tilts the caliper 20 deg far end DOWN about the ball: the beam slides by its own weight until the fixed
       jaw rests on the ball (~0.4 N, a caliper's light measuring force); the display then reads diameter + gap.
    6. The left nudges the slider onto the ball along the caliper axis (1 mm steps while the display reads > 30 mm,
       then 0.3 mm), reading the display after each step, until the reading stops falling (both jaws on the ball):
       that reading is the diameter.
    7. Undo: slider back 5 mm, ball out, caliper level; CONCURRENTLY the left puts the caliper back on the bench and the
       right puts the ball back in its dish.

    What the robot is told vs senses: the caliper's slider affordance on the bench (taught point), the ball (pole +
    wrist RGB-D), the display (exowatt:reading_mm, like the balance's display); the caliper is never tracked by the
    simulator during the task (its pose in the hand comes from the pinch). Ground truth only scores (score()).

    History (CPU): v1 opened the jaws on the bench and stopped short of measuring; v2/v3
    held the ball top-down beside a lifted caliper and missed the jaws: open-loop arm sag (~9.5 mm, no correction) and a
    top-down hand whose fingers overlap the jaw plane. This version: horizontal ball hand + FK closed loop + display
    feedback for the opening and for the contact."""

    phase_name = "P3_caliper"
    AFF_S = np.array([0.0375, 0.015, 0.00875])  # aff_slider in the slider frame S (origin: slider jaw's measuring face,
    ZM = 0.00325                                 # beam edge y = 0, caliper bottom z = 0; axes = the caliper's)
    MEAS_Y = -0.024                              # aff_measure: 24 mm out from the beam edge, jaw mid-plane

    # ------------------------------------------------------------------ the caliper's machine interface
    def cal(self) -> dict:
        m = next(m for m in self._req("machine.list") if m["id"] == self.cc["machine"])
        j = m.get("joints") or {}
        return {"state": m.get("state", {}), "joints": j if isinstance(j, dict) else dict((x[0], x[1]) for x in j),
                "aff": m.get("affordances", {})}

    def cal_reading(self) -> tuple[float | None, float | None]:
        c = self.cal()
        r = c["state"].get("reading_mm")
        q = next((float(v) for k, v in c["joints"].items() if "slide" in k), None)
        return (None if r is None else float(r)), q

    def read_caliper(self, label: str, settle: float = 0.3) -> float | None:
        if settle:
            self.ex.settle(settle)
        r, q = self.cal_reading()
        self.note("caliper_display", label=label, reading_mm=r, **({"_gt_slide_m": round(q, 5)} if _DEBUG and q is not None else {}))
        return r

    # ------------------------------------------------------------------ geometry helpers
    def fk(self, side: str, q=None) -> np.ndarray:
        return self.models[side].tcp_pose(self.q(side) if q is None else np.asarray(q, float)).matrix

    @staticmethod
    def rot(axis, ang) -> np.ndarray:
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

    def rot_about(self, M, axis, ang, c) -> np.ndarray:
        R = self.rot(axis, ang)
        M = np.array(M, float)
        out = np.eye(4)
        out[:3, :3] = R @ M[:3, :3]
        out[:3, 3] = R @ (M[:3, 3] - c) + c
        return out

    def S_world(self, q=None) -> np.ndarray:
        """The slider frame in the world from the caliper hand's REAL pose (FK of the measured joints)."""
        return self.fk(self.cal_arm, q) @ self.S_tcp

    def gt_slider_check(self, label: str) -> None:
        """LAB_DEBUG_GT only: the FK-based slider frame (pinch + the hand's real pose) vs the simulator's slider pose
        (machine.list affordance): position of the housing centre and the caliper axes' angle error."""
        if not _DEBUG or getattr(self, "aff_key", None) is None:
            return
        try:
            T = np.array(self.cal()["aff"][self.aff_key]["T_world"], float)
            R_live = T[:3, :3] @ self.R_aff_bench.T @ self.S_bench[:3, :3]
            S = self.S_world()
            dp = T[:3, 3] - (S[:3, :3] @ self.AFF_S + S[:3, 3])
            dR = R_live @ S[:3, :3].T
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
            jaw_live = T[:3, 3] + R_live @ (np.array([0.0, self.MEAS_Y, self.ZM]) - self.AFF_S)
            jaw_est = (S @ np.array([0.0, self.MEAS_Y, self.ZM, 1.0]))[:3]
            self.note("_gt_slider", label=label, housing_err_mm=np.round(1e3 * dp, 1).tolist(), axes_err_deg=round(ang, 2),
                      jaw_err_mm=np.round(1e3 * (jaw_live - jaw_est), 1).tolist(), x_live=np.round(R_live[:, 0], 3).tolist())
        except Exception as e:  # noqa: BLE001
            self.note("_gt_slider", label=label, error=repr(e))

    def ball_target(self, S) -> np.ndarray:
        return (S @ np.array([-self.r - self.gap, self.MEAS_Y, self.ZM, 1.0]))[:3]

    def ball_world(self, q=None) -> np.ndarray:
        return (self.fk(self.ball_arm, q) @ np.array([*self.ball_in_hand, 1.0]))[:3]

    def ball_hand_pose(self, B, X) -> Pose:
        """Right hand horizontal, pointing at the caliper's beam (Z = caliper +Y), pads above and below the ball
        (Y vertical), the ball (as measured in the hand) at ``B``."""
        X, Z = np.asarray(X, float), np.asarray(self.Yc, float)
        R = np.stack([X, np.cross(Z, X), Z], axis=1)
        return _pose(R, np.asarray(B, float) - R @ self.ball_in_hand)

    def cal_spheres(self, q_open: float = 0.0):
        """The held caliper as spheres in the caliper hand's TCP frame (for planning its carries): the beam beyond the
        housing, the far end and both outside jaws (at opening ``q_open``)."""
        P_, R_ = [], []
        for x in np.arange(0.09, 0.225 - q_open, 0.022):
            P_.append([x, 0.008, 0.004])
            R_.append(0.014)
        P_ += [[0.004, -0.024, 0.003], [-q_open - 0.004, -0.024, 0.003], [-q_open - 0.004, 0.0, 0.003]]
        R_ += [0.018, 0.018, 0.012]
        P_ = np.asarray(P_, float)
        Pt = (self.S_tcp[:3, :3] @ P_.T).T + self.S_tcp[:3, 3]
        return Pt, np.asarray(R_, float)

    def ck_cal(self, holding_cal: bool = True, other: bool = False, q_open: float = 0.0) -> dict:
        ck = self._ck(self.cal_arm, avoid_balls=False, finger_q=0.017)
        if not other:
            ck.pop("other_spheres", None)
        if holding_cal:
            ck["attached"] = self.cal_spheres(q_open)
        return ck

    # ------------------------------------------------------------------ close-quarters motion
    def fine(self, name: str, **paths) -> bool:
        """Both hands work 3-6 cm apart around the caliper, closer than the arms' sphere model allows (it over-covers
        the hand by up to 22 mm): these short exact moves (Cartesian lines / rotations planned per arm, other arm
        ignored, checked by the geometry of the set-up) are timed at contact speed and executed together; logged with
        their durations. A capacity trip on either arm stops both."""
        trajs = {}
        for side, W in paths.items():
            if W is None:
                continue
            if isinstance(W, Trajectory):  # already timed (a gripped stroke)
                trajs[side] = W
                paths[side] = np.asarray(W.positions, float)
                continue
            W = np.asarray(W, float)
            if len(W) < 2:
                continue
            trajs[side] = self._exact_time(side, W, slow=True)
        if not trajs:
            return True
        r = self.ex.follow_many(trajs)
        self.note("fine_move", label=name, arms=sorted(trajs), duration={s: round(float(t.duration), 3) for s, t in trajs.items()}, ok=bool(r.ok),
                  reason=r.reason)
        self.cmd.update({s: np.asarray(W, float)[-1] for s, W in paths.items() if W is not None and len(np.asarray(W)) >= 2})
        return self.step(name, r)

    def line(self, side: str, target: Pose, *, ck: dict | None = None, step: float = 0.002, q0=None):
        """Straight TCP line from the arm's last COMMANDED joints (so the trajectory starts where the position loop is
        aiming, no jump) to ``target``; joint path or None."""
        q0 = np.asarray(self.cmd.get(side, self.q(side)) if q0 is None else q0, float)
        ck = dict(ck if ck is not None else self._ck(side, avoid_balls=False))
        ck.pop("other_spheres", None)
        ck["ignore_env"] = True
        path = self.planners[side].cartesian(q0, target, step=step, **ck)
        if path is None and "joint jump" in self.planners[side].last_status:
            path = self.planners[side].cartesian(q0, target, step=0.001, **ck)
        if path is None:
            self._why = f"line: {self.planners[side].last_status}"
        return path

    def turn(self, side: str, axis, ang: float, c, *, n: int = 6, ck=None):
        """The hand rotated by ``ang`` about the world axis ``axis`` through ``c``, as a joint path of ``n`` straight
        segments (from the last commanded joints)."""
        q = np.asarray(self.cmd.get(side, self.q(side)), float)
        M0 = self.fk(side, q)
        path = [q]
        for k in range(1, n + 1):
            seg = self.line(side, Pose.from_matrix(self.rot_about(M0, axis, ang * k / n, c)), ck=ck, q0=path[-1])
            if seg is None:
                return None
            path += [np.asarray(w, float) for w in seg[1:]]
        return path

    def go_traj(self, name: str, **trajs) -> bool:
        ok = self.go(name, **trajs)
        for s, t in trajs.items():
            if t is not None and isinstance(t, Trajectory):
                self.cmd[s] = np.asarray(t.positions, float)[-1]
            elif isinstance(t, JointPath):
                self.cmd[s] = np.asarray(t.waypoints, float)[-1]
        return ok

    def correct(self, side: str, q_goal, *, world_err=None, rounds: int = 3, tol: float = 0.0008, label: str = "correct") -> np.ndarray:
        """Close the loop on an arm's soft position loop: command q_goal + (q_goal - q_measured) until the measured
        joints are within ``tol`` (TCP) of q_goal (``world_err(q_meas)``: a task-space error instead, e.g. the ball's
        offset from its spot in the caliper frame; then the goal is re-solved by IK each round). Returns the last
        command."""
        q_goal = np.asarray(q_goal, float)
        q_cmd = np.asarray(self.cmd.get(side, q_goal), float)
        for k in range(rounds):
            self.ex.settle(0.3)
            q_m = self.q(side)
            if world_err is not None:
                e = np.asarray(world_err(q_m), float)
                if np.linalg.norm(e) <= tol:
                    self.note(label, side=side, round=k, err_mm=np.round(1e3 * e, 2).tolist(), done=True)
                    return q_cmd
                T = self.fk(side, q_cmd)
                T[:3, 3] += e
                q_new = self.planners[side].ik(Pose.from_matrix(T), q_cmd)
                if q_new is None:
                    self.note(label, side=side, round=k, err_mm=np.round(1e3 * e, 2).tolist(), ik=False)
                    return q_cmd
            else:
                e = self.fk(side, q_goal)[:3, 3] - self.fk(side, q_m)[:3, 3]
                if np.linalg.norm(e) <= tol:
                    self.note(label, side=side, round=k, err_mm=np.round(1e3 * e, 2).tolist(), done=True)
                    return q_cmd
                q_new = q_cmd + (q_goal - q_m)
            self.note(label, side=side, round=k, err_mm=np.round(1e3 * e, 2).tolist(), dq_mrad=np.round(1e3 * (q_new - q_cmd), 1).tolist())
            if not self.fine(f"{label} {k + 1}", **{side: np.stack([q_cmd, q_new])}):
                return q_cmd
            q_cmd = q_new
        self.ex.settle(0.3)
        if world_err is not None:
            self.note(label, side=side, round=rounds, err_mm=np.round(1e3 * np.asarray(world_err(self.q(side))), 2).tolist())
        return q_cmd

    # ------------------------------------------------------------------ perception: the ball in the hand
    def measure_ball_in_hand(self, side: str, label: str):
        """The ball's centre in the hand's TCP frame from the wrist camera (known-radius sphere fit near the pads)."""
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.6)
        T = self.fk(side)
        loc = (pts - T[:3, 3]) @ T[:3, :3]
        exp = np.array([PAD_X + 0.0025, 0.0, self._ball_below_tcp()])
        # the ball's surface seen between the pads: within r + 5 mm of where it should sit and |y| < 12 mm (the pads and
        # fingers are at |y| >= r: in a 32 mm crop their faces outnumbered the ball and took the sphere fits)
        crop = loc[(np.linalg.norm(loc - exp, axis=1) < self.r + 0.005) & (np.abs(loc[:, 1]) < 0.012)]
        dets = P.detect_spheres(crop, self.r, support=None, min_inliers=40, max_spheres=3, rng=np.random.default_rng(3)) if len(crop) >= 80 else []
        dets = [d for d in dets if abs(d.center[1]) < 0.008 and np.linalg.norm(d.center - exp) < 0.015]
        if not dets:
            self.note("ball_in_hand", side=side, label=label, seen=False, crop_pts=int(len(crop)))
            return None
        d = min(dets, key=lambda d_: float(np.linalg.norm(d_.center - exp)))
        self.note("ball_in_hand", side=side, label=label, seen=True, mm=np.round(1e3 * d.center, 1).tolist(), fit_rms_mm=round(1e3 * float(d.rms), 2),
                  inliers=int(d.inliers))
        return np.asarray(d.center, float)

    # ------------------------------------------------------------------ the slider pinch (on the bench)
    def plan_slider(self, side: str) -> dict | None:
        """Pinch the slider housing (38 mm across the beam, 16 mm tall) from above, fingertips 7.5 mm above the bench
        (above the 5 mm beam top), the TCP on the far side of the housing from the jaws."""
        c = self.cal()
        A = c["aff"]
        k = next((k for k in A if k.endswith("aff_slider")), None) or next((k for k in A if "slider" in k and "roller" not in k), None)
        if k is None:
            self._why = f"caliper: no slider affordance in {sorted(A)}"
            return None
        p_aff = np.array(A[k]["T_world"], float)[:3, 3]
        yaw_c = math.radians(float(self.cc.get("yaw_deg", 180.0)))  # lab frame (station prior)
        Xc = np.asarray(self.world_T_stage, float)[:3, :3] @ np.array([math.cos(yaw_c), math.sin(yaw_c), 0.0])
        Xc[2] = 0.0
        Xc /= np.linalg.norm(Xc)
        z_bench = float(p_aff[2]) - float(self.cc.get("aff_above_bench", 0.0082))
        tip_z = float(self.cc.get("pinch_tip_z", 0.0075))
        open_q = float(self.cc.get("pinch_open_q", 0.026))
        # the slider frame on the bench (taught: the affordance + the station prior's yaw)
        R_S = np.stack([Xc, np.cross([0.0, 0.0, 1.0], Xc), np.array([0.0, 0.0, 1.0])], axis=1)
        S0 = np.eye(4)
        S0[:3, :3] = R_S
        S0[:3, 3] = p_aff - R_S @ self.AFF_S
        S0[2, 3] = z_bench
        self.S_bench = S0
        self.aff_key, self.R_aff_bench = k, np.array(A[k]["T_world"], float)[:3, :3]
        self.note("caliper_aff", key=k, p=np.round(p_aff, 4).tolist(), Xc=np.round(Xc, 3).tolist(), z_bench=round(z_bench, 4))
        q0 = self.q(side)
        ck = self._ck(side, avoid_balls=False, finger_q=open_q)
        ck.pop("other_spheres", None)
        ck_g = {**ck, "ignore_env": "fingers"}
        fails = []
        for sgn in (-1.0, 1.0):  # TCP on the far side of the housing (the hand clear of the jaws)
            Xt = sgn * Xc
            R = _rot_down(math.atan2(Xt[1], Xt[0]))
            p = np.array([p_aff[0], p_aff[1], z_bench + tip_z + TIP_BELOW_TCP]) - Xt * PAD_X
            pose = _pose(R, p)
            q_g = self.planners[side].ik(pose, q0, collision_kwargs=ck_g)
            if q_g is None:
                fails.append(f"{sgn:+.0f}: ik")
                continue
            q_pre = self.planners[side].ik(pose.translated(dz=0.06), q_g, collision_kwargs=ck)
            if q_pre is None:
                fails.append(f"{sgn:+.0f}: pre ik")
                continue
            down = self.planners[side].cartesian(q_pre, pose, step=0.004, **ck_g)
            if down is None:
                fails.append(f"{sgn:+.0f}: down line")
                continue
            # slide the jaws open on the bench (the beam's feet hold it back): lifted with the jaws ~40 mm open the
            # caliper's centre of mass sits near the pinch, so it hangs level in the hand (closed, the beam's far end
            # pulls it down)
            pull_pose = _pose(R, p + Xc * float(self.cc.get("open_m", 0.045)))
            ck_p = {**ck_g, "finger_q": 0.017}
            pull = self.planners[side].cartesian(np.asarray(down[-1], float), pull_pose, step=0.003, **ck_p)
            if pull is None:
                fails.append(f"{sgn:+.0f}: pull line")
                continue
            return {"q_pre": q_pre, "down": down, "pose": pose, "open_q": open_q, "sgn": sgn, "pull": pull}
        self._why = "caliper slider pinch: " + ", ".join(fails)
        return None

    # ------------------------------------------------------------------ the phase
    def pick_both(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        ball = self.find_ball()
        if ball is None:
            return self.step("find the ball", False)
        self.note("ball_top", center=np.round(ball.center, 4).tolist())
        sp = self.plan_slider(C_)
        if sp is None:
            return self.step("plan: pinch the caliper slider", False)
        q_look = self.look_plan(B_, ball.center)
        if q_look is None:
            return self.step("plan: wrist look", False)
        self.grip(C_, sp["open_q"], max_time=0.8)
        tC = self.traj_to(C_, sp["q_pre"], finger_q=sp["open_q"], other_q=q_look, label="caliper arm over the slider")
        tB = self.traj_to(B_, q_look, other_q=sp["q_pre"], label="look at the dish")
        self.caption("both arms: over the caliper's slider / wrist camera over the ball's dish", cam="top")
        if not self.go_traj("caliper arm over the slider + look at the dish", **{C_: tC, B_: tB}):
            return False
        self.ex.settle(0.15)
        b2 = self.wrist_ball(B_, ball.center)
        if b2 is not None:
            self.note("ball_wrist", center=np.round(b2.center, 4).tolist(), fit_rms_mm=round(1e3 * float(b2.rms), 2), inliers=int(b2.inliers))
            ball = b2
        g = self.plan_grasp(B_, ball)
        if g is None:
            return self.step("plan: grasp", False)
        self.ball = ball
        tPre = self.traj_to(B_, g["q_pre"], finger_q=g["open_q"], label="pre-grasp")
        self.caption("fingers down beside the slider housing / the ball arm opens its gripper", cam="top")
        if not self.go_traj("down to the slider + open the gripper", **{C_: self.path(sp["down"], label="down to the slider"), B_: Grip(g["open_q"], max_time=0.8)}):
            return False
        self.caption("pinch the caliper's slider housing / reach for the ball", cam="top")
        pinch = Grip(0.019 - 0.002, torque=GRIPPER.feedforward_torque, speed=GRIP_SPEED, max_time=1.5)
        if not self.go_traj("pinch the slider + pre-grasp", **{C_: pinch, B_: tPre}):
            return False
        # where the caliper sits in the hand: the taught slider frame on the bench seen from the hand's real pose, the
        # housing centred between the pads (a pinch centres it)
        self.ex.settle(0.2)
        Tq = self.fk(C_)
        S_tcp = np.linalg.inv(Tq) @ self.S_bench
        hc = S_tcp[:3, :3] @ self.AFF_S + S_tcp[:3, 3]
        S_tcp[1, 3] -= hc[1]
        self.S_tcp = S_tcp
        self.note("pinch", finger=round(self.fq(C_), 4), housing_in_hand_mm=np.round(1e3 * hc, 1).tolist())
        self.read_caliper("start (closed)", settle=0.0)
        self.caption("slide the jaws open on the bench / descend to the ball (the wrist camera re-centres the hand on it)", cam="top")
        if not self.descend_recentred(B_, g, ball, other={C_: self.stroke(C_, sp["pull"], payload=0.06, label="slide the jaws open")}, label="slide the jaws open + descend to the ball"):
            return False
        r1 = self.read_caliper("slid open on the bench", settle=0.0)
        if not self.step("close on the ball", self.close_on_ball(B_)):
            return False
        self.cmd = {}
        lift_B = self.planners[B_].cartesian(self.q(B_), g["p_g"].translated(dz=0.08), step=0.004,
                                             **{**self._ck(B_, holding=True, avoid_balls=False), "ignore_env": "fingers"})
        P0 = Pose.from_matrix(self.fk(C_))
        lift_C = self.planners[C_].cartesian(self.q(C_), P0.translated(dz=float(self.cc.get("lift_m", 0.06))), step=0.003,
                                             **{**self.ck_cal(), "ignore_env": True})
        if lift_B is None or lift_C is None:
            return self.step("plan: lift", False)
        self.lift_path, self.lift_c = lift_B, lift_C
        self.caption("lift the caliper by its slider (the beam hangs in the housing) / lift the ball", cam="top")
        if not self.go_traj("lift the caliper + lift the ball", **{C_: self.stroke(C_, lift_C, payload=float(self.cc.get('mass_kg', 0.173)), label="lift caliper"), B_: self.path(lift_B, slow=False, label="lift")}):
            return False
        held, n_ball, _ = self.holding(B_)
        self.note("hold_check", held=held, ball_px=n_ball, finger=round(self.fq(B_), 4))
        if not self.step("holding the ball (wrist camera)", StepResult(held, "" if held else f"wrist camera: no ball between the fingers ({n_ball} px)")):
            return False
        r_lift = self.read_caliper("lifted")
        self.note("caliper_lifted", reading_mm=r_lift)
        self.gt_slider_check("lifted")
        return True

    def to_meeting(self) -> bool:
        """Caliper to the middle (level, jaws toward the right arm) + the ball, hand turned horizontal, 6 cm in front of
        the jaws; both arms at once."""
        C_, B_ = self.cal_arm, self.ball_arm
        cc = self.cc
        self.Xc_meet = np.asarray(cc.get("meet_x", [1.0, 0.0, 0.0]), float)
        self.Yc = np.asarray(cc.get("meet_y", [0.0, 1.0, 0.0]), float)
        Zc = np.cross(self.Xc_meet, self.Yc)
        self.ball_in_hand = np.array([PAD_X + 0.0025, 0.0, self._ball_below_tcp()])
        found, tried = None, []
        for Bm in cc.get("meet_balls", [[0.27, 0.06, 0.14], [0.26, 0.04, 0.14], [0.28, 0.08, 0.15], [0.25, 0.06, 0.12]]):
            Bm = np.asarray(Bm, float)
            S = np.eye(4)
            S[:3, :3] = np.stack([self.Xc_meet, self.Yc, Zc], axis=1)
            S[:3, 3] = Bm - S[:3, :3] @ np.array([-self.r - self.gap, self.MEAS_Y, self.ZM])
            T_L = S @ np.linalg.inv(self.S_tcp)
            ckL = self.ck_cal()
            q_L = self.planners[C_].ik(Pose.from_matrix(T_L), self.q(C_), collision_kwargs=ckL)
            if q_L is None:
                q_L = self.planners[C_].ik(Pose.from_matrix(T_L), self.home, collision_kwargs=ckL)
            if q_L is None:
                tried.append(f"{Bm.tolist()}: caliper ik")
                continue
            ckB = self._ck(B_, holding=True, avoid_balls=False)
            ckB.pop("other_spheres", None)
            for Xr in (self.Xc_meet, -self.Xc_meet):
                pB = self.ball_hand_pose(Bm, Xr)
                pre = Pose.from_matrix(_shift(pB, -float(cc.get("ball_out_m", 0.06)) * self.Yc))
                q_pre = self.planners[B_].ik(pre, self.q(B_), collision_kwargs=ckB)
                if q_pre is None:
                    q_pre = self.planners[B_].ik(pre, self.home, collision_kwargs=ckB)
                if q_pre is None:
                    tried.append(f"{Bm.tolist()} X{Xr[0]:+.0f}: ball pre ik")
                    continue
                q_in = self.planners[B_].ik(pB, q_pre, collision_kwargs={**ckB, "ignore_env": True})
                if q_in is None:
                    tried.append(f"{Bm.tolist()} X{Xr[0]:+.0f}: ball ik")
                    continue
                found = (Bm, S, q_L, Xr, q_pre)
                break
            if found:
                break
        self.note("meet_plan", tried=tried, ok=found is not None)
        if found is None:
            self._why = "; ".join(tried[-4:])
            return self.step("plan: meeting point", False)
        Bm, S, q_L, Xr, q_pre = found
        self.Xr = Xr
        self.note("meet", ball_w=np.round(Bm, 4).tolist(), S=np.round(S, 4).tolist(), ball_hand_x=np.round(Xr, 2).tolist())
        with self.other_at(q_pre, self.fq(B_)):
            ckL = self.ck_cal(other=True)
        t_L = self.plan_traj(C_, q_L, finger_q=0.017, ck=ckL, label="carry the caliper")
        if t_L is None:  # without the caliper's spheres (the arm's own meshes still checked)
            self.note("carry_caliper_fallback", why=self._why)
            ck = self._ck(C_, avoid_balls=False, finger_q=0.017)
            ck.pop("other_spheres", None)
            t_L = self.plan_traj(C_, q_L, finger_q=0.017, ck=ck, label="carry the caliper")
        t_B = self.traj_to(B_, q_pre, holding=True, other_q=q_L, label="ball in front of the jaws")
        if t_L is None:
            return self.step("plan: carry the caliper", False)
        self.caption("both arms: caliper level between the arms, jaws toward the ball / ball hand turned horizontal, pads above and below the ball", cam="top")
        if not self.go_traj("caliper to the middle + ball in front of the jaws", **{C_: t_L, B_: t_B}):
            return False
        self.met = True
        self.gt_slider_check("at the meeting point")
        held, n_ball, _ = self.holding(B_)
        self.note("hold_check", held=held, ball_px=n_ball, finger=round(self.fq(B_), 4))
        bih = self.measure_ball_in_hand(B_, "horizontal hand")
        if bih is not None:
            self.ball_in_hand = bih
        elif not held:
            return self.step("holding the ball (wrist camera)", StepResult(False, "no ball in the horizontal hand"))
        return True

    def gravity_open(self) -> bool:
        """Tilt the caliper far end up about the slider until the display reads > open_mm, then level it."""
        C_ = self.cal_arm
        cc = self.cc
        r0 = self.read_caliper("before opening")
        want = float(cc.get("open_mm", 40.0))
        if r0 is not None and want <= r0 <= float(cc.get("open_max_mm", 90.0)):
            self.readings["jaw_opening_mm"] = r0
            return self.step("jaws open", True)
        r1 = r0
        for k in range(2):
            Yc = self.S_world()[:3, 1]
            c = self.fk(C_)[:3, 3]
            ang = -math.radians(float(cc.get("tilt_open_deg", 15.0)))  # far end (+X) up: the beam slides back, jaws open
            if r1 is not None and r1 > want:
                ang = -ang  # too far open: far end down
            up = self.turn(C_, Yc, ang, c, n=4, ck=self.ck_cal(holding_cal=False))
            if up is None:
                return self.step("plan: tilt to open", False)
            self.caption("tilt the caliper far end up: the beam slides back in the housing and the jaws open (display)", cam="top")
            if not self.fine("tilt: jaws open by gravity", **{C_: self.stroke(C_, up, payload=float(self.cc.get('mass_kg', 0.173)), label="tilt open")}):
                return False
            t_end = self.ex.t + float(cc.get("open_wait_s", 2.5))
            while self.ex.t < t_end:
                r, _ = self.cal_reading()
                if r is not None and ((ang < 0 and r >= want) or (ang > 0 and r <= want + 10)):
                    break
                self.ex.settle(0.05)
            if not self.fine("level the caliper", **{C_: self.stroke(C_, np.asarray(up, float)[::-1], payload=float(self.cc.get('mass_kg', 0.173)), label="level")}):
                return False
            r1 = self.read_caliper("jaws open")
            if r1 is not None and 32.0 < r1 <= float(cc.get("open_max_mm", 90.0)):
                break
        self.readings["jaw_opening_mm"] = r1
        from . import phase as _ph

        if r1 is not None:
            _ph.reading(self, "caliper jaws open", round(r1, 2), "mm")
        self.caption(f"caliper display {r1 if r1 is not None else float('nan'):.2f} mm: jaws open wider than the ~28 mm ball", cam="top")
        return self.step("jaws open (display > 32 mm)", StepResult(r1 is not None and r1 > 32.0, f"display {r1} mm"))

    def ball_between_jaws(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        S = self.S_world()
        Bt = self.ball_target(S)
        pB = self.ball_hand_pose(Bt, self.Xr)
        ckB = self._ck(B_, holding=True, avoid_balls=False)
        out = float(self.cc.get("ball_out_m", 0.06)) * self.Yc
        path = self.line(B_, Pose.from_matrix(_shift(pB, -out)), ck=ckB)
        if path is not None:  # first square up in front of the jaws, on the line the ball goes in along
            if not self.fine("ball square in front of the jaws", **{B_: path}):
                return False
            self.correct(B_, path[-1], world_err=lambda q: self.ball_target(self.S_world()) - out - self.ball_world(q), label="square up")
        S = self.S_world()
        Bt = self.ball_target(S)
        pB = self.ball_hand_pose(Bt, self.Xr)
        path = self.line(B_, pB, ck=ckB)
        if path is None:
            return self.step("plan: ball in between the jaws", False)
        self.caption("ball in between the open jaws, its equator on the jaw plane", cam=f"wrist_{B_[0]}")
        if not self.fine("ball between the jaws", **{B_: self.stroke(B_, path, payload=self.mass, label="ball in between the jaws", contact_tail=0.035)}):
            return False
        self.correct(B_, path[-1], world_err=lambda q: self.ball_target(self.S_world()) - self.ball_world(q), label="ball on its spot")
        S = self.S_world()
        e_S = S[:3, :3].T @ (self.ball_world() - self.ball_target(S))
        self.note("ball_in_caliper", err_mm=np.round(1e3 * e_S, 2).tolist())
        self.gt_slider_check("ball between the jaws")
        if _DEBUG and self.bench.simulated:
            try:
                self.note("_gt_ball_vs_est", err_mm=np.round(1e3 * (np.asarray(self.bench.world[self.cfg["densetone"]["prop"]].pose.position, float)
                                                                     - self.ball_world()), 1).tolist())
            except Exception:  # noqa: BLE001
                pass
        ok = abs(e_S[0]) < float(self.cc.get("tol_x", 0.003)) and abs(e_S[1]) < 0.008 and abs(e_S[2]) < 0.0025
        return self.step("ball between the jaws (hands' FK)", StepResult(ok, f"ball off its spot in the caliper frame by {np.round(1e3 * e_S, 1).tolist()} mm"))

    def close_and_read(self) -> bool:
        C_ = self.cal_arm
        cc = self.cc
        S = self.S_world()
        c = self.ball_world()
        ang = math.radians(float(cc.get("tilt_close_deg", 20.0)))  # far end (+X) down: the beam slides onto the ball
        Yc = S[:3, 1]
        tilt = self.turn(C_, Yc, ang, c, n=6, ck=self.ck_cal(holding_cal=False))
        if tilt is None:
            return self.step("plan: tilt to close", False)
        self.tilt = tilt
        self.caption(f"tilt the caliper {math.degrees(ang):.0f} deg about the ball: the beam slides down by its own weight until the fixed jaw rests on the ball", cam="top")
        if not self.fine("tilt: fixed jaw onto the ball by gravity", **{C_: tilt}):
            return False
        self.ex.settle(1.0)
        r_g = self.read_caliper("gravity closed")
        if r_g is None or not 24.0 < r_g < 45.0:
            return self.step("fixed jaw on the ball", StepResult(False, f"display {r_g} mm after the gravity close (jaws not on the ball)"))
        # slider onto the ball: steps along the tilted caliper axis, display after each, until it stops falling
        X = self.S_world()[:3, 0]
        r_prev, rd, nudges, still = r_g, r_g, [], 0
        nominal = 2e3 * self.r
        for i in range(int(cc.get("nudge_max", 30))):
            stp = float(cc.get("nudge_far_m", 0.001)) if (r_prev is not None and r_prev > nominal + 2.0) else float(cc.get("nudge_m", 0.0003))
            M = self.fk(C_, self.cmd[C_])
            M[:3, 3] -= X * stp
            seg = self.line(C_, Pose.from_matrix(M), ck=self.ck_cal(holding_cal=False), step=0.0005)
            if seg is None:
                break
            self.fine(f"slider onto the ball {i + 1}", **{C_: seg})
            self.ex.settle(0.25)
            r_i, _ = self.cal_reading()
            nudges.append(r_i)
            if r_i is not None and r_prev is not None and (r_prev - r_i) < 0.3 * stp * 1e3:
                still += 1
                if still >= 2:
                    break
            else:
                still = 0
            r_prev = r_i
        self.note("nudges", readings=nudges)
        self.caption("slider on the ball: reading the display", cam="top")
        rd = self.read_caliper("measured", settle=0.8)
        self.readings["reading_mm"] = rd
        from . import phase as _ph

        if rd is not None:
            _ph.reading(self, "ball diameter (digital caliper)", round(rd, 2), "mm", gravity_closed_mm=r_g, jaws_open_mm=self.readings.get("jaw_opening_mm"),
                        nudges=len(nudges))
        self.caption(f"caliper reads {rd if rd is not None else float('nan'):.2f} mm: the ball's diameter (both jaws on the ball, ~0.4 N)", cam="top")
        self.ex.settle(1.5)
        ok = rd is not None and 26.0 < rd < 30.0 and still >= 2
        self.meas_ok = ok
        return self.step("diameter read (display steady, 26-30 mm)", StepResult(ok, f"display {rd} mm, steady {still >= 2}"))

    def undo_and_return(self) -> bool:
        """Slider back 5 mm, ball out, caliper level; then, both at once, the caliper back onto the bench and the ball
        back into its dish."""
        C_, B_ = self.cal_arm, self.ball_arm
        X = self.S_world()[:3, 0]
        M = self.fk(C_, self.cmd[C_])
        M[:3, 3] += X * 0.005
        seg = self.line(C_, Pose.from_matrix(M), ck=self.ck_cal(holding_cal=False), step=0.001)
        if seg is not None and not self.fine("slider off the ball", **{C_: seg}):
            return False
        out = self.line(B_, Pose.from_matrix(_shift(self.fk(B_, self.cmd.get(B_)), -float(self.cc.get("ball_out_m", 0.06)) * self.Yc)),
                        ck=self._ck(B_, holding=True, avoid_balls=False))
        if out is None or not self.fine("ball out of the jaws", **{B_: self.stroke(B_, out, payload=self.mass, label="ball out")}):
            return self.step("ball out of the jaws", False) if out is None else False
        if getattr(self, "tilt", None) is not None:
            lev = self.turn(C_, self.S_world()[:3, 1], -math.radians(float(self.cc.get("tilt_close_deg", 20.0))), self.fk(C_)[:3, 3] + 0.0,
                            n=6, ck=self.ck_cal(holding_cal=False))
            if lev is not None:
                self.fine("level the caliper", **{C_: lev})
        self.read_caliper("after the measurement")
        return self.return_both()

    def return_both(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        qC = np.asarray(self.lift_c, float)[-1]
        qB = np.asarray(self.lift_path, float)[-1]
        r_now = self.cal_reading()[0] or 0.0
        with self.other_at(qB, self.fq(B_)):
            ckL = self.ck_cal(other=True, q_open=1e-3 * r_now)
        t_L = self.plan_traj(C_, qC, finger_q=0.017, ck=ckL, label="caliper back over the bench")
        if t_L is None:
            ck = self._ck(C_, avoid_balls=False, finger_q=0.017)
            ck.pop("other_spheres", None)
            t_L = self.plan_traj(C_, qC, finger_q=0.017, ck=ck, label="caliper back over the bench")
        if t_L is None:
            return self.step("plan: caliper back", False)
        t_B = self.traj_to(B_, qB, holding=True, other_q=qC, label="ball back over its dish")
        self.caption("both arms: caliper back over its place on the bench / ball back over its dish", cam="top")
        if not self.go_traj("caliper back + ball back over the dish", **{C_: t_L, B_: t_B}):
            return False
        down_C = np.asarray(self.lift_c, float)[::-1]
        down_B = np.asarray(self.lift_path, float)[::-1]
        self.caption("caliper down onto the bench / ball down into its dish", cam="top")
        if not self.go_traj("caliper down + ball down", **{C_: self.stroke(C_, down_C, payload=float(self.cc.get('mass_kg', 0.173)), label="caliper down", contact_tail=0.015), B_: self.stroke(B_, down_B, payload=self.mass, label="ball down", contact_tail=0.015)}):
            return False
        self.ex.settle(0.2)
        self.caption("let go of the caliper / release the ball (slow opening)", cam="top")
        if not self.go_traj("release both", **{C_: Grip(float(self.cc.get("pinch_open_q", 0.026)), max_time=0.8),
                                               B_: Grip(self.r + 0.006, max_time=1.5, speed=float(self.bc.get("release_speed", 0.01)))}):
            return False
        self.ex.settle(0.3)
        upC = self.planners[C_].cartesian(self.q(C_), Pose.from_matrix(self.fk(C_)).translated(dz=0.06), step=0.004,
                                          **{**self._ck(C_, avoid_balls=False, finger_q=0.026), "ignore_env": "fingers"})
        upB = self.planners[B_].cartesian(self.q(B_), Pose.from_matrix(self.fk(B_)).translated(dz=0.07), step=0.004,
                                          **{**self._ck(B_, avoid_balls=False, finger_q=self.r + 0.006), "ignore_env": "fingers"})
        # contact speed: at full speed the soft arm's lag swung an open finger into the released ball (x1: rolled 2 cm)
        ok = self.go_traj("both hands up", **{C_: None if upC is None else self.path(upC, label="up"),
                                               B_: None if upB is None else self.path(upB, label="up")})
        self.read_caliper("caliper back on the bench")
        return ok

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.cc = self.cfg["caliper"]
        self.cal_arm, self.ball_arm = self.cc.get("caliper_arm", "left"), self.cc.get("ball_arm", "right")
        self.gap = float(self.cc.get("ball_gap_m", 0.004))
        self.lift_path, self.lift_c, self.tilt = None, None, None
        self.meas_ok = False
        self.met = False
        self.cmd = {}
        try:
            self.cal_start = np.asarray(self.bench.world[self.cc["prop"]].pose.position, float) if self.bench.simulated else None
        except Exception:  # noqa: BLE001
            self.cal_start = None
        self.caption("measure the densetone: digital caliper (Uline H-7352, 0.01 mm)", cam="top")
        c = self.cal()
        self.note("caliper_display", label="start", **{k: c["state"].get(k) for k in ("power", "reading_mm", "zero_mm")})
        ok = False
        try:
            ok = self.pick_both()
            ok = ok and self.to_meeting()
            ok = ok and self.gravity_open()
            ok = ok and self.ball_between_jaws()
            ok = ok and self.close_and_read()
            if ok:
                ok = self.undo_and_return()
            elif self.met:  # stopped part-way: still put the ball back in its dish and the caliper on the bench
                try:
                    self.undo_and_return()
                except Exception as e:  # noqa: BLE001
                    self.note("undo_failed", reason=repr(e))
        except PlanFail as e:
            ok = False
            self.v["steps"]["plan"] = {"ok": False, "reason": str(e)}
            self.v["reason"] = self.v["reason"] or f"plan: {e}"
            self.note("plan_fail", reason=str(e))
        try:
            self.park_both()
        except PlanFail as e:
            self.note("park_fail", reason=str(e))
        r_end, _ = self.cal_reading()
        rd = self.readings.get("reading_mm")
        if ok:
            sc = self.observe_top()
            stn = self.stations["place"]
            back = [b for b in sc.balls if np.linalg.norm(b.center[:2] - stn.center[:2]) < stn.half_size - self.r]
            ok = self.step("ball back in the dish (pole camera)", bool(back))
        success = bool(ok and self.meas_ok)
        v.update(success=success, reading_mm=rd, jaw_opening_mm=self.readings.get("jaw_opening_mm"), caliper_display_end_mm=r_end)
        if success:
            self.caption(f"done: ball diameter {rd:.2f} mm (digital caliper)")
        else:
            self.caption(f"stopped: {v['reason']}" + (f" (caliper read {rd:.2f} mm)" if rd is not None else ""))
        return v

    def score(self) -> dict:
        lo, hi = self.cc.get("gt_band_mm", [26.68, 28.68])
        out = {"reading_mm": self.readings.get("reading_mm"), "true_mm": float(self.cc.get("true_mm", 28.21)), "gt_band_mm": [lo, hi],
               "jaw_opening_mm": self.readings.get("jaw_opening_mm"), "ball_lab_end": np.round(self.lab_pose_ball(), 4).tolist(), "success": False}
        try:
            p1 = np.asarray(self.bench.world[self.cc["prop"]].pose.position, float)
            if self.cal_start is not None:
                out["caliper_body_moved_mm"] = round(1e3 * float(np.linalg.norm(p1[:2] - self.cal_start[:2])), 1)
        except Exception:  # noqa: BLE001
            pass
        dish = np.array(self.cfg["place"]["center"], float)
        ball = self.lab_pose_ball()
        out["ball_in_dish_end"] = bool(np.linalg.norm(ball[:2] - dish) < 0.073 - self.r and ball[2] < 0.85 + 0.03)
        rd = out["reading_mm"]
        out["error_mm"] = None if rd is None else round(rd - out["true_mm"], 2)
        out["bench_moved_mm"] = self.bench_moved_mm()
        out["success"] = bool(rd is not None and lo <= rd <= hi and out["ball_in_dish_end"])
        return out


class CaliperThumb(Caliper):
    """P3 with the caliper's real guide friction (Coulomb 1.0 N on the slide; gravity no longer slides
    the 120 g beam below a ~58 deg tilt). The technician's way with two parallel-jaw hands: ONE HAND HOLDS THE CALIPER,
    THE OTHER WORKS THE SLIDER, the ball rests on the bench (approved by the lead, 2026-11-13: three things to control,
    two hands; the ball cannot be gauged in its dish under the 20 mm rim).

    1. CONCURRENTLY: the LEFT arm pinches the caliper's BEAM on the bench (across its 16 mm width, 20 cm from the jaws,
       the hand pitched 25 deg so its wrist leans away from the work) while the RIGHT arm looks at the dish and picks the
       ball (GPU grasp: wrist-camera re-centring, 2 mm preload, force-commanded close).
    2. CONCURRENTLY: the left lifts the caliper (jaws closed, display up) / the right carries the ball to a measuring spot
       on the bench in front of the cell and sets it down (slow opening), then looks at it (wrist RGB-D sphere fit).
    3. The left holds the caliper flat 4 cm above the ball; the right pinches the slider housing across its 38 mm width
       and slides it open (the display says how far), lets go.
    4. The left lowers the open caliper around the ball: jaw mid-plane on the ball's equator, fixed jaw 2 mm from it
       (the caliper's place in the hand from the pinch + the hand's FK; joint-space correction of the soft loop).
    5. The right pinches the housing again and closes the slider in steps (1 mm, then 0.3 mm), reading the display after
       each, until it stops changing (both jaws on the ball: the slider jaw pushes the ball the last 2 mm onto the fixed
       jaw); the reading, held, is the diameter. Then it opens the slider 4 mm and lets go.
    6. CONCURRENTLY: the left lifts the caliper off and puts it back on the bench / the right picks the ball off the
       bench and puts it back in its dish.

    The caliper is never tracked by the simulator during the task (its place in the hand comes from the pinch on the
    taught beam affordance). Ground truth only scores (ball travel during the close, reading band)."""

    phase_name = "P3_caliper"
    BEAM_C = 0.008          # beam centre line, caliper y
    HOUSING_C = (0.0375, 0.015)  # housing centre (x at q = 0, y) in the caliper frame

    # ------------------------------------------------------------------ the caliper frame
    def roty(self, phi) -> np.ndarray:
        c, s = math.cos(phi), math.sin(phi)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def taught_frame(self) -> np.ndarray:
        """The caliper frame on the bench (origin: measuring faces, beam bottom plane = bench, +X opening, +Z up) from the
        taught beam affordance and the station prior's yaw."""
        c = self.cal()
        A = c["aff"]
        k = next((k for k in A if k.endswith("aff_beam")), None)
        if k is None:
            raise PlanFail(f"caliper: no beam affordance in {sorted(A)}")
        p = np.array(A[k]["T_world"], float)[:3, 3]
        yaw = math.radians(float(self.cc.get("yaw_deg", 180.0)))
        X = np.asarray(self.world_T_stage, float)[:3, :3] @ np.array([math.cos(yaw), math.sin(yaw), 0.0])
        X[2] = 0.0
        X /= np.linalg.norm(X)
        R = np.stack([X, np.cross([0.0, 0.0, 1.0], X), np.array([0.0, 0.0, 1.0])], axis=1)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p - R @ np.array([0.150, self.BEAM_C, self.ZM])
        self.R_beam0 = np.array(A[k]["T_world"], float)[:3, :3]
        self.note("caliper_frame", aff=k, origin=np.round(T[:3, 3], 4).tolist(), X=np.round(X, 3).tolist())
        return T

    def gt_cal(self, label: str) -> None:
        """LAB_DEBUG_GT only (scoring / debugging, never used by the robot): the caliper frame the robot assumes (pinch +
        the holding hand's FK) vs the simulator's (live aff_beam pose): origin offset in the caliper frame (mm) and
        rotation about the caliper's X / Y / Z (deg): the caliper slipping or drooping in the pinch."""
        if not _DEBUG or getattr(self, "TLc", None) is None or getattr(self, "R_beam0", None) is None:
            return
        try:
            A = self.cal()["aff"]
            Ta = np.array(next(v for k, v in A.items() if k.endswith("aff_beam"))["T_world"], float)
            R = Ta[:3, :3] @ self.R_beam0.T @ self.T_home[:3, :3]
            o = Ta[:3, 3] - R @ np.array([0.150, self.BEAM_C, self.ZM])
            T = self.T_cal()
            dR = T[:3, :3].T @ R
            self.note("_gt_caliper", label=label, origin_err_mm=np.round(1e3 * (T[:3, :3].T @ (o - T[:3, 3])), 1).tolist(),
                      rot_err_deg=np.round(np.degrees([dR[2, 1], dR[0, 2], dR[1, 0]]), 2).tolist(), slide_mm=round(1e3 * (self.cal_reading()[1] or 0.0), 2))
        except Exception as e:  # noqa: BLE001
            self.note("_gt_caliper", label=label, error=repr(e))

    def pinch_pose(self, side: str, T, pc_c, xdir_c, phi: float, fq: float, zmin_c: float) -> Pose:
        """Top-down pinch, the hand's pad axis along caliper ``xdir_c``, pitched ``phi`` about the closing axis, the pads'
        centre at ``pc_c`` (caliper frame); placed so the fingers' lowest point is at caliper height ``zmin_c``."""
        X_h = T[:3, :3] @ np.asarray(xdir_c, float)
        R = _rot_down(math.atan2(X_h[1], X_h[0])) @ self.roty(phi)
        p = (T @ np.array([*pc_c, 1.0]))[:3] - R @ np.array([PAD_X, 0.0, TIP_BELOW_TCP - 0.002])
        q0 = np.zeros(6)
        Tt = self.models[side].tcp_pose(q0).matrix
        Lf = (self.mesh[side].world(q0, fq, links=("left_finger", "right_finger")) - Tt[:3, 3]) @ Tt[:3, :3]
        z_low = float((((Lf @ R.T + p) - T[:3, 3]) @ T[:3, :3])[:, 2].min())
        return _pose(R, p + T[:3, :3] @ np.array([0.0, 0.0, zmin_c - z_low]))

    def L_pose(self, T) -> Pose:
        cc = self.cc
        return self.pinch_pose(self.cal_arm, T, [float(cc.get("beam_grip_x", 0.20)), self.BEAM_C, 0.003], [1, 0, 0],
                               math.radians(float(cc.get("beam_pitch_deg", -25))), float(cc.get("beam_fq", 0.006)), float(cc.get("beam_tip_z", 0.0015)))

    def R_pose(self, T, q: float) -> Pose:
        cc = self.cc
        return self.pinch_pose(self.ball_arm, T, [q + self.HOUSING_C[0], self.HOUSING_C[1], 0.006], [-1, 0, 0],
                               math.radians(float(cc.get("housing_pitch_deg", -45))), 0.017, float(cc.get("housing_tip_z", 0.002)))

    def T_cal(self, q=None) -> np.ndarray:
        """The caliper frame from the holding hand's REAL pose (FK of the measured joints) and the pinch."""
        return self.fk(self.cal_arm, q) @ np.linalg.inv(self.TLc)

    def slow_cal(self, traj: Trajectory, label: str) -> Trajectory:
        """A move of the caliper hand while it carries the caliper alone, slowed until its TCP acceleration is <=
        ``cal_tcp_accel`` (m/s^2): the beam pinch holds the caliper's 0.16-0.21 N m weight torque about the pads' normal
        by friction only (GPU dev t3: a 0.25 m/s lift stroke with a 1.2 N m squeeze let it droop 15 deg in the pinch)."""
        out = self._limit_tcp_accel(self.cal_arm, traj, float(self.cc.get("cal_tcp_accel", 1.0)))
        self.note("caliper_carry_timing", label=label, duration=round(float(out.duration), 2), was_s=round(float(traj.duration), 2))
        return out

    def cal_spheres2(self, q_open: float = 0.0):
        """The held caliper as spheres in the holding hand's TCP frame (beam, jaws, housing at opening ``q_open``)."""
        P_, R_ = [], []
        for x in np.arange(-0.004, 0.222, 0.012):
            if abs(x - float(self.cc.get("beam_grip_x", 0.20))) < 0.02:
                continue  # under the fingers
            P_.append([x, self.BEAM_C, 0.0033])
            R_.append(0.0095)
        for x in (0.0, q_open):
            P_ += [[x - 0.004 * (1 if x == 0.0 else -1), -0.012, 0.0033], [x - 0.004 * (1 if x == 0.0 else -1), -0.030, 0.0033]]
            R_ += [0.008, 0.008]
        hx = q_open + self.HOUSING_C[0]
        P_ += [[hx - 0.015, self.HOUSING_C[1], 0.009], [hx + 0.015, self.HOUSING_C[1], 0.009]]
        R_ += [0.02, 0.02]
        Pc = np.asarray(P_, float)
        Ti = np.linalg.inv(self.TLc)
        return (Ti[:3, :3] @ Pc.T).T + Ti[:3, 3], np.asarray(R_, float)

    def ck_cal2(self, q_open: float = 0.0, other: bool = False) -> dict:
        ck = self._ck(self.cal_arm, avoid_balls=False, finger_q=float(self.cc.get("beam_fq", 0.006)))
        if not other:
            ck.pop("other_spheres", None)
        ck["attached"] = self.cal_spheres2(q_open)
        return ck

    # ------------------------------------------------------------------ perception: the ball on the bench
    def ball_on_bench(self, side: str, near) -> object | None:
        """The ball resting on the bench, from the wrist camera: points within 35 mm (xy) of ``near``, a known-radius
        sphere fit on the bench plane."""
        cam = f"wrist_{side[0]}"
        self.ex.settle(0.15)
        fr = self.read_fresh(cam)
        pts, _ = P.deproject(fr)
        near = np.asarray(near, float)
        rng = np.random.default_rng(int(self.ex.t * 1000) % 2**31)
        z_b = float(self.bench_z)
        tab = pts[(np.hypot(pts[:, 0] - near[0], pts[:, 1] - near[1]) < 0.09) & (np.abs(pts[:, 2] - z_b) < 0.006)]
        pl = P.fit_plane(tab, rng=rng) if len(tab) >= 100 else None
        sp = pts[(np.hypot(pts[:, 0] - near[0], pts[:, 1] - near[1]) < 0.035) & (pts[:, 2] > z_b + 0.002) & (pts[:, 2] < z_b + 0.05)]
        dets = P.detect_spheres(sp, self.r, support=pl, rng=rng) if pl is not None and len(sp) >= 12 else []
        dets = [d_ for d_ in dets if d_.inliers >= 12 and np.linalg.norm(d_.center[:2] - near[:2]) < 0.03]
        self.note("ball_on_bench", camera=cam, plane=pl is not None, crop_pts=int(len(sp)), balls=[np.round(d_.center, 4).tolist() for d_ in dets],
                  fit_rms_mm=[round(1e3 * float(d_.rms), 2) for d_ in dets])
        return min(dets, key=lambda d_: float(np.linalg.norm(d_.center[:2] - near[:2]))) if dets else None

    def gt_ball(self):
        if not (_DEBUG and self.bench.simulated):
            return None
        try:
            return np.asarray(self.bench.world[self.cfg["densetone"]["prop"]].pose.position, float)
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------ steps
    def pick_both2(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        ball = self.find_ball()
        if ball is None:
            return self.step("find the ball", False)
        self.note("ball_top", center=np.round(ball.center, 4).tolist())
        T0 = self.taught_frame()
        self.T_home = T0
        self.bench_z = float(T0[2, 3])
        pL = self.L_pose(T0)
        open_L = float(self.cc.get("beam_open_q", 0.014))
        ckg = {**self._ck(C_, avoid_balls=False, finger_q=open_L), "ignore_env": "fingers"}
        ckg.pop("other_spheres", None)
        qLg = self.planners[C_].ik(pL, self.home, collision_kwargs=ckg)
        if qLg is None:
            return self.step("plan: pinch the caliper beam", StepResult(False, f"IK: {self.planners[C_].last_status}"))
        ckp = {k: v for k, v in ckg.items() if k != "ignore_env"}
        qLpre = self.planners[C_].ik(pL.translated(dz=0.06), qLg, collision_kwargs=ckp)
        down = None if qLpre is None else self.planners[C_].cartesian(qLpre, pL, step=0.003, **ckg)
        if down is None:
            return self.step("plan: down to the beam", False)
        self.TLc = np.linalg.inv(T0) @ pL.matrix
        q_look = self.look_plan(B_, ball.center)
        if q_look is None:
            return self.step("plan: wrist look", False)
        self.grip(C_, open_L, max_time=0.8)
        tC = self.traj_to(C_, qLpre, finger_q=open_L, other_q=q_look, label="caliper arm over the beam")
        tB = self.traj_to(B_, q_look, other_q=qLpre, label="look at the dish")
        self.caption("both arms: over the caliper's beam / wrist camera over the ball's dish", cam="top")
        if not self.go_traj("caliper arm over the beam + look at the dish", **{C_: tC, B_: tB}):
            return False
        self.ex.settle(0.15)
        b2 = self.wrist_ball(B_, ball.center)
        if b2 is not None:
            self.note("ball_wrist", center=np.round(b2.center, 4).tolist(), fit_rms_mm=round(1e3 * float(b2.rms), 2), inliers=int(b2.inliers))
            ball = b2
        g = self.plan_grasp(B_, ball)
        if g is None:
            return self.step("plan: grasp", False)
        self.ball = ball
        tPre = self.traj_to(B_, g["q_pre"], finger_q=g["open_q"], label="pre-grasp")
        self.caption("fingers down beside the caliper's beam / the ball arm opens its gripper", cam="top")
        if not self.go_traj("down to the beam + open the gripper", **{C_: self.path(down, label="down to the beam"), B_: Grip(g["open_q"], max_time=0.8)}):
            return False
        bw = float(self.cc.get("beam_fq", 0.006))
        self.caption("pinch the caliper's beam / reach for the ball", cam="top")
        pinch = Grip(bw, torque=float(self.cc.get("beam_torque", 1.2)), speed=GRIP_SPEED, max_time=2.0, expect=0.008)
        if not self.go_traj("pinch the beam + pre-grasp", **{C_: pinch, B_: tPre}):
            return False
        self.note("pinch", finger=round(self.fq(C_), 4))
        self.read_caliper("start (closed)", settle=0.0)
        self.caption("descend to the ball (the wrist camera re-centres the hand on it)", cam=f"wrist_{B_[0]}")
        if not self.descend_recentred(B_, g, ball, label="descend to the ball"):
            return False
        if not self.step("close on the ball", self.close_on_ball(B_)):
            return False
        self.cmd = {}
        lift_B = self.planners[B_].cartesian(self.q(B_), g["p_g"].translated(dz=0.08), step=0.004,
                                             **{**self._ck(B_, holding=True, avoid_balls=False), "ignore_env": "fingers"})
        lift_C = self.planners[C_].cartesian(self.q(C_), Pose.from_matrix(self.fk(C_)).translated(dz=float(self.cc.get("lift_m", 0.06))), step=0.003,
                                             **{**self.ck_cal2(), "ignore_env": True})
        if lift_B is None or lift_C is None:
            return self.step("plan: lift", False)
        self.lift_path, self.lift_c = lift_B, lift_C
        self.caption("lift the caliper by its beam / lift the ball", cam="top")
        if not self.go_traj("lift the caliper + lift the ball", **{C_: self.slow_cal(self._exact_time(C_, lift_C, slow=True), "lift caliper"),
                                                                   B_: self.stroke(B_, lift_B, payload=self.mass, label="lift")}):
            return False
        held, n_ball, _ = self.holding(B_)
        self.note("hold_check", held=held, ball_px=n_ball, finger=round(self.fq(B_), 4))
        if not self.step("holding the ball (wrist camera)", StepResult(held, "" if held else f"wrist camera: no ball between the fingers ({n_ball} px)")):
            return False
        r_lift = self.read_caliper("lifted")
        self.note("caliper_lifted", reading_mm=r_lift)
        self.gt_cal("lifted")
        return True

    def ball_to_spot(self) -> bool:
        """The ball arm sets the ball down on the bench at the measuring spot (slow opening), then looks at it."""
        B_ = self.ball_arm
        S = np.array([*self.cc.get("ball_spot", [0.30, -0.08]), self.bench_z + self.r + 0.0008], float)
        ckh = self._ck(B_, holding=True, avoid_balls=False)
        ckh.pop("other_spheres", None)
        found = None
        for yaw in np.radians(self.cc.get("spot_yaws", [90, 60, 120, 30, 150, 0, 180])):
            R = _rot_down(float(yaw))
            pose = _pose(R, S - R[:, 0] * PAD_X + np.array([0.0, 0.0, self._ball_below_tcp()]))
            q_rel = self.planners[B_].ik(pose, self.q(B_), collision_kwargs={**ckh, "ignore_env": "fingers"})
            if q_rel is None:
                continue
            q_pre = self.planners[B_].ik(pose.translated(dz=0.06), q_rel, collision_kwargs=ckh)
            if q_pre is None:
                continue
            down = self.planners[B_].cartesian(q_pre, pose, step=0.004, **{**ckh, "ignore_env": "fingers"})
            if down is not None:
                found = (pose, q_pre, down)
                break
        if found is None:
            return self.step("plan: ball onto the bench", False)
        pose, q_pre, down = found
        t = self.traj_to(B_, q_pre, holding=True, label="ball to the measuring spot")
        self.caption("carry the ball to a clear spot on the bench in front of the cell", cam="top")
        if t is not None and not self.go("ball over the measuring spot", **{B_: t}):
            return False
        if not self.go("set the ball down on the bench", **{B_: self.stroke(B_, down, payload=self.mass, label="down onto the bench", contact_tail=0.015)}):
            return False
        self.ex.settle(0.2)
        self.caption("release on the bench (slow opening: the ball must not roll)")
        self.grip(B_, self.r + 0.006, max_time=1.5, speed=float(self.bc.get("release_speed", 0.01)))
        self.ex.settle(0.4)
        up = self.planners[B_].cartesian(self.q(B_), pose.translated(dz=0.07), step=0.004,
                                         **{**self._ck(B_, avoid_balls=False, finger_q=self.r + 0.006), "ignore_env": "fingers"})
        if up is None or not self.go("hand up off the ball", **{B_: self.path(up, label="up")}):
            return self.step("hand up off the ball", False) if up is None else False
        q_look = self.look_plan(B_, S)
        if q_look is not None:
            t = self.traj_to(B_, q_look, label="look at the ball")
            if t is not None and not self.go("look at the ball on the bench", **{B_: t}):
                return False
        d = self.ball_on_bench(B_, S)
        self.ball_B = np.asarray(d.center, float) if d is not None else S.copy()
        g = self.gt_ball()
        self.note("ball_spot", est=np.round(self.ball_B, 4).tolist(), seen=d is not None,
                  **({"_gt_err_mm": np.round(1e3 * (g - self.ball_B), 1).tolist()} if g is not None else {}))
        return self.step("ball on the bench (wrist camera)", StepResult(d is not None, "" if d is not None else "wrist camera: no ball on the bench"))

    def T_measure(self, raise_m: float = 0.0) -> np.ndarray:
        """Caliper frame with the ball between the outside jaws: jaw mid-plane on the ball's equator, ball centre
        ``gap`` + r off the fixed jaw face, ``ball_y`` out from the beam; the caliper flat, +X as taught (home yaw)."""
        T = np.eye(4)
        T[:3, :3] = self.T_home[:3, :3]
        b = np.array([self.gap + self.r, float(self.cc.get("ball_y", -0.030)), self.ZM])
        T[:3, 3] = self.ball_B - T[:3, :3] @ b + np.array([0.0, 0.0, raise_m + float(self.cc.get("jaw_z_bias", 0.0005))])
        return T

    def caliper_to(self, T, label: str, other_q=None) -> bool:
        C_ = self.cal_arm
        pose = Pose.from_matrix(T @ self.TLc)
        ck = self.ck_cal2(q_open=1e-3 * (self.cal_reading()[0] or 0.0))
        q = self.planners[C_].ik(pose, self.q(C_), collision_kwargs={**ck, "ignore_env": True})
        if q is None:
            return self.step(f"plan: {label}", StepResult(False, f"IK: {self.planners[C_].last_status}"))
        return q

    def open_jaws(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        cc = self.cc
        H = float(cc.get("hover_m", 0.04))
        q_pre = self.caliper_to(self.T_measure(H), "caliper over the ball")
        if q_pre is False:
            return False
        bq = float(cc.get("beam_fq", 0.006))
        # the ball arm (looking down at the ball) makes room: it goes to its pre-pinch pose high over where the housing
        # will be WHILE the caliper comes over the ball (GPU dev t2: the caliper hand ran into the looking arm, -33 mm)
        qR = self.housing_up(self.T_measure(H), 0.0, float(cc.get("wait_dz", 0.09)))
        tR = tL = None
        if qR is not None:  # (the caliper hand where it is now; it waits, if need be, until this arm has left: first=)
            tR = self.plan_traj(B_, qR, finger_q=0.027, ck=self._ck(B_, avoid_balls=False, finger_q=0.027), label="slider hand over the caliper")
            if tR is not None:
                with self.other_at(qR, 0.027):
                    ck = self.ck_cal2(other=True)
                tL = self.plan_traj(C_, q_pre, finger_q=bq, ck=ck, label="caliper over the ball")
        if tR is None or tL is None:  # else: the ball arm home first, then the caliper
            self.note("caliper_over_fallback", r_wait=qR is not None, r_plan=tR is not None, l_plan=tL is not None, why=self._why)
            tR = self.traj_to(B_, self.home, finger_q=self.fq(B_), label="ball arm out of the way")
            if tR is not None and not self.go_traj("ball arm out of the way", **{B_: tR}):
                return False
            tR = None
            with self.other_at(self.q(B_), self.fq(B_)):
                ck = self.ck_cal2(other=True)
            tL = self.plan_traj(C_, q_pre, finger_q=bq, ck=ck, label="caliper over the ball")
        if tL is None:
            return self.step("plan: caliper over the ball", False)
        tL = self.slow_cal(tL, "caliper over the ball")
        self.caption("the caliper, held flat by its beam, over the ball", cam="top")
        if not self.go("caliper over the ball", first=B_, **{C_: tL, B_: tR}):
            return False
        self.cmd.update({s: np.asarray(t.positions, float)[-1] for s, t in ((C_, tL), (B_, tR)) if t is not None})
        self.gt_cal("over the ball")
        self.cmd[C_] = self.correct(C_, q_pre, label="caliper hand on its pose")
        if not self.pinch_housing("pinch the slider housing"):
            return False
        want = float(cc.get("open_mm", 42.0))
        r0 = self.cal_reading()[0] or 0.0
        X = self.T_cal()[:3, 0]
        M = self.fk(B_, self.cmd[B_])
        M[:3, 3] += X * 1e-3 * max(0.0, want - r0 + 1.0)
        seg = self.line(B_, Pose.from_matrix(M), ck={**self._ck(B_, avoid_balls=False, finger_q=0.017)}, step=0.002)
        if seg is None:
            return self.step("plan: slide the jaws open", False)
        self.caption("the other hand slides the slider open: the jaws open past the ball (display)", cam="top")
        if not self.fine("slide the jaws open", **{B_: seg}):
            return False
        r1 = self.read_caliper("jaws open")
        self.readings["jaw_opening_mm"] = r1
        from . import phase as _ph

        if r1 is not None:
            _ph.reading(self, "caliper jaws open", round(r1, 2), "mm")
        if not self.release_housing():
            return False
        return self.step("jaws open (display > 34 mm)", StepResult(r1 is not None and r1 > 34.0, f"display {r1} mm"))

    def housing_up(self, T, q_open: float, dz: float):
        """The slider hand's joints ``dz`` straight above its housing pinch (caliper frame ``T``, opening ``q_open``), or
        None."""
        B_ = self.ball_arm
        ck = self._ck(B_, avoid_balls=False, finger_q=0.027)
        ck.pop("other_spheres", None)
        pose = self.R_pose(T, q_open)
        q_p = self.planners[B_].ik(pose, self.q(B_), collision_kwargs={**ck, "ignore_env": True})
        return None if q_p is None else self.planners[B_].ik(pose.translated(dz=dz), q_p, collision_kwargs={**ck, "ignore_env": True})

    def pinch_housing(self, label: str) -> bool:
        """The ball arm pinches the slider housing across its 38 mm width (from above, fingertips 2 mm above the
        caliper's underside), where the caliper hand's FK and the display say the housing is."""
        B_ = self.ball_arm
        q_open = 1e-3 * (self.cal_reading()[0] or 0.0)
        T = self.T_cal()
        pose = self.R_pose(T, q_open)
        ck = self._ck(B_, avoid_balls=False, finger_q=0.027)
        ck.pop("other_spheres", None)
        q_p = self.planners[B_].ik(pose, self.q(B_), collision_kwargs={**ck, "ignore_env": True})
        if q_p is None:
            return self.step(f"plan: {label}", StepResult(False, f"IK: {self.planners[B_].last_status}"))
        q_up = self.planners[B_].ik(pose.translated(dz=0.05), q_p, collision_kwargs={**ck, "ignore_env": True})
        down = None if q_up is None else self.planners[B_].cartesian(q_up, pose, step=0.003, finger_q=0.027, ignore_env=True)
        if down is None:
            return self.step(f"plan: {label} (descent)", False)
        with self.other_at(self.cmd.get(self.cal_arm, self.q(self.cal_arm)), float(self.cc.get("beam_fq", 0.006))):
            ckB = self._ck(B_, avoid_balls=False, finger_q=0.027)
        t = self.plan_traj(B_, q_up, finger_q=0.027, ck=ckB, label=label)
        if t is None:
            return self.step(f"plan: {label} (to above the housing)", False)
        self.grip(B_, 0.027, max_time=0.8)
        if not self.go_traj(f"{label}: above the housing", **{B_: t}):
            return False
        if not self.fine(f"{label}: fingers down beside the housing", **{B_: np.asarray(down, float)}):
            return False
        # the soft position loop leaves the hand mm off its target (sag): close the loop on the measured joints, the
        # pads must meet the housing's two faces together (a stop > 1.2 mm wide = one finger alone: one_sided)
        self.cmd[B_] = self.correct(B_, np.asarray(down, float)[-1], rounds=2, label="slider hand on the housing")
        for k in range(2):
            # 2nd try (one finger met the housing first and the caliper hand held it): squeeze anyway, the caliper
            # yields sideways in its hand until the second pad is on
            g = self.grip(B_, 0.019 - 0.002, torque=GRIPPER.feedforward_torque, speed=GRIP_SPEED, max_time=2.0, expect=0.019 if k == 0 else None)
            self.note("housing_pinch", label=label, attempt=k, **{k_: g.info.get(k_) for k_ in ("phase", "contact_q", "one_sided", "missed", "effort", "position")})
            if not g.info.get("one_sided"):
                break
            self.grip(B_, 0.027, max_time=0.6)
        ok = abs(self.fq(B_) - 0.019) < 0.004 and not g.info.get("missed") and not g.info.get("one_sided")
        return self.step(label, StepResult(ok, f"fingers at {2e3 * self.fq(B_):.1f} mm (housing 38 mm)"))

    def release_housing(self) -> bool:
        B_ = self.ball_arm
        self.grip(B_, 0.027, max_time=0.8)
        self.ex.settle(0.2)
        # 8 cm: the caliper is lifted 4 cm off the ball next, between the open fingers' former place
        up = self.planners[B_].cartesian(self.q(B_), Pose.from_matrix(self.fk(B_)).translated(dz=0.08), step=0.003, finger_q=0.027, ignore_env=True)
        if up is None:
            return self.step("hand up off the housing", False)
        ok = self.fine("hand up off the housing", **{B_: np.asarray(up, float)})
        self.cmd.pop(B_, None)
        return ok

    def jaws_round_ball(self) -> bool:
        C_ = self.cal_arm
        q_m = self.caliper_to(self.T_measure(0.0), "caliper down round the ball")
        if q_m is False:
            return False
        path = self.line(C_, Pose.from_matrix(self.T_measure(0.0) @ self.TLc), ck=self.ck_cal2(q_open=1e-3 * (self.cal_reading()[0] or 0.0)), step=0.002)
        if path is None:
            return self.step("plan: caliper down round the ball", False)
        self.caption("lower the open jaws round the ball: jaw plane on its equator, fixed jaw beside it", cam="top")
        if not self.fine("caliper down round the ball", **{C_: path}):
            return False
        Tm = self.T_measure(0.0)
        self.cmd[C_] = self.correct(C_, path[-1], world_err=lambda q: Tm[:3, 3] - self.T_cal(q)[:3, 3], label="jaws on the ball's equator")
        T = self.T_cal()
        e = T[:3, :3].T @ (self.ball_B - (T @ np.array([self.gap + self.r, float(self.cc.get("ball_y", -0.030)), self.ZM, 1.0]))[:3])
        self.note("ball_in_jaws", err_mm=np.round(1e3 * e, 2).tolist())
        self.gt_cal("round the ball")
        g = self.gt_ball()
        if g is not None:
            self.note("_gt_ball_in_caliper", mm=np.round(1e3 * (T[:3, :3].T @ (g - T[:3, 3])), 1).tolist())
        ok = abs(e[2]) < 0.0015 and abs(e[1]) < 0.006 and -0.004 < e[0] < 0.004
        return self.step("jaws round the ball (hand FK)", StepResult(ok, f"ball off its spot in the caliper frame by {np.round(1e3 * e, 1).tolist()} mm"))

    def close_on_ball2(self) -> bool:
        B_ = self.ball_arm
        cc = self.cc
        if not self.pinch_housing("pinch the slider housing again"):
            return False
        g0 = self.gt_ball()
        X = self.T_cal()[:3, 0]
        r_prev = self.cal_reading()[0]
        nudges, still = [], 0
        nominal = 2e3 * self.r
        self.caption("thumb on the slider: close the jaws onto the ball, step by step, watching the display", cam="top")
        # the free travel in one slow stroke, to ~1 mm before the slider jaw meets the ball (it sits ``gap`` off the
        # fixed jaw); then steps
        far_to = nominal + 1e3 * self.gap + float(cc.get("far_stop_mm", 1.0))
        if r_prev is not None and r_prev > far_to + 0.5:
            M = self.fk(B_, self.cmd[B_])
            M[:3, 3] -= X * 1e-3 * (r_prev - far_to)
            seg = self.line(B_, Pose.from_matrix(M), ck=self._ck(B_, avoid_balls=False, finger_q=0.017), step=0.001)
            if seg is not None:
                self.fine("slider toward the ball", **{B_: seg})
                self.ex.settle(0.25)
                r_prev = self.cal_reading()[0]
                nudges.append(r_prev)
        for i in range(int(cc.get("nudge_max", 40))):
            stp = float(cc.get("nudge_far_m", 0.001)) if (r_prev is not None and r_prev > nominal + 2.0) else float(cc.get("nudge_m", 0.0003))
            M = self.fk(B_, self.cmd[B_])
            M[:3, 3] -= X * stp
            seg = self.line(B_, Pose.from_matrix(M), ck=self._ck(B_, avoid_balls=False, finger_q=0.017), step=0.0005)
            if seg is None:
                break
            self.fine(f"slider onto the ball {i + 1}", **{B_: seg})
            self.ex.settle(0.25)
            r_i, _ = self.cal_reading()
            nudges.append(r_i)
            if r_i is not None and r_prev is not None and (r_prev - r_i) < 0.3 * stp * 1e3 and r_i < nominal + 2.0:
                still += 1
                if still >= 2:
                    break
            else:
                still = 0
            r_prev = r_i
        self.note("nudges", readings=nudges)
        rd = self.read_caliper("measured", settle=0.5)
        g1 = self.gt_ball()
        if g0 is not None and g1 is not None:
            self.ball_travel_mm = round(1e3 * float(np.linalg.norm(g1 - g0)), 2)
            self.note("_gt_ball_travel_close", mm=self.ball_travel_mm)
        self.readings["reading_mm"] = rd
        if rd is not None and 20.0 < rd < 36.0:  # both jaws on it: the ball's centre is half the reading off the fixed jaw
            T = self.T_cal()
            b = T[:3, :3].T @ (self.ball_B - T[:3, 3])
            b[0] = 0.5e-3 * rd
            self.ball_B = T[:3, :3] @ b + T[:3, 3]
            self.note("ball_after_close", est=np.round(self.ball_B, 4).tolist())
        from . import phase as _ph

        if rd is not None:
            _ph.reading(self, "ball diameter (digital caliper)", round(rd, 2), "mm", jaws_open_mm=self.readings.get("jaw_opening_mm"), nudges=len(nudges))
        self.caption(f"caliper reads {rd if rd is not None else float('nan'):.2f} mm: the ball's diameter (both jaws on the ball)", cam="top")
        self.ex.settle(1.0)
        ok = rd is not None and 26.0 < rd < 30.0 and still >= 2
        self.meas_ok = ok
        self.step("diameter read (display steady, 26-30 mm)", StepResult(ok, f"display {rd} mm, steady {still >= 2}"))
        # open the jaws a little off the ball and let go of the housing
        M = self.fk(B_, self.cmd[B_])
        M[:3, 3] += X * float(cc.get("release_open_m", 0.004))
        seg = self.line(B_, Pose.from_matrix(M), ck=self._ck(B_, avoid_balls=False, finger_q=0.017), step=0.001)
        if seg is not None:
            self.fine("slider off the ball", **{B_: seg})
        self.read_caliper("off the ball")
        return self.release_housing() and ok

    def return_both2(self) -> bool:
        C_, B_ = self.cal_arm, self.ball_arm
        # the caliper straight up off the ball, then home; the ball arm takes the ball back to its dish meanwhile
        up = self.line(C_, Pose.from_matrix(self.T_measure(float(self.cc.get("hover_m", 0.04))) @ self.TLc), ck=self.ck_cal2(q_open=1e-3 * (self.cal_reading()[0] or 0.0)), step=0.002)
        if up is None or not self.fine("caliper up off the ball", **{C_: up}):
            return self.step("caliper up off the ball", False) if up is None else False
        qC = np.asarray(self.lift_c, float)[-1]
        r_now = self.cal_reading()[0] or 0.0
        with self.other_at(self.q(B_), self.fq(B_)):
            ckL = self.ck_cal2(q_open=1e-3 * r_now, other=True)
        t_L = self.plan_traj(C_, qC, finger_q=float(self.cc.get("beam_fq", 0.006)), ck=ckL, label="caliper back over the bench")
        if t_L is None:
            t_L = self.plan_traj(C_, qC, finger_q=float(self.cc.get("beam_fq", 0.006)), ck=self.ck_cal2(q_open=1e-3 * r_now), label="caliper back over the bench")
        if t_L is None:
            return self.step("plan: caliper back", False)
        t_L = self.slow_cal(t_L, "caliper back over its place")
        if not self.go_traj("caliper back over its place", **{C_: t_L}):
            return False
        down_C = np.asarray(self.lift_c, float)[::-1]
        g = self.plan_grasp(B_, types_ball(self.ball_B))
        if g is None:
            return self.step("plan: grasp the ball on the bench", False)
        tPre = self.traj_to(B_, g["q_pre"], finger_q=g["open_q"], other_q=down_C[-1], label="pre-grasp (bench)")
        self.caption("caliper back down on the bench / the other hand takes the ball", cam="top")
        if not self.go_traj("caliper down + ball pre-grasp", **{C_: self.slow_cal(self._exact_time(C_, down_C, slow=True), "caliper down"), B_: tPre}):
            return False
        upC = self.planners[C_].cartesian(self.q(C_), Pose.from_matrix(self.fk(C_)).translated(dz=0.06), step=0.004,
                                          **{**self._ck(C_, avoid_balls=False, finger_q=0.014), "ignore_env": "fingers"})
        if not self.go_traj("let go of the caliper + open the gripper", **{C_: Grip(float(self.cc.get("beam_open_q", 0.014)), max_time=0.8), B_: Grip(g["open_q"], max_time=0.8)}):
            return False
        if not self.descend_recentred(B_, g, types_ball(self.ball_B), other={C_: None if upC is None else self.path(upC, label="up")}, label="hand up / descend to the ball"):
            return False
        if not self.step("close on the ball (bench)", self.close_on_ball(B_)):
            return False
        lift = self.planners[B_].cartesian(self.q(B_), g["p_g"].translated(dz=0.08), step=0.004,
                                           **{**self._ck(B_, holding=True, avoid_balls=False), "ignore_env": "fingers"})
        if lift is None or not self.go("lift the ball", **{B_: self.stroke(B_, lift, payload=self.mass, label="lift")}):
            return self.step("plan: lift", False) if lift is None else False
        return self.ball_to_dish()

    def ball_to_dish(self) -> bool:
        B_ = self.ball_arm
        sc = self.observe_top()
        spot = min(sc.spots, key=lambda s_: float(np.linalg.norm(s_["xy"] - self.ball.center[:2]))) if sc.spots else {"xy": self.ball.center[:2].copy()}
        floor = sc.floor_z.get("place", self.stations["place"].surface_z + 0.002)
        hmap = sc.hmaps.get("place")
        pl = self.place_plan(B_, spot, floor, hmap, self.q(B_)) if hmap is not None else None
        if pl is None:
            return self.step("plan: release in the dish", False)
        yaw, q_rel, p_rel, pre, q_pre = pl
        t_pre = self.traj_to(B_, q_pre, holding=True, other=True, label="to the dish")
        self.caption("ball back to its dish", cam=f"wrist_{B_[0]}")
        if not self.go("carry to the dish", **{B_: t_pre}):
            return False
        ck_rel = {**self._ck(B_, holding=True), "ignore_env": "fingers"}
        ck_rel.pop("other_spheres", None)
        down = self.planners[B_].cartesian(self.q(B_), p_rel, step=0.004, **ck_rel)
        if down is None or not self.go("set the ball down in its dish", **{B_: self.stroke(B_, down, payload=self.mass, label="down into the dish", contact_tail=0.015)}):
            return self.step("plan: descend into the dish", False) if down is None else False
        self.grip(B_, self.r + 0.006, max_time=0.8)
        self.ex.settle(0.3)
        up = self.planners[B_].cartesian(self.q(B_), pre, step=0.004, **{**self._ck(B_, avoid_balls=False, finger_q=self.r + 0.006), "ignore_env": "fingers"})
        return up is not None and self.go("retreat", **{B_: self.path(up)})

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.cc = {**self.cfg["caliper"], **(self.cfg.get("caliper_thumb") or {})}
        self.cal_arm, self.ball_arm = self.cc.get("caliper_arm", "left"), self.cc.get("ball_arm", "right")
        self.gap = float(self.cc.get("ball_gap_m", 0.002))
        self.bench_z = None
        self.lift_path, self.lift_c, self.tilt = None, None, None
        self.meas_ok, self.met, self.cmd = False, False, {}
        self.ball_travel_mm = None
        try:
            self.cal_start = np.asarray(self.bench.world[self.cc["prop"]].pose.position, float) if self.bench.simulated else None
        except Exception:  # noqa: BLE001
            self.cal_start = None
        self.caption("measure the densetone: digital caliper (Uline H-7352, 0.01 mm)", cam="top")
        c = self.cal()
        self.note("caliper_display", label="start", **{k: c["state"].get(k) for k in ("power", "reading_mm", "zero_mm")})
        ok = False
        try:
            ok = self.pick_both2()
            ok = ok and self.ball_to_spot()
            ok = ok and self.open_jaws()
            ok = ok and self.jaws_round_ball()
            ok = ok and self.close_on_ball2()
            ok = self.return_both2() and ok
        except PlanFail as e:
            ok = False
            self.v["steps"]["plan"] = {"ok": False, "reason": str(e)}
            self.v["reason"] = self.v["reason"] or f"plan: {e}"
            self.note("plan_fail", reason=str(e))
        try:
            self.park_both()
        except PlanFail as e:
            self.note("park_fail", reason=str(e))
        r_end, _ = self.cal_reading()
        rd = self.readings.get("reading_mm")
        if ok:
            sc = self.observe_top()
            stn = self.stations["place"]
            back = [b for b in sc.balls if np.linalg.norm(b.center[:2] - stn.center[:2]) < stn.half_size - self.r]
            ok = self.step("ball back in the dish (pole camera)", bool(back))
        success = bool(ok and self.meas_ok)
        v.update(success=success, reading_mm=rd, jaw_opening_mm=self.readings.get("jaw_opening_mm"), caliper_display_end_mm=r_end,
                 method="thumb: one hand holds the beam, the other works the slider; ball on the bench")
        self.caption(f"done: ball diameter {rd:.2f} mm (digital caliper)" if success else
                     f"stopped: {v['reason']}" + (f" (caliper read {rd:.2f} mm)" if rd is not None else ""))
        return v

    def score(self) -> dict:
        out = super().score()
        out["ball_travel_during_close_mm"] = self.ball_travel_mm
        out["method"] = "thumb"
        return out


def types_ball(c):
    """A ball 'detection' at ``c`` (for plan_grasp / descend_recentred)."""
    import types as _t

    return _t.SimpleNamespace(center=np.asarray(c, float), rms=0.0, inliers=0)


# ---------------------------------------------------------------------------------------------- entry point
PHASES = {"P2": ("P2_weigh", "robots/stages/lab_balance_weigh.usda", "Weigh"),
          "P3": ("P3_caliper", "robots/stages/lab_balance_caliper.usda", "Caliper"),
          "P7": ("P7_reweigh", "robots/stages/lab_balance_reweigh.usda", "Reweigh")}
TITLES = {"P2": "OpenYAM, fully autonomous: weighing a Denstone 57 ball (Sartorius Entris II)",
          "P3": "OpenYAM, fully autonomous: measuring the ball's diameter with a digital caliper",
          "P7": "OpenYAM, fully autonomous: re-weighing the fired ball + a wrist-camera crack check"}


def setup(bench, task, rng, a) -> dict:
    """Scenario setup (before the run): the ball lies in its dish where it was carried over: seed-dependent spot in
    the dish (+-15 mm) - the robot finds it with its cameras. Arms at the scenario's start pose (LAB_START_Q)."""
    from .run_transfer import place_prop

    bench.sim.step(4)
    info = {"stage": task.cfg["stage"], "seed": a.seed}
    if bench.simulated and int(a.seed) != 0:
        name = task.cfg["densetone"]["prop"]
        p0 = np.asarray(bench.world[name].pose.position, float)
        d = rng.uniform(-0.015, 0.015, 2)
        p = p0 + np.array([d[0], d[1], 0.0])
        place_prop(bench, name, [*p, 0.0, 0.0, 0.0, 1.0])
        bench.sim.step(60)
        info["ball_offset_mm"] = np.round(1e3 * d, 1).tolist()
    if bench.simulated:
        info["ball_lab_start"] = np.round(task.lab_pose_ball(), 4).tolist()
    return info


def main(argv=None) -> int:
    from . import phase

    argv = list(sys.argv[1:] if argv is None else argv)
    which = argv.pop(0) if argv and argv[0] in PHASES else "P2"
    name, stage, cls_name = PHASES[which]
    ap = phase.parser(TITLES[which], config="robots/config/lab_balance.yaml", phase=name, station="balance")
    ap.set_defaults(target="ws://127.0.0.1:8771", inset_cam="wrist_r", title=TITLES[which])
    ap.add_argument("--stage", default=stage)
    a = ap.parse_args(argv)
    cls = globals()[cls_name]
    if which == "P3" and __import__("os").environ.get("LAB_P3_METHOD", "thumb") == "thumb":
        cls = CaliperThumb  # the slider worked by the other hand (guide friction: gravity no longer slides the beam)

    def make(bench, cfg):
        cfg["stage"] = a.stage
        return cls(bench, cfg, stage_path=phase.REPO / a.stage)

    return phase.run_phase(make, a, setup=setup)


if __name__ == "__main__":
    sys.exit(main())
