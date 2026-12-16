"""Station 'carton' (materials-testing loop P1), fully autonomous: take a Denstone 57 ball out of the open carton,
inspect it on the other arm's wrist camera, put it in the sample dish on table_centre.

The technician's steps 1-2 (lab procedure): take a ball from the carton, look it over (size, flat spots,
chips), put it in a dish. The cell stands east of the carton facing west (robots/tools/scenarios/carton.py,
robots/tools/carton_cell_check.py). The LEFT arm is the hand (carton -> inspection -> dish), the RIGHT arm is the
eye (its wrist camera looks at the dish and holds still in front of the ball for the inspection). Both arms move at
the same time wherever a technician would use both hands (Transfer.parallel).

Pipeline (zero human input; simulator ground truth only scores, LAB_DEBUG_GT=1 notes `_gt_*`):

1. Look (both arms at once): the left wrist camera straight down into the carton (ball layer), the right one down
   at the dish's taught spot on the table.
2. Ball layer from RGB-D (left wrist): known-radius sphere fits on every local maximum of the layer's height map,
   the 31.5 mm lattice fitted through them, the carton rim (wall tops) -> inner wall faces. The dish from RGB-D
   (right wrist): table plane, dish floor, free spot (Transfer's station perception).
3. Grasp selection: the Anvil fingers are 12 mm blades at the tips (hand x 12-24 mm, the leading edge slanting back
   toward the palm); between balls 3.5 mm apart they fit only into the DIAGONAL gaps. The ball sits at pad_x
   (17.5 mm: the blade tips' middle, so each blade is centred in its gap) with the fingertips 2 mm above its equator
   (pad contact ~8 deg up, ~1.75 mm from the neighbours). Every perceived ball x wrist yaw is scored by the clearance of the real
   finger collision hulls (URDF meshes, open for the descent and closed on the ball) to every perceived neighbour
   ball, the carton walls and the perceived surfaces in the gaps; then collision-free IK for the grasp and a
   straight descent from above the rim. The seed picks among the best few balls (scenario randomization).
4. Descend: proprioceptive sag servo at a hover 25 mm up, then the wrist camera re-centres the hand on the ball
   (Transfer._recentre, ball in the hand frame), straight down into the gaps. Pick with the Anvil gripper law (streamed
   gentle close, target grip_inside inside the ball; squeeze force logged against Anvil's rating), lift straight
   up out of the carton; meanwhile the right arm brings its wrist camera to the inspection spot. The wrist camera
   of the left arm confirms the ball is between the pads (Transfer.holding).
5. Inspect: the left arm holds the ball in front of the right wrist camera and turns it with the wrist roll (joint 6)
   in 60 deg steps; each RGB-D frame's ball points go into the hand frame and ONE free-radius sphere is fitted to
   all of them: diameter estimate, fit residual, coverage, inward deviations (flat spots / chips).
6. Place: the left arm carries the ball to the dish (the right arm moves to look at the dish at the same time),
   releases it just above the floor (Transfer.place_plan / release_tcp_z), retreats.
7. Verify from perception (left wrist camera above the dish, the right arm parks): a new ball-sized bump on the dish
   floor since the first look (height-map change detection; the table round the dish is cluttered, so sphere fits
   alone gave false hits and a false miss), the sphere fit reported alongside.

    python -m lab_autonomy.carton --target ws://127.0.0.1:8770 --config robots/config/lab_carton.yaml --out demo/runs/carton --seed 0
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from openyam_bench.geometry import Pose
from scipy import ndimage
from scipy.spatial import cKDTree

from . import perception as P
from .capacity import CAPS, GRIPPER, check_trajectory, grip_check
from .executor import Executor, StepResult
from .transfer import (GRIP_PRELOAD, GRIP_SPEED, PAD_X, TCP_IN_HAND, TIP_BELOW_TCP, JointGoal, JointPath, LineTo, Scene, Transfer,
                       _pose, _rot_down, smooth_path_time)

log = logging.getLogger("lab_autonomy.carton")
REPO = Path(__file__).resolve().parents[2]
_DEBUG = bool(int(__import__("os").environ.get("LAB_DEBUG_GT", "0")))


# ---------------------------------------------------------------------------------------------- geometry helpers
def fit_sphere_known_r(pts: np.ndarray, c0, r: float, iters: int = 15) -> tuple[np.ndarray, float]:
    """Gauss-Newton centre of a sphere of known radius through ``pts`` (start ``c0``). Returns (centre, rms)."""
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        v = pts - c
        d = np.linalg.norm(v, axis=1)
        J = -v / np.maximum(d, 1e-9)[:, None]
        step = np.linalg.lstsq(J, -(d - r), rcond=None)[0]
        c += step
        if np.linalg.norm(step) < 1e-7:
            break
    res = np.linalg.norm(pts - c, axis=1) - r
    return c, float(np.sqrt(np.mean(res ** 2)))


def fit_sphere_free(pts: np.ndarray, iters: int = 20, trim: float = 3.0) -> tuple[np.ndarray, float, np.ndarray]:
    """Free-radius sphere fit: algebraic (linear least squares) start, then Gauss-Newton with a trimmed refit (points
    beyond ``trim`` x the robust residual scale are dropped once). Returns (centre, radius, residuals of all pts)."""
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = np.sum(pts ** 2, axis=1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c = sol[:3]
    R = float(np.sqrt(max(sol[3] + c @ c, 1e-12)))
    keep = np.ones(len(pts), bool)
    for k in range(2):
        Q = pts[keep]
        for _ in range(iters):
            v = Q - c
            d = np.linalg.norm(v, axis=1)
            J = np.c_[-v / np.maximum(d, 1e-9)[:, None], -np.ones(len(Q))]
            step = np.linalg.lstsq(J, -(d - R), rcond=None)[0]
            c, R = c + step[:3], R + step[3]
            if np.linalg.norm(step) < 1e-8:
                break
        res = np.linalg.norm(pts - c, axis=1) - R
        if k == 0:
            s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-5
            keep = np.abs(res) < trim * s + 2e-4
    return c, float(R), np.linalg.norm(pts - c, axis=1) - R


def _T_up(M: np.ndarray, dz: float) -> np.ndarray:
    M = np.array(M, float)
    M[2, 3] += dz
    return M


def wrap_near(q, ref, lim: float = 2 * math.pi - 0.35) -> np.ndarray:
    """Per joint, the equivalent angle (q + 2 pi k) nearest ``ref`` with |angle| <= lim."""
    q = np.asarray(q, float).copy()
    for i in range(len(q)):
        c = [q[i] + 2 * math.pi * k for k in range(-3, 4)]
        c = [x for x in c if abs(x) <= lim] or [math.remainder(q[i], 2 * math.pi)]
        q[i] = min(c, key=lambda x: abs(x - ref[i]))
    return q


def _T_shift(M: np.ndarray, d) -> np.ndarray:
    M = np.array(M, float)
    M[:3, 3] += np.asarray(d, float)
    return M


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fibonacci_dirs(n: int = 400) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = math.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


class CartonPick(Transfer):
    """Pick a ball from the open carton, inspect it, place it in the dish (see the module docstring)."""

    HAND, EYE = "left", "right"

    def __init__(self, bench, cfg: dict, *, stage_path, seed: int = 0):
        self.cc = cfg["carton"]
        super().__init__(bench, cfg, stage_path=stage_path, env_exclude=(self.cc["balls_prefix"],))
        self._retry_camera_reads(bench)
        # fingertips tip_above_centre above the ball's equator, so the ball centre is TIP_BELOW_TCP + h_tip below the
        # TCP (Transfer._ball_below_tcp = TIP_BELOW_TCP + tip_clear - r, i.e. tip_clear = r + h_tip)
        self.h_tip = float(self.cc["tip_above_centre"])
        self.tip_clear = self.r + self.h_tip
        # where the ball sits along the hand x in the grasp (Transfer.PAD_X = 15 mm; the blade tips span hand x 12-24 mm,
        # their leading edge slants back toward the palm: a ball centred nearer the tip middle is not pushed out along -x)
        self.pad_x = float(self.cc.get("pad_x", PAD_X))
        self.HAND = cfg.get("hand_arm", "left")
        self.EYE = "right" if self.HAND == "left" else "left"
        self.seed = int(seed)
        self._fingers: dict = {}
        # contact planners for the descent into / lift out of the carton: like Transfer's "fingers" contact phase, but
        # the gripper housing is left out of the lab-map term too (its sphere cover is ~2 cm fatter than its mesh); the
        # housing MESH is checked against the perceived inner wall faces instead (finger_clearance)
        from .collision import CollisionChecker
        from .planner import ArmPlanner

        self.contact_planners = {}
        for side in ("left", "right"):
            m = self.models[side]
            ck = CollisionChecker(m, self.env, margin=0.008)
            ck._env_idx_contact = ck._env_idx_contact[m.sphere_link[ck._env_idx_contact] != m.link_index["hand"]]
            a = self.desc.arms[side]
            self.contact_planners[side] = ArmPlanner(ck, a.chain(), a.base)
        self.layer: dict | None = None
        self.layer_cam = None
        self.dish_scene = None
        self.inspection: dict | None = None
        self.picked: dict | None = None
        self.steps: dict = {}

    @staticmethod
    def _retry_camera_reads(bench) -> None:
        """Every camera.read of this connection (the wrist reads AND the recorder's hero/robot-cam frames) retried up to
        3x on Isaac's transient empty-render error under GPU load ('too many indices for array: array is
        0-dimensional': an empty RGB annotator buffer; the server renders again on the retry, the sim stays paused)."""
        try:
            t = bench.aio._t
        except AttributeError:
            return
        if getattr(t, "_carton_retry", False):
            return
        orig = t.request

        async def request(op, _timeout=None, **args):
            import asyncio

            for k in range(4):
                try:
                    return await orig(op, _timeout, **args)
                except Exception as e:  # noqa: BLE001
                    if op != "camera.read" or k == 3 or type(e).__name__ != "RemoteError" or "0-dimensional" not in str(e):
                        raise
                    log.warning("camera.read %s: transient render error, retry %d", args.get("name"), k + 1)
                    await asyncio.sleep(0.05)

        t.request, t._carton_retry = request, True

    def read_fresh(self, cam: str):
        """Transfer.read_fresh, retried on a transient server render failure (Isaac 6.2 under GPU load: an empty RGB
        annotator buffer, 'too many indices for array: array is 0-dimensional'); one frame of sim time per retry."""
        for attempt in range(4):
            try:
                return super().read_fresh(cam)
            except Exception as e:  # noqa: BLE001
                if attempt == 3 or type(e).__name__ != "RemoteError":
                    raise
                self.note("camera_retry", cam=cam, attempt=attempt + 1, error=repr(e)[:160])
                if self.ex is not None:
                    self.ex.settle(0.0)

    # ------------------------------------------------------------------ frames
    def to_bench(self, xyz) -> np.ndarray:
        return (self.world_T_stage @ np.array([*xyz, 1.0]))[:3]

    def to_lab(self, p) -> np.ndarray:
        p = np.atleast_2d(p)
        return p @ self.stage_T_world[:3, :3].T + self.stage_T_world[:3, 3]

    def lab_yaw_to_bench(self, a: float) -> float:
        R = self.world_T_stage[:3, :3]
        return a + math.atan2(R[1, 0], R[0, 0])

    # ------------------------------------------------------------------ collision context
    def _ck(self, side: str, *, holding: bool = False, avoid_balls: bool = True, finger_q: float | None = None) -> dict:
        """Transfer's context + the perceived ball layer (out of the static lab map) as dynamic spheres."""
        kw = super()._ck(side, holding=holding, avoid_balls=avoid_balls, finger_q=finger_q)
        if avoid_balls and self.layer is not None and len(self.layer["centres_b"]):
            C = np.r_[self.layer["centres_b"], self.layer.get("filled_b", np.zeros((0, 3)))]
            Rr = np.full(len(C), self.r + 0.002)
            if "dynamic" in kw:
                kw["dynamic"] = (np.r_[kw["dynamic"][0], C], np.r_[kw["dynamic"][1], Rr])
            else:
                kw["dynamic"] = (C, Rr)
        return kw

    # ------------------------------------------------------------------ fingers
    def finger_points(self, q: float, coarse: bool = False) -> np.ndarray:
        if coarse:
            key = ("coarse", round(float(q), 4))
            if key not in self._fingers:
                P = self.finger_points(q)
                _, first = np.unique(np.floor(P / 0.0025).astype(int), axis=0, return_index=True)
                self._fingers[key] = P[first]
            return self._fingers[key]
        return self._finger_points(q)

    def _finger_points(self, q: float) -> np.ndarray:
        """The two fingers' collision-hull surfaces (URDF meshes, both fingers at opening ``q`` per finger) in the
        hand_tcp frame (+Z toward the tips), lowest 40 mm, on a 1.5 mm grid."""
        key = round(float(q), 4)
        if key not in self._fingers:
            from .robot_model import sample_triangles

            m = self.models["left"]
            Tl = m.link_transforms(np.zeros(6), key)
            inv = np.linalg.inv(Tl[m.tcp_index])
            Ps = []
            for n in ("left_finger", "right_finger"):
                for V, F in m.collision_meshes(n):
                    Vt = (V @ Tl[m.link_index[n], :3, :3].T + Tl[m.link_index[n], :3, 3]) @ inv[:3, :3].T + inv[:3, 3]
                    Ps.append(np.concatenate(list(sample_triangles(Vt[F], 0.001))))
            Pf = np.concatenate(Ps)
            Pf = Pf[Pf[:, 2] > Pf[:, 2].max() - 0.04]
            _, first = np.unique(np.floor(Pf / 0.0012).astype(int), axis=0, return_index=True)
            self._fingers[key] = Pf[first]  # one real surface sample per 1.2 mm cell
        return self._fingers[key]

    def tip_depth(self) -> float:
        """Fingertip distance below the TCP from the hulls (TIP_BELOW_TCP is the spec value)."""
        return float(self.finger_points(0.014)[:, 2].max())

    # ------------------------------------------------------------------ perception: the ball layer
    def perceive_layer(self, frames) -> dict | None:
        """Ball layer, lattice and carton rim from wrist/pole RGB-D frames (lab frame analysis; the carton is placed
        square to the lab, its pose comes out of the lattice and the rim)."""
        pts = np.concatenate([P.deproject(fr, max_depth=1.2)[0] for fr in frames])
        L = self.to_lab(pts)
        cx, cy = self.cc["center"]
        ix, iy = 0.5 * self.cc["inner"][0], 0.5 * self.cc["inner"][1]
        zl, wt = float(self.cc["layer_z"]), float(self.cc["wall_top_z"])
        roi = (np.abs(L[:, 0] - cx) < ix + 0.07) & (np.abs(L[:, 1] - cy) < iy + 0.07)
        L = L[roi]
        # rim: wall-top points (within 2.5 cm below the taught wall top) near each wall line
        rim = {}
        top = L[(L[:, 2] > wt - 0.025) & (L[:, 2] < wt + 0.012)]
        for key, ax, sgn, half, other in (("xp", 0, 1, ix, iy), ("xn", 0, -1, ix, iy), ("yp", 1, 1, iy, ix), ("yn", 1, -1, iy, ix)):
            c_ax, c_o = (cx, cy) if ax == 0 else (cy, cx)
            m = (np.abs(top[:, ax] - (c_ax + sgn * (half + 0.0035))) < 0.03) & (np.abs(top[:, 1 - ax] - c_o) < other - 0.03)
            if m.sum() > 40:
                rim[key] = float(np.median(top[m, ax])) - sgn * 0.0035  # inner face: half the 7 mm board inside
        # balls: local maxima of the band around the layer
        band = L[(L[:, 2] > zl - 0.02) & (L[:, 2] < zl + self.r + 0.006) & (np.abs(L[:, 0] - cx) < ix - 0.002) & (np.abs(L[:, 1] - cy) < iy - 0.002)]
        if len(band) < 200:
            self.note("perceive_layer", ok=False, points=int(len(band)))
            return None
        hm = P.height_map(band, (cx, cy), max(ix, iy) + 0.005, res=0.001)
        z = np.where(np.isfinite(hm.z), hm.z, -np.inf)
        peak = (z == ndimage.maximum_filter(z, size=19, mode="constant", cval=-np.inf)) & (z > zl + self.r - 0.008)
        tree = cKDTree(band[:, :2])
        cents, rmss = [], []
        for i, j in zip(*np.nonzero(peak)):
            pxy = hm.xy(i, j)
            if any(np.hypot(*(pxy - c[:2])) < 0.015 for c in cents):
                continue
            idx = tree.query_ball_point(pxy, 0.0135)
            Q = band[idx]
            Q = Q[Q[:, 2] > z[i, j] - 0.011]
            if len(Q) < 40:
                continue
            c, rms = fit_sphere_known_r(Q, [pxy[0], pxy[1], z[i, j] - self.r], self.r)
            if rms > 0.0012 or np.hypot(*(c[:2] - pxy)) > 0.006:
                continue
            cents.append(c)
            rmss.append(rms)
        if len(cents) < 4:
            self.note("perceive_layer", ok=False, balls=len(cents))
            return None
        C = np.array(cents)
        # lattice: yaw from nearest-neighbour vectors (mod 90 deg), origin + indices
        p = float(self.cc["pitch"])
        d, k = cKDTree(C[:, :2]).query(C[:, :2], k=2)
        v = C[k[:, 1], :2] - C[:, :2]
        ok = (d[:, 1] > 0.8 * p) & (d[:, 1] < 1.2 * p)
        ang = np.arctan2(v[ok, 1], v[ok, 0])
        yaw = float(np.angle(np.mean(np.exp(4j * ang))) / 4) if ok.any() else 0.0
        Rl = _rz(-yaw)[:2, :2]
        U = C[:, :2] @ Rl.T
        ij = np.round((U - U[0]) / p).astype(int)
        ij -= ij.min(axis=0)
        o = np.mean(U - ij * p, axis=0)
        lat_res = np.linalg.norm(U - o - ij * p, axis=1)
        n_ij = ij.max(axis=0) + 1
        # walls: perceived rim, else from the lattice extents (nominal 44.8 / 47 mm from the outer ball centres)
        ext_lo = (o + ij.min(axis=0) * p) @ Rl  # back to lab (rotation inverse = transpose; Rl is R(-yaw))
        ext_hi = (o + ij.max(axis=0) * p) @ Rl
        walls = {"xn": rim.get("xn", ext_lo[0] - 0.0448), "xp": rim.get("xp", ext_hi[0] + 0.0448),
                 "yn": rim.get("yn", ext_lo[1] - 0.047), "yp": rim.get("yp", ext_hi[1] + 0.047)}
        # surfaces in the gaps (not under a perceived ball's disc): margins along the walls, the clump layer
        hz = hm.z.copy()
        X, Y = np.meshgrid(hm.origin[0] + np.arange(hz.shape[0]) * hm.res, hm.origin[1] + np.arange(hz.shape[1]) * hm.res, indexing="ij")
        dmin = cKDTree(C[:, :2]).query(np.c_[X.ravel(), Y.ravel()])[0].reshape(hz.shape)
        hz[dmin < self.r + 0.0008] = np.nan
        gaps = P.HeightMap(hz, hm.origin, hm.res)
        # lattice sites without a fitted ball (occluded / too oblique): assumed occupied, at the lattice position
        have = {tuple(x) for x in ij.tolist()}
        zl_m = float(np.median(C[:, 2]))
        fill = [np.r_[(o + np.array([i_, j_]) * p) @ Rl, zl_m] for i_ in range(n_ij[0]) for j_ in range(n_ij[1]) if (i_, j_) not in have]
        filled_b = np.array([self.to_bench(c) for c in fill]) if fill else np.zeros((0, 3))
        out = {"centres_lab": C, "centres_b": np.array([self.to_bench(c) for c in C]), "filled_b": filled_b, "rms": np.array(rmss), "ij": ij, "n_ij": n_ij.tolist(),
               "yaw": yaw, "lattice_res": float(lat_res.max()), "walls": walls, "rim_seen": sorted(rim), "gaps": gaps,
               "layer_z": float(np.median(C[:, 2]))}
        self.note("perceive_layer", ok=True, balls=len(C), unseen_sites=len(fill), grid=out["n_ij"], yaw_deg=round(math.degrees(yaw), 2), layer_z=round(out["layer_z"], 4),
                  fit_rms_mm=round(1e3 * float(np.median(rmss)), 2), lattice_res_mm=round(1e3 * out["lattice_res"], 2),
                  rim_seen=out["rim_seen"], walls={k_: round(v_, 4) for k_, v_ in walls.items()})
        return out

    # ------------------------------------------------------------------ grasp selection
    def grasp_pose(self, c_b, yaw: float, tilt: float = 0.0) -> Pose:
        """Grasp of the ball centred at ``c_b`` (bench): pads around it, fingertips h_tip above its equator; the hand
        top-down at wrist ``yaw``, then tilted by ``tilt`` about its closing axis through the ball centre (the pads
        stay on the ball's sides, the 116 mm gripper housing leans away from a near carton wall)."""
        R = _rot_down(yaw)
        p = np.array([c_b[0], c_b[1], c_b[2] + self._ball_below_tcp()]) - R[:, 0] * self.pad_x
        if tilt:
            y = R[:, 1]
            K = np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]])
            Rt = np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K
            R, p = Rt @ R, Rt @ (p - c_b) + c_b
        return _pose(R, p)

    def rho(self) -> float:
        return math.sqrt(self.r ** 2 - self.h_tip ** 2)

    def open_q(self) -> float:
        return self.rho() + float(self.cc.get("open_extra", 0.002))

    def hand_points(self) -> np.ndarray:
        """The gripper housing's collision mesh surface (URDF 'hand' link) in the hand_tcp frame."""
        if "hand" not in self._fingers:
            from .robot_model import sample_triangles

            m = self.models["left"]
            Tl = m.link_transforms(np.zeros(6), 0.02)
            inv = np.linalg.inv(Tl[m.tcp_index])
            Th = Tl[m.link_index["hand"]]
            Ps = []
            for V, F in m.collision_meshes("hand"):
                Vt = (V @ Th[:3, :3].T + Th[:3, 3]) @ inv[:3, :3].T + inv[:3, 3]
                Ps.append(np.concatenate(list(sample_triangles(Vt[F], 0.003))))
            self._fingers["hand"] = np.concatenate(Ps)
        return self._fingers["hand"]

    def _walls_d(self, Lw: np.ndarray, layer: dict) -> np.ndarray:
        wl = layer["walls"]
        return np.minimum.reduce([Lw[:, 0] - wl["xn"], wl["xp"] - Lw[:, 0], Lw[:, 1] - wl["yn"], wl["yp"] - Lw[:, 1]])

    def finger_clearance(self, k: int, yaw: float, tilt: float = 0.0, layer: dict | None = None, coarse: bool = False) -> tuple[float, float]:
        """(finger clearance, housing clearance) in m (< 0 = overlap). Fingers: both hulls, open for the descent (at
        the bottom and 1 / 2 cm above it) and closed on the ball, against every other perceived ball, the inner wall
        faces and the perceived surfaces in the gaps. Housing: its mesh below the rim against the inner wall faces."""
        layer = layer or self.layer
        C = layer["centres_b"]
        tgt = C[k]
        tree = cKDTree(np.r_[np.delete(C, k, axis=0), layer.get("filled_b", np.zeros((0, 3)))])
        g = self.grasp_pose(tgt, yaw, tilt).matrix
        worst = np.inf
        gz = layer.get("gaps")
        for q, dz in ((self.open_q(), 0.0), (self.open_q(), 0.01), (self.open_q(), 0.02), (self.rho() - float(self.cc.get("close_stop", 0.0007)), 0.0)):
            W = self.finger_points(q, coarse) @ g[:3, :3].T + g[:3, 3] + [0, 0, dz]
            W = W[W[:, 2] < tgt[2] + 0.05]
            Lw = self.to_lab(W)
            worst = min(worst, float((tree.query(W)[0] - self.r).min()), float(self._walls_d(Lw, layer).min()))
            if gz is not None:
                ii = np.round((Lw[:, :2] - gz.origin) / gz.res).astype(int)
                okk = (ii[:, 0] >= 0) & (ii[:, 1] >= 0) & (ii[:, 0] < gz.z.shape[0]) & (ii[:, 1] < gz.z.shape[1])
                hz = np.full(len(Lw), -np.inf)
                hz[okk] = np.nan_to_num(gz.z[ii[okk, 0], ii[okk, 1]], nan=-np.inf)
                worst = min(worst, float((Lw[:, 2] - hz).min()))
        H = self.to_lab(self.hand_points() @ g[:3, :3].T + g[:3, 3])
        H = H[H[:, 2] < float(self.cc["wall_top_z"]) + 0.01]
        hw = float(self._walls_d(H, layer).min()) if len(H) else 1.0
        return worst, hw

    def grasp_candidates(self, layer: dict, max_balls: int = 12) -> list[list[dict]]:
        """Every perceived ball x wrist yaw (the 4 diagonal gaps +-15 deg) x tilt, ranked by finger clearance; a
        candidate needs the fingers >= finger_clear and the housing >= housing_clear from everything. Returns per
        ball (best first) its feasible options."""
        ij = layer["ij"]
        yaw0 = self.lab_yaw_to_bench(layer["yaw"])
        fmin, hmin = float(self.cc["finger_clear"]), float(self.cc.get("housing_clear", 0.008))
        best = {}
        # nearest balls to the hand arm's base first (they are the reachable ones); stop once max_balls qualify
        base = np.asarray(self.desc.arms[self.HAND].base_pose[:2], float)
        order = np.argsort(np.linalg.norm(layer["centres_b"][:, :2] - base, axis=1))
        for k in order:
            if len(best) >= max_balls:
                break
            for dg in (45, 135, 225, 315):
                for dy in (0, -15, 15):
                    for td in self.cc.get("tilts_deg", [15, 0, -15]):
                        y, t = float(yaw0 + math.radians(dg + dy)), math.radians(td)
                        f, hw = self.finger_clearance(k, y, t, layer, coarse=True)
                        if f < fmin - 0.0012 or hw < hmin - 0.003:
                            continue
                        f, hw = self.finger_clearance(k, y, t, layer)
                        if f >= fmin and hw >= hmin:
                            best.setdefault(k, []).append({"k": k, "yaw": y, "tilt": t, "clear": f, "housing": hw, "ij": ij[k].tolist()})
        out = sorted(best.values(), key=lambda v: -max(o["clear"] for o in v))
        for v in out:
            v.sort(key=lambda o: -o["clear"])
        return out[:max_balls]

    def pre_grasp_dz(self, c_b) -> float:
        """How far above the grasp the straight descent starts: fingertips 4 cm above the carton rim."""
        wt_b = self.to_bench((0.0, 0.0, float(self.cc["wall_top_z"])))[2]
        return float(wt_b + 0.04 - (c_b[2] + self.h_tip))

    def other_at(self, side: str, q_other) -> tuple:
        """The other arm's spheres at configuration ``q_other`` (where it will be, not where it is)."""
        o = "right" if side == "left" else "left"
        c, r, _ = self.models[o].spheres_world(np.asarray(q_other, float), float(getattr(self.bench.refresh(), o).gripper.position))
        return (c, r)

    def plan_grasp(self, side: str, opts: list[dict], q0, q_other=None) -> dict | None:
        """First option of a ball whose grasp, straight vertical descent from above the rim and pre-grasp are
        collision-free (descent: contact planner, fingers + housing cleared from perception). ``q_other``: where the
        other arm will stand meanwhile (default: where it is)."""
        pl, cpl = self.planners[side], self.contact_planners[side]
        oq = self.open_q()
        oth = {} if q_other is None else {"other_spheres": self.other_at(side, q_other)}
        for o in opts:
            c = self.layer["centres_b"][o["k"]]
            g = self.grasp_pose(c, o["yaw"], o.get("tilt", 0.0))
            ck_g = {**self._ck(side, avoid_balls=False, finger_q=oq), "ignore_env": "fingers", **oth}
            q_g = cpl.ik(g, q0, collision_kwargs=ck_g)
            if q_g is None:
                o["why"] = "grasp IK"
                continue
            pre = Pose.from_matrix(_T_up(g.matrix, self.pre_grasp_dz(c)))
            q_pre = pl.ik(pre, q_g, collision_kwargs={**self._ck(side, finger_q=oq), **oth})
            if q_pre is None:
                o["why"] = "pre-grasp IK"
                continue
            path = cpl.cartesian(q_pre, g, step=0.004, **ck_g)
            if path is None:
                o["why"] = f"descent: {cpl.last_status}"
                continue
            return {**o, "pose": g, "pre": pre, "q_g": q_g, "q_pre": q_pre, "centre_b": c}
        return None

    def grip(self, side: str, position: float, label: str, **kw) -> StepResult:
        """Executor.gripper + a note with its duration (the film plays every motion at 1x)."""
        g = self.ex.gripper(side, position, **kw)
        self.note("gripper", side=side, label=label, target=round(float(position), 4), finger=round(float(g.info.get("position", 0.0)), 4),
                  duration=round(g.t_end - g.t_start, 2))
        return g

    def recentre(self, side: str, p_target: Pose, ball, *, label: str, max_shift: float = 0.004, in_hand: bool = True) -> Pose:
        """Wrist-camera re-centre (Transfer._recentre's measurement, carton's own aim): fit the ball (known radius) on
        the hand camera's depth around where the eye camera saw it (FK extrinsics) and return ``p_target`` shifted
        (world xy). ``in_hand`` (at grasp height): by the ball's offset from (pad_x, 0) in the hand_tcp frame of the
        measured joints, so the hand's own residual offset is corrected too (the command keeps its sag aim). Else (at
        the hover, which is then re-servoed on FK): by where the ball IS minus where the eye camera put it, world xy -
        in the hand frame the hover's expected ball is not at pad_x for a tilted grasp (25 mm up along world z is
        6.5 mm along a 15-deg tilted hand x). Shifts beyond ``max_shift`` are dropped (a wrong fit)."""
        self.ex.settle(0.1)
        fr = self.read_fresh(f"wrist_{side[0]}")
        T = self.models[side].tcp_pose(self.q(side)).matrix
        pts, _ = P.deproject(fr, max_depth=0.45)
        c0 = np.asarray(ball.center, float)
        crop = pts[np.linalg.norm(pts - c0, axis=1) < 0.026]
        dets = P.detect_spheres(crop, self.r, support=None, min_inliers=60, max_spheres=2, rng=np.random.default_rng(0)) if len(crop) >= 150 else []
        dets = [d for d in dets if np.linalg.norm(d.center[:2] - c0[:2]) < 0.02]  # the neighbours sit 31.5 mm away
        if not dets:
            self.note("recentre", side=side, label=label, seen=False, points=int(len(crop)))
            return p_target
        c = min(dets, key=lambda d: np.linalg.norm(d.center[:2] - c0[:2])).center
        loc = (c - T[:3, 3]) @ T[:3, :3]
        d = T[:3, :3] @ np.array([loc[0] - self.pad_x, loc[1], 0.0]) if in_hand else c - c0
        d[2] = 0.0
        n = float(np.linalg.norm(d))
        self.note("recentre", side=side, label=label, seen=True, ball_in_hand_mm=np.round(1e3 * loc, 1).tolist(), shift_mm=np.round(1e3 * d, 1).tolist(),
                  accepted=n <= max_shift)
        if n > max_shift:
            return p_target
        return p_target.translated(dx=float(d[0]), dy=float(d[1]))

    def line_terms(self, side: str, target: Pose, ck: dict) -> dict:
        """Diagnostics: the straight line from where the arm is to ``target`` (self-collision checked only) and the
        minimum surface distance per collision term along it (mm), against ``ck``."""
        pl = self.planners[side]
        status = pl.last_status
        raw = pl.cartesian(self.q(side), target, step=0.004, ignore_env=True)
        if raw is None:
            return {"status": status, "raw": pl.last_status}
        return {"status": status, "min_terms_mm": {k: round(1e3 * float(v.min()), 1) for k, v in pl.checker.terms_batch(np.array(raw), **ck).items()},
                "start_terms_mm": {k: round(1e3 * float(v[0]), 1) for k, v in pl.checker.terms_batch(np.array(raw[:1]), **ck).items()}}

    def tcp_err(self, side: str, target: Pose) -> np.ndarray:
        """Where the hand IS (encoders + forward kinematics) minus where it should be, world xyz."""
        self.ex.settle(0.0)
        return self.models[side].tcp_pose(self.q(side)).position - target.position

    def servo_to(self, side: str, target: Pose, aim: np.ndarray, *, its: int, stage: str) -> np.ndarray:
        """Proprioceptive servo: settle, read the TCP offset (FK of the measured joints) from ``target``, re-aim the
        command by ``gain`` x it, up to ``its`` times. Returns the accumulated aim offset (command = target + aim).
        GPU dynamics: the resting hand wanders ~0.5 mm frame to frame and a full-gain re-aim overshot (-1.4 -> +1.3
        mm), so the offset is the mean over the last 0.2 s of the settle and the re-aim gain is 0.6."""
        aim = np.array(aim, float)
        gain = float(self.cc.get("servo_gain", 0.6))
        for it in range(its):
            self.ex.settle(0.15)
            E = []
            for _ in range(6):
                self.ex.settle(0.0)
                E.append(self.models[side].tcp_pose(self.q(side)).position - target.position)
            E = np.array(E)
            e = E.mean(axis=0)
            self.note("servo", stage=stage, it=it, err_mm=np.round(1e3 * e, 2).tolist(), spread_mm=round(1e3 * float(np.ptp(E, axis=0).max()), 2))
            if np.linalg.norm(e) < 0.0006:
                break
            e = gain * e
            aim -= e
            tr, why = self.contact_traj(side, Pose.from_matrix(_T_shift(target.matrix, aim)), holding=False, label=f"{stage} correction")
            if tr is None:
                aim += e
                break
            self.ex.follow(side, tr)
        return aim

    def servo_descend(self, side: str, g: dict) -> StepResult:
        """Descend into the diagonal gaps with ~1.5 mm to spare, closing the loop on the hand twice:

        1. proprioception: the soft Anvil position loop sags a few mm under gravity at the end of a slow line (FK of the
           measured joints), so line to a hover pose 25 mm above the grasp, settle, read the offset, re-aim (<= 3x);
        2. the wrist camera (Transfer._recentre): at the hover the ball is seen between the open blades; its centre in
           the hand frame shifts the grasp target so the ball sits at pad_x (= PAD_X + 2.5 mm, the middle of the blade
           tips) between the pads. This removes the eye camera's layer estimate error (~1 mm) and what is left of the
           sag; re-servo on the shifted hover;
        3. the last 25 mm straight down aimed at the grasp + the measured sag; at grasp height the wrist camera measures
           once more and the hand side-steps only if the ball is off by more than recentre_bottom (in the gaps the
           blades are ~1.5 mm from the neighbours, and a small side-step on the soft loop overshoots).
        Every line is noted with its duration (contact_traj)."""
        hover = Pose.from_matrix(_T_up(g["pose"].matrix, 0.025))
        tr, why = self.contact_traj(side, hover, holding=False, label="descend to hover", stroke=True)
        if tr is None:
            return StepResult(False, why)
        r = self.ex.follow(side, tr)
        if not r.ok:
            return r
        aim = self.servo_to(side, hover, np.zeros(3), its=3, stage="hover")
        ball = __import__("types").SimpleNamespace(center=np.asarray(g["centre_b"], float))
        max_shift = float(self.cc.get("recentre_max", 0.004))
        if self.cc.get("recentre", True):
            h2 = self.recentre(side, hover, ball, label="hover", max_shift=max_shift, in_hand=False)
            self._gt_in_hand("hover recentre")
            d = h2.position - hover.position
            if np.linalg.norm(d) > 0.0004:
                g["pose"] = Pose.from_matrix(_T_shift(g["pose"].matrix, d))
                ball.center = ball.center + d
                hover = h2
                aim = self.servo_to(side, hover, aim, its=2, stage="hover recentred")
        final = None
        for k_aim in (1.0, 0.5, 0.0):  # a noisy aim can put the line inside a wall's margin: fall back to less of it
            final = Pose.from_matrix(_T_shift(g["pose"].matrix, k_aim * aim))
            tr, why = self.contact_traj(side, final, holding=False, label="descend into the gaps")
            if tr is not None:
                break
        if tr is None:
            return StepResult(False, why)
        r = self.ex.follow(side, tr)
        if not r.ok:
            return r
        self.ex.settle(0.3)
        e = self.tcp_err(side, g["pose"])
        self.note("servo", stage="grasp", err_mm=np.round(1e3 * e, 2).tolist(), aim_mm=np.round(1e3 * k_aim * aim, 2).tolist())
        if self.cc.get("recentre", True):
            p_c = self.recentre(side, final, ball, label="grasp height", max_shift=max_shift)
            self._gt_in_hand("grasp height recentre")
            d = p_c.position - final.position
            if np.linalg.norm(d) > float(self.cc.get("recentre_bottom", 0.003)):
                tr, why = self.contact_traj(side, p_c, holding=False, label="centre on the ball")
                if tr is not None:
                    self.ex.follow(side, tr)
                    self.ex.settle(0.3)  # the soft arm keeps moving ~0.4 s after a short side-step
                    self._gt_in_hand("after centring")
        return StepResult(True, "")

    def contact_traj(self, side: str, target: Pose, *, holding: bool, label: str, stroke: bool = False):
        """Straight TCP line with the contact planner (descent / lift in the carton), capacity-checked: (Trajectory,
        None) or (None, reason). Timing: contact caps (the last 1-2 cm into contact, side-steps in the gaps), or with
        ``stroke`` Transfer.time_stroke (the long free descent to the hover, the gripped lift once out of the gaps:
        CAPS.vmax_stroke, TCP <= CAPS.stroke_tcp_speed, falls back to contact caps if check_trajectory fails)."""
        cpl = self.contact_planners[side]
        q0 = self.q(side)
        ck = {**self._ck(side, holding=holding, avoid_balls=False, finger_q=None if holding else self.open_q()), "ignore_env": "fingers"}
        path = cpl.cartesian(q0, target, step=0.004, **ck)
        if path is None and "joint jump" in cpl.last_status:
            path = cpl.cartesian(q0, target, step=0.0015, **ck)
        if path is None:
            status, terms = cpl.last_status, {}
            if "collision" in status:  # which term: the same line checked for self-collision only, then every term
                raw = cpl.cartesian(q0, target, step=0.004, ignore_env=True)
                if raw is not None:
                    terms = {k: round(1e3 * float(v.min()), 1) for k, v in cpl.checker.terms_batch(np.array(raw), **ck).items()}
            self.note("linear_failed", label=label, side=side, status=status, min_terms_mm=terms)
            return None, f"no straight-line path ({label}: {status})"
        load = self.mass if holding else 0.0
        if stroke:
            traj, rep, mode, tcp_v = self.time_stroke(side, path, payload=load, label=label)
        else:
            traj = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
            rep, mode, tcp_v = check_trajectory(self.models[side], traj, payload_mass=load, theta0=self.ex.monitors[side].theta if self.ex else None), "contact", None
        self.note("linear", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2), capacity_ok=rep.ok,
                  peak_ratio=rep.peak_ratio.round(2).tolist(), timing=mode, **({"tcp_mps": tcp_v} if tcp_v is not None else {}))
        if not rep.ok:
            return None, f"capacity check failed ({label}): {rep.detail}"
        return traj, None

    # ------------------------------------------------------------------ looks
    LOOK_YAWS = np.radians([180, 150, 210, 120, 240, 90, 270, 0, 30, 330, 60, 300])

    def look_q(self, side: str, target_b, heights, q0, ck: dict | None = None):
        """IK for the wrist camera straight above ``target_b`` at one of ``heights``: (q, height) or (None, None)."""
        ck = ck if ck is not None else self._ck(side, avoid_balls=False)
        for h in heights:
            for yaw in self.LOOK_YAWS:
                q = self.planners[side].ik(self.tcp_for_cam_look(target_b, h, yaw), q0, collision_kwargs=ck)
                if q is not None:
                    return q, h
        return None, None

    def carton_target_b(self) -> np.ndarray:
        cx, cy = self.cc["center"]
        return self.to_bench((cx, cy, float(self.cc["layer_z"])))

    def dish_target_b(self) -> np.ndarray:
        s = self.stations["place"]
        return np.array([s.center[0], s.center[1], s.surface_z])

    # ------------------------------------------------------------------ inspection geometry
    def cam_in(self, side: str) -> np.ndarray:
        return Pose.from_list(self.desc.cameras[f"wrist_{side[0]}"].mount_pose).matrix

    def tcp_for_cam(self, side: str, cam_T: np.ndarray) -> Pose:
        """TCP pose that puts ``side``'s wrist camera optical frame at ``cam_T`` (bench)."""
        hand = cam_T @ np.linalg.inv(self.cam_in(side))
        T = np.eye(4)
        T[2, 3] = TCP_IN_HAND
        return Pose.from_matrix(hand @ T)

    def ball_in_tcp(self) -> np.ndarray:
        return np.array([self.pad_x, 0.0, self._ball_below_tcp()])

    def ball_centre(self, side: str, q) -> np.ndarray:
        T = self.models[side].tcp_pose(np.asarray(q, float)).matrix
        return T[:3, :3] @ self.ball_in_tcp() + T[:3, 3]

    def roll_configs(self, q_h) -> list[np.ndarray]:
        """Wrist-roll (joint 6) steps of the holding arm from ``q_h``: |rolls_deg| in the direction that keeps joint 6
        inside +-(2 pi - 0.35) (the joint is continuous; no 300-deg unwind needed between the pick and the look)."""
        q_h = np.asarray(q_h, float)
        mags = [abs(float(d)) for d in self.cfg["inspect"]["rolls_deg"]]
        sgn = 1.0 if q_h[5] + math.radians(max(mags)) <= 2 * math.pi - 0.35 else -1.0
        out = []
        for d in mags:
            q = q_h.copy()
            q[5] += sgn * math.radians(d)
            out.append(q)
        return out

    def inspect_plan(self, q_hand0, q_eye0) -> dict | None:
        """Hold configuration of the hand arm (ball top-down at the inspection point, all wrist-roll steps collision
        free) and the eye arm's camera configuration looking at the ball from ``cam_dist`` (slightly from below, so
        the ball's lower half below the fingertips is always in view)."""
        ic = self.cfg["inspect"]
        H = np.asarray(ic["hold_bench"], float)
        d = float(ic["cam_dist"])
        hand, eye = self.HAND, self.EYE
        pl_h, pl_e = self.planners[hand], self.planners[eye]
        base_e = np.asarray(self.desc.arms[eye].base_pose[:3], float)
        az0 = math.atan2(base_e[1] - H[1], base_e[0] - H[0])
        tries = 0
        found = []
        for hy in np.radians(np.arange(0, 360, 45)):
            R = _rot_down(hy)
            p_h = _pose(R, H - R @ self.ball_in_tcp())
            ck_h = {**self._ck(hand, holding=True, avoid_balls=False)}
            ck_h.pop("other_spheres", None)
            q_h = pl_h.ik(p_h, q_hand0, collision_kwargs=ck_h)
            if q_h is None:
                continue
            q_h = wrap_near(q_h, np.asarray(q_hand0, float))  # nearest the pick: no big wrist spin with the ball
            rolls = self.roll_configs(q_h)
            if pl_h.checker.in_collision_batch(np.array(rolls), ck_h.get("finger_q", 0.0), None, ck_h.get("attached"), False, None).any():
                continue
            c0 = self.ball_centre(hand, q_h)
            n0 = len(found)
            for daz in np.radians([0, 30, -30, 60, -60]):
                if len(found) > n0:
                    break
                for el in np.radians([-25, -40]):
                    if len(found) > n0:
                        break
                    az = az0 + daz
                    u = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                    Z = -u
                    for cr in np.radians([0, 180]):
                        X0 = np.cross(Z, [0, 0, -1.0])
                        X0 /= np.linalg.norm(X0)
                        Y0 = np.cross(Z, X0)
                        X = math.cos(cr) * X0 + math.sin(cr) * Y0
                        Y = np.cross(Z, X)
                        cam = np.eye(4)
                        cam[:3, :3] = np.stack([X, Y, Z], axis=1)
                        cam[:3, 3] = c0 + d * u
                        tries += 1
                        # the eye vs the hand arm AND the held ball in every roll step, and vs the lab map
                        hs = [self.models[hand].spheres_world(q_, finger_q=self.rho())[:2] for q_ in rolls]
                        bc = np.array([self.ball_centre(hand, q_) for q_ in rolls])
                        oth = (np.concatenate([h_[0] for h_ in hs] + [bc]), np.concatenate([h_[1] for h_ in hs] + [np.full(len(bc), self.r)]))
                        ck_e = {**self._ck(eye, avoid_balls=False), "other_spheres": oth}
                        q_e = pl_e.ik(self.tcp_for_cam(eye, cam), q_eye0, collision_kwargs=ck_e)
                        if q_e is None:
                            continue
                        q_e = wrap_near(q_e, q_eye0)
                        # and the hand's own check (as the executor will plan it) with the eye standing there
                        ck_hx = {**self._ck(hand, holding=True, avoid_balls=False), "other_spheres": self.other_at(hand, q_e)}
                        if pl_h.checker.in_collision_batch(np.array(rolls), self.rho(), ck_hx["other_spheres"], ck_hx.get("attached"), False, None).any():
                            continue
                        found.append({"q_hand": q_h, "q_eye": q_e, "hand_yaw": float(hy), "cam": cam, "az_deg": round(math.degrees(az), 1),
                                      "el_deg": round(math.degrees(el), 1), "ball0": c0, "tries": tries})
                        break
        if not found:
            return None
        # the hold yaw with the least wrist spin from the pick (then least joint motion): a 3.9 rad joint-6 spin at
        # 10 rad/s carrying the ball lost it on GPU (seed 2, pinched 2 mm above its equator); a technician would not
        # whirl the ball round either
        q0 = np.asarray(q_hand0, float)
        best = min(found, key=lambda f: (round(abs(float(f["q_hand"][5] - q0[5])), 2), float(np.sum(np.abs(f["q_hand"] - q0)))))
        best["options"] = len(found)
        best["wrist_spin_deg"] = round(math.degrees(float(best["q_hand"][5] - q0[5])), 1)
        return best

    # ------------------------------------------------------------------ execution helpers
    def _both(self, hand=None, eye=None, *, label: str, first: str | None = None) -> StepResult:
        """One motion per role at once (Transfer.parallel; roles -> sides). Joint goals are taken as the equivalent
        angles nearest the arm's current ones within +-(2 pi - 0.35) (the joints are continuous; the twin's PhysX
        drive misbehaves past +-2 pi: a goal at -7.07 rad spun joint 6 at 11 rad/s into the other arm)."""
        for m, side in ((hand, self.HAND), (eye, self.EYE)):
            if isinstance(m, JointGoal) and np.any(np.abs(np.asarray(m.q, float)) > 2 * math.pi - 0.35):
                m.q = wrap_near(m.q, self.q(side))
        kw = {self.HAND: hand, self.EYE: eye}
        return self.parallel(left=kw["left"], right=kw["right"], label=label, first=first)

    def q(self, side: str) -> np.ndarray:
        return np.asarray(getattr(self.bench.refresh(), side).q, float)

    def step(self, name: str, r: StepResult) -> bool:
        self.steps[name] = {"ok": bool(r.ok), "reason": r.reason, "t": round(self.ex.t, 2) if self.ex else 0.0}
        self.note("step", name=name, ok=bool(r.ok), reason=r.reason)
        return bool(r.ok)

    # ------------------------------------------------------------------ 1-2: look + perceive
    def look(self) -> StepResult:
        """Both wrist cameras at once: the eye's straight down into the carton (ball layer), the hand's down at the
        dish (its free spot; the eye arm does not reach the dish from this cell pose). If the eye cannot look into
        the carton, the hand looks there afterwards."""
        hand, eye = self.HAND, self.EYE
        q_d, h_d = self.look_q(hand, self.dish_target_b(), (0.30, 0.26, 0.34), self.q(hand))
        q_l, h_l = self.look_q(eye, self.carton_target_b(), (float(self.cc["look_height"]), 0.34, 0.26), self.q(eye))
        if q_d is None:
            return StepResult(False, "dish look unreachable")
        self.caption("look: right wrist camera into the carton, left wrist camera at the dish", cam=f"wrist_{eye[0]}")
        r = self._both(JointGoal(q=q_d, label="look at the dish"), None if q_l is None else JointGoal(q=q_l, label="look into the carton"), label="looks")
        if not r.ok:
            return r
        self.ex.settle(0.15)
        fr_d = self.read_fresh(f"wrist_{hand[0]}")
        self.dish_scene = self._update_scene(fr_d, f"wrist_{hand[0]}")
        if "place" not in self.dish_scene.hmaps or not self.dish_scene.spots:
            return StepResult(False, "dish (free spot) not perceived")
        self.dish_hmap_before = self.dish_scene.hmaps["place"]  # the empty dish: change detection in verify_dish
        if q_l is not None:
            self.layer = self.perceive_layer([self.read_fresh(f"wrist_{eye[0]}")])
            self.layer_cam = f"wrist_{eye[0]}"
        if self.layer is None:  # the hand looks into the carton itself
            q_l, h_l = self.look_q(hand, self.carton_target_b(), (float(self.cc["look_height"]), 0.34, 0.26), self.q(hand))
            if q_l is None:
                return StepResult(False, "carton look unreachable")
            self.caption("look into the carton (left wrist camera)", cam=f"wrist_{hand[0]}")
            r = self._both(JointGoal(q=q_l, label="look into the carton"), None, label="look into the carton")
            if not r.ok:
                return r
            self.ex.settle(0.15)
            self.layer = self.perceive_layer([self.read_fresh(f"wrist_{hand[0]}")])
            self.layer_cam = f"wrist_{hand[0]}"
        if self.layer is None:
            return StepResult(False, "ball layer not perceived")
        return StepResult(True, "")

    # ------------------------------------------------------------------ 3-4: grasp selection + pick + lift
    def choose_grasp(self) -> dict | None:
        opts = self.grasp_candidates(self.layer)
        if not opts:
            self.note("grasp_candidates", n=0)
            return None
        q0 = self.q(self.HAND)
        feas = []
        q_eye_sb = np.asarray(self.desc.arms[self.EYE].home, float)  # the eye stands by at its ready pose meanwhile
        for o in opts:
            g = self.plan_grasp(self.HAND, o, q0, q_other=q_eye_sb)
            if g is not None:
                feas.append(g)
            if len(feas) >= 4:
                break
        self.note("grasp_candidates", n=len(opts), feasible=[{"ij": g["ij"], "yaw_deg": round(math.degrees(g["yaw"])), "clear_mm": round(1e3 * g["clear"], 1)} for g in feas],
                  rejected=[{"ij": o[0]["ij"], "why": [x.get("why") for x in o][:3]} for o in opts if not any(f["k"] == o[0]["k"] for f in feas)][:6])
        if not feas:
            return None
        k = int(np.random.default_rng(self.seed).integers(len(feas)))  # scenario randomization: which ball
        g = feas[k]
        self.note("grasp_choice", ij=g["ij"], yaw_deg=round(math.degrees(g["yaw"])), clear_mm=round(1e3 * g["clear"], 1), of=len(feas),
                  ball_lab=np.round(self.layer["centres_lab"][g["k"]], 4).tolist())
        return g

    def pick(self, g: dict, q_eye_insp) -> StepResult:
        hand = self.HAND
        oq = self.open_q()
        self.caption("grasp: open just wider than the ball, above the carton", cam=f"wrist_{hand[0]}")
        r = self._both(JointGoal(q=g["q_pre"], label="pre-grasp", ck=self._ck(hand, finger_q=0.03)),
                       JointGoal(q=np.asarray(self.desc.arms[self.EYE].home, float), label="eye stands by"), label="pre-grasp + eye stands by")
        if not r.ok:
            return r
        self.grip(hand, oq, "open for the descent", max_time=0.8)
        self._gt_pick(g, "pre-grasp")
        self.caption("grasp: straight down into the diagonal gaps")
        r = self.servo_descend(hand, g)
        if not r.ok:
            return r
        self._gt_pick(g, "after descent")
        rho = math.sqrt(self.r ** 2 - self.h_tip ** 2)
        self.caption("grasp: slow, gentle close (Anvil gripper law, streamed target)")
        # target inside the ball: the faceted collider (inradius 0.95 r) is up to ~1 mm narrower than the sphere at the
        # pads' height, and Anvil's law ramps its feed-forward to zero within 3 mm of the target: a target only
        # GRIP_PRELOAD inside the sphere left ~0 N on the ball (fingers at the target, effort 0, ball stayed behind)
        tgt = rho - float(self.cc.get("grip_inside", 0.0025))
        self._trace_ball(g, True)
        if self.cc.get("two_stage", True):
            # Two-stage close (Transfer.pick's GPU lesson): at the full squeeze the faceted ball nested on 4 clump balls is
            # a many-way contact, and leaving that pocket under ~16 N it snapped out of the pads on GPU (3 lifts in 7
            # since 03Z, once with a 30 mm kick to the whole carton). So: close to a light touch (~3 N), raise the ball
            # 3 mm out of its pocket, then squeeze to the preload in the air
            touch = rho - float(self.cc.get("touch_inside", 0.0008))
            gt_ = self.ex.gripper(hand, touch, torque=GRIPPER.feedforward_torque, max_time=2.5, speed=GRIP_SPEED)
            self.note("touch", side=hand, finger=round(gt_.info["position"], 4), effort=round(gt_.info["effort"], 3),
                      duration=round(gt_.t_end - gt_.t_start, 2))
            if gt_.info["position"] > touch + 0.0003:  # stopped on the ball
                tr, why = self.contact_traj(hand, Pose.from_matrix(_T_up(g["pose"].matrix, float(self.cc.get("lift_off", 0.003)))), holding=True,
                                            label="lift off the pocket")
                if tr is not None:
                    self.ex.follow(hand, tr)
            self._gt_pick(g, "after lift-off")
        gr = self.ex.gripper(hand, tgt, torque=GRIPPER.feedforward_torque, max_time=2.5, speed=GRIP_SPEED)
        pos = gr.info["position"]
        tq = abs(float(gr.info["effort"]))  # gripper motor torque, N*m (the law's feed-forward share at this opening)
        gc = grip_check(self.mass, self.mu, torque=tq)
        self.note("close", side=hand, finger=round(pos, 4), effort=round(gr.info["effort"], 3), grasped=gr.info["grasped"],
                  duration=round(gr.t_end - gr.t_start, 2),
                  squeeze_N=round(gc["squeeze_N"], 2), required_N=round(gc["required_N"], 2),
                  within_rating=bool(tq <= GRIPPER.safe_torque and tq <= GRIPPER.feedforward_torque + 1e-6))
        self._gt_pick(g, "after close")
        if pos < tgt + 0.0003:  # closed to the target: nothing (or nothing firm) between the pads
            self.grip(hand, oq, "open (missed)", max_time=0.6)
            tr, _ = self.contact_traj(hand, g["pre"], holding=False, label="retreat (missed)")
            if tr is not None:
                self.ex.follow(hand, tr)
            return StepResult(False, f"grasp missed: fingers closed to {pos * 2e3:.1f} mm")
        # lift straight up out of the carton while the eye arm brings its camera to the inspection spot
        self.caption("lift out of the carton; the right wrist camera moves to the inspection spot")
        # ONE straight lift at contact caps (4.8 s). Faster variants dropped the ball on GPU: a 15 mm contact-timed lift
        # out of the gaps + a gripped stroke (time_stroke) the rest of the way lost it 2 seeds in 3, 9-11 mm up (s1:
        # squeezed out sideways with a 3-9 mm kick to the whole carton; s3: slid out of the pads back into its pocket);
        # this single line held 7 of 7 GPU lifts with the ball fixed in the hand to 0.1 mm (LAB_TRACE_FRAMES)
        tr, why = self.contact_traj(hand, g["pre"], holding=True, label="lift")
        if tr is None:
            return StepResult(False, why)
        r = self._both(tr,
                       JointGoal(q=q_eye_insp, label="camera to the inspection spot"), label="lift + camera to the inspection spot")
        if not r.ok:
            return r
        self._gt_pick(g, "after lift")
        held, n_ball, _ = self.holding(hand)
        g2 = getattr(self.bench.refresh(), hand).gripper
        self.note("hold_check", side=hand, held=held, ball_px=n_ball, finger=round(g2.position, 4))
        if not held or g2.position < tgt + 0.0003:
            return StepResult(False, f"nothing between the fingers after the lift (wrist camera {n_ball} px)")
        self.layer["centres_b"] = np.delete(self.layer["centres_b"], g["k"], axis=0)
        self.layer["centres_lab"] = np.delete(self.layer["centres_lab"], g["k"], axis=0)
        self.last_grasp = (g["pose"], g["q_pre"])
        return StepResult(True, "")

    # ------------------------------------------------------------------ 5: inspection
    def ball_points(self, fr, c_exp, T_tcp, finger) -> np.ndarray:
        """Ball surface points of one eye-camera frame, in the hand_tcp frame: within 8 mm of the expected sphere
        (the ball may sit a few mm off its nominal place between the pads), not on the finger pads (|y| < finger
        opening - 0.6 mm)."""
        pts, _ = P.deproject(fr, max_depth=0.6)
        m = np.abs(np.linalg.norm(pts - c_exp, axis=1) - self.r) < 0.008
        Ti = np.linalg.inv(T_tcp)
        loc = pts[m] @ Ti[:3, :3].T + Ti[:3, 3]
        return loc[np.abs(loc[:, 1]) < finger - 0.0006]

    def inspect(self, plan: dict) -> StepResult:
        hand, eye = self.HAND, self.EYE
        self.caption("inspect: hold the ball in front of the right wrist camera", cam=f"wrist_{eye[0]}")
        self.note("inspect_plan", q_hand_now=np.round(self.q(hand), 3).tolist(), q_hand=np.round(plan["q_hand"], 3).tolist(),
                  q_eye_now=np.round(self.q(eye), 3).tolist(), q_eye=np.round(plan["q_eye"], 3).tolist(), az=plan["az_deg"], el=plan["el_deg"],
                  wrist_spin_deg=plan.get("wrist_spin_deg"), hold_options=plan.get("options"))
        r = self._both(JointGoal(q=plan["q_hand"], holding=True, label="to the inspection spot"), None, label="ball to the camera")
        self._gt_pick({"centre_b": None}, "at the inspection spot")
        self._trace_ball(None, False)
        if not r.ok:
            return r
        finger = float(getattr(self.bench.refresh(), hand).gripper.position)
        clouds, views = [], []
        self._dbg_frames = []
        q_start = self.q(hand)
        for k, qk in enumerate(self.roll_configs(plan["q_hand"])):
            d = round(math.degrees(qk[5] - plan["q_hand"][5]))
            self.caption(f"inspect: turn it with the wrist roll ({d:+.0f} deg)")
            if k > 0:
                tr_roll, rep_roll, mode, _ = self.time_stroke(hand, np.linspace(self.q(hand), qk, 12), payload=self.mass, label=f"roll {d:+.0f}")
                rr = self._both(tr_roll, None, label=f"roll {d:+.0f}") if rep_roll.ok else \
                    self._both(JointPath(waypoints=np.linspace(self.q(hand), qk, 12)[1:], holding=True, label=f"roll {d:+.0f}"), None, label=f"roll {d:+.0f}")
                if not rr.ok:
                    self.note("roll_failed", roll=d, reason=rr.reason)
                    continue
            self.ex.settle(0.2)
            qh = self.q(hand)
            T = self.models[hand].tcp_pose(qh).matrix
            c_exp = T[:3, :3] @ self.ball_in_tcp() + T[:3, 3]
            fr = self.read_fresh(f"wrist_{eye[0]}")
            loc = self.ball_points(fr, c_exp, T, finger)
            views.append({"roll_deg": d, "points": int(len(loc))})
            if _DEBUG:
                self._dbg_frames.append({"roll": d, "depth": np.asarray(fr.depth), "K": np.asarray(fr.K), "cam": fr.pose.matrix, "T_tcp": T,
                                         "rgb": np.asarray(fr.rgb), "finger": finger,
                                         "gt": self.gt_balls().get(getattr(self, "_gt_k", None) or "", None) if self.bench.simulated else None})
            if len(loc) > 30:
                clouds.append(loc)
        if _DEBUG and self._dbg_frames:
            dd = REPO / "demo/results/loop/_carton_debug"
            dd.mkdir(parents=True, exist_ok=True)
            import pickle

            (dd / f"inspect_{int(time.time())}.pkl").write_bytes(pickle.dumps(self._dbg_frames))
        if not clouds:
            return StepResult(False, "inspection: no ball points seen")
        # one sphere fit per view (the ball's centre wobbles ~0.4 mm on the roll circle between views, so the views are
        # not merged into one fit): free radius, re-gated at 1.5 mm, refit. Two size numbers: the fit through all
        # points (mean surface) and the outer envelope (99th percentile of the radial distance: what a caliper's
        # jaws would touch). Flat spots / chips: a connected patch >= ~3 mm across lying > chip_depth inside the fit.
        chip_depth = float(self.cfg["inspect"].get("chip_depth", 0.001))
        Rs, envs, rmss, inward, chips, dirs = [], [], [], [], 0, []
        for cl in clouds:
            c, R, res = fit_sphere_free(cl)
            k = np.abs(res) < 0.0015
            if k.sum() < 60:
                continue
            cl = cl[k]
            c, R, res = fit_sphere_free(cl)
            d = np.linalg.norm(cl - c, axis=1)
            Rs.append(R)
            envs.append(float(np.quantile(d, 0.99)))
            rmss.append(float(np.sqrt(np.mean(res ** 2))))
            inward.append(float(-res.min()))
            dirs.append((cl - c) / d[:, None])
            deep = cl[res < -chip_depth]
            if len(deep) >= 12:
                tree = cKDTree(deep)
                seen = np.zeros(len(deep), bool)
                for i in range(len(deep)):
                    if seen[i]:
                        continue
                    stack, members = [i], 0
                    seen[i] = True
                    while stack:
                        j = stack.pop()
                        members += 1
                        for nb in tree.query_ball_point(deep[j], 0.002):
                            if not seen[nb]:
                                seen[nb] = True
                                stack.append(nb)
                    chips += members >= 12
        if not Rs:
            return StepResult(False, "inspection: no usable view of the ball")
        F = fibonacci_dirs(400)
        Dd = np.concatenate(dirs)
        cov = float(np.mean(np.max(F @ Dd[:: max(1, len(Dd) // 4000)].T, axis=1) > math.cos(math.radians(9))))
        d_fit, d_env = 2e3 * float(np.median(Rs)), 2e3 * float(np.median(envs))
        rms = float(np.median(rmss))
        verdict = "flat spots / chips: none seen" if chips == 0 else f"{chips} suspect patch(es) deeper than {1e3 * chip_depth:.1f} mm"
        self.inspection = {"diameter_mm": round(d_env, 2), "diameter_envelope_mm": round(d_env, 2), "diameter_mean_surface_mm": round(d_fit, 2),
                           "per_view_envelope_mm": [round(2e3 * e, 2) for e in envs], "per_view_fit_mm": [round(2e3 * x, 2) for x in Rs],
                           "fit_rms_mm": round(1e3 * rms, 3), "deepest_inward_mm": round(1e3 * max(inward), 3), "chip_threshold_mm": 1e3 * chip_depth,
                           "points": int(sum(len(c_) for c_ in clouds)), "coverage": round(cov, 3), "views": views, "chips_or_flats": int(chips),
                           "verdict": verdict}
        R = 0.5e-3 * d_env
        self.note("inspection", **self.inspection)
        from . import phase as _ph  # reading events for the cut (diameter on screen)

        _ph.reading(self, "diameter (RGB-D sphere fit, outer envelope)", round(d_env, 1), "mm", mean_surface_mm=round(d_fit, 1), rms_mm=round(1e3 * rms, 2))
        _ph.reading(self, "flat spots / chips", "none seen" if chips == 0 else chips, "", threshold_mm=1e3 * chip_depth,
                    deepest_mm=round(1e3 * max(inward), 2), coverage=round(cov, 2))
        self.caption(f"inspect: diameter {d_env:.1f} mm (RGB-D sphere fit, outer envelope; mean surface {d_fit:.1f} mm, rms {1e3 * rms:.2f} mm, "
                     f"{100 * cov:.0f}% of the surface seen); {verdict}")
        self.ex.settle(1.0)
        held, n_ball, _ = self.holding(hand)
        self.note("hold_check", side=hand, held=held, ball_px=n_ball, after="inspection")
        if not held:
            return StepResult(False, f"ball lost during the inspection (wrist camera {n_ball} px)")
        return StepResult(True, "")

    # ------------------------------------------------------------------ 6: place in the dish
    def place_in_dish(self) -> StepResult:
        hand, eye = self.HAND, self.EYE
        sc = self.dish_scene
        spot = sc.spots[0]
        floor = spot.get("floor_z", sc.floor_z.get("place", self.stations["place"].surface_z + 0.002))
        hm = sc.hmaps["place"]
        pp = self.place_plan(hand, spot, floor, hm, self.q(hand))
        if pp is None:
            return StepResult(False, "no collision-free release / pre-place pose over the dish")
        yaw, q_rel, p_rel, pre, q_pre = pp
        self.place_spot, self.place_floor = spot, floor
        self.caption("carry the ball to the dish; the right arm steps back", cam=f"wrist_{hand[0]}")
        q_eye_park = np.asarray(self.desc.arms[eye].home, float)
        r = self._both(JointGoal(q=q_pre, holding=True, label="transport"), JointGoal(q=q_eye_park, label="eye steps back"), label="transport + step back")
        if not r.ok and "no path within" in r.reason:
            # a bigger RRT budget (15 s x planner.ITERS_PER_S iterations; the budget was wall-clock until 2026-11-14, and
            # a loaded GPU box got 405 iterations in 4 s on seed 2). Sim time is paused while it plans: the film is unaffected
            r = self._both(JointGoal(q=q_pre, holding=True, label="transport", timeout=15.0), JointGoal(q=q_eye_park, label="eye steps back", timeout=15.0),
                           label="transport + step back")
            if not r.ok and "no path within" in r.reason:  # one after the other: the eye out of the way first
                r = self._both(None, JointGoal(q=q_eye_park, label="eye steps back", timeout=15.0), label="eye steps back")
                if r.ok:
                    r = self._both(JointGoal(q=q_pre, holding=True, label="transport", timeout=15.0), None, label="transport")
        if not r.ok:
            return r
        self.caption("place: descend into the dish")
        ck_rel = {**self._ck(hand, holding=True), "ignore_env": "fingers"}

        def descend(ck) -> StepResult:
            # a gripped stroke down to 2 cm above the release, the last 2 cm at contact caps
            mid = p_rel.translated(dz=0.02)
            if self.models[hand].tcp_pose(self.q(hand)).position[2] > mid.position[2] + 0.001:
                r_ = self.linear(hand, mid, holding=True, label="descend to release", ck=ck, stroke=True)
                if not r_.ok:
                    return r_
            return self.linear(hand, p_rel, holding=True, label="descend to release (last 2 cm)", ck=ck)

        r = descend(ck_rel)
        if not r.ok and "no straight-line path" in r.reason:
            # the line starts where the arm IS: right after the fast transport the soft loop still lags (~0.07 rad) and
            # that start sat 7.6 mm from the lab map (env term, 8 mm margin; seed 1), while the commanded pre-place pose
            # is clear: note which term blocked, let the arm arrive, check again
            self.note("place_line_terms", **self.line_terms(hand, p_rel, ck_rel))
            self.ex.settle(0.3)
            ck_rel = {**self._ck(hand, holding=True), "ignore_env": "fingers"}
            r = descend(ck_rel)
            if not r.ok:
                self.note("place_line_terms", **self.line_terms(hand, p_rel, ck_rel))
        if not r.ok:
            return r
        self.ex.settle(0.1)
        self.caption("place: release")
        open_q = self.r + 0.006
        self.grip(hand, open_q, "release", max_time=0.8)
        self.ex.settle(0.3)
        self.note("released", spot=np.round(spot["xy"], 4).tolist(), yaw_deg=round(math.degrees(yaw), 1))
        ck_ret = {**self._ck(hand, avoid_balls=False, finger_q=open_q), "ignore_env": "fingers"}
        self.linear(hand, pre, label="retreat", ck=ck_ret, stroke=True)
        return StepResult(True, "")

    # ------------------------------------------------------------------ 7: verify
    def verify_dish(self) -> StepResult:
        """The hand's wrist camera straight above the dish (the eye arm parks at the same time): one ball resting on
        the dish floor, inside its wall."""
        hand, eye = self.HAND, self.EYE
        q_d, _ = self.look_q(hand, self.dish_target_b(), (0.30, 0.26, 0.34), self.q(hand))
        if q_d is None:
            return StepResult(False, "verify: dish look unreachable")
        self.caption("verify: is the ball in the dish? (left wrist camera)", cam=f"wrist_{hand[0]}")
        r = self._both(JointGoal(q=q_d, label="look at the dish"), JointGoal(q=np.asarray(self.desc.arms[eye].home, float), label="eye parks"),
                       label="look at the dish + eye parks")
        if not r.ok:
            return r
        self.ex.settle(0.3)
        sc = self._update_scene(self.read_fresh(f"wrist_{hand[0]}"), f"wrist_{hand[0]}",
                                Scene(planes=dict(self.dish_scene.planes), floor_z=dict(self.dish_scene.floor_z)))
        hm = sc.hmaps.get("place")
        floor = self.place_floor
        dish = self.dish_floor_mask(floor)
        spot_xy = np.asarray(self.place_spot["xy"], float)

        def in_dish(xy) -> bool:
            if dish is None:
                return True
            i, j = hm.ij(xy)
            return bool(0 <= i < dish.shape[0] and 0 <= j < dish.shape[1] and dish[i, j])

        # (a) sphere fits on this view: resting on the floor (within 6 mm of floor + r: on the wall / rim it would sit
        # >= 14 mm higher; the fitted centre reads a few mm low on the twin's faceted render) over the dish's own floor.
        # The table round the dish is cluttered (probe rods, bags, leads): fits on that clutter are not the ball, so a
        # fit only counts over the dish floor seen empty at the first look, nearest the release spot.
        fits = []
        for b in sc.balls:
            if b.extra.get("station") != "place":
                continue
            dz = float(b.center[2] - (floor + self.r))
            ok_in = in_dish(b.center[:2])
            self.note("verify_candidate", ball=np.round(self.to_lab(b.center)[0], 4).tolist(), dz_mm=round(1e3 * dz, 1), inside=ok_in)
            if ok_in and abs(dz) < 0.006:
                fits.append(b)
        fit = min(fits, key=lambda b: float(np.linalg.norm(b.center[:2] - spot_xy))) if fits else None
        # (b) change detection against the empty dish seen at the first look (same height-map grid, bench frame): a
        # ball placed since is a new bump whose top stands a ball's height above the floor, over the dish floor. A ball
        # the sphere fit misses (faceted render, glass-wall reflections) still shows; clutter that did not change never
        # does. This decides when the empty dish was seen; the fit is reported alongside.
        change = self.dish_change(hm, floor, in_dish, spot_xy)
        found_xy = None
        if change is not None:
            found_xy = change[0]
        elif getattr(self, "dish_hmap_before", None) is None and fit is not None:
            found_xy = fit.center[:2]
        self.note("verify", ok=found_xy is not None, by="change" if change is not None else ("fit" if found_xy is not None else None),
                  ball=None if found_xy is None else np.round(self.to_lab([*found_xy, floor + self.r])[0], 4).tolist(),
                  change_cells=None if change is None else change[1], fit=None if fit is None else np.round(self.to_lab(fit.center)[0], 4).tolist())
        if found_xy is None:
            return StepResult(False, "ball not seen resting in the dish")
        self.caption("verified: the ball rests in the dish (left wrist camera)")
        self.ex.settle(0.8)
        return StepResult(True, "")

    def dish_floor_mask(self, floor: float):
        """The dish's own floor, from the EMPTY dish height map of the first look: floor-level cells enclosed by the
        dish wall, the connected region holding the release spot, grown by 2 cells (a resting ball's apex lies over
        it). None if the first look's map is missing."""
        hb = getattr(self, "dish_hmap_before", None)
        if hb is None:
            return None
        z = hb.z
        obs = np.isfinite(z)
        flo = obs & (np.abs(np.where(obs, z, 0) - floor) < 0.0025)
        high = obs & (np.where(obs, z, -np.inf) > floor + 0.0025)
        walls = ndimage.binary_closing(high, structure=np.ones((3, 3)), iterations=2)
        enc = ndimage.binary_fill_holes(walls) & ~walls
        lab, n = ndimage.label(ndimage.binary_closing(flo & enc, structure=np.ones((3, 3))) & enc, structure=np.ones((3, 3)))
        i, j = hb.ij(np.asarray(self.place_spot["xy"], float))
        k = int(lab[i, j]) if 0 <= i < lab.shape[0] and 0 <= j < lab.shape[1] else 0
        if k == 0:  # the spot's own cell unseen: the largest enclosed floor region
            if n == 0:
                return None
            k = 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))))
        return ndimage.binary_dilation(lab == k, iterations=2)

    def dish_change(self, hm, floor: float, in_dish, spot_xy):
        """(xy, cells) of the new ball-sized bump in the dish since the first look, nearest the release spot, or None."""
        before = getattr(self, "dish_hmap_before", None)
        if before is None or hm is None or hm.z.shape != before.z.shape:
            return None
        both = np.isfinite(hm.z) & np.isfinite(before.z)  # cells seen both times
        zz = np.where(both, hm.z, 0.0)
        new = both & (zz - np.where(both, before.z, 0.0) > self.r) & (np.abs(zz - (floor + 2 * self.r)) < 0.006)
        lab, n = ndimage.label(new)
        best, blobs = None, []
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            c_xy = np.asarray(hm.xy(*cells.mean(axis=0)), float)
            ok = 20 <= len(cells) <= 180 and in_dish(c_xy)  # a 28 mm ball's top cap within 6 mm of its apex: ~100 cells at 2 mm
            blobs.append({"lab": np.round(self.to_lab([*c_xy, floor + self.r])[0][:2], 4).tolist(), "cells": int(len(cells)), "ok": ok})
            if ok and (best is None or np.linalg.norm(c_xy - spot_xy) < np.linalg.norm(best[0] - spot_xy)):
                best = (c_xy, int(len(cells)))
        self.note("verify_change", blobs=blobs[:8], found=best is not None)
        return best

    # ------------------------------------------------------------------ the task
    def run(self, ex: Executor) -> dict:
        self.ex = ex
        self.events, self.steps = [], {}
        self.scene = Scene()
        gc = grip_check(self.mass, self.mu, torque=GRIPPER.feedforward_torque * 0.0005 / 0.003)
        self.note("grip_check", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in gc.items()})
        hand, eye = self.HAND, self.EYE
        if self.gt_initial is None and _DEBUG and self.bench.simulated:
            self.gt_initial = self.gt_balls()
        verdict = {"success": False, "steps": self.steps}
        ok = self.step("look", self.look())
        g = None
        if ok:
            g = self.choose_grasp()
            ok = self.step("grasp selection", StepResult(g is not None, "" if g else "no reachable ball with both fingers clear of its neighbours"))
        plan = None
        if ok:
            # the inspection configuration, planned with the hand holding the ball (the eye goes there during the lift)
            plan = self.inspect_plan(g["q_pre"], self.q(eye))
            ok = self.step("inspection plan", StepResult(plan is not None, "" if plan else "no hold / camera configuration for the inspection"))
        if ok:
            ok = self.step("pick", self.pick(g, plan["q_eye"]))
            self.picked = {"ij": g["ij"], "ball_lab": np.round(self.to_lab(g["centre_b"])[0], 4).tolist()} if ok else None
        if ok:
            ok = self.step("inspect", self.inspect(plan))
        self._trace_ball(g, False)
        if ok:
            ok = self.step("place", self.place_in_dish())
        if ok:
            ok = self.step("verify", self.verify_dish())
        else:
            try:
                self._both(JointGoal(q=np.asarray(self.desc.arms[hand].home, float)), JointGoal(q=np.asarray(self.desc.arms[eye].home, float)), label="park")
            except Exception:  # noqa: BLE001
                pass
        verdict.update(success=ok, inspection=self.inspection, picked=self.picked,
                       overlap_s=round(sum(e.get("overlap_s", 0.0) or 0.0 for e in self.events if e.get("event") == "parallel"), 2))
        return verdict

    gt_initial = None

    def _trace_ball(self, g: dict, on: bool) -> None:
        """Debugging only (LAB_DEBUG_GT=1 + LAB_TRACE_FRAMES=1): the picked ball in the hand_tcp frame every video frame
        from the close through the lift (simulator pose, never used by the robot). ``on=False`` stops and notes the
        rows [t, finger m, x, y, z mm, carton body moved since the setup mm]."""
        import os

        if not (_DEBUG and self.bench.simulated and os.environ.get("LAB_TRACE_FRAMES") and self.ex is not None):
            return
        if on:
            if "frame" in self.ex.__dict__:
                return
            orig, rows, hand = self.ex.frame, [], self.HAND
            self._gt_pick(g, "trace start")
            k = getattr(self, "_gt_k", None)

            def frame(*a, **kw):
                f = orig(*a, **kw)
                try:
                    st = getattr(f["state"], hand)
                    T = self.models[hand].tcp_pose(np.asarray(st.q, float)).matrix
                    b = self.to_bench(self.gt_balls()[k])
                    loc = (b - T[:3, 3]) @ T[:3, :3]
                    rows.append([round(self.ex.t, 3), round(float(st.gripper.position), 4), *np.round(1e3 * loc, 1).tolist(), self.carton_moved_mm()])
                except Exception:  # noqa: BLE001
                    pass
                return f

            self.ex.frame, self._trace_rows = frame, rows
        elif "frame" in self.ex.__dict__:
            del self.ex.frame
            self.note("ball_in_hand_mm", side=self.HAND, rows=getattr(self, "_trace_rows", []))

    def _gt_in_hand(self, when: str) -> None:
        """Debugging only (LAB_DEBUG_GT=1): the simulator's ball in the hand_tcp frame (mm), to compare with what the
        wrist camera measured (recentre ball_in_hand_mm)."""
        if not (_DEBUG and self.bench.simulated and getattr(self, "_gt_k", None)):
            return
        try:
            T = self.models[self.HAND].tcp_pose(self.q(self.HAND)).matrix
            b = self.to_bench(self.gt_balls()[self._gt_k])
            self.note("_gt_in_hand", when=when, ball_in_hand_mm=np.round(1e3 * ((b - T[:3, 3]) @ T[:3, :3]), 1).tolist())
        except Exception as e:  # noqa: BLE001
            self.note("_gt_pick_error", error=repr(e))

    def _gt_pick(self, g: dict, when: str) -> None:
        """Debugging only (LAB_DEBUG_GT=1): the simulator's position of the ball being picked + the hand TCP."""
        if not (_DEBUG and self.bench.simulated):
            return
        try:
            now = self.gt_balls()
            ref = self.gt_initial or now
            if getattr(self, "_gt_k", None) is None:
                c = self.to_lab(g["centre_b"])[0]
                self._gt_k = min(ref, key=lambda n: float(np.linalg.norm(ref[n] - c)))
            k = self._gt_k
            tcp = self.to_lab(self.models[self.HAND].tcp_pose(self.q(self.HAND)).position)[0]
            ball_exp = self.to_lab(self.ball_centre(self.HAND, self.q(self.HAND)))[0]
            init = (self.gt_initial or {}).get(k)
            self.note("_gt_pick", when=when, ball=k, gt=np.round(now[k], 4).tolist(), init=None if init is None else np.round(init, 4).tolist(),
                      carton_moved_mm=self.carton_moved_mm(),
                      ball_in_hand_expected=np.round(ball_exp, 4).tolist(), tcp=np.round(tcp, 4).tolist(),
                      moved_neighbours={n: round(1e3 * float(np.linalg.norm(now[n] - self.gt_initial[n])), 1) for n in now
                                        if self.gt_initial and n != k and np.linalg.norm(now[n] - self.gt_initial[n]) > 0.0008})
        except Exception as e:  # noqa: BLE001
            self.note("_gt_pick_error", error=repr(e))

    # ------------------------------------------------------------------ ground truth (scoring only)
    def gt_balls(self) -> dict:
        """Live lab positions of the carton's free balls (machine.list affordance frames balls/b_###/aff_grasp); the
        carton body's own frame (carton/aff_pick_area) is kept in self._gt_carton (scoring / debugging only)."""
        ms = self.bench._l.run(self.bench.aio._t.request("machine.list"))
        m = next(x for x in ms if x["id"] == self.cc["machine"])
        out = {}
        for k, a in m["affordances"].items():
            if k.startswith("balls/") and k.endswith("aff_grasp"):
                out[k.split("/")[1]] = self.to_lab(np.array(a["T_world"])[:3, 3])[0]
            elif k.startswith("carton/"):
                self._gt_carton = self.to_lab(np.array(a["T_world"])[:3, 3])[0]
        if getattr(self, "_gt_carton0", None) is None and getattr(self, "_gt_carton", None) is not None:
            self._gt_carton0 = self._gt_carton
        return out

    def carton_moved_mm(self) -> float | None:
        c, c0 = getattr(self, "_gt_carton", None), getattr(self, "_gt_carton0", None)
        return None if c is None or c0 is None else round(1e3 * float(np.linalg.norm(c - c0)), 2)

    def score(self) -> dict:
        """Ground truth: exactly one carton ball resting in the dish. At rest = it moved < 1 mm over 0.25 s after a 1 s
        settle (GPU dynamics: a resting ball reports 2-3 cm/s velocity jitter while its position holds to 0.1 mm, so
        rest is judged by displacement, never by velocity). The settle is not recorded (capture off)."""
        drift = {}
        if self.ex is not None:
            cap, self.ex.capture = self.ex.capture, None
            try:
                self.ex.settle(1.0)
                a = self.gt_balls()
                self.ex.settle(0.25)
                now = self.gt_balls()
                drift = {k: float(np.linalg.norm(now[k] - a[k])) for k in now if k in a}
            finally:
                self.ex.capture = cap
        else:
            now = self.gt_balls()
        dish = self.to_lab(self.bench.world["sample_dish"].pose.position)[0]
        inside = {k: p for k, p in now.items() if np.hypot(*(p[:2] - dish[:2])) < 0.073 - self.r + 0.002 and abs(p[2] - (dish[2] + 0.002 + self.r)) < 0.006
                  and drift.get(k, 0.0) < 0.001}
        moved = {}
        if self.gt_initial:
            moved = {k: round(float(np.linalg.norm(now[k] - self.gt_initial[k])), 4) for k in now if np.linalg.norm(now[k] - self.gt_initial[k]) > 0.003}
        others_moved = {k: v for k, v in moved.items() if k not in inside}
        props_moved = {}
        try:  # props (dish, carton, benches, tables...) that moved > 1 mm since the setup (the robot only touches the balls)
            for p in self.bench.world.list():
                p0 = getattr(self, "props0", {}).get(p.name)
                if p0 is not None and np.linalg.norm(np.asarray(p.pose.position, float) - p0) > 0.001:
                    props_moved[p.name] = round(1e3 * float(np.linalg.norm(np.asarray(p.pose.position, float) - p0)), 1)
        except Exception as e:  # noqa: BLE001
            props_moved = {"error": repr(e)}
        out = {"success": len(inside) == 1, "balls_in_dish": {k: np.round(p, 4).tolist() for k, p in inside.items()},
               "rest_drift_mm": {k: round(1e3 * drift[k], 3) for k in inside if k in drift},
               "dish_lab": np.round(dish, 4).tolist(), "moved_m": moved, "others_disturbed": len(others_moved),
               "carton_moved_mm": self.carton_moved_mm(),
               "props_moved_mm": dict(sorted(props_moved.items(), key=lambda kv: -kv[1] if isinstance(kv[1], float) else 0)[:12]),
               "props_tracked": len(getattr(self, "props0", {}))}
        if inside and self.picked:
            k = next(iter(inside))
            if self.gt_initial:
                out["picked_gt_initial"] = np.round(self.gt_initial[k], 4).tolist()
                out["pick_estimate_err_mm"] = round(1e3 * float(np.linalg.norm(np.array(self.picked["ball_lab"]) - self.gt_initial[k])), 2)
        return out


# ---------------------------------------------------------------------------------------------- phase entry point
def setup(bench, task: CartonPick, rng, a) -> dict:
    """Scenario setup (before the run, like a person would): arms at Anvil's ready pose. Ground truth snapshot of the
    carton's balls for scoring only."""
    bench.sim.reset(int(a.seed), home=True)
    bench.sim.step(4)
    info = {"stage": task.cfg["stage"], "seed": a.seed}
    if bench.simulated:
        try:
            task.gt_initial = task.gt_balls()
            info["balls_gt"] = len(task.gt_initial)
        except Exception as e:  # noqa: BLE001
            info["gt_error"] = repr(e)
        try:  # every prop's start pose (scoring only): does anything under the ball creep (GPU mobile-bench check)?
            task.props0 = {p.name: np.asarray(p.pose.position, float) for p in bench.world.list()}
            info["props"] = len(task.props0)
        except Exception as e:  # noqa: BLE001
            info["props_error"] = repr(e)
    return info


def main(argv=None) -> int:
    from . import phase

    ap = phase.parser("P1 carton: take a Denstone 57 ball from the open carton, inspect it on a wrist camera, put it in the dish",
                      config="robots/config/lab_carton.yaml", phase="P1_carton", station="carton")
    ap.set_defaults(target="ws://127.0.0.1:8770", inset_cam="wrist_l",
                    title="OpenYAM, fully autonomous: a Denstone 57 ball from the carton, inspected, into the dish")
    ap.add_argument("--stage", help="override the config's stage (seeded scenario stages carton_s<k>)")
    a = ap.parse_args(argv)

    def make(bench, cfg):
        if a.stage:
            cfg["stage"] = a.stage
        return CartonPick(bench, cfg, stage_path=phase.REPO / cfg["stage"], seed=a.seed)

    return phase.run_phase(make, a, setup=setup)


if __name__ == "__main__":
    sys.exit(main())
