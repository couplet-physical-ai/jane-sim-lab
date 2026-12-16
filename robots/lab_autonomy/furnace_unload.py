"""P5 of the materials-testing loop (robots/LOOP_BRIEF.md, lab procedure steps 7-8): after the cool-down,
open the Carbolite CWF's door with BOTH hands, take the alumina boat (the densetone in it) out of the chamber and set
it on the bench staging spot by the furnace to cool. Runs on GPU PhysX (serve with LAB_GPU=1).

The cell stays at cart B (lab (-1.78, 1.00), yaw 180, lift max), where P4c left it (no cart move). Sequence:

1. Door up, two hands (FurnaceLoad.move_door_both): the left arm pinches the south lift wedge, the right arm the
   north one, one synchronized stroke (each arm carries half of the door's ~27 N start force).
2. The pole camera looks under the raised door: the boat's rim and the densetone in it.
3. RIGHT arm, like tongs on the boat's front wall: its fingers straddle the 4 mm front (room-side) wall at its middle,
   the hand leaning ~50 deg toward the south and tilted ~10 deg into the furnace (the deepest reach through the
   278 mm opening from the north arm base; a top-down hand does not fit under the raised door, and a side-wall pinch
   at home puts the wrist camera into the throat floor). Pinch (Anvil gripper law, full squeeze), lift the boat a few
   mm off the hearth, carry it straight out to the mouth (front over the entrance lip), set it down, let go. The pull
   along the pinch axis is carried by the inner pad's normal force on the wall, not by friction. Meanwhile the left
   arm parks.
4. The right arm parks out of the pole camera's view; the pole camera re-measures the boat (and the ball) at the lip.
5. LEFT arm: y-wall pinch (one finger inside, one outside the south wall, hand pitched toward the furnace, as P4b's
   load_boat in reverse), lift, slide out over the lip, carry to the bench staging spot, set down, let go; the right
   arm stays parked.
6. The left wrist camera checks the boat on the staging spot with the ball in it (the robot's own verdict); park.

No tongs: assets/equipment/furnace_tongs exist but a parallel gripper can only squeeze their loops, not open them
(their README); the Anvil fingers pinch the 4 mm boat walls directly (captioned).

    python -m lab_autonomy.furnace_unload --target ws://127.0.0.1:8773 [--seed N] [--video] [--tag _gpu]  # P5 phase runner
    python -m lab_autonomy.furnace_unload check --desc /tmp/furnace_desc.json                 # offline reach check (no sim)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import types
from pathlib import Path

import numpy as np
from openyam_bench.geometry import Pose

from . import perception as P
from . import phase
from .capacity import GRIPPER, grip_check
from .executor import StepResult
from .furnace import FWD, LAT, UP, _Margin, _rz, _tz, _tz_world, frame
from .furnace_loop import _Phase
from .planner import _wrap_to
from .transfer import PAD_X, TIP_BELOW_TCP, Grip, JointGoal

log = logging.getLogger("lab_autonomy.furnace_unload")
STAGE = "robots/stages/lab_furnace_unload_gpu.usda"  # robots/tools/scenarios/unload.py 'unload_gpu'

# P5 parameters (override the old CPU attempt's `unload:` block in robots/config/lab_furnace.yaml)
UNLOAD = {
    "door_min": 0.25,                 # accepted door lift: the hand and the carried boat pass under its bottom
    "door_squeeze_nm": 1.6,           # door-wedge pinch squeeze, gripper motor N*m (Anvil default 0.8; safe <= 3): Unload._door_squeeze
    "door_stroke_timing": "contact",  # two-hand door stroke: "contact" = stock timing (default); "stroke" = gripped-stroke timing
    # (Unload._door_stroke_timed; door harness 7/7 vs stock 5/7, but full P5 episodes 2 door-short fails on 3 seeds stock passed: off)
    "boat_guess_xy": [-2.24, 0.99],   # taught: where P4c's push leaves the boat (push_to_x -2.24 +- 5 mm, lab); the pole camera re-measures it
    "recentre_max": 0.010,           # wrist-camera correction of the boat pose before the side-wall pinch, at most this far (m)
    "pull_arm": "right",
    "x_lip": -2.135,                  # boat centre after the pull: front 17 mm behind the entrance lip's edge (-2.068)
    # right-arm front-wall pinch (offline: furnace_unload check): lean toward the far (south) side, tilt into the furnace
    "pull_v": [0.0, 0.015, -0.015, 0.03, -0.03],   # along the wall (boat/bench y) from its middle
    "pull_lean_deg": [40, 35, 45, 30],
    "pull_tilt_deg": [30, 25, 20, 15],
    "pull_ysg": [1, -1],
    "pull_tip_depth": [0.008, 0.006, 0.010],       # pad point below the rim
    "pull_mode": "side",              # "front": front-wall straddle (6 mm, 30 deg: closes on nothing live); "side": side-wall pinch at its furnace end
    "side_u": [0.04, 0.042, 0.038],
    "side_pitch_deg": [55, 57, 53],
    "side_tip_depth": [0.010, 0.011, 0.012, 0.009],
    "pull_open": 0.012,               # per finger while straddling the wall (24 mm gap round a 4 mm wall)
    "pull_pre_up": [0.04, 0.03, 0.05, 0.022],      # straight down onto the wall from here (under the raised door)
    "pull_pre_back": [0.03, 0.022, 0.026],         # else back along the hand's own axis (cart B: the only reachable ones)
    "pull_lift": 0.0,                 # 0: the boat slides out along the hearth (pull on the pinched wall, no lift)
    "pull_set": 0.0015,               # set down: hand target this far above the hearth contact (soft loop sag)
    "retreat_up": 0.04,               # fingers up out of the boat after the release
    "retreat_out": [0.08, 0.06, 0.04],  # then out toward the room (lab +x)
    "lip_margin": 0.002,              # hand a few mm over the entrance lip / under the opening (conservative spheres)
    "contact_margin": -0.004,         # contact strokes: the sphere model over-covers the links (furnace.SET_DOWN_MARGIN)
    # left-arm y-wall pinch at the lip (furnace_unload check at cart B: pitch 60, south wall, 2 cm toward the room)
    "pinch_along": [0.0, 0.01, 0.02, 0.03, 0.035],  # >= 0: nearer the front corner the inner blade crosses the front wall; 0.03+ for a ball near the wall centre
    "lip_pitch_deg": [60, 65, 55, 50],
    "pick_pre_up": [0.06, 0.045, 0.035, 0.025],
    "carry_clear": 0.018,             # boat bottom above the hearth while it slides out
    "out_dx": [0.15, 0.12, 0.10, 0.08],  # slide out this far (live x_devlip2: from 0.10 out the carry plan started inside the margin)
    "staging_center": [-2.24, 0.368],  # bench spot the boat cools on (P4a/b's staging spot, free)
    "surface_z": 0.865,
    "set_above": 0.10,
    "set_yaw_deg": [0, 10, -10, 20, -20],
}


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


_FINGERS_TCP: dict = {}


def _finger_pts_tcp(model, fq: float) -> np.ndarray:
    """Both fingers' collision meshes sampled every 1 mm, open ``fq`` per finger, in the hand_tcp frame (cached)."""
    key = round(float(fq), 4)
    if key not in _FINGERS_TCP:
        from .robot_model import sample_triangles

        T = model.link_transforms(np.zeros(6), fq)
        Ti = np.linalg.inv(T[model.tcp_index])
        out = []
        for n in ("left_finger", "right_finger"):
            for V, F in model.collision_meshes(n):
                Vt = V @ T[model.link_index[n], :3, :3].T + T[model.link_index[n], :3, 3]
                out.append(np.concatenate(list(sample_triangles(Vt[F], 0.001))))
        P_ = np.concatenate(out)
        _FINGERS_TCP[key] = P_ @ Ti[:3, :3].T + Ti[:3, 3]
    return _FINGERS_TCP[key]


class Unload(_Phase):
    """P5: two-hand door lift; the right arm carries the boat out to the lip by its front wall; the left arm takes it
    from the lip to the bench by a side wall."""

    def __init__(self, bench, cfg: dict, *, stage_path):
        super().__init__(bench, cfg, stage_path=stage_path)
        self.uc = {**cfg.get("unload", {}), **UNLOAD}
        self.pull_arm = self.uc["pull_arm"]
        self.carry_arm = "left" if self.pull_arm == "right" else "right"
        self.boat_arm = self.carry_arm

    def _door_pick(self, side, aff_name, m, dz, load_kg):
        """FurnaceLoad._door_pick, retried with the IK seeded at the commanded tuck (live run 4 at cart B: the left
        arm's straight way in to door/aff_handle_r failed from the measured tuck, a few mrad off, while runs 1 and 3
        found it): measured start, then the tuck, then the tuck +-0.01 rad."""
        pk = super()._door_pick(side, aff_name, m, dz, load_kg)
        if pk is not None:
            return pk
        st = self.bench.refresh()
        real = self.bench.refresh
        rng = np.random.default_rng(7)
        for k in range(3):
            q_seed = np.asarray(self.home, float) + (rng.uniform(-0.01, 0.01, 6) if k else 0.0)
            fake = types.SimpleNamespace(left=st.left, right=st.right)
            setattr(fake, side, types.SimpleNamespace(q=q_seed, gripper=getattr(st, side).gripper))
            try:
                self.bench.refresh = lambda fake=fake: fake
            except AttributeError:
                return None
            try:
                pk = super()._door_pick(side, aff_name, m, dz, load_kg)
            finally:
                self.bench.refresh = real
            self.note("door_pick_retry", side=side, seed=k, ok=pk is not None)
            if pk is not None:
                return pk
        return self._door_pick_rr(side, aff_name, m, dz, load_kg)

    def _door_pick_rr(self, side, aff_name, m, dz, load_kg):
        """FurnaceLoad._door_pick with the straight way in traced by damped least-squares resolved-rate steps
        (Unload.rr_path) instead of planner IK: near the wrist singularity at the wedge the planner's line reports joint
        jumps (live _x_full1, right arm on door/aff_handle_l: pinch and stroke fine, 'no free way in')."""
        from .furnace import _tz

        c = self.aff(aff_name, m)[:3, 3]
        q0 = self._q(side)
        ck = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.014), "ignore_env": "fingers"}
        ck_o = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"}
        full = self._ck(side, door=False, avoid_balls=False, finger_q=0.024)
        pl = self.planners[side]
        why = []
        for b in np.radians([20, 40, 0, 60, -20]):
            for Yh in (LAT, -LAT):
                G = self.door_grasp_pose(c, b, Yh)
                q_g = pl.ik(G, q0, collision_kwargs=ck)
                if q_g is None:
                    why.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), "ik"))
                    continue
                path = pl.cartesian(q_g, self.door_grasp_pose(c + dz * UP, b, Yh), step=0.002, **ck)
                if path is None:
                    why.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), "stroke " + pl.last_status[:30]))
                    continue
                _, rep, _, _ = self.time_stroke(side, path, payload=load_kg, label="door stroke check")
                if not rep.ok:
                    why.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), "load"))
                    continue
                for back_d in (0.06, 0.04, 0.03):
                    back = self.rr_path(side, q_g, G.matrix @ _tz(-back_d), step=0.002, ck=ck_o)
                    if back is None:
                        why.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), f"rr back {back_d}"))
                        continue
                    with _Margin(self.checkers[side], 0.004):
                        free = not self.checkers[side].in_collision(np.asarray(back[-1]), **full)
                    if free:
                        self.note("door_pick_rr", side=side, aff=aff_name, pitch_deg=round(float(np.degrees(b))), yh=int(np.sign(Yh[1])), back_m=back_d,
                                  waypoints=len(back))
                        return b, Yh, q_g, [np.asarray(q, float) for q in back], c
                    why.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), f"rr back {back_d} not free"))
        self.note("door_pick_rr_failed", side=side, aff=aff_name, why=why[:20])
        return None

    # ------------------------------------------------------------------ helpers
    def _grip(self, side, label, position, **kw):
        """Executor.gripper + a note with its duration (the film cutter plays every motion at 1x)."""
        if position >= 0.005:  # opening: Executor.gripper's still test (< 2 mm per frame) ends a slow GPU opening early
            kw = {"vel_tol": 0.0003, **kw}
        g = self.ex.gripper(side, position, **kw)
        self.note("close" if position < 0.005 else "open", side=side, label=label, target=round(float(position), 4),
                  finger=round(float(g.info.get("position", 0.0)), 4), duration=round(g.t_end - g.t_start, 2))
        return g
    def _q(self, side) -> np.ndarray:
        return np.asarray(getattr(self.bench.refresh(), side).q, float)

    def nudge_path(self, side, q0, d, *, steps: int = 20, ck=None):
        """A dense joint path moving the TCP by ``d`` (bench frame, m) with its orientation held, by damped
        least-squares resolved-rate steps on a finite-difference Jacobian (for poses where the planner's IK does not
        converge to the nearby branch, e.g. near a wrist singularity). None if a waypoint collides under ``ck``."""
        m = self.models[side]
        q = np.asarray(q0, float).copy()
        T0 = m.tcp_pose(q).matrix
        path = [q.copy()]
        for i in range(1, steps + 1):
            Tt = T0.copy(); Tt[:3, 3] = T0[:3, 3] + np.asarray(d, float) * i / steps
            for _ in range(3):
                T = m.tcp_pose(q).matrix
                Rerr = Tt[:3, :3] @ T[:3, :3].T
                w = 0.5 * np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]])
                e = np.concatenate([Tt[:3, 3] - T[:3, 3], w])
                J = np.zeros((6, len(q)))
                for j in range(len(q)):
                    dq = np.zeros(len(q)); dq[j] = 1e-4
                    T2 = m.tcp_pose(q + dq).matrix
                    R2 = T2[:3, :3] @ T[:3, :3].T
                    J[:, j] = np.concatenate([T2[:3, 3] - T[:3, 3], 0.5 * np.array([R2[2, 1] - R2[1, 2], R2[0, 2] - R2[2, 0], R2[1, 0] - R2[0, 1]])]) / 1e-4
                lam = 1e-3
                q = q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            if ck is not None and self.checkers[side].in_collision(q, **ck):
                return None
            path.append(q.copy())
        T = m.tcp_pose(q).matrix
        if np.linalg.norm(T[:3, 3] - (T0[:3, 3] + np.asarray(d, float))) > 0.002:
            return None
        return np.asarray(path)

    def rr_path(self, side, q0, T_goal, *, step: float = 0.004, ck=None, tol: float = 0.002):
        """A dense joint path taking the TCP from FK(q0) to ``T_goal`` along a straight line, its orientation turned
        uniformly (axis-angle), by damped least-squares resolved-rate steps (no IK branch flips near the wrist
        singularity where ``planner.cartesian`` reports joint jumps). None if a waypoint collides under ``ck`` or the
        end is more than ``tol`` m / 2 deg off."""
        from scipy.spatial.transform import Rotation as Rot

        m = self.models[side]
        q = np.asarray(q0, float).copy()
        T0 = m.tcp_pose(q).matrix
        Tg = np.asarray(T_goal, float)
        rv = Rot.from_matrix(Tg[:3, :3] @ T0[:3, :3].T).as_rotvec()
        n = max(2, int(np.ceil(max(np.linalg.norm(Tg[:3, 3] - T0[:3, 3]) / step, np.linalg.norm(rv) / math.radians(1.5)))))
        path = [q.copy()]
        for i in range(1, n + 1):
            Tt = np.eye(4)
            Tt[:3, :3] = Rot.from_rotvec(rv * i / n).as_matrix() @ T0[:3, :3]
            Tt[:3, 3] = T0[:3, 3] + (Tg[:3, 3] - T0[:3, 3]) * i / n
            for _ in range(4):
                T = m.tcp_pose(q).matrix
                Re = Tt[:3, :3] @ T[:3, :3].T
                e = np.concatenate([Tt[:3, 3] - T[:3, 3], 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])])
                if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                    break
                J = np.zeros((6, len(q)))
                for j in range(len(q)):
                    dq = np.zeros(len(q)); dq[j] = 1e-4
                    T2 = m.tcp_pose(q + dq).matrix
                    R2 = T2[:3, :3] @ T[:3, :3].T
                    J[:, j] = np.concatenate([T2[:3, 3] - T[:3, 3], 0.5 * np.array([R2[2, 1] - R2[1, 2], R2[0, 2] - R2[2, 0], R2[1, 0] - R2[0, 1]])]) / 1e-4
                W = np.diag([1, 1, 1, 0.15, 0.15, 0.15])  # rad weighted like 15 cm: positions first
                Jw, ew = W @ J, W @ e
                q = q + Jw.T @ np.linalg.solve(Jw @ Jw.T + 2e-4 * np.eye(6), ew)
            if np.max(np.abs(q - path[-1])) > 0.25:  # a branch flip, not a small step
                return None
            if ck is not None and self.checkers[side].in_collision(q, **ck):
                return None
            path.append(q.copy())
        T = m.tcp_pose(q).matrix
        Re = Tg[:3, :3] @ T[:3, :3].T
        ang = math.degrees(math.acos(np.clip((np.trace(Re) - 1) / 2, -1, 1)))
        if np.linalg.norm(T[:3, 3] - Tg[:3, 3]) > tol or ang > 2.0:
            return None
        return np.asarray(path)

    def _tcp(self, side) -> np.ndarray:
        return self.models[side].tcp_pose(self._q(side)).matrix

    def lab_inv(self, p) -> np.ndarray:
        return (self.stage_T_world @ np.array([*p, 1.0]))[:3]

    def _lab_x(self, d: float) -> np.ndarray:
        """A displacement of ``d`` metres along lab +x (out of the furnace, toward the room), in the bench frame."""
        return self.lab((d, 0, 0)) - self.lab((0, 0, 0))

    def _shift(self, M, d) -> np.ndarray:
        M = np.array(M, float)
        M[:3, 3] += np.asarray(d, float)
        return M

    def _boat_T(self, xy, yaw=0.0) -> np.ndarray:
        """The boat (bottom centre) on the hearth at lab ``xy``, yaw in the bench frame."""
        return _T(_rz(float(yaw)), self.lab((float(xy[0]), float(xy[1]), self.fc["hearth_z"])))

    def _ball_in_boat(self, T_b, seen) -> np.ndarray | None:
        if seen.get("ball_xy") is None:
            return None
        return (np.linalg.inv(T_b) @ np.array([*self.lab((*seen["ball_xy"], self.fc["hearth_z"])), 1.0]))[:2]

    def _ck_held(self, side, T_bh=None, *, contact=False) -> dict:
        """Collision context for ``side`` with the boat in its hand (grasp ``T_bh``: hand in the boat frame) or
        none; the raised door as spheres; ``contact``: the fingers and the boat work against the hearth."""
        kw = {"other_spheres": self._other_spheres(side), "finger_q": 0.002}
        if T_bh is not None:
            saved, self.boat_grasp = self.boat_grasp, T_bh
            try:
                kw["attached"] = self._boat_spheres()
            finally:
                self.boat_grasp = saved
        kw["dynamic"] = self._door_spheres(self.joint("door_lift"))
        if contact:
            kw["ignore_env"] = "fingers"
        return kw

    def _fingers_vs_boat(self, side, T_bh, fq, ball_b=None) -> dict:
        """Exact finger meshes (1 mm samples, open ``fq``) of a grasp ``T_bh`` against the boat's walls and floor
        (the planner's finger spheres are coarse and contact strokes ignore the fingers vs the lab map): points
        inside a wall or the floor, the lowest point above the hearth, the clearance to the ball."""
        s, h, w = 0.5 * self.bc["size"], self.bc["height"], self.bc["wall"]
        F = _finger_pts_tcp(self.models[side], fq) @ T_bh[:3, :3].T + T_bh[:3, 3]
        x, y, z = F[:, 0], F[:, 1], F[:, 2]
        inside = (np.abs(x) <= s) & (np.abs(y) <= s) & (z <= h)
        cavity = (np.abs(x) < s - w) & (np.abs(y) < s - w) & (z > w)
        out = {"solid_pts": int((inside & ~cavity).sum()), "zmin_mm": round(1e3 * float(z.min()), 1)}
        if ball_b is not None:
            c = np.array([ball_b[0], ball_b[1], w + self.r])
            out["ball_mm"] = round(1e3 * float((np.linalg.norm(F - c, axis=1) - self.r).min()), 1)
        return out

    # ------------------------------------------------------------------ is the furnace where it was taught?
    def _station_frames(self) -> dict:
        """Live body frames (machine.list affordances, physics views: live under GPU) of the furnace (hearth centre)
        and its bench (top), bench frame."""
        ms = self._req("machine.list")
        out = {}
        for key, mid, aff in (("furnace", self.fc["machine"], "aff_hearth_centre"), ("bench", "bench_mobile_3", "aff_top")):
            m = next((x for x in ms if x["id"] == mid), None)
            T = None if m is None else next((a["T_world"] for k, a in m["affordances"].items() if k.endswith(aff)), None)
            if T is not None:
                out[key] = np.asarray(T, float)[:3, 3]
        return out

    def parallel(self, *a, **kw):
        lab = str(kw.get("label", ""))
        if lab.endswith(": pinch") or lab.endswith(": pinch again"):  # FurnaceLoad.pinch_wedges' door-wedge close
            kw = self._door_squeeze(kw)
        r = self._door_stroke_timed(kw) if lab.endswith(": door stroke, both arms") else None
        if r is None:
            r = super().parallel(*a, **kw)
        self._watch_station(lab)
        return r

    def _door_squeeze(self, kw) -> dict:
        """The door-wedge pinch's squeeze (motor N*m; FurnaceLoad: Anvil's default 0.8) from UNLOAD['door_squeeze_nm']
        (LAB_P5_DOOR_SQUEEZE overrides; dev A/B).

        Why 1.6 (p5shove, 2026-11-15): during the two-hand stroke each arm's soft position loop sags under the door's
        lift resistance, and the coupled compliance also pushes the door INTO the furnace (joint lag fit of production
        s3003: per hand ~7-13 N down + 11-18 N horizontal at the wedge). The pads carry both by friction; at 0.8 N*m
        (22.9 N per pad) that is at the pad-on-ABS friction limit, so the pads creep 7-17 mm up the wedges in stick-slip
        (the 'door short' stroke) and on GPU a slip of the squeezed mimic finger pair can release violently: the left
        finger flies open 14 -> 27-34 mm in one frame (the left wrist sags in twist, j1/j5/j6; the right arm only in
        pitch), the hands are thrown and the furnace moves 14-77 mm ('furnace still in place' after the door; production
        s3001 / s3002). Twice the squeeze doubles the friction margin: no creep, no burst. Applied only after the
        force-commanded close found BOTH pads on the wedge (pinch_wedges), well inside Anvil's safe 3 N*m."""
        import dataclasses
        import os

        tq = float(os.environ.get("LAB_P5_DOOR_SQUEEZE", self.uc.get("door_squeeze_nm", GRIPPER.feedforward_torque)))
        out = dict(kw)
        for s_ in ("left", "right"):
            g = kw.get(s_)
            if g is not None and dataclasses.is_dataclass(g) and getattr(g, "torque", None) is not None:
                out[s_] = dataclasses.replace(g, torque=tq)
        if tq != GRIPPER.feedforward_torque:
            self.note("door_squeeze", torque_nm=tq, squeeze_n=round(GRIPPER.squeeze(tq), 1))
        return out

    def _door_stroke_timed(self, kw) -> StepResult | None:
        """FurnaceLoad.move_door_both's two-hand door stroke, timed as a gripped stroke (Transfer.time_stroke: TCP peak
        <= 0.3 m/s, capacity-checked with each arm's half of the door load) instead of contact caps, both arms on one
        clock. Why: on GPU the LEFT gripper on its wedge stores energy while it squeezes (the mimic-follower pump,
        gpu-campaign 4.5) and releases it when the door first slips. With the contact-cap quintic (7.4 s for 0.3 m) the
        hands' lead builds so slowly that the stuck door breaks free only 1.3 s into the stroke; the later the burst
        after the squeeze, the bigger: production s3202 / s3000 burst 1.4-1.5 s after the pinch contact (door kicked
        17 mm, furnace 0.2-0.3 mm), s3201 1.7 s (hands thrown 24 mm sideways, furnace 17.5 mm), s3002 2.4 s (110 mm,
        furnace 77 mm), s3200 2.2 s (left lost the wedge, door short). A brisk stroke has the door moving ~0.4 s in.
        None = not applicable (the caller runs the stock contact-cap stroke)."""
        import os

        from openyam_bench.control.trajectory import Trajectory

        from .furnace import DOOR_LOAD_KG
        from .transfer import LineTo

        mode = os.environ.get("LAB_P5_DOOR_STROKE", str(self.uc.get("door_stroke_timing", "contact")))
        specs = {s_: kw.get(s_) for s_ in ("left", "right")}
        if mode != "stroke" or not all(isinstance(m, LineTo) for m in specs.values()):
            return None
        st = self.bench.refresh()
        trajs, info = {}, {}
        for s_, m in specs.items():
            pl = self.planners[s_]
            q0 = np.asarray(getattr(st, s_).q, float)
            ck = dict(m.ck or {})
            path = pl.cartesian(q0, m.pose, step=0.004, **ck)
            if path is None and "joint jump" in pl.last_status:
                path = pl.cartesian(q0, m.pose, step=0.0015, **ck)
            if path is None:
                self.note("door_stroke_fast_failed", side=s_, reason=pl.last_status[:60])
                return None
            traj, rep, tmode, tcp = self.time_stroke(s_, path, payload=DOOR_LOAD_KG / 2, label="door stroke")
            if tmode != "stroke" or not rep.ok:
                self.note("door_stroke_fast_failed", side=s_, reason=f"timing {tmode}: {str(getattr(rep, 'detail', ''))[:60]}")
                return None
            trajs[s_], info[s_] = traj, {"s": round(float(traj.duration), 2), "tcp_mps": tcp}
        D = max(float(tr.duration) for tr in trajs.values())
        for s_, tr in trajs.items():  # one clock: the quicker arm slowed to the slower one's duration (still within its caps)
            k = D / float(tr.duration)
            if k > 1.0 + 1e-9:
                trajs[s_] = Trajectory(np.asarray(tr.times, float) * k, tr.positions, None if tr.velocities is None else np.asarray(tr.velocities, float) / k)
        self.note("door_stroke_fast", arms=info, synced_s=round(D, 2))
        return super().parallel(left=trajs["left"], right=trajs["right"], label=kw["label"])

    def plan_and_go(self, *a, **kw):
        if str(kw.get("label", "")).endswith("let go (joint move)"):
            r = self._let_go_line(a[0], kw.get("ck"))
            if r is not None:
                self._watch_station(kw.get("label", ""))
                return r
        r = super().plan_and_go(*a, **kw)
        self._watch_station(kw.get("label", ""))
        return r

    def _let_go_line(self, side, ck):
        """FurnaceLoad.move_door_both's fallback after a let-go at the top of the door stroke is a free joint move to
        an IK solution 7 cm back, often 2.5 rad of base turn in 0.45 s right beside the raised door (live _x_full4: the
        furnace moved 19 mm in that let-go; _x_door1: 0.9 mm). Instead: straight back along the fingers, traced by
        resolved-rate steps (no IK branch flips at the wrist singularity), contact timing. None if no such line."""
        from .capacity import CAPS, check_trajectory
        from .transfer import smooth_path_time

        T = self._tcp(side)
        # shortest first: near the singularity 7 cm takes 6 s at contact caps (_gpu_s1), and with the door up the
        # furnace + bench creep ~0.05 mm/s on GPU (station_watch), so every second counts toward the 3 mm limit
        for d in (0.04, 0.05, 0.07):
            P_ = self.rr_path(side, self._q(side), T @ _tz(-d), step=0.002, ck=ck)
            if P_ is None:
                continue
            traj = smooth_path_time(P_, CAPS.vmax_slow, CAPS.amax_slow)
            rep = check_trajectory(self.models[side], traj, payload_mass=0.0, theta0=self.ex.monitors[side].theta)
            self.note("linear", label="open the door: fingers straight back off the wedge", side=side, waypoints=len(P_), back_m=d,
                      duration=round(float(traj.duration), 2), capacity_ok=rep.ok, timing="contact")
            if rep.ok:
                return self.ex.follow(side, traj)
        # no line back (live s3000 / s3201, the left arm on handle_r: at the top of the stroke it is near the wrist
        # singularity and every line back folds the hand onto link3, sphere-model self-collision 2.6-3.4 cm out; offline
        # from the recorded joints, also toward the room or up): the caller's fallback is then a 2.5 rad joint move in
        # 0.5 s beside the raised door (s3201: furnace 17.5 mm, a station-rule failure). Instead straight DOWN along the
        # door face: the open fingers (48 mm round the 28 mm wedge) slide off the 80 mm tall wedge, pinched at its
        # middle, past its bottom and the door's (13 cm: the next free-space plan starts clear of the door spheres,
        # 23-26 mm; at 7 cm they still overlap the fingers 15-19 mm and plan_and_go's escape would go back UP);
        # ~1 rad of joint motion, self clearance 16 mm (offline, both recorded states; any line back from there still
        # folds onto link3).
        q = self._q(side)
        ck_free = self._ck(side, avoid_balls=False)
        for dz in (0.13, 0.15, 0.11):
            T1 = np.array(T, float)
            T1[:3, 3] -= dz * UP
            P_ = self.rr_path(side, q, T1, step=0.002, ck=ck)
            if P_ is None or self.checkers[side].in_collision(P_[-1], **ck_free):
                continue
            traj = smooth_path_time(P_, CAPS.vmax_slow, CAPS.amax_slow)
            rep = check_trajectory(self.models[side], traj, payload_mass=0.0, theta0=self.ex.monitors[side].theta)
            self.note("linear", label="open the door: fingers straight down off the wedge", side=side, waypoints=len(P_), down_m=dz,
                      duration=round(float(traj.duration), 2), capacity_ok=rep.ok, timing="contact")
            if rep.ok:
                return self.ex.follow(side, traj)
        self.note("let_go_line_failed", side=side)
        return None

    def linear(self, *a, **kw):
        r = super().linear(*a, **kw)
        self._watch_station(kw.get("label", ""))
        return r

    def _watch_station(self, label):
        """Debug only (LAB_DEBUG_GT): the furnace / bench shift after every arm move, to find the move that shoves them."""
        if not self._dbg() or not getattr(self, "_frames0", None):
            return
        now = self._station_frames()
        self.note("station_watch", label=label, moved_mm={k: round(1e3 * float(np.linalg.norm(now[k] - self._frames0[k])), 1) for k in now if k in self._frames0})

    def station_moved(self, label: str) -> StepResult:
        """The robot's lab map and taught points assume the furnace and bench_mobile_3 stand still: compare their live
        frames with the start of the run; > 3 mm = stop (a stale map around the 278 mm opening is unsafe)."""
        if not hasattr(self, "_frames0"):
            self._frames0 = self._station_frames()
            return StepResult(True, "")
        now = self._station_frames()
        mv = {k: round(1e3 * float(np.linalg.norm(now[k] - self._frames0[k])), 1) for k in now if k in self._frames0}
        self._station_last = mv
        if mv and max(mv.values()) > 3.0:
            self.note("station_moved", label=label, moved_mm=mv)
            return StepResult(False, f"{label}: the furnace / its bench moved {mv} mm since the start (lab map stale)")
        return StepResult(True, "", info={"moved_mm": mv})

    # ------------------------------------------------------------------ boat: perception
    def perceive_mouth(self, near_xy) -> dict | None:
        """The boat on the hearth from the pole camera (looking under the raised door): its rim (FurnaceLoad's
        observe_boat_in_mouth) and the densetone in it (a 28 mm sphere on the boat floor)."""
        self.caption("pole camera: where are the boat and the ball?", cam="top")
        self.ex.settle(0.15)
        fr = self.read_fresh("top")
        pts, _ = P.deproject(fr)
        hz = self.fc["hearth_z"]
        c = self.lab((near_xy[0], near_xy[1], hz))
        m = (np.abs(pts[:, 0] - c[0]) < 0.15) & (np.abs(pts[:, 1] - c[1]) < 0.12) & (np.abs(pts[:, 2] - c[2]) < 0.06)
        hm = P.height_map(pts[m], c[:2], 0.14, res=0.002)
        box = P.find_box(hm, table_z=c[2], size=self.bc["size"], height=self.bc["height"])
        if box is None:
            self.note("perceive_boat_mouth", boat=None, gt_boat=self.gt_boat() if self._dbg() else None)
            return None
        lab = self.lab_inv([box["xy"][0], box["xy"][1], c[2]])
        yaw = (box["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        floor = P.Plane(normal=np.array([0, 0, 1.0]), d=-(c[2] + 0.004), inliers=0, z_at=c[2] + 0.004)
        inb = m & (np.abs(pts[:, 0] - box["xy"][0]) < 0.046) & (np.abs(pts[:, 1] - box["xy"][1]) < 0.046)
        balls = [b for b in P.detect_spheres(pts[inb], self.r, support=floor, rng=np.random.default_rng(1)) if b.inliers >= 12]
        ball = self.lab_inv(balls[0].center)[:2] if balls else None
        out = {"xy": lab[:2], "yaw": float(yaw), "seen": box["seen"], "ball_xy": ball}
        self.note("perceive_boat_mouth", camera="top", lab_xy=np.round(lab[:2], 4).tolist(), yaw_deg=round(float(np.degrees(yaw)), 1),
                  seen=box["seen"], ball_lab_xy=None if ball is None else np.round(ball, 4).tolist(),
                  gt_boat=self.gt_boat() if self._dbg() else None)
        return out

    @staticmethod
    def _dbg() -> bool:
        from .furnace import _DEBUG

        return _DEBUG

    # ------------------------------------------------------------------ boat: front-wall pinch, out to the lip
    def pull_grasps(self, ball_b=None):
        if self.uc.get("pull_mode", "front") == "side":
            yield from self.side_pull_grasps(ball_b)
            return
        yield from self.front_pull_grasps(ball_b)

    def side_pull_grasps(self, ball_b=None):
        """Pinch across a side (y) wall near its FURNACE-side end (boat x ``u`` > 0), the hand pitched ``phi`` from
        top-down toward the furnace with its wrist camera up (hand x toward the furnace and up): the only hand roll
        that clears the 278 mm opening's floor, and at u >= 3.5 cm its slanted blades (they run ~80 mm back toward the
        room from the pads) stay inside the boat. For a slide along the hearth, not a lift (the boat's centre of mass
        is u behind the pinch). Hand in the boat frame; key (u, phi, wall y, tip depth)."""
        s, h = 0.5 * self.bc["size"], self.bc["height"]
        wc = s - 0.5 * self.bc["wall"]
        walls = self.uc.get("side_walls", [wc, -wc])
        for uu in self.uc["side_u"]:
            for phi_d in self.uc["side_pitch_deg"]:
                for wy in walls:
                    for td in self.uc["side_tip_depth"]:
                        phi = math.radians(phi_d)
                        Zh = math.cos(phi) * -UP + math.sin(phi) * FWD
                        Xh = -np.cross(LAT, Zh)
                        tip = np.array([uu, wy, h - td])
                        yield (uu, phi_d, round(float(wy), 3), td, -1), frame(Xh, Zh, tip - PAD_X * Xh - TIP_BELOW_TCP * Zh).matrix

    def front_pull_grasps(self, ball_b=None):
        """Pinch across the boat's front (room-side) wall, like tongs: one finger inside the boat, one outside, the
        pinch axis along the boat's x (``ysg``: which way the hand's y points), the hand leaning ``a`` deg toward the
        side away from the pull arm and tilted ``t`` deg into the furnace (``t`` > 0 turns the pinch axis off the wall
        normal by ``t``). ``v``: where along the wall (boat y). Hand in the boat frame."""
        s, h, w = 0.5 * self.bc["size"], self.bc["height"], self.bc["wall"]
        xc = -(s - 0.5 * w)  # boat frame x = into the furnace: the front wall is at -x
        armside = 1.0 if self.pull_arm == "left" else -1.0  # bench y of the arm's side (left arm: bench +y)
        for v in self.uc["pull_v"]:
            for a_d in self.uc["pull_lean_deg"]:
                for t_d in self.uc["pull_tilt_deg"]:
                    for ysg in self.uc["pull_ysg"]:
                        for td in self.uc["pull_tip_depth"]:
                            a, t = math.radians(a_d), math.radians(t_d)
                            Zh = math.cos(a) * -UP - armside * math.sin(a) * LAT
                            Zh = Zh * math.cos(t) + FWD * math.sin(t)
                            Zh /= np.linalg.norm(Zh)
                            Yh = ysg * FWD - np.dot(ysg * FWD, Zh) * Zh
                            Yh /= np.linalg.norm(Yh)
                            Xh = np.cross(Yh, Zh)
                            tip = np.array([xc, v, h - td])
                            yield (v, a_d, t_d, ysg, td), frame(Xh, Zh, tip - PAD_X * Xh - TIP_BELOW_TCP * Zh).matrix

    def plan_pull(self, T_b, ball_b=None, *, q0=None, x_to=None):
        """Front-wall pinch on the boat at ``T_b`` (bench frame, on the hearth) + lift + straight out to lab x
        ``x_to`` (boat centre) + set down + let go + fingers up and out. Every stroke a straight Cartesian line,
        checked with the boat in the hand; the fingers' exact meshes checked against the boat and the ball."""
        side = self.pull_arm
        pl = self.planners[side]
        q0 = self._q(side) if q0 is None else np.asarray(q0, float)
        x_to = float(self.uc["x_lip"]) if x_to is None else float(x_to)
        bl = self.lab_inv(T_b[:3, 3])
        pull = x_to - float(bl[0])
        lift, set_ = float(self.uc["pull_lift"]), float(self.uc["pull_set"])
        bs = self._box_spheres(T_b)
        door = self._ck(side, avoid_balls=False, finger_q=0.012)["dynamic"]
        tries = []
        with _Margin(self.checkers[side], float(self.uc["lip_margin"])):
            for key, T_bh in self.pull_grasps(ball_b):
                # the fingers open as wide as the ball lets them: the inner finger's blade lies over the boat floor
                # along the whole wall (pitch 55 deg), so a ball within ~5 mm of the wall's centre line needs it
                # opened less (open 6 mm: still 4 mm either side of the 4 mm wall)
                for fq in self.uc.get("pull_open_try", [float(self.uc["pull_open"]), 0.010, 0.008, 0.006]):
                    geo = self._fingers_vs_boat(side, T_bh, fq, ball_b)
                    if not (geo["solid_pts"] or geo["zmin_mm"] < 2.0 or geo.get("ball_mm", 99) < 4.0):
                        break
                if geo["solid_pts"] or geo["zmin_mm"] < 2.0 or geo.get("ball_mm", 99) < 4.0:
                    tries.append((*key, "fingers", geo))
                    continue
                geo["open_mm"] = round(1e3 * fq, 1)
                ck_c = {**self._ck(side, avoid_balls=False, finger_q=fq), "ignore_env": "fingers"}
                ck_o = self._ck(side, avoid_balls=False, finger_q=fq)
                g = T_b @ T_bh
                # the boat's walls as obstacles for the reach, except the wall segment the fingers straddle
                tip_w = (T_b @ np.array([*(T_bh[:3, 3] + PAD_X * T_bh[:3, 0] + TIP_BELOW_TCP * T_bh[:3, 2]), 1.0]))[:3]
                keep = np.linalg.norm(bs[0] - tip_w, axis=1) > 0.07
                ck_t = {**ck_o, "dynamic": (np.concatenate([door[0], bs[0][keep]]), np.concatenate([door[1], bs[1][keep]]))}
                qg = None
                for seed in (q0, np.asarray(self.home, float)):
                    qg = pl.ik(Pose.from_matrix(g), seed, collision_kwargs=ck_c)
                    if qg is not None:
                        break
                if qg is None:
                    tries.append((*key, "pinch", pl.last_status[:40]))
                    continue
                down, q_pre, why = None, None, ""
                # pre-grasp straight above the pinch, else back along the hand's own axis (the fingers slide in along
                # themselves; at cart B the vertical pre-grasps all collide or have no IK, the hand-axis ones 22-30 mm
                # back reach: offline /tmp/p5u/preB.py)
                for T_pre, hp in [(_tz_world(g, hp), hp) for hp in self.uc["pull_pre_up"]] + \
                                 [(g @ _tz(-hp), -hp) for hp in self.uc.get("pull_pre_back", [0.03, 0.022, 0.026])]:
                    q_pre = pl.ik(Pose.from_matrix(T_pre), qg, collision_kwargs=ck_o)
                    if q_pre is None:
                        why = f"pre {hp}: {pl.last_status[:40]}"
                        continue
                    q_pre = _wrap_to(q_pre, q0)  # same pose, the angles nearest the arm's start (plan_unload)
                    down = pl.cartesian(q_pre, Pose.from_matrix(g), step=0.003, **ck_c)
                    if down is not None:
                        break
                    why = f"down {hp}: {pl.last_status[:40]}"
                if down is None:
                    tries.append((*key, why))
                    continue
                g_up = _tz_world(g, lift)
                g_out = self._shift(g_up, self._lab_x(pull))
                g_set = _tz_world(g_out, set_ - lift) if lift > 0 else g_out
                ckh = self._ck_held(side, T_bh, contact=True)
                p_up = pl.cartesian(down[-1], Pose.from_matrix(g_up), step=0.003, **ckh) if lift > 0 else [down[-1]]
                p_out = pl.cartesian(p_up[-1], Pose.from_matrix(g_out), step=0.003, **ckh) if p_up is not None else None
                p_set = (pl.cartesian(p_out[-1], Pose.from_matrix(g_set), step=0.003, **ckh) if lift > 0 else [p_out[-1]]) if p_out is not None else None
                if p_set is None:
                    tries.append((*key, "carry out", pl.last_status[:40]))
                    continue
                g_r = _tz_world(g_set, float(self.uc["retreat_up"]))
                p_r = pl.cartesian(p_set[-1], Pose.from_matrix(g_r), step=0.003, **ck_c)
                if p_r is None:
                    tries.append((*key, "fingers up", pl.last_status[:40]))
                    continue
                T_b2 = self._shift(T_b, self._lab_x(pull))
                ck_o2 = self._ck(side, avoid_balls=False, finger_q=fq)
                bs2 = self._box_spheres(T_b2)
                ck_o2["dynamic"] = (np.concatenate([ck_o2["dynamic"][0], bs2[0]]), np.concatenate([ck_o2["dynamic"][1], bs2[1]]))
                p_away, g_away = None, None
                for d_out in self.uc["retreat_out"]:
                    g_away = self._shift(g_r, self._lab_x(d_out))
                    p_away = pl.cartesian(p_r[-1], Pose.from_matrix(g_away), step=0.003, **{**ck_o2, "ignore_env": "fingers"})
                    if p_away is not None:
                        break
                if p_away is None:
                    tries.append((*key, "out of the mouth", pl.last_status[:40]))
                    continue
                # the reach to the pre-grasp: the boat's walls (away from the straddled corner) as obstacles if the
                # pre-grasp clears them, else the lab map + door only (the pre-grasp hovers 2-5 cm over the rim)
                ck_reach = ck_t if not self.checkers[side].in_collision(np.asarray(q_pre), **ck_t) else ck_o
                return {"key": key, "fq": fq, "pull": pull, "geo": geo, "T_bh": T_bh, "q_pre": q_pre, "g": g, "g_up": g_up, "g_out": g_out,
                        "g_set": g_set, "g_r": g_r, "g_away": g_away, "ck_o": ck_reach, "ck_c": ck_c, "T_b2": T_b2,
                        "paths": {"down": down, "up": p_up, "out": p_out, "set": p_set, "r": p_r, "away": p_away}}, tries
        return None, tries

    def pull_to_lip(self, seen) -> StepResult:
        """Right arm: pinch the front wall, lift the boat a few mm, carry it straight out to the lip, set it down,
        let go, fingers up and out of the mouth. The left arm parks at the same time as the reach."""
        side, other = self.pull_arm, self.carry_arm
        T_b = self._boat_T(seen["xy"], seen["yaw"])
        ball_b = self._ball_in_boat(T_b, seen)
        plan, tries = self.plan_pull(T_b, ball_b)
        if plan is None:
            self.note("pull_tries", tries=tries[:60])
            return StepResult(False, "no front-wall pinch reaches the boat and carries it out to the lip")
        T_bh = plan["T_bh"]
        mode = self.uc.get("pull_mode", "front")
        roll = mode == "side" and bool(self.uc.get("roll_ball", True)) and self.need_roll(T_b, ball_b)
        names = ("u", "pitch_deg", "wall_y", "tip_depth", "roll") if mode == "side" else ("along", "lean_deg", "tilt_deg", "ysg", "tip_depth")
        self.note("pull_plan", side=side, mode=mode, grasp=dict(zip(names, plan["key"])), pull_m=round(plan["pull"], 4),
                  boat_lab=np.round(np.asarray(seen["xy"], float), 4).tolist(), fingers=plan["geo"])
        fq = float(plan.get("fq", self.uc["pull_open"]))
        wn = "side wall" if mode == "side" else "front wall"
        self.caption("right hand into the mouth, left hand parks", cam=f"wrist_{side[0]}")
        lm = float(self.uc["lip_margin"])
        with _Margin(self.checkers[side], lm):
            r = self.parallel(**{side: JointGoal(plan["q_pre"], ck=plan["ck_o"], timeout=10.0, slow=True, label="right hand over the boat's wall"),
                                 other: JointGoal(np.asarray(self.home, float), ck=self._ck(other, avoid_balls=False), label="left hand parks")},
                              label="right hand in, left hand parks")
            if not r.ok:
                self.note("parallel_fallback", reason=r.reason)
                self.park_side(other)
                # contact-cap timing: at full stretch a fast reach lags 0.05-0.08 rad and the hand brushes the boat
                r = self.plan_and_go(side, plan["q_pre"], label="right hand over the boat's front wall", ck=plan["ck_o"], timeout=10.0, slow=True)
                if not r.ok:
                    return r
            self._grip(side, "right hand: open astride the wall", fq, max_time=1.5)
            self.ex.settle(0.3)  # the soft position loop converges over the boat before the camera read and the descent
            if self.uc.get("pull_mode", "front") == "side":
                d = self.wall_recentre(side, T_b, plan)
                if np.linalg.norm(d) > 1e-4:
                    for k in ("g", "g_up", "g_out", "g_set"):
                        plan[k] = self._shift(plan[k], d)
                    plan["paths"]["down"] = None
            self.caption(f"fingers astride the boat's {wn} (no tongs: the Anvil fingers pinch the 4 mm wall)", cam=f"wrist_{side[0]}")
            # contact strokes on the sphere model's contact margin: the hand ends the reach a few mm off its plan
            # (soft position loop) and the conservative spheres over-cover the links (furnace.SET_DOWN_MARGIN)
            self.checkers[side].margin = float(self.uc["contact_margin"])
            if plan["paths"]["down"] is not None:
                r = self.follow_path(side, plan["paths"]["down"], label="front wall: fingers down astride it")
            else:  # re-centred on the wall the wrist camera measured: a straight line at contact caps
                r = self.linear(side, Pose.from_matrix(plan["g"]), label="front wall: fingers down astride it", ck=plan["ck_c"])
            if not r.ok:
                return r
            self.caption(f"pinch the {wn} (Anvil gripper law)")
            gr = self._grip(side, f"right hand: pinch the {wn}", self.desc.arms[side].gripper.closed, torque=GRIPPER.feedforward_torque, max_time=2.0, speed=0.02)
            gc = grip_check(self.mass, float(self.bc.get("mu", 0.45)), torque=GRIPPER.feedforward_torque)
            self.note("front_pinch", finger=round(gr.info["position"], 4), effort=round(gr.info["effort"], 3),
                      squeeze_N=round(gc["squeeze_N"], 2), required_N=round(gc["required_N"], 2), gt_boat=self.gt_boat() if self._dbg() else None)
            if gr.info["position"] < 0.0005:  # closed past the 4 mm wall: nothing between the pads
                self._grip(side, "right hand: reopen", fq, max_time=0.6)
                return StepResult(False, f"{wn} not between the pads (fingers {2e3 * gr.info['position']:.1f} mm)")
            self.boat_grasp = T_bh
            self.caption(f"lift the boat off the hearth and carry it {plan['pull'] * 100:.0f} cm out to the mouth" if float(self.uc["pull_lift"]) > 0 else
                         f"pull the boat {plan['pull'] * 100:.0f} cm straight out along the hearth, front over the lip")
            lifted = float(self.uc["pull_lift"]) > 0
            r = self.linear(side, Pose.from_matrix(plan["g_up"]), holding=True, label="boat: lift off the hearth", stroke=True, payload=self.mass,
                            ck=self._ck_held(side, T_bh, contact=True)) if lifted else StepResult(True, "")
            if r.ok:
                r = self.linear(side, Pose.from_matrix(plan["g_out"]), holding=True, label="boat: out to the lip", stroke=True, payload=self.mass,
                                ck=self._ck_held(side, T_bh, contact=True))
            g2 = getattr(self.bench.refresh(), side).gripper
            self.note("pulled", ok=r.ok, reason=r.reason, finger=round(g2.position, 4), gt_boat=self.gt_boat() if self._dbg() else None)
            if r.ok and lifted:
                self.caption("set the boat down at the mouth")
                r = self.linear(side, Pose.from_matrix(plan["g_set"]), holding=True, label="boat: set down at the lip", ck=self._ck_held(side, T_bh, contact=True))
            if r.ok and roll:
                self.roll_ball_clear(side, T_b, T_bh, ball_b, plan)
            self.ex.settle(0.2)
            self.caption(f"let go of the {wn}")
            self._grip(side, f"right hand: let go of the {wn}", fq, max_time=0.8)
            self.boat_grasp = None
            self.ex.settle(0.3)
            self.note("pull_released", gt_boat=self.gt_boat() if self._dbg() else None)
            self.caption("fingers up and out of the mouth")
            r2 = self.linear(side, Pose.from_matrix(_tz_world(self._tcp(side), float(self.uc["retreat_up"]))), label="right hand: fingers up", ck=plan["ck_c"])
            if r2.ok:
                g_now = self._tcp(side)
                for d_out in self.uc["retreat_out"]:
                    if self.linear(side, Pose.from_matrix(self._shift(g_now, self._lab_x(d_out))), label="right hand: out of the mouth",
                                   ck={**self._ck(side, avoid_balls=False, finger_q=fq), "ignore_env": "fingers"}).ok:
                        break
            else:
                self.note("fingers_up_failed", reason=r2.reason)
        return r

    def need_roll(self, T_b, ball_b) -> bool:
        """Before the pull (both arms at their start poses): would the ball, where the pole camera sees it, block every
        lip pick that a ball rolled against the -y wall would not? (Assumes it rides along in the slide: live _x_dh2
        moved it < 2 mm in the boat.)"""
        if ball_b is None:
            return False
        x_lip = float(self.uc["x_lip"])
        T_lip = self._shift(T_b, self._lab_x(x_lip - float(self.lab_inv(T_b[:3, 3])[0])))
        if self.plan_unload(T_lip, np.asarray(ball_b, float))[0] is not None:
            return False
        ok = self.plan_unload(T_lip, np.array([float(ball_b[0]), -0.025]))[0] is not None
        self.note("roll_ball_needed", ok=ok, ball_boat_mm=np.round(1e3 * np.asarray(ball_b), 1).tolist())
        return ok

    def roll_ball_clear(self, side, T_b, T_bh, ball_b, plan) -> None:
        """Seed sensitivity: the left hand's lip pick pinches the boat's +y wall (bench) and its inner finger needs the
        ball >~ 3 cm from that wall. If the perceived ball would block every lip pick but a ball rolled toward the -y wall
        would not, tilt the boat with the hand still on its -y wall: turn it about its -y bottom edge (the +y side rises
        ~1.5 cm, the -y edge stays on the hearth), hold while the ball rolls downhill toward the -y wall, turn back."""
        m = self.models[side]
        T_tcp = m.tcp_pose(self._q(side)).matrix
        Tb_now = T_tcp @ np.linalg.inv(T_bh)  # where the boat is, from the hand holding it
        s_ = 0.5 * self.bc["size"]
        piv = Tb_now @ _T(np.eye(3), [0.0, -s_ if float(plan["key"][2]) < 0 else s_, 0.0])
        sgn = 1.0 if float(plan["key"][2]) < 0 else -1.0
        ck = {**self._ck(side, avoid_balls=False, finger_q=0.002), "ignore_env": "fingers"}
        a = math.radians(float(self.uc.get("roll_deg", 9.0)))
        Rx = np.eye(4)
        Rx[1:3, 1:3] = [[math.cos(sgn * a), -math.sin(sgn * a)], [math.sin(sgn * a), math.cos(sgn * a)]]
        T_up = piv @ Rx @ np.linalg.inv(piv) @ T_tcp
        self.caption("tilt the boat: the densetone rolls away from the side wall the other hand will pinch")
        with _Margin(self.checkers[side], float(self.uc["contact_margin"])):
            path = self.rr_path(side, self._q(side), T_up, step=0.002, ck=ck)
            if path is None:
                self.note("roll_ball_failed", reason="no tilt path")
                return
            from .capacity import CAPS, check_trajectory
            from .transfer import smooth_path_time

            for P_, lab in ((path, "boat: tilt (ball rolls clear)"), (None, "boat: level again")):
                if P_ is None:
                    P_ = self.rr_path(side, self._q(side), T_tcp, step=0.002, ck=ck)
                    if P_ is None:
                        self.note("roll_ball_failed", reason="no way back level")
                        return
                traj = smooth_path_time(P_, CAPS.vmax_slow, CAPS.amax_slow)
                rep = check_trajectory(m, traj, payload_mass=self.mass, theta0=self.ex.monitors[side].theta if self.ex else None)
                self.note("linear", label=lab, side=side, waypoints=len(P_), duration=round(float(traj.duration), 2), capacity_ok=rep.ok, timing="contact")
                if not rep.ok or not self.ex.follow(side, traj).ok:
                    return
                if P_ is path:
                    self.ex.settle(0.6)
                    self.note("ball_rolled", gt_boat=self.gt_boat() if self._dbg() else None)
        self.ex.settle(0.2)

    def wall_recentre(self, side, T_b, plan) -> np.ndarray:
        """The side-wall pinch, closed-loop: the pull hand's wrist camera (FK extrinsics) at the pre-grasp sees the rims
        near the pinch; the side wall's rim top (its y and height) and the furnace-end wall's rim (its x) in the planned
        boat frame give the boat's offset from the pole camera's estimate. Returns that offset (bench frame, each
        component clipped to ``recentre_max``) to shift the pinch and the strokes by."""
        u_, wy = float(plan["key"][0]), float(plan["key"][2])
        s, h, w = 0.5 * self.bc["size"], self.bc["height"], self.bc["wall"]
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.45)
        Ti = np.linalg.inv(T_b)
        pb = pts @ Ti[:3, :3].T + Ti[:3, 3]
        rim = np.abs(pb[:, 2] - h) < 0.004
        ms = rim & (np.abs(pb[:, 0] - u_) < 0.03) & (np.abs(pb[:, 1] - wy) < 0.02)
        xb = s - 0.5 * w
        mb = rim & (np.abs(pb[:, 0] - xb) < 0.015) & (np.abs(pb[:, 1]) < s - 0.012)
        off = np.zeros(3)
        if ms.sum() >= 30:
            off[1] = float(np.median(pb[ms, 1])) - wy
            off[2] = float(np.median(pb[ms, 2])) - h
        if mb.sum() >= 30:
            off[0] = float(np.median(pb[mb, 0])) - xb
        lim = float(self.uc.get("recentre_max", 0.010))
        off_c = np.clip(off, -lim, lim)
        d = T_b[:3, :3] @ off_c
        self.note("wall_recentre", side=side, n_side=int(ms.sum()), n_back=int(mb.sum()), boat_offset_mm=np.round(1e3 * off, 1).tolist(),
                  shift_mm=np.round(1e3 * d, 1).tolist(), gt_boat=self.gt_boat() if self._dbg() else None)
        return d

    # ------------------------------------------------------------------ boat: wall pinch at the lip, to the bench
    def wall_grasps(self, ball_b=None):
        """FurnaceLoad.boat_grasps (y-wall pinch, hand pitched toward the furnace, hand y = +bench y: the slanted
        blades' pads at the bottom of the fingers) at ``pinch_along`` positions along the wall; with the ball's
        position in the boat frame known, only the grasps whose inner finger keeps clear of it."""
        s, h = 0.5 * self.bc["size"], self.bc["height"]
        wc = s - 0.5 * self.bc["wall"]
        for u in self.uc["pinch_along"]:
            for phi in np.radians(self.uc["lip_pitch_deg"]):
                Zh = math.cos(phi) * -UP + math.sin(phi) * FWD
                Xh = np.cross(LAT, Zh)
                for wy in (wc, -wc):
                    if ball_b is not None:
                        inner = np.array([u, wy - np.sign(wy) * 0.012])  # inner finger body ~8 mm inside the wall
                        if np.linalg.norm(np.asarray(ball_b[:2]) - inner) < 0.014 + 0.016:
                            continue
                    tip = np.array([u, wy, h - self.bc["tip_depth"]])
                    yield round(float(np.degrees(phi))), wy, u, frame(Xh, Zh, tip - PAD_X * Xh - TIP_BELOW_TCP * Zh).matrix

    def _stage_T(self) -> np.ndarray:
        sx, sy = self.uc["staging_center"]
        return _T(np.eye(3), self.lab((sx, sy, float(self.uc["surface_z"]))))

    def plan_unload(self, T_b, ball_b=None, *, q0=None):
        """Pinch + lift + slide out + set-down plan for the carry arm. ``T_b``: the boat (bottom centre) at the lip."""
        side = self.carry_arm
        pl = self.planners[side]
        q0 = self._q(side) if q0 is None else q0
        cc = float(self.uc["carry_clear"])
        T_st = self._stage_T()
        tries = []
        ck_c = {**self._ck(side, avoid_balls=False, finger_q=0.012), "ignore_env": "fingers"}
        lip = _Margin(self.checkers[side], float(self.uc["lip_margin"]))  # the hand a few mm over the lip
        for phi, wy, u, T_bh in self.wall_grasps(ball_b):
            geo = self._fingers_vs_boat(side, T_bh, 0.012, ball_b)
            if geo["solid_pts"] or geo["zmin_mm"] < 2.0 or geo.get("ball_mm", 99) < 3.0:
                tries.append((phi, round(wy, 3), u, "fingers", geo))
                continue
            lip.__enter__()
            qg = pl.ik(Pose.from_matrix(T_b @ T_bh), q0, collision_kwargs=ck_c)
            if qg is None:
                qg = pl.ik(Pose.from_matrix(T_b @ T_bh), np.asarray(self.home, float), collision_kwargs=ck_c)
            if qg is None:
                lip.__exit__()
                tries.append((phi, round(wy, 3), u, "pick", pl.last_status))
                continue
            q_pre, q_dn = None, None
            for hp in self.uc["pick_pre_up"]:  # under the opening's top edge
                q_pre = pl.ik(Pose.from_matrix(_tz_world((T_b @ T_bh), hp)), qg, collision_kwargs=self._ck(side, avoid_balls=False, finger_q=0.012))
                if q_pre is not None:
                    # the IK unwraps toward its seed qg, which can sit on another branch (base turned ~pi the other
                    # way): live s3000/s3100 got j4 4.49 / j6 -4.07 rad, 2 pi from where the tucked arm can unwind them,
                    # and the reach to it found no path in 45 + 75 s (offline: 3 of 3 seeds fail; the same pose wrapped
                    # next to the start plans in 4 iterations). Same pose, the angles nearest the arm's start.
                    q_pre = _wrap_to(q_pre, q0)
                    dn = pl.cartesian(q_pre, Pose.from_matrix(T_b @ T_bh), step=0.004, **ck_c)
                    if dn is not None:
                        q_dn = np.asarray(dn[-1], float)  # where the live descent from q_pre ends (its branch)
                        break
                q_pre = None
            if q_pre is None:
                lip.__exit__()
                tries.append((phi, round(wy, 3), u, "pre", pl.last_status))
                continue
            self.boat_grasp = T_bh
            try:
                T_in = _tz_world(T_b, cc)
                # lift / slide-out / set-down checked on the branch the live strokes run on (from q_pre's descent)
                q_in = pl.ik(Pose.from_matrix(T_in @ T_bh), q_dn, collision_kwargs=self._ck_boat(contact=True))
                if q_in is None:
                    tries.append((phi, round(wy, 3), u, "lift", pl.last_status))
                    continue
                q_out, T_o = None, None
                for dx in self.uc["out_dx"]:
                    T_o = self._shift(T_in, self._lab_x(dx))
                    if pl.cartesian(q_in, Pose.from_matrix(T_o @ T_bh), step=0.004, **self._ck_boat(contact=True)) is not None:
                        q_out = pl.ik(Pose.from_matrix(T_o @ T_bh), q_in, collision_kwargs=self._ck_boat())
                        if q_out is not None:
                            break
                if q_out is None:
                    tries.append((phi, round(wy, 3), u, "slide out", pl.last_status))
                    continue
                lip.__exit__()
                q_set = None
                for yaw in np.radians(self.uc["set_yaw_deg"]):
                    T_s = T_st.copy()
                    T_s[:3, :3] = _rz(yaw)
                    T_hi = _tz_world(T_s, float(self.uc["set_above"]))
                    q_hi = pl.ik(Pose.from_matrix(T_hi @ T_bh), q_out, collision_kwargs=self._ck_boat())
                    if q_hi is None:
                        continue
                    down = pl.cartesian(q_hi, Pose.from_matrix(_tz_world(T_s, 0.003) @ T_bh), step=0.004, **self._ck_boat(contact=True))
                    if down is not None:
                        q_set = (q_hi, T_s, T_hi)
                        break
                if q_set is None:
                    tries.append((phi, round(wy, 3), u, "set down", pl.last_status))
                    continue
                return {"phi": phi, "wy": wy, "u": u, "T_bh": T_bh, "qg": q_dn, "q_pre": q_pre, "T_b": T_b, "T_in": T_in, "T_o": T_o, "q_out": q_out,
                        "q_hi": q_set[0], "T_s": q_set[1], "T_hi": q_set[2], "geo": geo}, tries
            finally:
                self.boat_grasp = None
                if self.checkers[side].margin != lip.old:
                    lip.__exit__()
        return None, tries

    def unload_boat(self, seen) -> StepResult:
        side = self.carry_arm
        T_b = self._boat_T(seen["xy"], seen["yaw"])
        ball_b = self._ball_in_boat(T_b, seen)
        plan, tries = self.plan_unload(T_b, ball_b)
        if plan is None:
            self.note("unload_tries", tries=tries[:60])
            return StepResult(False, "no y-wall pinch both picks the boat at the lip and sets it down on the bench")
        T_bh = plan["T_bh"]
        self.note("unload_plan", side=side, pitch_deg=plan["phi"], wall="+y" if plan["wy"] > 0 else "-y", along=plan["u"], fingers=plan["geo"],
                  boat_lab=np.round(self.lab_inv(T_b[:3, 3]), 4).tolist(), set_yaw_deg=round(math.degrees(math.atan2(plan["T_s"][1, 0], plan["T_s"][0, 0]))))
        g = T_b @ T_bh
        self.caption("left hand: pinch the boat's side wall (no tongs: the Anvil fingers straddle the 4 mm wall)", cam=f"wrist_{side[0]}")
        self._grip(side, "left hand: open for the side wall", 0.012, max_time=1.5)
        with _Margin(self.checkers[side], float(self.uc["lip_margin"])):
            r = self._unload_pick(side, plan, g, T_bh)
        if not r.ok:
            return r
        self.caption("boat: carry to the bench staging spot, kept level", cam="top")
        # the carry starts a few mm under the furnace front's margin (the slide-out end is planned at lip_margin): plan
        # it at lip_margin (the sphere model over-covers the links, cf. furnace.SET_DOWN_MARGIN)
        # first 4 cm up and 3 cm further out, a short joint move on the contact margin (live: the slide-out ends with a
        # link 0.1 mm inside the 2 mm lip margin of the conservative spheres, and a straight line up flips the wrist)
        # (the held boat's spheres ride where the plan put it, 15 mm above where it really hangs: not checked vs the lab
        # map for this short vertical stroke over the bench edge)
        ck_up = {k: v for k, v in self._ck_boat(contact=True).items() if k != "attached"}
        with _Margin(self.checkers[side], float(self.uc["contact_margin"])):
            # the slide-out ends near a wrist singularity (live: every straight line from there 'joint jump' 0.10/3.14 rad):
            # a short joint-space move to an IK solution 3-5 cm higher instead
            # (the arm is near its upper reach there: smallest singular value 0.04; 1.5 cm up takes 0.31 rad of j3, and
            # 3 cm with the hand's orientation held is out of reach; offline the carry plans from 0.8-1.5 cm up)
            for dz in (0.015, 0.012, 0.008):
                up_path = self.nudge_path(side, self._q(side), dz * UP, ck=ck_up)
                if up_path is None:
                    self.note("nudge_failed", label="boat: up off the lip", dz=dz)
                    continue
                traj, rep, mode, tcp_v = self.time_stroke(side, up_path, payload=self.mass, label="boat: up off the lip")
                self.note("linear", label="boat: up off the lip", side=side, waypoints=len(up_path), duration=round(float(traj.duration), 2),
                          capacity_ok=rep.ok, timing=mode, tcp_mps=tcp_v)
                if rep.ok and self.ex.follow(side, traj).ok:
                    break
        # the boat stays LEVEL on the way (resolved-rate straight segments, only turning about the vertical): a joint-space
        # RRT carry tilts it 40-75 deg on the way (offline, 4 plans) and live _x_dh2 lost the ball to the floor that way
        r = self.level_carry(side, plan)
        if not r.ok:
            self.note("level_carry_failed", reason=r.reason)
            lm = _Margin(self.checkers[side], float(self.uc["lip_margin"]))
            lm.__enter__()
            try:
                if self.checkers[side].in_collision(self._q(side), **self._ck_boat()):
                    # live: the measured start still reads 1-3 mm inside the lip margin: plan at the contact margin (the
                    # conservative spheres over-cover the links by ~4 mm, cf. furnace.SET_DOWN_MARGIN)
                    self.checkers[side].margin = float(self.uc["contact_margin"])
                    self.note("carry_margin", margin=float(self.uc["contact_margin"]))
                # contact-cap timing: a single side-wall pinch lets the boat swing (live _x_devlip10: a 3.05 s carry at
                # peak 0.45 of the joint caps dropped boat + ball to the floor)
                r = self.plan_and_go(side, plan["q_hi"], holding=True, slow=True, label="boat: carry to the bench", ck=self._ck_boat(), timeout=20.0)
            finally:
                lm.__exit__()
            if not r.ok:  # still within the margin of the furnace front: straight on out toward the room, then plan again
                g_now = self._tcp(side)
                for d_out in (0.05, 0.03):
                    if self.linear(side, Pose.from_matrix(self._shift(g_now, self._lab_x(d_out))), holding=True, label="boat: further out",
                                   stroke=True, payload=self.mass, ck=self._ck_boat(contact=True)).ok:
                        break
                r = self.plan_and_go(side, plan["q_hi"], holding=True, slow=True, label="boat: carry to the bench", ck=self._ck_boat(), timeout=20.0)
        if not r.ok:
            return r
        gs = getattr(self.bench.refresh(), side).gripper
        if gs.position < 0.001:  # fingers closed past the 4 mm wall: the boat is gone
            self.note("boat_dropped", finger=round(float(gs.position), 4))
            return StepResult(False, f"boat not in the gripper after the carry (fingers {2e3 * gs.position:.1f} mm)")
        self.caption("boat: set down on the bench to cool", cam=f"wrist_{side[0]}")
        # gripped stroke down to 2 cm above the bench, contact timing for the last 2 cm
        r = self.linear(side, Pose.from_matrix(_tz_world(plan["T_s"], 0.02) @ T_bh), holding=True, label="boat: down to the bench", stroke=True,
                        payload=self.mass, ck=self._ck_boat(contact=True))
        if r.ok:
            r = self.linear(side, Pose.from_matrix(_tz_world(plan["T_s"], 0.003) @ T_bh), holding=True, label="boat: set down", ck=self._ck_boat(contact=True))
        if not r.ok:
            return r
        self.ex.settle(0.2)
        self.caption("boat: release")
        self._grip(side, "left hand: release the boat", 0.012, max_time=0.8)
        self.ex.settle(0.3)
        self.boat_grasp = None
        self.note("boat_set_down", gt_boat=self.gt_boat() if self._dbg() else None)
        ck_r = {**self._ck(side, avoid_balls=False, finger_q=0.012), "ignore_env": "fingers"}
        self.linear(side, Pose.from_matrix(_tz_world(self._tcp(side), self.bc["tip_depth"] + 0.03)), label="boat: fingers out", ck=ck_r)
        return StepResult(True, "")

    # level-carry waypoints (lab, boat bottom centre): out of the mouth and up from where the slide-out ends, turned about
    # the vertical; then in front of the furnace's south corner; then over the staging spot (offline screen at the P5
    # cart: these orders reach it with the boat within 0.1 deg of level)
    LEVEL_W1 = [(0.08, 0.04, -45), (0.08, 0.04, -70), (0.05, 0.02, -70), (0.08, 0.04, -90), (0.08, 0.04, 45), (0.08, 0.04, 70), (0.08, 0.04, 0)]
    LEVEL_W2 = [(-2.04, 0.55, 1.15, 0), (-2.04, 0.55, 1.05, 0), (-1.98, 0.70, 1.15, -45), (-1.98, 0.55, 1.05, 0), (-1.98, 0.70, 1.05, -70)]

    def level_carry(self, side, plan) -> StepResult:
        """Carry the held boat from the lip to above the staging spot with it level: three straight segments
        (resolved-rate paths: no IK branch flips at the wrist singularity the slide-out ends near), the boat only turning
        about the vertical; each segment rest-to-rest at contact caps (a single side-wall pinch lets the boat swing).
        The staging pose may end turned by 90/180 deg (the boat is square). Updates plan['T_s']."""
        from .capacity import CAPS, check_trajectory
        from .transfer import smooth_path_time

        T_bh = plan["T_bh"]
        Tbh_i = np.linalg.inv(T_bh)
        m = self.models[side]
        q0 = self._q(side)
        T0 = m.tcp_pose(q0).matrix @ Tbh_i
        x0, y0, z0 = self.lab_inv(T0[:3, 3])
        yaw0 = math.atan2(T0[1, 0], T0[0, 0])
        yawS = math.atan2(plan["T_s"][1, 0], plan["T_s"][0, 0])
        sx, sy = self.uc["staging_center"]
        sz = float(self.uc["surface_z"])

        def bT(x, y, z, yaw):
            return _T(_rz(yaw), self.lab((x, y, z)))

        found, tried = None, 0
        with _Margin(self.checkers[side], float(self.uc["contact_margin"])):
            ck = self._ck_boat()
            for dx1, dz1, dyaw1 in self.LEVEL_W1:
                p1 = self.rr_path(side, q0, bT(x0 + dx1, y0, z0 + dz1, yaw0 + math.radians(dyaw1)) @ T_bh, ck=ck)
                tried += 1
                if p1 is None:
                    continue
                for x2, y2, z2, dyaw2 in self.LEVEL_W2:
                    p2 = self.rr_path(side, p1[-1], bT(x2, y2, z2, yaw0 + math.radians(dyaw2)) @ T_bh, ck=ck)
                    tried += 1
                    if p2 is None:
                        continue
                    for ys in (0, 90, -90, 180):
                        Ts = bT(sx, sy, sz, yawS + math.radians(ys))
                        p3 = self.rr_path(side, p2[-1], _tz_world(Ts, float(self.uc["set_above"])) @ T_bh, ck=ck)
                        tried += 1
                        if p3 is not None:
                            found = ((p1, p2, p3), Ts, (dx1, dz1, dyaw1), (x2, y2, z2, dyaw2), ys)
                            break
                    if found:
                        break
                if found:
                    break
        if found is None:
            return StepResult(False, f"level carry: no level path ({tried} segments tried)")
        paths, Ts, w1, w2, ys = found
        tilt = max(math.degrees(math.acos(np.clip((m.tcp_pose(q).matrix @ Tbh_i)[2, 2], -1, 1))) for P_ in paths for q in P_)
        self.note("level_carry_plan", w1=w1, w2=w2, staging_turn_deg=ys, max_tilt_deg=round(tilt, 2), waypoints=[len(P_) for P_ in paths])
        theta0 = self.ex.monitors[side].theta if self.ex else None
        for P_, lab in zip(paths, ("boat: out of the mouth, level", "boat: to the bench, level", "boat: over the staging spot, level")):
            traj = smooth_path_time(P_, CAPS.vmax_slow, CAPS.amax_slow)
            rep = check_trajectory(m, traj, payload_mass=self.mass, theta0=theta0)
            self.note("linear", label=lab, side=side, waypoints=len(P_), duration=round(float(traj.duration), 2), capacity_ok=rep.ok,
                      peak_ratio=rep.peak_ratio.round(2).tolist(), timing="contact")
            if not rep.ok:
                return StepResult(False, f"capacity check failed ({lab}): {rep.detail}")
            r = self.ex.follow(side, traj)
            if not r.ok:
                return r
        plan["T_s"] = Ts
        return StepResult(True, "")

    def _unload_pick(self, side, plan, g, T_bh) -> StepResult:
        other = self.pull_arm
        r = self.parallel(**{side: JointGoal(plan["q_pre"], ck=self._ck(side, avoid_balls=False, finger_q=0.012), timeout=15.0, slow=True, label="left hand over the side wall"),
                             other: JointGoal(np.asarray(self.home, float), ck=self._ck(other, avoid_balls=False), label="right hand stays parked")},
                          label="left hand to the boat at the lip")
        if not r.ok:
            r = self.plan_and_go(side, plan["q_pre"], label="boat: over the side wall", ck=self._ck(side, avoid_balls=False, finger_q=0.012), timeout=25.0, slow=True)
            if not r.ok:
                return r
        ck_c = {**self._ck(side, avoid_balls=False, finger_q=0.012), "ignore_env": "fingers"}
        self.ex.settle(0.3)  # the soft position loop converges over the boat before the descent (track error up to 0.08 rad)
        self.checkers[side].margin = float(self.uc["contact_margin"])  # restored by the caller's _Margin
        r = self.linear(side, Pose.from_matrix(g), label="boat: fingers astride the side wall", ck=ck_c)
        if not r.ok:
            return r
        self.caption("boat: pinch the side wall (Anvil gripper law, full squeeze)")
        gr = self._grip(side, "left hand: pinch the side wall", self.desc.arms[side].gripper.closed, torque=GRIPPER.feedforward_torque, max_time=2.0, speed=0.02)
        gc = grip_check(self.mass, float(self.bc.get("mu", 0.45)), torque=GRIPPER.feedforward_torque)
        self.note("boat_pinch", finger=round(gr.info["position"], 4), effort=round(gr.info["effort"], 3), squeeze_N=round(gc["squeeze_N"], 2),
                  required_N=round(gc["required_N"], 2), gt_boat=self.gt_boat() if self._dbg() else None)
        if gr.info["position"] < 0.0005:
            self._grip(side, "left hand: reopen", 0.012, max_time=0.6)
            return StepResult(False, f"side wall not between the pads (fingers {2e3 * gr.info['position']:.1f} mm)")
        self.boat_grasp = T_bh
        self.caption("boat: lift off the hearth")
        r = self.linear(side, Pose.from_matrix(plan["T_in"] @ T_bh), holding=True, label="boat: lift", stroke=True, payload=self.mass,
                        ck=self._ck_boat(contact=True))
        if not r.ok:
            return r
        g2 = getattr(self.bench.refresh(), side).gripper
        self.note("boat_lifted", finger=round(g2.position, 4), gt_boat=self.gt_boat() if self._dbg() else None)
        if g2.position < 0.0005:
            self._grip(side, "left hand: reopen", 0.012, max_time=0.6)
            self.boat_grasp = None
            return StepResult(False, f"boat not in the gripper after the lift (fingers {2e3 * g2.position:.1f} mm)")
        self.caption("boat: out of the furnace, over the lip")
        return self.linear(side, Pose.from_matrix(plan["T_o"] @ T_bh), holding=True, label="boat: slide out", stroke=True, payload=self.mass,
                           ck=self._ck_boat(contact=True))

    def verify_on_bench(self) -> StepResult:
        """The robot's own check: the carry arm's wrist camera over the staging spot sees a 100 mm box there with a
        28 mm sphere in it (FurnaceLoad.observe_boat)."""
        self.bc["staging_center"] = list(self.uc["staging_center"])
        box = self.observe_boat()
        if box is None:
            return StepResult(False, "wrist camera: no boat on the staging spot")
        c = self.lab((*self.uc["staging_center"], self.uc["surface_z"]))
        off = float(np.linalg.norm(np.asarray(box["xy"][:2]) - c[:2]))
        balls = [e for e in self.events if e["event"] == "perceive_boat"][-1].get("balls") or []
        inb = [b for b in balls if np.all(np.abs(np.asarray(b[:2]) - np.asarray(box["xy"][:2])) < 0.046)]
        # the sphere fits also land on the walls of an empty boat (_x_dh2: 8 fits, no ball): the ball must also show as
        # depth pixels standing 8-34 mm above the boat floor inside its walls (a 28 mm ball from this view: ~1000)
        fr = self.read_fresh(f"wrist_{self.boat_arm[0]}")
        pts, _ = P.deproject(fr)
        Tb = box["T"]
        loc = (pts - Tb[:3, 3]) @ Tb[:3, :3]
        w = float(self.bc["wall"])
        n_up = int(((np.abs(loc[:, 0]) < 0.036) & (np.abs(loc[:, 1]) < 0.036) & (loc[:, 2] > w + 0.008) & (loc[:, 2] < w + 0.034)).sum())
        ball_in = bool(inb) and n_up >= 150
        self.note("verify_on_bench", boat_off_mm=round(1e3 * off, 1), ball_in_boat=ball_in, sphere_fits_in_boat=len(inb), ball_pixels=n_up)
        inb = ball_in
        ok = off < 0.03 and bool(inb)
        return StepResult(ok, "" if ok else f"wrist camera: boat {1e3 * off:.0f} mm off the staging spot, ball in it: {bool(inb)}")

    # ------------------------------------------------------------------ the phase
    def run(self, ex) -> dict:
        v = self._start(ex)
        st0 = self.state()
        self.note("furnace_state", **{k: st0.get(k) for k in ("power", "setpoint_c", "chamber_temp_c", "door_open", "program_state")},
                  door_lift=round(self.joint("door_lift"), 4))
        self.caption("after the cool-down: door shut, the boat with its densetone home in the chamber", cam="top")
        try:
            self.station_moved("start")
        except Exception as e:  # noqa: BLE001 - no bench_mobile_3 machine on this stage: nothing to compare
            self.note("station_frames_unavailable", error=repr(e))
            self._frames0 = {}
        # the two-hand lift (FurnaceLoad.move_door_both): left arm on the south wedge, right arm on the north one, one
        # stroke for both (from cart B one arm alone trips joint 4's 7 N*m peak)
        if self.joint("door_lift") >= float(self.uc["door_min"]):  # debugging on a used server only
            self.note("door_already_open", lift=round(self.joint("door_lift"), 4))
            ok = True
        else:
            ok = self._step(v, "open door (both hands)", self.move_door_both(self.fc["door_open_lift"], "open the door"))
        guess = np.asarray(self.uc["boat_guess_xy"], float)
        x_lip = float(self.uc["x_lip"])
        seen = None
        if ok:
            ok = self._step_if_bad(v, "furnace still in place", self.station_moved("after the door"))
        if ok:
            seen = self.perceive_mouth(guess)
            if seen is None:
                self.note("perceive_fallback", reason="pole camera: no boat rim; taught spot", xy=guess.tolist())
                seen = {"xy": guess, "yaw": 0.0, "ball_xy": None}
            x0 = float(seen["xy"][0])
            if x0 >= x_lip - 0.01:  # already at the lip (nothing to pull)
                self.note("boat_at_lip", x=round(x0, 4))
                r = StepResult(True, "")
            else:
                r = self.pull_to_lip(seen)
            if r.ok and x0 < x_lip - 0.01:
                self.caption("right hand parks, out of the pole camera's view", cam="top")
                self.park_side(self.pull_arm)
                seen = self.perceive_mouth(np.array([x_lip, seen["xy"][1]]))
                # the robot's own check: the pole camera must see the boat at the lip
                if seen is None:
                    r = StepResult(False, "pole camera: no boat rim at the lip after the pull")
                elif abs(float(seen["xy"][0]) - x_lip) > 0.025:
                    r = StepResult(False, f"pole camera: the boat moved {1e3 * (float(seen['xy'][0]) - x0):.0f} mm, at x {seen['xy'][0]:.3f}, "
                                          f"not at the lip ({x_lip})")
            ok = self._step(v, "boat pulled out to the lip (side-wall pinch)" if self.uc.get("pull_mode", "front") == "side" else
                            "boat pulled out to the lip (front-wall pinch)", r)
        if ok:
            ok = self._step_if_bad(v, "furnace still in place", self.station_moved("before the boat carry"))
        if ok:
            ok = self._step(v, "boat to the bench (wall pinch)", self.unload_boat(seen))
        if ok:
            ok = self._step(v, "check: boat on the staging spot, ball in it (left wrist camera)", self.verify_on_bench())
        self.caption("park both arms (the door stays open)", cam="top")
        h = np.asarray(self.home, float)
        r = self.parallel(left=JointGoal(h, ck=self._ck("left", avoid_balls=False), label="left arm parks"),
                          right=JointGoal(h, ck=self._ck("right", avoid_balls=False), label="right arm parks"), label="park both arms")
        if not r.ok:
            self.park()
        if ok:  # the lab map must still hold for the next phase (the carry and set-down lean on bench_mobile_3)
            ok = self._step_if_bad(v, "furnace still in place", self.station_moved("at the end"))
        mv = getattr(self, "_station_last", None)
        if mv is not None:
            v["station_moved_mm"] = mv
        st = self.state()
        v["success"] = ok
        v["door_lift"] = round(self.joint("door_lift"), 4)
        v["final_state"] = {k: st.get(k) for k in ("power", "chamber_temp_c", "door_open")}
        return v

    def _step_if_bad(self, v, name, r) -> bool:
        """A check step: recorded only when it fails (keeps the step list identical to the CPU clip otherwise)."""
        if r.ok:
            return True
        return self._step(v, name, r)

    def score(self) -> dict:
        """Ground truth (simulator only): boat on the bench top at the staging spot, the ball in it, the door up;
        boat and ball at rest (< 1 mm in 0.25 s: GPU velocity jitter makes a velocity test meaningless)."""
        b0, d0 = self._boat_lab(), self._ball_lab()
        try:
            self.ex.settle(0.25)
        except Exception:  # noqa: BLE001
            pass
        b, d = self._boat_lab(), self._ball_lab()
        sx, sy = self.uc["staging_center"]
        sz = float(self.uc["surface_z"])
        on_bench = bool(abs(b[0] - sx) < 0.06 and abs(b[1] - sy) < 0.06 and abs(b[2] - sz - 0.004) < 0.006)
        ball_in = bool(np.all(np.abs(d[:2] - b[:2]) < 0.046) and abs(d[2] - b[2] - 0.0127) < 0.006)
        rest = bool(np.linalg.norm(b - b0) < 0.001 and np.linalg.norm(d - d0) < 0.001)
        lift = self.joint("door_lift")
        door_up = bool(lift >= float(self.uc["door_min"]))
        # the furnace and bench_mobile_3 may move <= 3 mm over the run (the lab map / taught points; worker brief)
        st_mv, st_ok = None, True
        try:
            if getattr(self, "_frames0", None):
                now = self._station_frames()
                st_mv = {k: round(1e3 * float(np.linalg.norm(now[k] - self._frames0[k])), 1) for k in now if k in self._frames0}
                st_ok = bool(max(st_mv.values()) <= 3.0) if st_mv else True
        except Exception:  # noqa: BLE001 - no station frames on this stage
            pass
        return {"boat_lab": np.round(b, 4).tolist(), "ball_lab": np.round(d, 4).tolist(), "staging": [sx, sy, sz],
                "boat_off_staging_mm": np.round(1e3 * (b[:2] - np.array([sx, sy])), 1).tolist(), "boat_on_bench": on_bench,
                "ball_in_boat": ball_in, "at_rest": rest, "rest_drift_mm": {"boat": round(1e3 * float(np.linalg.norm(b - b0)), 2),
                                                                            "ball": round(1e3 * float(np.linalg.norm(d - d0)), 2)},
                "door_lift": round(lift, 4), "door_up": door_up, "station_moved_mm": st_mv, "station_ok": st_ok,
                "success": bool(on_bench and ball_in and rest and door_up and st_ok)}


# ---------------------------------------------------------------------- entry points
def _setup(bench, task: Unload, rng, args) -> dict:
    """Scenario setup (before the run, like a person would): seed > 0 shifts the densetone on the boat floor."""
    info = {"after": "P4c cool-down (fresh server: door shut, chamber at ambient)", "boat_lab": task.uc.get("boat_guess_xy"),
            "cart": {"lab_xy": [-1.78, 1.0], "yaw_deg": 180.0, "lift": "max", "note": "cart B, where P4c left it"}}
    if args.seed:
        from .run_transfer import place_prop, random_quat

        floor = np.array(task.gt_boat())
        off = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.015, 0.015)])
        p = floor + np.array([*off, task.r + 0.002])
        place_prop(bench, task.cfg["densetone"]["prop"], [*p.tolist(), *random_quat(rng)])
        info["ball_offset_mm"] = np.round(1e3 * off, 1).tolist()
        log.info("seed %d: densetone %s mm from the boat centre", args.seed, info["ball_offset_mm"])
    return info


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check":
        return check(argv[1:])
    if argv and argv[0] == "diag":
        return diag(argv[1:])
    if argv and argv[0] == "P5":
        argv = argv[1:]
    ap = phase.parser(__doc__, config="robots/config/lab_furnace.yaml", phase="P5_furnace_unload", station="furnace")
    ap.add_argument("--stage", default=STAGE)
    a = ap.parse_args(argv)
    if not a.title:
        a.title = "OpenYAM, fully autonomous: unloading the Carbolite CWF furnace"

    def make(bench, cfg):
        cfg["stage"] = a.stage
        return Unload(bench, cfg, stage_path=phase.REPO / a.stage)

    return phase.run_phase(make, a, setup=_setup)


def diag(argv) -> int:
    """Live, no motion: the arms' state, the boat (GT) and the door pinch search on the server."""
    import openyam_bench as yam
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ws://127.0.0.1:8773")
    ap.add_argument("--config", default="robots/config/lab_furnace.yaml")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(open(a.config))
    bench = yam.connect(a.target, timeout=120)
    bench.sim.pause()
    u = Unload(bench, cfg, stage_path=phase.REPO / STAGE)
    st = bench.refresh()
    print("q", {s_: np.round(getattr(st, s_).q, 3).tolist() for s_ in ("left", "right")},
          "grip", {s_: round(float(getattr(st, s_).gripper.position), 4) for s_ in ("left", "right")})
    print("door_lift", u.joint("door_lift"), "boat gt (bench)", u.gt_boat(), "boat lab", np.round(u._boat_lab(), 4).tolist(),
          "ball lab", np.round(u._ball_lab(), 4).tolist())
    bench.close()
    return 0


# ---------------------------------------------------------------------- offline reach check (no simulator)
def offline_task(desc_path: str, config: str, stage: Path, lift: float = 0.28) -> Unload:
    """An Unload on a stand-in bench (start pose, no server): the runtime planners + lab map of ``stage``."""
    import yaml
    from openyam_bench.description import BenchDescription
    from pxr import Usd, UsdGeom

    cfg = yaml.safe_load(open(config))
    st_ = Usd.Stage.Open(str(stage))
    Tb = np.array(UsdGeom.Xformable(st_.GetPrimAtPath("/World/Bench/bracket")).ComputeLocalToWorldTransform(0)).T
    Tb[:3, :3] /= np.linalg.norm(Tb[:3, :3], axis=0)
    desc = BenchDescription.from_wire(json.loads(Path(desc_path).read_text()))
    desc.stage_from_world = Pose.from_matrix(Tb).to_list()
    home = np.asarray(cfg["cell"]["start_q"], float)
    arm = lambda: types.SimpleNamespace(q=home.copy(), gripper=types.SimpleNamespace(position=0.0))  # noqa: E731
    st = types.SimpleNamespace(left=arm(), right=arm())
    bench = types.SimpleNamespace(description=desc, state=st, refresh=lambda: st, simulated=False)
    u = Unload(bench, cfg, stage_path=stage)
    L = [lift]
    u._lift = L
    u.joint = lambda name, m=None: L[0] if name == "door_lift" else 0.0
    aff = {"door/aff_handle_l": (-2.079, 1.300, 1.283), "door/aff_handle_r": (-2.079, 0.810, 1.283)}
    u.aff = lambda name, m=None: _T(np.eye(3), u.lab(aff[name]))
    return u


def check(argv) -> int:
    """Offline: door picks (both arms), the right arm's front-wall pull from the boat's home to the lip, the left
    arm's lip pick + carry + set-down on the staging spot, and the free-space plans between them."""
    ap = argparse.ArgumentParser(description="P5 offline reach check")
    ap.add_argument("--desc", required=True)
    ap.add_argument("--config", default=str(phase.REPO / "robots/config/lab_furnace.yaml"))
    ap.add_argument("--stage", default=STAGE)
    ap.add_argument("--boat", default="", help="lab x,y of the boat at home (default: boat_guess_xy)")
    ap.add_argument("--ball", default="", help="lab x,y of the ball (default: none)")
    ap.add_argument("--only", default="door,pull,unload")
    ap.add_argument("--lift", type=float, default=0.28, help="door lift for the boat steps")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    stage = phase.REPO / a.stage
    u = offline_task(a.desc, a.config, stage, a.lift)
    home = np.asarray(u.home, float)
    out = {"bases_lab": {s_: np.round(u.lab_inv(u.desc.arms[s_].base.position), 3).tolist() for s_ in ("left", "right")}}
    only = a.only.split(",")
    if "door" in only:
        u._lift[0] = 0.0
        for s_, nm in ((u.door_arm, "door/aff_handle_l"), (u.carry_arm, "door/aff_handle_r")):
            pk = u._door_pick(s_, nm, None, float(u.fc["door_open_lift"]), 1.5)
            out[f"door_{s_}"] = "FAIL" if pk is None else f"ok pitch {round(math.degrees(pk[0]))}"
        u._lift[0] = a.lift
    bxy = np.array([float(v) for v in a.boat.split(",")]) if a.boat else np.asarray(u.uc["boat_guess_xy"], float)
    ball = np.array([float(v) for v in a.ball.split(",")]) if a.ball else None
    if "pull" in only:
        T_b = u._boat_T(bxy)
        seen = {"xy": bxy, "yaw": 0.0, "ball_xy": ball}
        p, tries = u.plan_pull(T_b, u._ball_in_boat(T_b, seen), q0=home)
        if p is None:
            out["pull"] = "FAIL"
            from collections import Counter
            out["pull_why"] = Counter(str(t[5])[:24] for t in tries).most_common(8)
        else:
            out["pull"] = {"key": p["key"], "pull_m": round(p["pull"], 4), "fingers": p["geo"]}
            side = u.pull_arm
            with _Margin(u.checkers[side], float(u.uc["lip_margin"])):
                path = u.planners[side].plan(home, p["q_pre"], timeout=10.0, **p["ck_o"])
            out["pull_pre_plan"] = "ok" if path is not None else u.planners[side].last_status
            q_end = p["paths"]["away"][-1]
            path = u.planners[side].plan(q_end, home, timeout=10.0, **u._ck(side, avoid_balls=False))
            out["pull_park_plan"] = "ok" if path is not None else u.planners[side].last_status
    if "unload" in only:
        T_b = u._boat_T((float(u.uc["x_lip"]), bxy[1]))
        p, tries = u.plan_unload(T_b, np.zeros(2), q0=home)
        if p is None:
            out["unload"] = "FAIL"
            out["unload_tries"] = [t[:4] for t in tries[:24]]
        else:
            out["unload"] = {"pitch": p["phi"], "wall": "+y" if p["wy"] > 0 else "-y", "along": p["u"], "fingers": p["geo"],
                             "set_yaw": round(math.degrees(math.atan2(p["T_s"][1, 0], p["T_s"][0, 0])))}
            side = u.carry_arm
            path = u.planners[side].plan(home, p["q_pre"], timeout=8.0, **u._ck(side, avoid_balls=False, finger_q=0.012))
            out["unload_pre_plan"] = "ok" if path is not None else u.planners[side].last_status
            u.boat_grasp = p["T_bh"]
            with _Margin(u.checkers[side], float(u.uc["lip_margin"])):
                path = u.planners[side].plan(p["q_out"], p["q_hi"], timeout=20.0, **u._ck_boat())
            out["carry_plan"] = "ok" if path is not None else u.planners[side].last_status
            u.boat_grasp = None
            q = u.boat_look_q()
            out["verify_look"] = "ok" if q is not None else "FAIL"
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
