"""Furnace operation, fully autonomous: load the boat crucible (with a densetone in it) into the Carbolite CWF 13/65,
close it, switch it on, set the setpoint on the 301 controller's keys and watch it heat.

The cell stands in front of the furnace (robots/tools/furnace_reach.py: lab (-1.86, 1.05), yaw 180, lift at max).
The right arm works the machine: it lifts the vertical-lift door by its right-hand lift wedge (door/aff_handle_l,
lab north), presses the instrument rocker and the keys. The left arm carries the boat. Everything is contact-driven
physics: the door rises because the fingers pinch its wedge and the arm lifts against its ~26 N start force; the
switch and keys move because a fingertip pushes them; the furnace's behaviour model (lab-equip's
behavior_furnace_carbolite.py, stepped by lab_autonomy.machines) reacts to those joint positions.

What the robot is told vs what it senses:
- Taught points (as a real machine-tending cell is taught once): the furnace's affordance frames (handle, rocker,
  keys, hearth place site) from lab_autonomy.machines' machine.list, and the free staging spot for the boat.
- Sensed: the boat's pose from the pole camera (rim of a 100 mm box in the depth image); the door position, the
  switch state, the setpoint and the chamber temperature from the furnace's own signals (door switch, controller
  display): exowatt: state attributes of the furnace, read through machine.list.
- Ground truth (simulator poses) only scores the run.

    python -m lab_autonomy.furnace --target ws://127.0.0.1:8768 --config robots/config/lab_furnace.yaml --out demo/runs/furnace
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

from . import perception as P
from .capacity import ARM_CAPACITY, CAPS, GRIPPER, check_trajectory
from .executor import Executor, StepResult
from .transfer import PAD_X, TIP_BELOW_TCP, Grip, JointGoal, JointPath, LineTo, Transfer, _pose, smooth_path_time

log = logging.getLogger("lab_autonomy.furnace")
REPO = Path(__file__).resolve().parents[2]
# the boat's set-down puts the hand body ~2 mm (conservative spheres) above the entrance lip; elsewhere 8 mm
SET_DOWN_MARGIN = 0.001
PLAN_MARGIN = 0.008  # Transfer's collision checkers' default margin
_DEBUG = bool(int(__import__("os").environ.get("LAB_DEBUG_GT", "0")))
FWD, UP, LAT = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])  # bench frame: +x = into the furnace


def frame(X, Z, p) -> Pose:
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    X = X - np.dot(X, Z) * Z
    X /= np.linalg.norm(X)
    return _pose(np.stack([X, np.cross(Z, X), Z], axis=1), p)


class _Margin:
    """Temporarily set a collision checker's margin (the boat's set-down puts the hand a few mm above the lip)."""

    def __init__(self, ck, margin):
        self.ck, self.m = ck, margin

    def __enter__(self):
        self.old, self.ck.margin = self.ck.margin, self.m

    def __exit__(self, *a):
        self.ck.margin = self.old


class _SelfMargin:
    """Temporarily relax a checker's self-collision clearance. The arm's sphere model over-covers its links: at the
    rocker press (left arm folded, yaw -30 deg) two spheres of link3/link5 overlap 0.7 mm while the real collision
    meshes stay 10.7 mm apart (checked by sampling both meshes)."""

    def __init__(self, ck, margin):
        self.ck, self.m = ck, margin

    def __enter__(self):
        self.old, self.ck.self_margin = self.ck.self_margin, self.m

    def __exit__(self, *a):
        self.ck.self_margin = self.old


class _RecPaths:
    """Record the joint paths the arm's planner hands out (``cartesian`` lines and ``plan`` RRT paths, in call order)
    while the hand makes its way in, so the way out can retrace them exactly (GPU P4c s3/s4: after a deep push every
    straight retreat from over the entrance lip left the arm's reach and the free-space planner started in collision
    at its 8 mm margin, so the boat arm never parked)."""

    def __init__(self, pl):
        self.pl, self.paths = pl, []

    def __enter__(self):
        pl, cart, plan = self.pl, self.pl.cartesian, self.pl.plan

        def _cart(*a, **k):
            r = cart(*a, **k)
            if r is not None:
                self.paths.append(("line", [np.asarray(q, float) for q in r], float(getattr(pl.checker, "margin", 0.0))))
            return r

        def _plan(*a, **k):
            r = plan(*a, **k)
            if r is not None:  # + the margin it was planned at (a path planned at the 1 mm set-down margin is retraced slowly)
                self.paths.append(("free", [np.asarray(q, float) for q in r], float(getattr(pl.checker, "margin", 0.0))))
            return r

        pl.cartesian, pl.plan = _cart, _plan
        return self

    def __exit__(self, *a):
        for n in ("cartesian", "plan"):
            self.pl.__dict__.pop(n, None)


FOLDED_SELF_MARGIN = -0.003
# key press: 1.5 mm stroke + the soft arm's ~4 mm tracking lag; past the stroke the cap bottoms on the bezel
KEY_DEPTH = 0.008
DOOR_LOAD_KG = 3.0  # the door's start force (~27 N, lab-equip one-corner lift test) as an equivalent TCP payload
DOOR_CLOSE_LOAD_KG = 1.5  # lowering: pad friction less the door's ~6 N residual weight (README: ~15 N to push it down)
DOOR_WEDGE_Q = 0.014  # gripper position with BOTH pads on the 28 mm lift wedge (a wider stop = one pad on an edge)
# move_door's pinch pitches (deg), in the order tried: the stock five, then the 15-30 deg band they skipped. From cart A
# the 30 cm lift ends at the door arm's reach: at the top its elbow is nearly straight (joint3 -> 2.90 rad, the stretched
# singularity), so the straight stroke has no IK a little higher (the 'joint jump' / 3.142 rad 'wrist wrap' is the IK
# leaving the dead branch, not a wrap). With the cart toward the furnace (dx, dy -8..-10 mm, yaw +0.4..+0.9 deg) the +y
# pinch at 20 deg stops ~2 cm short of the top; the -y one (the gripper's pi-symmetric pinch about its approach axis)
# reaches it with ~1.5 cm to spare but trips joint4's peak under the door load (0.91 of the 0.9 margin); 22.5-30 deg (-y)
# reach 3-7 cm past the top at 0.86-0.57 of joint4's peak (DATASETS.md "P4b failure buckets").
DOOR_PITCHES_DEG = (20, 40, 0, 60, -20, 22.5, 25, 27.5, 30, 17.5, 15)
# Preferred opening pinch: its straight line also reaches DOOR_REACH_MARGIN past the top and its stroke check loads no
# joint above DOOR_LOAD_PREF of its peak rating. The soft position loop leaves the pinching hand ~2 cm short under the
# door's load, and the top-up line from there keeps the sagged hand's orientation, which costs ~2 cm of reach (dev s180:
# 3.4 deg cost 2.3 cm; production s3603 / s3608 with ~1.7 cm: the top-up hit the reach limit, door 0.268 m <
# door_open_min; >= 2.2 cm topped up) and loads joint4 ~0.05 more than the planned stroke (dev s15 / s54 / s180 / s654 at
# 22.5 deg: 0.83-0.86 -> 0.88-0.91, s654's top-up failed the capacity check). Planning preferences, not limits (the
# capacity check is unchanged): without such a pinch, the first one with the reach margin, else the first feasible one
# (the stock choice).
DOOR_REACH_MARGIN = 0.025  # m
DOOR_LOAD_PREF = 0.80  # of the motors' peak torque, any joint, in the stroke check


def _retry_camera_reads(bench) -> None:
    """Every camera.read of this connection (pole / wrist reads AND the recorder's frames) retried up to 3x on Isaac's
    transient empty-render error under GPU load ('too many indices for array: array is 0-dimensional'; GPU P4c s0
    2026-11-13 08:17 died on it at the first pole-camera read). Same as carton.py's retry (the server renders again,
    the sim stays paused)."""
    t = getattr(getattr(bench, "aio", None), "_t", None)
    if t is None or getattr(t, "_camera_retry", False) or getattr(t, "_carton_retry", False):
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

    t.request, t._camera_retry = request, True


class FurnaceLoad(Transfer):
    def __init__(self, bench, cfg: dict, *, stage_path):
        _retry_camera_reads(bench)
        self.fc, self.bc = cfg["furnace"], cfg["boat"]
        super().__init__(bench, cfg, stage_path=stage_path,
                         env_exclude=(f"/World/Lab/Equipment/{cfg['furnace']['machine']}/door", f"/World/Props/{cfg['boat']['prop']}"))
        self.mass = float(self.bc["mass"]) + float(cfg["densetone"]["mass"])
        self.door_arm, self.boat_arm = self.fc.get("door_arm", "right"), self.bc.get("arm", "left")
        # rest / observe pose: the arms tucked (at Anvil's home the grippers would be inside the furnace's front)
        self.home = np.asarray(cfg["cell"]["start_q"], float)
        self.boat_grasp = None  # hand pose in the boat frame while carrying
        # where the furnace and its bench stood when the run started (taught_refs) and the rigid motion of each since
        # (refresh_frames): identity until taught_refs() is called
        self._refs, self._Cf, self._Cb = None, np.eye(4), np.eye(4)

    # ------------------------------------------------------------------ where the furnace and its bench are now
    # The cell was taught the furnace's points (set-down spots in the mouth, push depth, door slab, staging spot) with
    # the furnace and its bench where they stand at the start. The machine interface reports body-fixed affordance
    # frames live (hearth centre on the furnace body, the top of bench_mobile_3), so the taught points follow the
    # furnace / bench if they shift (under GPU dynamics bench_mobile_3 creeps while the door is worked, 2026-11-13).
    def _anchor(self, mid: str, aff: str, ms: list | None = None) -> np.ndarray:
        ms = ms if ms is not None else self._req("machine.list")
        m = next(x for x in ms if x["id"] == mid)
        return np.array(next(a["T_world"] for k, a in m["affordances"].items() if k.endswith(aff)), float)

    def _anchors(self) -> dict:
        ms = self._req("machine.list")
        return {"furnace": self._anchor(self.fc["machine"], "aff_hearth_centre", ms),
                "bench": self._anchor(self.fc.get("bench_machine", "bench_mobile_3"), "body/aff_top", ms)}

    def taught_refs(self) -> None:
        """Remember where the furnace and its bench stand now (call at the start of a run, before any contact)."""
        self._refs = self._anchors()
        self._Cf, self._Cb = np.eye(4), np.eye(4)

    def refresh_frames(self) -> dict:
        """Re-read the furnace's and the bench's body frames; the taught points move with them. Notes a shift > 2 mm."""
        if self._refs is None:
            return {}
        now = self._anchors()
        self._Cf = now["furnace"] @ np.linalg.inv(self._refs["furnace"])
        self._Cb = now["bench"] @ np.linalg.inv(self._refs["bench"])
        mv = {k: round(1e3 * float(np.linalg.norm(now[k][:3, 3] - self._refs[k][:3, 3])), 1) for k in now}
        if max(mv.values()) > 2.0:
            self.note("machine_shift", moved_mm=mv,
                      furnace_d_lab_mm=np.round(1e3 * (self.stage_T_world[:3, :3] @ (now["furnace"][:3, 3] - self._refs["furnace"][:3, 3])), 1).tolist(),
                      bench_d_lab_mm=np.round(1e3 * (self.stage_T_world[:3, :3] @ (now["bench"][:3, 3] - self._refs["bench"][:3, 3])), 1).tolist())
        return mv

    def flab(self, xyz) -> np.ndarray:
        """World point of a taught furnace point given in lab coordinates (follows the furnace)."""
        return (self._Cf @ np.array([*self.lab(xyz), 1.0]))[:3]

    def blab(self, xyz) -> np.ndarray:
        """World point of a taught bench-top point given in lab coordinates (follows the bench)."""
        return (self._Cb @ np.array([*self.lab(xyz), 1.0]))[:3]

    def to_flab(self, p_world) -> np.ndarray:
        """Lab coordinates, in the furnace's taught placement, of a world point (inverse of flab)."""
        p = np.linalg.inv(self._Cf) @ np.array([*np.asarray(p_world, float)[:3], 1.0])
        return (self.stage_T_world @ p)[:3]

    def grip(self, side, position, *, label, **kw):
        """ex.gripper + a 'close' / 'open' note with its duration (the film retimer plays gripper motions at 1x)."""
        g0 = float(getattr(self.bench.refresh(), side).gripper.position)
        g = self.ex.gripper(side, position, **kw)
        self.note("close" if position < g0 - 1e-4 else "open", side=side, label=label, finger=round(float(g.info.get("position", 0.0)), 4),
                  effort=round(float(g.info.get("effort", 0.0)), 3), duration=round(g.t_end - g.t_start, 2))
        return g

    # ------------------------------------------------------------------ machine interface
    def _req(self, op, **kw):
        return self.bench._l.run(self.bench.aio._t.request(op, **kw))

    def machine(self) -> dict:
        return next(m for m in self._req("machine.list") if m["id"] == self.fc["machine"])

    def aff(self, name: str, m: dict | None = None) -> np.ndarray:
        m = m or self.machine()
        return np.array(next(a["T_world"] for k, a in m["affordances"].items() if k.endswith(name)), float)

    def joint(self, name: str, m: dict | None = None) -> float:
        m = m or self.machine()
        j = m["joints"]
        return float((j if isinstance(j, dict) else dict((x[0], x[1]) for x in j))[name])

    def gt_boat(self) -> list | None:
        """Ground truth (scoring / debugging only): the boat's floor centre from its live ball-site frames."""
        try:
            m = next(x for x in self._req("machine.list") if x["id"] == self.bc["prop"])
        except StopIteration:
            return None
        P_ = [np.array(a["T_world"])[:3, 3] for k, a in m["affordances"].items() if "aff_ball_" in k]
        return np.round(np.mean(P_, axis=0), 4).tolist()

    def state(self, m: dict | None = None) -> dict:
        return (m or self.machine())["state"]

    def lab(self, xyz) -> np.ndarray:
        return (self.world_T_stage @ np.array([*xyz, 1.0]))[:3]

    # ------------------------------------------------------------------ collision context
    def _ck(self, side, *, door=True, **kw):
        """Transfer's collision context + the furnace door (not in the lab map: it moves) as spheres at its current
        lift, unless the caller works the door itself (door=False) or passes its own dynamic obstacles."""
        ck = super()._ck(side, **kw)
        if door and "dynamic" not in ck:
            ck["dynamic"] = self._door_spheres(self.joint("door_lift"))
        return ck

    def _boat_spheres(self) -> tuple[np.ndarray, np.ndarray]:
        """The carried boat (walls + floor) as spheres in the TCP frame."""
        T_hb = np.linalg.inv(self.boat_grasp)  # boat in hand
        s, h = 0.5 * self.bc["size"], self.bc["height"]
        pts = []
        for u in np.linspace(-s + 0.012, s - 0.012, 6):
            for v in (-s + 0.01, s - 0.01):
                pts += [(u, v, 0.012), (v, u, 0.012), (u, v, h - 0.012), (v, u, h - 0.012)]
            for w in np.linspace(-s + 0.012, s - 0.012, 6):
                pts.append((u, w, 0.01))
        P_ = np.c_[np.array(pts), np.ones(len(pts))] @ T_hb.T
        return P_[:, :3], np.full(len(pts), 0.013)

    def _door_spheres(self, lift: float):
        """The door at ``lift`` (its slab in front of the furnace face) as spheres in the bench frame."""
        x0, x1 = self.fc["door_slab_x"]
        y0, y1 = self.fc["door_y"]
        zb = self.fc["hearth_z"] + lift
        pts = [self.flab((x, y, z)) for x in np.linspace(x0 + 0.015, x1 - 0.015, 2) for y in np.arange(y0, y1 + 1e-9, 0.03)
               for z in np.arange(zb + 0.018, zb + self.fc["door_h"], 0.03)]
        # the door's side arms ride up with it along the case sides (build_furnace_carbolite.py arm_plate/arm_conn:
        # furnace frame x 0.330..front, y +-0.405..0.411, z 0.260..0.660; connectors y 0.29..0.411, z 0.372..0.450)
        fx, fy, fz = self.fc["origin_lab"]
        front = x1
        for sgn in (1, -1):
            for x in np.arange(fx + 0.33, front + 1e-9, 0.03):
                for z in np.arange(fz + 0.26 + lift, fz + 0.66 + lift + 1e-9, 0.03):
                    pts.append(self.flab((x, fy + sgn * 0.408, z)))
            for y in np.arange(0.29, 0.411 + 1e-9, 0.03):
                for z in (fz + 0.38 + lift, fz + 0.44 + lift):
                    pts.append(self.flab((front, fy + sgn * y, z)))
        return np.array(pts), np.full(len(pts), 0.018)

    def _ck_boat(self, *, contact=False, lift: float | None = None):
        kw = {"other_spheres": self._other_spheres(self.boat_arm), "finger_q": 0.002}
        if self.boat_grasp is not None:
            kw["attached"] = self._boat_spheres()
        kw["dynamic"] = self._door_spheres(self.joint("door_lift") if lift is None else lift)
        if contact:
            kw["ignore_env"] = "fingers"
        return kw

    # ------------------------------------------------------------------ door
    def door_grasp_pose(self, c, b, Yh) -> Pose:
        Zh = math.cos(b) * FWD + math.sin(b) * UP
        Xh = np.cross(Yh, Zh)
        return frame(Xh, Zh, c - PAD_X * Xh - (TIP_BELOW_TCP - 0.012) * Zh)

    def move_door(self, to_lift: float, label: str, *, with_pre=None, with_stroke=None) -> StepResult:
        """Pinch the door's lift wedge (door/aff_handle_l) and move it straight to ``to_lift`` (0 = closed).
        ``with_pre`` / ``with_stroke``: motions (transfer.JointGoal, ...) the other arm makes at the same time as the
        reach to the wedge / the door stroke (Transfer.parallel)."""
        side = self.door_arm
        m = self.machine()
        L0 = self.joint("door_lift", m)
        c = self.aff("door/aff_handle_l", m)[:3, 3]
        dz = to_lift - L0
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.014), "ignore_env": "fingers"}
        pl = self.planners[side]
        pick, reach_only, first = None, None, None  # preferred pick (opening); the first with the reach margin; the first feasible
        tried = []
        for b in np.radians(DOOR_PITCHES_DEG):  # a fixed pinch orientation that holds over the whole stroke
            if pick:
                break
            for Yh in (LAT, -LAT):
                cand = None
                for k in range(3):  # IK branches at the wedge: the straight-line stroke must be continuous from it
                    q_g = pl.ik(self.door_grasp_pose(c, b, Yh), q0, collision_kwargs=ck, seed=k)
                    if q_g is None:
                        break
                    path = pl.cartesian(q_g, self.door_grasp_pose(c + dz * UP, b, Yh), step=0.002, **ck)
                    tried.append((round(float(np.degrees(b)), 1), int(Yh[1]), k, pl.last_status))
                    if path is None:
                        continue
                    # the door pulls back on the hand (~27 N to start it moving, README): checked as a 3 kg payload
                    # at the TCP against the motors' peak and continuous ratings, like any carried load
                    # (timed as the gripped stroke it will run as: Transfer.time_stroke, contact caps if faster fails)
                    _, rep, _, _ = self.time_stroke(side, path, payload=DOOR_LOAD_KG if to_lift > L0 else DOOR_CLOSE_LOAD_KG, label=f"{label}: stroke check")
                    tried.append((round(float(np.degrees(b)), 1), int(Yh[1]), k, f"door load: peak {rep.peak_ratio.round(2).tolist()} ok={rep.ok}"))
                    if not rep.ok:
                        break
                    # the way in: traced back out from the grasp (one IK branch), its end free of the lab map
                    ck_o = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"}
                    for back_d in (0.06, 0.04):
                        back = pl.cartesian(q_g, Pose.from_matrix(self.door_grasp_pose(c, b, Yh).matrix @ _tz(-back_d)), step=0.002, **ck_o)
                        with _Margin(self.checkers[side], 0.004):
                            free = back is not None and not self.checkers[side].in_collision(np.asarray(back[-1]), **self._ck(side, door=False, avoid_balls=False, finger_q=0.024))
                        tried.append((round(float(np.degrees(b)), 1), int(Yh[1]), k, f"back {back_d}: {pl.last_status} free={free}"))
                        if free:
                            cand = (b, Yh, q_g, back)
                            break
                    if cand:
                        break
                if cand is None:
                    continue
                if dz <= 0:  # lowering: the first feasible pinch, as before
                    pick = cand
                    break
                # opening: the same straight line DOOR_REACH_MARGIN past the top, continuous from the stroke's end
                more = pl.cartesian(np.asarray(path[-1], float), self.door_grasp_pose(c + (dz + DOOR_REACH_MARGIN) * UP, b, Yh), step=0.002, **ck)
                tried.append((round(float(np.degrees(b)), 1), int(Yh[1]), 0, f"reach +{DOOR_REACH_MARGIN}: {pl.last_status}"))
                if more is not None and float(np.max(rep.peak_ratio)) <= DOOR_LOAD_PREF:
                    pick = cand
                    break
                if more is not None:
                    reach_only = reach_only or cand
                first = first or cand
        if pick is None and first is not None:  # no preferred pinch: the first with the reach margin, else as before
            pick = reach_only or first
            self.note("door_pick_fallback", label=label, reach_margin=reach_only is not None, pitch_deg=round(float(np.degrees(pick[0])), 1),
                      side_y=int(pick[1][1]))
        if pick is None:
            self.note("door_tries", tries=tried)
            return StepResult(False, f"{label}: no pinch orientation reaches the whole door stroke")
        b, Yh, q_g, back = pick
        g = self.door_grasp_pose(c, b, Yh)
        pre = Pose.from_matrix(g.matrix @ _tz(-0.06))
        self.note("door_plan", label=label, lift_from=round(L0, 3), lift_to=to_lift, pitch_deg=round(float(np.degrees(b)), 1), side_y=int(Yh[1]))
        self.caption(f"{label}: reach the door's lift wedge", cam=f"wrist_{side[0]}")
        self.refresh_frames()
        self.grip(side, 0.024, label=f"{label}: open fingers", max_time=0.6)
        other = self.boat_arm if side == self.door_arm else self.door_arm
        with _Margin(self.checkers[side], 0.004):
            ck_pre = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.024)}
            if with_pre is not None:
                r = self.parallel(**{side: JointGoal(np.asarray(back[-1], float), ck=ck_pre, timeout=8.0), other: with_pre},
                                  label=f"{label}: pre-grasp + {getattr(with_pre, 'label', None) or 'other arm'}")
                if not r.ok:  # the other arm's half may have failed: the door arm still needs its pre-grasp
                    r = self.plan_and_go(side, np.asarray(back[-1], float), label=f"{label}: pre-grasp", ck=ck_pre, timeout=8.0)
            else:
                r = self.plan_and_go(side, np.asarray(back[-1], float), label=f"{label}: pre-grasp", ck=ck_pre, timeout=8.0)
        if not r.ok:
            return r
        r = self.follow_path(side, list(reversed(back)), label=f"{label}: to wedge")
        if not r.ok:
            return r
        # the hand at the wedge (encoders, FK) vs the planned pinch pose, in the hand frame (x across the pads, y, z
        # along the fingers), and how far the wedge itself moved since the plan
        T_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        c_now = self.aff("door/aff_handle_l")[:3, 3]
        self.note("wedge_reach", hand_err_mm=np.round(1e3 * (g.matrix[:3, :3].T @ (T_now[:3, 3] - g.matrix[:3, 3])), 1).tolist(),
                  wedge_moved_mm=np.round(1e3 * (c_now - c), 1).tolist())
        self.caption(f"{label}: pinch the wedge (Anvil gripper law)")
        gr = self.pinch_wedges([side], label, speed=float(self.fc.get("door_pinch_speed", 0.008)), picks={side: ("door/aff_handle_l", b, Yh)})
        if not gr.ok:
            self.grip(side, 0.024, label=f"{label}: let go", max_time=0.6)
            return gr
        g = Pose.from_matrix(self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix)  # stroke from here
        self.caption(f"{label}: {'lift' if dz > 0 else 'lower'} the door {abs(dz) * 100:.0f} cm")
        tcp_z = lambda: float(self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).position[2])  # noqa: E731
        z0 = tcp_z()
        door_kg = DOOR_LOAD_KG if dz > 0 else DOOR_CLOSE_LOAD_KG  # the door's pull on the pinching hand as a TCP payload
        if with_stroke is not None:
            r = self.parallel(**{side: LineTo(Pose.from_matrix(_tz_world(g.matrix, dz)), ck=ck), other: with_stroke},
                              label=f"{label}: move door + {getattr(with_stroke, 'label', None) or 'other arm'}")
            if not r.ok and abs(tcp_z() - z0) < 0.01:  # nothing moved: the door stroke alone
                r = self.linear(side, Pose.from_matrix(_tz_world(g.matrix, dz)), label=f"{label}: move door", ck=ck, stroke=True, payload=door_kg)
        else:
            r = self.linear(side, Pose.from_matrix(_tz_world(g.matrix, dz)), label=f"{label}: move door", ck=ck, stroke=True, payload=door_kg)
        # the arm's own encoders: the door moved with the pinched hand. The soft Anvil position loop lags under the
        # door's load, so top up the stroke from the measured hand travel (twice at most)
        for _ in range(1):
            moved = tcp_z() - z0
            short = dz - moved
            if not r.ok or abs(short) < 0.008:
                break
            self.note("door_short", hand_travel=round(moved, 4), short=round(short, 4))
            g_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
            r = self.linear(side, Pose.from_matrix(_tz_world(g_now, short)), label=f"{label}: top up", ck=ck, stroke=True, payload=door_kg)
            if not r.ok and r.reason.startswith("no straight-line path"):
                # the hand sags under the door's load (a few deg of pitch), and along the sagged orientation the top lies
                # past the arm's reach (dev P4b s180: 3.4 deg cost 2.3 cm, 'joint jump 3.141 rad'): the same top with the
                # stroke's own pinch orientation, which the planned stroke reached
                T_top = _tz_world(g_now, short)
                T_top[:3, :3] = g.matrix[:3, :3]
                r = self.linear(side, Pose.from_matrix(T_top), label=f"{label}: top up (stroke orientation)", ck=ck, stroke=True, payload=door_kg)
        L1 = self.joint("door_lift")
        self.note("door_moved", lift=round(L1, 4), hand_travel=round(tcp_z() - z0, 4), ok=r.ok, reason=r.reason)
        self.grip(side, 0.024, label=f"{label}: let go", max_time=0.6)
        self.ex.settle(0.5)
        L2 = self.joint("door_lift")
        g_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        ck_o = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"}
        back = np.eye(4)
        back[:3, 3] = self.lab((0.05, 0, 0)) - self.lab((0, 0, 0))  # lab +x: straight away from the furnace face
        for T_away in (g_now @ _tz(-0.07), back @ g_now, g_now @ _tz(-0.04)):  # fingers off the wedge, then away
            if self.linear(side, Pose.from_matrix(T_away), label=f"{label}: let go", ck=ck_o, stroke=True).ok:
                break
            # near the wrist singularity at the top of the stroke a straight line can flip the wrist: a short
            # joint-space move to the same pose instead
            q_a = self.planners[side].ik(Pose.from_matrix(T_away), getattr(self.bench.refresh(), side).q, collision_kwargs=ck_o)
            if q_a is not None and self.plan_and_go(side, q_a, label=f"{label}: let go (joint move)", ck=ck_o).ok:
                break
        self.note("door_released", lift=round(L2, 4), lift_after=round(self.joint("door_lift"), 4))
        ok = L2 >= self.fc["door_open_min"] if to_lift > 0 else L2 < L0 - 0.01  # closing: progress counts (strokes)
        if not ok:
            return StepResult(False, f"{label}: door at {L2:.3f} m, wanted {to_lift:.3f}")
        return StepResult(True, "", info={"lift": L2})

    def _door_pick(self, side, aff_name, m, dz, load_kg):
        """A pinch on the wedge ``aff_name`` that holds over the whole stroke ``dz`` (continuous straight line, within
        the motors' ratings under ``load_kg`` at the TCP) and its straight way in. (b, Yh, q_g, back_path, c) or None."""
        c = self.aff(aff_name, m)[:3, 3]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.014), "ignore_env": "fingers"}
        ck_o = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"}
        pl = self.planners[side]
        th0 = self.ex.monitors[side].theta if self.ex is not None and self.ex.monitors[side].theta is not None else np.zeros(6)
        tried = []
        self._door_tried = tried
        for b in np.radians([20, 40, 0, 60, -20]):
            for Yh in (LAT, -LAT):
                for k in range(3):
                    q_g = pl.ik(self.door_grasp_pose(c, b, Yh), q0, collision_kwargs=ck, seed=k)
                    if q_g is None:
                        tried.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), k, "ik: " + pl.last_status[:40]))
                        break
                    path = pl.cartesian(q_g, self.door_grasp_pose(c + dz * UP, b, Yh), step=0.002, **ck)
                    if path is None:
                        tried.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), k, pl.last_status[:40]))
                        continue
                    _, rep, _, _ = self.time_stroke(side, path, payload=load_kg, label="door stroke check")
                    if not rep.ok:
                        tried.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), k, "load " + str(rep.detail)[:60]))
                        break
                    why = []
                    for back_d, mg in ((0.06, 0.004), (0.04, 0.004), (0.03, 0.004), (0.04, 0.001), (0.03, 0.001)):
                        back = pl.cartesian(q_g, Pose.from_matrix(self.door_grasp_pose(c, b, Yh).matrix @ _tz(-back_d)), step=0.002, **ck_o)
                        if back is None:  # trace it with IK seeded step by step (continuous branch, each step checked)
                            back = self._trace_line(side, q_g, self.door_grasp_pose(c, b, Yh).matrix, -back_d, ck_o)
                        if back is None:
                            msg = f"{back_d}: {pl.last_status[:24]}"
                            if back_d == 0.03 and mg == 0.004:
                                for dd in (0.0, 0.01, 0.02):
                                    q1 = q_g if dd == 0 else pl.ik(Pose.from_matrix(self.door_grasp_pose(c, b, Yh).matrix @ _tz(-dd)), q_g, collision_kwargs={})
                                    if q1 is not None:
                                        chk_ = self.checkers[side]
                                        msg += f" | at {dd}: " + str({kk: round(float(v[0]), 4) for kk, v in chk_.terms_batch(np.asarray(q1)[None], **ck_o).items()}) \
                                            + f" inc={chk_.in_collision(np.asarray(q1), **ck_o)} m={getattr(chk_, 'margin', None)} sm={getattr(chk_, 'self_margin', None)} keys={sorted(ck_o)}"
                            why.append(msg)
                            continue
                        full = self._ck(side, door=False, avoid_balls=False, finger_q=0.024)
                        with _Margin(self.checkers[side], mg):
                            free = not self.checkers[side].in_collision(np.asarray(back[-1]), **full)
                            if not free:
                                why.append(f"{back_d}/{mg}: " + str({kk: round(float(v[0]), 3) for kk, v in self.checkers[side].terms_batch(np.asarray(back[-1])[None], **full).items()}))
                        if free:
                            return b, Yh, q_g, back, c
                    tried.append((round(float(np.degrees(b))), int(np.sign(Yh[1])), k, "no free way in " + "; ".join(why)))
        return None

    def _trace_line(self, side, q_start, T_start, dist, ck, step=0.003, max_jump=0.08):
        """Joint waypoints along the TCP's own z axis from T_start (``dist`` metres, negative = backwards): IK seeded
        from the previous step, every step collision-checked under ``ck`` and continuous (no joint jumps)."""
        pl, chk = self.planners[side], self.checkers[side]
        n = max(2, int(abs(dist) / step) + 1)
        path, q = [np.asarray(q_start, float)], np.asarray(q_start, float)
        for k in range(1, n + 1):
            T = T_start @ _tz(dist * k / n)
            q1 = pl.ik(Pose.from_matrix(T), q, collision_kwargs=ck, restarts=8)
            if q1 is None or np.max(np.abs(np.asarray(q1) - q)) > max_jump or chk.in_collision(np.asarray(q1), **ck):
                return None
            q = np.asarray(q1, float)
            path.append(q)
        return path

    def wedge_error(self, side: str, aff: str, b: float, Yh) -> tuple[np.ndarray, np.ndarray, dict]:
        """Where this hand is vs its pinch on the lift wedge ``aff``: the pinch pose from the wedge's LIVE pose (the
        furnace's machine frames, physics views: live under GPU) and the planned pitch ``b`` / closing side ``Yh``,
        vs the hand's own FK. Returns (pinch pose 4x4, TCP error in the pinch's hand frame [x along the pad faces,
        y = the fingers' closing axis, z along the fingers], cam) where ``cam`` is the wrist camera's cross-check: the
        points between the open fingers (the wedge's face) in that frame, their closing-axis centre."""
        c = self.aff(aff)[:3, 3]
        G = FurnaceLoad.door_grasp_pose(self, c, b, Yh).matrix  # the class's pinch pose for the live wedge
        T = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        e = G[:3, :3].T @ (T[:3, 3] - G[:3, 3])
        cam = {}
        try:
            fr = self.read_fresh(f"wrist_{side[0]}")
            pts, _ = P.deproject(fr, max_depth=0.25)
            ph = (pts - T[:3, 3]) @ T[:3, :3]  # hand (TCP) frame
            m = (np.abs(ph[:, 1]) < 0.020) & (ph[:, 0] > -0.005) & (ph[:, 0] < 0.035) & (ph[:, 2] > -0.03) & (ph[:, 2] < 0.04)
            if m.sum() >= 40:
                z0 = np.percentile(ph[m, 2], 5)
                near = m & (ph[:, 2] < z0 + 0.012)  # the nearest surface between the fingers: the wedge
                ys = ph[near, 1]
                cam = {"n": int(near.sum()), "y_centre_mm": round(1e3 * 0.5 * (np.percentile(ys, 3) + np.percentile(ys, 97)), 1),
                       "y_span_mm": round(1e3 * (np.percentile(ys, 97) - np.percentile(ys, 3)), 1), "z_face_mm": round(1e3 * z0, 1)}
            else:
                cam = {"n": int(m.sum())}
        except Exception as ex_:  # noqa: BLE001 - the cross-check never blocks the pinch
            cam = {"error": repr(ex_)[:80]}
        return G, e, cam

    def centre_on_wedges(self, picks: dict, label: str, *, tol: float = 0.001, iters: int = 3) -> dict:
        """Pre-close centring (overseer-approved, what a technician does before squeezing): each hand, fingers open and
        astride its wedge, is brought onto its pinch pose for the wedge's live pose to < ``tol`` (FK; the soft
        position loops sag, so the command is corrected by the measured residual, up to ``iters`` lines at contact
        timing, both hands at once). ``picks``: {side: (aff, b, Yh)}. Returns the last error per side (mm)."""
        out = {}
        corr = {s_: np.zeros(3) for s_ in picks}
        for k in range(iters + 1):
            goals, errs, cams = {}, {}, {}
            for s_, (aff, b, Yh) in picks.items():
                G, e, cam = self.wedge_error(s_, aff, b, Yh)
                errs[s_], cams[s_] = e, cam
                if np.linalg.norm(e) > tol and k < iters:
                    corr[s_] = corr[s_] - e
                    G2 = G.copy()
                    G2[:3, 3] = G[:3, 3] + G[:3, :3] @ corr[s_]
                    goals[s_] = LineTo(Pose.from_matrix(G2), ck={**self._ck(s_, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"})
            out = {s_: np.round(1e3 * e, 1).tolist() for s_, e in errs.items()}
            self.note("wedge_centre", label=label, iter=k, hand_err_mm=out, cam=cams)
            if not goals:
                break
            if k == 0:
                self.caption(f"{label}: centre each hand on its wedge before the close (encoders + the wedge's position)")
            r = self.parallel(**goals, label=f"{label}: centre on the wedge")
            if not r.ok:
                self.note("wedge_centre_failed", reason=r.reason)
                break
        return out

    def pinch_wedges(self, sides: list, label: str, *, speed: float = 0.008, picks: dict | None = None) -> StepResult:
        """Pinch the door's lift wedge(s) with ``sides`` at once. First the pre-close centring (``picks``, see
        centre_on_wedges), then the force-commanded close (executor: a light find, the squeeze only once the fingers
        stop where BOTH pads touch the 28 mm wedge, ``expect`` DOOR_WEDGE_Q). lab-world's repro of the P5 two-hand
        launch: one pad landing first on the wedge's edge lets GPU PhysX's mimic follower finger carry the whole pinch
        (100-1700 N solver forces): never squeeze, never stroke unless both pads touch. A hand whose fingers stop wide
        (one pad on an edge) or closed on nothing relaxes, opens, is centred again, then tries 4 mm deeper along the
        fingers. ok False when a hand never gets both pads on its wedge: nothing is squeezed or stroked then."""
        closed = {s_: self.desc.arms[s_].gripper.closed for s_ in sides}
        wq = float(self.fc.get("door_wedge_q", DOOR_WEDGE_Q))
        if picks:
            self.centre_on_wedges(picks, label)

        def close(ss, lab_):
            r_ = self.parallel(**{s_: Grip(closed[s_], torque=GRIPPER.feedforward_torque, max_time=2.0, speed=speed, expect=wq)
                                  for s_ in ss}, label=lab_)
            arms = r_.info.get("arms", {})
            return {s_: dict(arms.get(s_, {})) for s_ in ss}

        info = close(list(sides), f"{label}: pinch")
        bad_ = lambda v: bool(v.get("one_sided") or v.get("missed"))  # noqa: E731
        self.note("door_pinch", finger={s_: round(float(v.get("position", 0.0)), 4) for s_, v in info.items()},
                  contact_q={s_: v.get("contact_q") for s_, v in info.items()}, one_sided=[s_ for s_, v in info.items() if v.get("one_sided")],
                  missed=[s_ for s_, v in info.items() if v.get("missed")], wedge_q=wq)
        for deeper in (0.0, 0.004):
            pend = [s_ for s_ in sides if bad_(info[s_])]
            if not pend:
                break
            self.caption(f"{label}: a finger stopped on the wedge's edge (gripper reads wide): open and re-centre")
            self.parallel(**{s_: Grip(0.024, max_time=0.6) for s_ in pend}, label=f"{label}: re-centre: open")
            if picks:
                self.centre_on_wedges({s_: picks[s_] for s_ in pend if s_ in picks}, label)
            if deeper:
                goals = {}
                for s_ in pend:
                    T = self.models[s_].tcp_pose(getattr(self.bench.refresh(), s_).q).matrix
                    goals[s_] = LineTo(Pose.from_matrix(T @ _tz(deeper)), ck={**self._ck(s_, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"})
                r = self.parallel(**goals, label=f"{label}: re-centre: deeper on the wedge")
                if not r.ok:
                    self.note("door_recentre_failed", sides=pend, reason=r.reason)
            info.update(close(pend, f"{label}: pinch again"))
            self.note("door_pinch", retry=deeper, finger={s_: round(float(info[s_].get("position", 0.0)), 4) for s_ in pend},
                      contact_q={s_: info[s_].get("contact_q") for s_ in pend}, one_sided=[s_ for s_ in pend if info[s_].get("one_sided")],
                      missed=[s_ for s_ in pend if info[s_].get("missed")])
        bad = [s_ for s_ in sides if bad_(info[s_])]
        if bad:
            return StepResult(False, f"{label}: {', '.join(bad)} never got both pads on the wedge (no squeeze, no stroke)")
        return StepResult(True, "", info={"pinch": info})

    def move_door_both(self, to_lift: float, label: str) -> StepResult:
        """Both hands on the door, one per lift wedge (the door arm on door/aff_handle_l, the boat arm on
        door/aff_handle_r), the stroke made by both arms at once: half the door's load per arm (a single arm
        from cart B trips joint4's 7 N m peak). The pads hold the door wherever it is let go."""
        m = self.machine()
        L0 = self.joint("door_lift", m)
        dz = to_lift - L0
        load = (DOOR_LOAD_KG if dz > 0 else DOOR_CLOSE_LOAD_KG) / 2
        sides = {self.door_arm: "door/aff_handle_l", self.boat_arm: "door/aff_handle_r"}
        picks = {}
        for side, aff in sides.items():
            pk = self._door_pick(side, aff, m, dz, load)
            if pk is None:
                self.note("door_pick_failed", side=side, aff=aff, c_lab=np.round(np.linalg.inv(self.world_T_stage) @ np.r_[self.aff(aff, m)[:3, 3], 1.0], 4)[:3].tolist(),
                          q0=np.round(getattr(self.bench.refresh(), side).q, 3).tolist(), tried=self._door_tried)
                return StepResult(False, f"{label}: the {side} arm reaches no pinch on {aff.split('/')[-1]} for the whole stroke")
            picks[side] = pk
        self.note("door_plan_both", label=label, lift_from=round(L0, 3), lift_to=to_lift,
                  pitch_deg={s_: round(float(np.degrees(pk[0]))) for s_, pk in picks.items()})
        ck_pre = {s_: self._ck(s_, door=False, avoid_balls=False, finger_q=0.024) for s_ in sides}
        ck_g = {s_: {**self._ck(s_, door=False, avoid_balls=False, finger_q=0.014), "ignore_env": "fingers"} for s_ in sides}
        self.caption(f"{label}: both hands to the door's lift wedges", cam=f"wrist_{self.boat_arm[0]}")
        r = self.parallel(**{s_: Grip(0.024, max_time=0.6) for s_ in sides}, label=f"{label}: open fingers")
        with _Margin(self.checkers[self.door_arm], 0.004), _Margin(self.checkers[self.boat_arm], 0.004):
            r = self.parallel(**{s_: JointGoal(np.asarray(pk[3][-1], float), ck=ck_pre[s_], timeout=12.0) for s_, pk in picks.items()},
                              label=f"{label}: both arms to the wedges")
        if not r.ok:
            return r
        r = self.parallel(**{s_: JointPath([np.asarray(q, float) for q in reversed(pk[3])]) for s_, pk in picks.items()},
                          label=f"{label}: fingers astride the wedges")
        if not r.ok:
            return r
        self.caption(f"{label}: pinch both wedges (Anvil gripper law)")
        pr = self.pinch_wedges(list(sides), label, speed=float(self.fc.get("door_pinch_speed", 0.008)),
                               picks={s_: (sides[s_], pk[0], pk[1]) for s_, pk in picks.items()})
        if not pr.ok:
            self.parallel(**{s_: Grip(0.024, max_time=0.6) for s_ in sides}, label=f"{label}: let go")
            return pr
        # the stroke starts from where each hand pinches now (a re-centred hand is no longer at the planned pose)
        G = {s_: Pose.from_matrix(self.models[s_].tcp_pose(getattr(self.bench.refresh(), s_).q).matrix) for s_ in sides}
        tcp_z = lambda s_: float(self.models[s_].tcp_pose(getattr(self.bench.refresh(), s_).q).position[2])  # noqa: E731
        z0 = {s_: tcp_z(s_) for s_ in sides}
        self.caption(f"{label}: {'lift' if dz > 0 else 'lower'} the door {abs(dz) * 100:.0f} cm with both arms")
        r = self.parallel(**{s_: LineTo(Pose.from_matrix(_tz_world(G[s_].matrix, dz)), ck=ck_g[s_]) for s_ in sides},
                          label=f"{label}: door stroke, both arms")
        short = {s_: dz - (tcp_z(s_) - z0[s_]) for s_ in sides}
        if r.ok and max(abs(v) for v in short.values()) > 0.008:  # the soft position loops lag under the load: top up
            self.note("door_short", short={k: round(v, 4) for k, v in short.items()})
            r = self.parallel(**{s_: LineTo(Pose.from_matrix(_tz_world(self.models[s_].tcp_pose(getattr(self.bench.refresh(), s_).q).matrix, short[s_])),
                                            ck=ck_g[s_]) for s_ in sides}, label=f"{label}: top up")
        L1 = self.joint("door_lift")
        self.note("door_moved", lift=round(L1, 4), hand_travel={s_: round(tcp_z(s_) - z0[s_], 4) for s_ in sides}, ok=r.ok, reason=r.reason, both=True)
        self.parallel(**{s_: Grip(0.024, max_time=0.6) for s_ in sides}, label=f"{label}: let go")
        self.ex.settle(0.5)
        L2 = self.joint("door_lift")
        ck_o = {s_: {**self._ck(s_, door=False, avoid_balls=False, finger_q=0.024), "ignore_env": "fingers"} for s_ in sides}
        g_now = {s_: self.models[s_].tcp_pose(getattr(self.bench.refresh(), s_).q).matrix for s_ in sides}
        r2 = self.parallel(**{s_: LineTo(Pose.from_matrix(g_now[s_] @ _tz(-0.07)), ck=ck_o[s_]) for s_ in sides}, label=f"{label}: fingers off the wedges")
        if not r2.ok:  # near the wrist singularity at the top: joint moves back, one arm at a time
            for s_ in sides:
                q_a = self.planners[s_].ik(Pose.from_matrix(g_now[s_] @ _tz(-0.07)), getattr(self.bench.refresh(), s_).q, collision_kwargs=ck_o[s_])
                if q_a is not None:
                    self.plan_and_go(s_, q_a, label=f"{label}: let go (joint move)", ck=ck_o[s_])
        self.note("door_released", lift=round(L2, 4), lift_after=round(self.joint("door_lift"), 4), both=True)
        ok = L2 >= self.fc["door_open_min"] if to_lift > L0 else L2 <= 0.004
        return StepResult(ok, "" if ok else f"{label}: door at {L2:.3f} m, wanted {to_lift:.3f}", info={"lift": L2})

    def close_door_any(self) -> StepResult:
        """Close the door: push its lift wedge down from the top if the arm reaches over it; else pinch the wedge
        and lower it in strokes (the pinch slips on the friction-held door, so it may take two or three)."""
        if self.fc.get("close_by_wedge_top", False):
            r = self.close_door()
            if r.ok:
                return r
            self.note("door_close_fallback", reason=r.reason)
        for k in range(3):
            # aim 2 cm past closed: the door stops on the lip (the pinch slips on the wedge), so the last strokes
            # still push with the arm's full position-loop force instead of stalling short of the lip
            r = self.move_door(-0.02, f"close the door (stroke {k + 1})")
            L = self.joint("door_lift")
            self.note("door_close_stroke", stroke=k + 1, lift=round(L, 4))
            if L <= 0.004:
                st = self.state()
                return StepResult(not st.get("door_open"), "")
        return StepResult(False, f"door still at {self.joint('door_lift'):.3f} m")

    def close_door(self, label="close the door") -> StepResult:
        """Push the door down to the lip: closed fingers on top of the lift wedge (pinching it and pulling down
        slips: the friction pads hold the door), straight down past the closed position (README: push down to
        close, ~15 N). The wedge is 80 mm tall around door/aff_handle_l."""
        side = self.door_arm
        pl = self.planners[side]
        m = self.machine()
        L0 = self.joint("door_lift", m)
        c = self.aff("door/aff_handle_l", m)[:3, 3]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = {**self._ck(side, door=False, avoid_balls=False, finger_q=0.0), "ignore_env": "fingers"}
        RAISE, DOWN = 0.063, L0 + 0.0115 + 0.008  # finger underside 5-12 mm above the wedge top; end 8 mm past closed
        pick = None
        for b in np.radians([20, 0, 40, -20]):
            for Yh in (LAT, -LAT):
                q_s = pl.ik(self.door_grasp_pose(c + RAISE * UP, b, Yh), q0, collision_kwargs=ck)
                if q_s is not None and pl.cartesian(q_s, Pose.from_matrix(_tz_world(self.door_grasp_pose(c + RAISE * UP, b, Yh).matrix, -DOWN)),
                                                    step=0.004, **ck) is not None:
                    pick = (b, Yh, q_s)
                    break
            if pick:
                break
        if pick is None:
            return StepResult(False, f"{label}: the wedge top is out of reach")
        b, Yh, q_s = pick
        top = self.door_grasp_pose(c + RAISE * UP, b, Yh)
        self.note("door_close_plan", lift_from=round(L0, 3), pitch_deg=round(float(np.degrees(b))))
        self.caption(f"{label}: fingers on top of the lift wedge", cam=f"wrist_{side[0]}")
        self.grip(side, self.desc.arms[side].gripper.closed, label=f"{label}: close fingers", max_time=0.6)
        up = Pose.from_matrix(_tz_world(top.matrix, 0.04))
        q_up = pl.ik(up, q_s, collision_kwargs=self._ck(side, door=False, avoid_balls=False, finger_q=0.0))
        r = self.plan_and_go(side, q_up if q_up is not None else q_s, label=f"{label}: above the wedge",
                             ck=self._ck(side, door=False, avoid_balls=False, finger_q=0.0) if q_up is not None else ck)
        if not r.ok:
            return r
        r = self.linear(side, top, label=f"{label}: onto the wedge", ck=ck)
        if not r.ok:
            return r
        T_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        self.note("wedge_top_reach", hand_err_mm=np.round(1e3 * (top.matrix[:3, :3].T @ (T_now[:3, 3] - top.matrix[:3, 3])), 1).tolist(),
                  wedge_moved_mm=np.round(1e3 * (self.aff("door/aff_handle_l")[:3, 3] - c), 1).tolist())
        self.caption(f"{label}: push it down to the lip")
        r = self.linear(side, Pose.from_matrix(_tz_world(top.matrix, -DOWN)), label=f"{label}: push down", ck=ck, stroke=True, payload=DOOR_CLOSE_LOAD_KG)
        self.ex.settle(0.4)
        L1 = self.joint("door_lift")
        self.note("door_pushed", lift=round(L1, 4), ok=r.ok)
        g_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        self.linear(side, Pose.from_matrix(_tz_world(g_now, 0.05)), label=f"{label}: lift off", ck=ck, stroke=True)
        self.ex.settle(0.3)
        L2 = self.joint("door_lift")
        st = self.state()
        self.note("door_closed", lift=round(L2, 4), door_open=st.get("door_open"))
        return StepResult(L2 <= 0.004 and not st.get("door_open"), "" if L2 <= 0.004 else f"{label}: door at {L2:.3f} m")

    # ------------------------------------------------------------------ boat
    def boat_look_q(self):
        """Boat-arm joints that put its wrist camera 25 (20) cm above the taught staging spot, looking down."""
        side = self.boat_arm
        c = self.blab((*self.bc["staging_center"], self.bc["surface_z"]))
        q0 = getattr(self.bench.refresh(), side).q
        for hgt in (0.25, 0.20):
            poses = [self.tcp_for_cam_look(c, hgt, yaw) for yaw in np.radians([180, 150, 210, 120, 240, 90, 270, 0])]
            q, _ = self.ik_any(side, poses, q0, **self._ck(side, avoid_balls=False))
            if q is not None:
                return q
        return None

    def observe_boat(self) -> dict | None:
        """The boat's pose from the boat arm's wrist camera, 25 cm above the taught staging spot (the pole camera looks
        ahead at the furnace; the staging spot is 0.7 m to the side)."""
        side = self.boat_arm
        self.refresh_frames()  # the staging spot moves with the bench
        c = self.blab((*self.bc["staging_center"], self.bc["surface_z"]))
        q = self.boat_look_q()
        if q is None:
            self.note("look_unreachable", side=side, label="boat")
            return None
        self.caption("find the boat: wrist camera", cam=f"wrist_{side[0]}")
        r = self.plan_and_go(side, q, label="look at the boat", ck=self._ck(side, avoid_balls=False))
        if not r.ok:
            self.note("look_failed", side=side, reason=r.reason)
            return None
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr)
        hs = self.bc["half_size"]
        m = (np.abs(pts[:, 0] - c[0]) < hs + 0.10) & (np.abs(pts[:, 1] - c[1]) < hs + 0.10) & (np.abs(pts[:, 2] - c[2]) < 0.08)
        sp = pts[m]
        pl = P.fit_plane(sp[np.abs(sp[:, 2] - c[2]) < 0.012], rng=np.random.default_rng(0))
        box = None
        if pl is not None:
            # the height map centred on what stands a wall's height above the bench near the taught spot (the boat need
            # not sit exactly where it was put down)
            hgt = sp @ pl.normal + pl.d
            walls = sp[(hgt > 0.015) & (hgt < 0.036)]
            cc = np.median(walls[:, :2], axis=0) if len(walls) > 200 else c[:2]
            if np.linalg.norm(cc - c[:2]) > 0.08:
                cc = c[:2]
            hm = P.height_map(sp[hgt < 0.06], cc, hs, res=0.002)
            box = P.find_box(hm, table_z=pl.z_at, size=self.bc["size"], height=self.bc["height"])
            balls = P.detect_spheres(sp, self.r, support=pl, rng=np.random.default_rng(1))
            self.note("perceive_boat", camera=f"wrist_{side[0]}", boat=None if box is None else {"xy": np.round(box["xy"], 4).tolist(),
                      "yaw_deg": round(float(np.degrees(box["yaw"])), 1), "rim_z": round(box["rim_z"], 4), "sides_mm": np.round(1e3 * box["sides"], 1).tolist()},
                      balls=[np.round(b.center, 4).tolist() for b in balls if b.inliers >= 12], table_z=round(pl.z_at, 4))
        if box is None:  # too little rim beside the finger blades: look again from a camera shifted clear of them
            box, pl = self._boat_second_look(c, sp, fr)
            if box is None:
                return None
        box["table_z"] = pl.z_at
        # the box yaw is ambiguous by 90 deg: take the one closest to the furnace's axis (boats go in square to it)
        a = (box["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        T = np.eye(4)
        T[:3, :3] = _rz(a)
        T[:3, 3] = [box["xy"][0], box["xy"][1], pl.z_at]
        box["T"] = T
        return box

    # observe_boat's second look (only when the first finds no boat). From the first look the wrist camera sees the two
    # finger blades fill the lower middle of its image, right where the boat lies: a boat >= ~6 mm further along lab +x
    # (toward the blades' side of the image at the usual look yaw) shows too little rim beside them for the ring fit
    # (DATASETS.md "P4b failure buckets": 11 of 13 there vs 1 of 47 below; GPU dumps of dev seeds 17 / 21: every depth
    # pixel valid, 36 % of the image is the blades). The second look moves the camera along its own image +Y, the blades'
    # side, so the boat shows in the upper half of the image beside the blade tips. (shift, height above the bench) in m,
    # the first reachable wins: 65 mm at 25 cm keeps ~0.7 of the rim visible over the boat's whole +-10 / +-4 mm, +-3 deg
    # range in a blade-silhouette model of the dumped frames (the first look: 0.21 at +10 mm to 0.44 at -10 mm).
    BOAT_LOOK2 = ((0.065, 0.25), (0.05, 0.22), (0.04, 0.20), (0.08, 0.25))
    BOAT_LOOK2_MAX_OFF = 0.04  # a second-look box further than this from the taught spot is clutter, not the boat

    def boat_look2_q(self, c, yaw0: float):
        """Boat-arm joints for the second look: the wrist camera straight down at a BOAT_LOOK2 height, shifted along its
        own image +Y from above the staging spot ``c``; image yaw ``yaw0`` (the first look's) first, then +-30..90 deg."""
        side = self.boat_arm
        q0 = getattr(self.bench.refresh(), side).q
        yaws = [yaw0 + math.radians(d) for d in (0, 30, -30, 60, -60, 90, -90)]
        for b, hgt in self.BOAT_LOOK2:
            # transfer._rot_down(yaw): image +X = (cos, sin, 0), image +Y = Z x X = (sin, -cos, 0)
            poses = [self.tcp_for_cam_look(np.asarray(c, float) + b * np.array([math.sin(y), -math.cos(y), 0.0]), hgt, y) for y in yaws]
            q, p = self.ik_any(side, poses, q0, **self._ck(side, avoid_balls=False))
            if q is not None:
                k = next(i for i, x in enumerate(poses) if x is p)
                return q, {"shift_mm": round(1e3 * b), "height_mm": round(1e3 * hgt), "yaw_deg": round(math.degrees(yaws[k])) % 360}
        return None, None

    def _boat_second_look(self, c, sp1, fr1):
        """The second look (BOAT_LOOK2): its cloud merged with the first look's ``sp1``, the height map centred on the taught
        spot (from here the median of what stands a wall's height above the bench is pulled by the clutter beside the
        spot, e.g. the cable bundle, which then wins the ring fit). Returns (box, plane) or (None, None)."""
        side = self.boat_arm
        T1 = np.asarray(fr1.pose.matrix, float)
        q, view = self.boat_look2_q(c, math.atan2(T1[1, 0], T1[0, 0]))
        if q is None:
            self.note("look2_unreachable", side=side, label="boat")
            return None, None
        self.caption("find the boat: wrist camera, second look", cam=f"wrist_{side[0]}")
        r = self.plan_and_go(side, q, label="look at the boat again", ck=self._ck(side, avoid_balls=False))
        if not r.ok:
            self.note("look2_failed", side=side, reason=r.reason)
            return None, None
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr)
        hs = self.bc["half_size"]
        m = (np.abs(pts[:, 0] - c[0]) < hs + 0.10) & (np.abs(pts[:, 1] - c[1]) < hs + 0.10) & (np.abs(pts[:, 2] - c[2]) < 0.08)
        sp = np.concatenate([sp1, pts[m]])
        pl = P.fit_plane(sp[np.abs(sp[:, 2] - c[2]) < 0.012], rng=np.random.default_rng(0))
        if pl is None:
            self.note("perceive_boat", camera=f"wrist_{side[0]}", look=2, view=view, boat=None, balls=[], table_z=None)
            return None, None
        hgt = sp @ pl.normal + pl.d
        hm = P.height_map(sp[hgt < 0.06], c[:2], hs, res=0.002)
        box = P.find_box(hm, table_z=pl.z_at, size=self.bc["size"], height=self.bc["height"])
        balls = P.detect_spheres(sp, self.r, support=pl, rng=np.random.default_rng(1))
        off = None if box is None else float(np.linalg.norm(box["xy"] - c[:2]))
        self.note("perceive_boat", camera=f"wrist_{side[0]}", look=2, view=view, boat=None if box is None else {"xy": np.round(box["xy"], 4).tolist(),
                  "yaw_deg": round(float(np.degrees(box["yaw"])), 1), "rim_z": round(box["rim_z"], 4), "sides_mm": np.round(1e3 * box["sides"], 1).tolist(),
                  "seen": box["seen"], "off_mm": round(1e3 * off, 1)},
                  balls=[np.round(b.center, 4).tolist() for b in balls if b.inliers >= 12], table_z=round(pl.z_at, 4))
        if box is None or off > self.BOAT_LOOK2_MAX_OFF:
            return None, None
        return box, pl

    def boat_grasps(self):
        """Candidate carry grasps (hand in the boat frame): a pinch across one y wall (one finger inside, one outside,
        fingertips ``tip_depth`` below the rim), the hand pitched ``phi`` from top-down toward the furnace. Hand Y =
        +lab-bench y for both walls: that keeps the pad at the bottom of the finger, the finger body rising up and back
        from it (the other sign hangs the finger body below the pad, through the boat's end wall)."""
        s, h = 0.5 * self.bc["size"], self.bc["height"]
        wc = s - 0.5 * self.bc["wall"]
        out = []
        for phi in np.radians(self.bc.get("pitch_deg", [50, 45, 55])):
            Zh = math.cos(phi) * -UP + math.sin(phi) * FWD
            Xh = np.cross(LAT, Zh)
            for wy in (wc, -wc):
                tip = np.array([0.0, wy, h - self.bc["tip_depth"]])
                out.append((round(float(np.degrees(phi))), wy, frame(Xh, Zh, tip - PAD_X * Xh - TIP_BELOW_TCP * Zh).matrix))
        return out

    def _follow_furnace(self, *Ts):
        """World targets planned against the furnace where it stood then, moved with it to where it stands now."""
        C0 = self._Cf.copy()
        self.refresh_frames()
        D = self._Cf @ np.linalg.inv(C0)
        return tuple(D @ T for T in Ts)

    def _boat_T(self, x, y, dz=0.0) -> np.ndarray:
        """The boat at taught furnace point (x, y) on the hearth (+dz): follows the furnace (refresh_frames)."""
        T = np.eye(4)
        T[:3, 3] = self.lab((x, y, self.fc["hearth_z"] + dz))
        return self._Cf @ T

    def load_boat(self, *, with_pre=None) -> StepResult:
        """Carry the boat into the mouth and set it down as deep as the arm reaches (the cell stands 0.2 m in front
        of the lip, so the boat goes in with its rear still over the lip), then push it home with the fingertips."""
        side = self.boat_arm
        pl = self.planners[side]
        box = self.observe_boat()
        if box is None:
            return StepResult(False, "boat not found at the staging spot")
        T_b = box["T"]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck_c = {**self._ck(side, avoid_balls=False, finger_q=0.012), "ignore_env": "fingers"}
        lift_plan = float(self.fc["door_open_lift"])
        chosen, tries = None, []
        for phi, wy, T_bh in self.boat_grasps():
            qg = pl.ik(Pose.from_matrix(T_b @ T_bh), q0, collision_kwargs=ck_c)
            if qg is None:
                tries.append((phi, round(wy, 3), "pick", pl.last_status))
                continue
            self.boat_grasp = T_bh
            for sx, sy in self.fc["set_down_xy"]:
                T_site, T_in = self._boat_T(sx, sy), self._boat_T(sx, sy, self.fc["carry_clear"])
                plan = None
                for dx in (0.03, 0.05, 0.07):  # pre-insert: carry height, dx in front of the set-down spot (full check)
                    T_o = self._boat_T(sx + dx, sy, self.fc["carry_clear"])
                    qo = pl.ik(Pose.from_matrix(T_o @ T_bh), qg, collision_kwargs=self._ck_boat(lift=lift_plan))
                    if qo is None:
                        continue
                    qi = pl.ik(Pose.from_matrix(T_in @ T_bh), qo, collision_kwargs=self._ck_boat(contact=True, lift=lift_plan))
                    if qi is None:
                        continue
                    with _Margin(self.checkers[side], SET_DOWN_MARGIN):
                        qs = pl.ik(Pose.from_matrix(_tz_world(T_site, 0.003) @ T_bh), qi, collision_kwargs=self._ck_boat(contact=True, lift=lift_plan))
                    if qs is not None:
                        plan = (T_o, T_in, T_site)
                        break
                if plan is None:
                    tries.append((phi, round(wy, 3), f"set down {sx},{sy}", pl.last_status))
                    continue
                chosen = (phi, wy, T_bh, qg, (sx, sy), plan)
                break
            self.boat_grasp = None
            if chosen:
                break
        if chosen is None:
            self.note("boat_grasp_tries", tries=tries)
            return StepResult(False, "no wall pinch both picks the boat and sets it down in the mouth")
        phi, wy, T_bh, qg, (sx, sy), (T_out, T_in, T_site) = chosen
        self.note("boat_plan", pitch_deg=phi, wall="+y" if wy > 0 else "-y", boat=np.round(T_b[:3, 3], 4).tolist(), set_down_lab=[sx, sy])
        g = Pose.from_matrix(T_b @ T_bh)
        # straight down onto the wall: the pitched fingers slide down in the wall's plane
        pre = Pose.from_matrix(_tz_world(g.matrix, 0.07))
        self.caption("boat: reach the crucible wall", cam=f"wrist_{side[0]}")
        self.grip(side, 0.012, label="boat: open fingers", max_time=0.6)
        ck_o = self._ck(side, avoid_balls=False, finger_q=0.012)
        q_pre = pl.ik(pre, qg, collision_kwargs=ck_o)
        if q_pre is None:
            return StepResult(False, "boat pre-grasp unreachable")
        if with_pre is not None:  # the other arm moves (e.g. parks) while this one reaches the boat
            other = self.door_arm if side == self.boat_arm else self.boat_arm
            r = self.parallel(**{side: JointGoal(q_pre, ck=ck_o), other: with_pre}, label="boat: pre-grasp + other arm")
            if not r.ok:
                r = self.plan_and_go(side, q_pre, label="boat: pre-grasp", ck=ck_o)
        else:
            r = self.plan_and_go(side, q_pre, label="boat: pre-grasp", ck=ck_o)
        if not r.ok:
            return r
        r = self.linear(side, g, label="boat: fingers astride the wall", ck=ck_c)
        if not r.ok:
            return r
        self.caption("boat: pinch the wall (Anvil gripper law, full squeeze)")
        gr = self.grip(side, self.desc.arms[side].gripper.closed, label="boat: pinch the wall", torque=GRIPPER.feedforward_torque, max_time=2.0, speed=0.02)
        self.note("boat_pinch", finger=round(gr.info["position"], 4), effort=round(gr.info["effort"], 3), duration=round(gr.t_end - gr.t_start, 2),
                  gt_boat=self.gt_boat() if _DEBUG else None)
        self.boat_grasp = T_bh
        self.caption("boat: lift")
        r = self.linear(side, Pose.from_matrix(_tz_world(g.matrix, self.bc.get("lift", 0.12))), holding=True, label="boat: lift", stroke=True, payload=self.mass,
                        ck=self._ck_boat(contact=True))
        if not r.ok:
            return r
        g2 = getattr(self.bench.refresh(), side).gripper
        self.note("boat_lifted", finger=round(g2.position, 4), gt_boat=self.gt_boat() if _DEBUG else None)
        if g2.position < 0.0005:  # closed past the 4 mm wall: nothing between the pads
            self.grip(side, 0.012, label="boat: open fingers", max_time=0.6)
            self.boat_grasp = None
            return StepResult(False, f"boat not in the gripper after the lift (fingers {2e3 * g2.position:.1f} mm)")
        self.caption("boat: carry to the furnace (collision-free plan; door is open)")
        T_out, T_in, T_site = self._follow_furnace(T_out, T_in, T_site)
        q_out = pl.ik(Pose.from_matrix(T_out @ T_bh), np.asarray(getattr(self.bench.refresh(), side).q, float), collision_kwargs=self._ck_boat())
        if q_out is None:
            return StepResult(False, "pre-insert pose unreachable")
        r = self.plan_and_go(side, q_out, holding=True, label="boat: carry", ck=self._ck_boat(), timeout=20.0)
        if not r.ok:
            return r
        T_out, T_in, T_site = self._follow_furnace(T_out, T_in, T_site)
        self.caption("boat: into the mouth", cam=f"wrist_{side[0]}")
        r = self.linear(side, Pose.from_matrix(T_in @ T_bh), holding=True, label="boat: into the mouth", ck=self._ck_boat(contact=True), stroke=True, payload=self.mass)
        if not r.ok:
            return r
        self.caption("boat: set down")
        with _Margin(self.checkers[side], SET_DOWN_MARGIN):
            r = self.linear(side, Pose.from_matrix(_tz_world(T_site, 0.003) @ T_bh), holding=True, label="boat: set down", ck=self._ck_boat(contact=True))
        if not r.ok:
            return r
        self.ex.settle(0.2)
        self.caption("boat: release")
        self.grip(side, 0.012, label="boat: release", max_time=0.8)
        self.ex.settle(0.3)
        self.boat_grasp = None
        self.note("boat_set_down", gt_boat=self.gt_boat() if _DEBUG else None)
        ck_r = {**self._ck(side, avoid_balls=False, finger_q=0.012), "ignore_env": "fingers", "dynamic": self._door_spheres(self.joint("door_lift"))}
        g_set = _tz_world(T_site, 0.003) @ T_bh
        with _Margin(self.checkers[side], SET_DOWN_MARGIN):  # straight up until the fingertips clear the rim
            r = self.linear(side, Pose.from_matrix(_tz_world(g_set, self.bc["tip_depth"] + 0.012)), label="boat: fingers out", ck=ck_r, stroke=True)
        if not r.ok:
            return r
        if self.fc.get("push_to_x") is None:
            self.hand_out_of_mouth(side, ck_r)
            self.park_side(side)
            return StepResult(True, "")
        return self.push_boat((sx, sy), float(self.fc["push_to_x"]))

    def hand_out_of_mouth(self, side, ck) -> bool:
        """After the set-down the boat arm's hand is over the lip, 4-6 mm from the lab map (CPU v3, GPU P4b_A s0): the
        planner's 8 mm margin puts it 'in collision' and the straight back-out up leaves the reach, so the arm never
        parked (and stayed in the pole camera's view of the mouth). Straight out toward the room first, at the
        fingers-out height (the reverse of the way the boat came in), fingers in the collision check."""
        ck = {k: v for k, v in ck.items() if k != "ignore_env"}
        g = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
        with _Margin(self.checkers[side], SET_DOWN_MARGIN):
            for back in (0.10, 0.08, 0.06, 0.04):
                T = g.copy()
                T[:3, 3] = self.lab_to_bench_vec(g, back)
                if self.linear(side, Pose.from_matrix(T), label="boat: hand out of the mouth", ck=ck, stroke=True).ok:
                    return True
        return False

    def _push_plan(self, at_y: float, x_rear: float, goal_rear: float, ck: dict):
        """One straight push: the deepest end (down to ``goal_rear``) that a single fixed hand orientation reaches
        from just behind the rear wall. Returns (pitch, tcp(x), start gap, end rear x, q at the start, dy) or None."""
        side = self.boat_arm
        pl = self.planners[side]
        # fingertips mid-wall (a push near the rim rides the inclined finger up over it)
        z = self.fc["hearth_z"] + self.bc["height"] - float(self.fc.get("push_below_rim", 0.014))
        seeds = [np.asarray(getattr(self.bench.refresh(), side).q, float), np.asarray(self.home, float)]
        ends = [e for e in np.arange(goal_rear, x_rear - 0.004, 0.01)]  # deepest first, at least 4 mm of progress (corrections)
        for end in ends:
            for dy in (0.0, -0.02, -0.03):  # contact south of the wall's middle when the arm's elbow needs it
                for b_d in self.fc.get("push_pitch_deg", [40, 50, 45, 30]):
                    bb = math.radians(b_d)
                    Zh = math.cos(bb) * FWD - math.sin(bb) * UP
                    for Xh0 in (UP, -UP, LAT, -LAT):
                        Xh = Xh0 - np.dot(Xh0, Zh) * Zh
                        if np.linalg.norm(Xh) < 0.5:
                            continue
                        Xh = Xh / np.linalg.norm(Xh)

                        def tcp(xr, Xh=Xh, Zh=Zh, dy=dy):
                            # the closed fingers' blades sit PAD_X along the hand's x (not on the TCP axis): without
                            # this offset a hand x toward lab up put the real fingertips 13 mm higher, on the rim, and
                            # on GPU they slid over it after 16-20 mm of a 60-80 mm stroke (P4c furnace-2 s4)
                            return frame(Xh, Zh, self.flab((xr + 0.003, at_y + dy, z)) - PAD_X * Xh - TIP_BELOW_TCP * Zh)  # 3 mm: tip pad

                        tcp.hand_x = np.round(Xh, 3).tolist()
                        for gap in (0.012, 0.02, 0.008):  # 12 mm first: at 20 mm the hand starts over the lip front (s0 08:26)
                            q0 = next((q for q in (pl.ik(tcp(x_rear + gap), sd, collision_kwargs=ck) for sd in seeds) if q is not None), None)
                            if q0 is not None and pl.cartesian(q0, tcp(end), step=0.004, **ck) is not None:
                                return b_d, tcp, gap, float(end), q0, dy
        return None

    def observe_boat_in_mouth(self, near_xy) -> dict | None:
        """The boat on the hearth, from the pole camera (it looks under the raised door into the mouth): the rim of a
        100 mm box 30 mm above the hearth. Returns lab centre xy, yaw (rad) and the fraction of the rim seen."""
        self.caption("pole camera: where is the boat now?", cam="top")
        self.refresh_frames()
        self.ex.settle(0.1)
        fr = self.read_fresh("top")
        pts, _ = P.deproject(fr)
        c = self.flab((near_xy[0], near_xy[1], self.fc["hearth_z"]))
        m = (np.abs(pts[:, 0] - c[0]) < 0.15) & (np.abs(pts[:, 1] - c[1]) < 0.12) & (np.abs(pts[:, 2] - c[2]) < 0.06)
        hm = P.height_map(pts[m], c[:2], 0.14, res=0.002)
        box = P.find_box(hm, table_z=c[2], size=self.bc["size"], height=self.bc["height"])
        if box is None:
            self.note("perceive_boat_mouth", boat=None)
            return None
        lab = self.to_flab([box["xy"][0], box["xy"][1], c[2]])  # in the furnace's taught placement
        yaw = (box["yaw"] - math.atan2(self._Cf[1, 0], self._Cf[0, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        out = {"xy": lab[:2], "yaw": float(yaw), "seen": box["seen"]}
        self.note("perceive_boat_mouth", camera="top", lab_xy=np.round(lab[:2], 4).tolist(), yaw_deg=round(float(np.degrees(yaw)), 1),
                  seen=box["seen"], gt_boat=self.gt_boat() if _DEBUG else None)
        return out

    def push_boat(self, at_xy, to_x: float) -> StepResult:
        """Slide the boat deeper along the hearth: closed fingertips on its rear wall's outer face, pushed straight
        in (lab -x), in as many straight strokes as the arm needs. Before each stroke the pole camera measures where
        the boat is (it can shift on release). Alumina on alumina, ~0.34 kg: a few newtons.

        Each stroke: fingertips down behind the wall, onto it at contact speed (alumina e 0.7: a fingertip arriving at
        stroke speed bats the boat ahead; GPU P4c s0 slid it 56 mm past the target, s4 turned it 43 deg), the push at
        stroke timing with its last 2 cm at contact speed (the boat stops with the hand), then the hand backs out
        the exact way it came in (recorded joint paths, reversed) and the pole camera re-measures the boat. Short of
        ``to_x`` by more than 5 mm: another (short) stroke."""
        side = self.boat_arm
        pl = self.planners[side]
        s = 0.5 * self.bc["size"]
        goal = to_x + s
        rear_max = self.fc.get("rear_max_x", -2.135)  # behind the door panel's inner face (-2.12), 15 mm to spare
        tol = float(self.fc.get("push_tol", 0.005))
        xy = np.array(at_xy, float)
        x_rear = xy[0] + s
        for stroke in range(5):
            seen = self.observe_boat_in_mouth(xy)
            if seen is not None:
                xy = seen["xy"]
                x_rear = xy[0] + s
            self.note("push_check", stroke=stroke, boat_x=round(float(xy[0]), 4), push_to_x=round(float(to_x), 4),
                      err_mm=round(1e3 * float(xy[0] - to_x), 1), yaw_deg=None if seen is None else round(float(np.degrees(seen["yaw"])), 1))
            if x_rear <= goal + tol:
                break
            ck = {**self._ck(side, avoid_balls=False, finger_q=0.0), "ignore_env": "fingers", "dynamic": self._door_spheres(self.joint("door_lift"))}
            with _Margin(self.checkers[side], SET_DOWN_MARGIN):  # the hand passes a few mm over the entrance lip
                plan = self._push_plan(xy[1], x_rear, goal, ck)
            if plan is None:
                self.note("push_no_plan", stroke=stroke, rear_x=round(float(x_rear), 4))
                break
            b_d, tcp, gap, end, q_a, dy = plan
            self.note("push_plan", stroke=stroke, pitch_deg=b_d, from_rear_x=round(float(x_rear), 3), to_rear_x=round(end, 3), contact_dy=dy, start_gap=gap,
                      hand_x=getattr(tcp, "hand_x", None))
            self.caption("boat: push it home along the hearth", cam=f"wrist_{side[0]}")
            self.grip(side, self.desc.arms[side].gripper.closed, label="push: close fingers", max_time=0.6)
            # transit (the released boat is not in the lab map): fingertips up 2 cm, a straight line over the rim to
            # 2 cm above the push start, then straight down behind the wall. Every joint path is recorded (way back).
            rec = _RecPaths(pl)
            with _Margin(self.checkers[side], SET_DOWN_MARGIN), rec:
                g_now = self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).matrix
                self.linear(side, Pose.from_matrix(_tz_world(g_now, 0.02)), label="push: fingers up", ck=ck, stroke=True)
                above = Pose.from_matrix(_tz_world(tcp(x_rear + gap).matrix, 0.02))
                r = self.linear(side, above, label="push: over the rim", ck=ck, stroke=True)
                if not r.ok:
                    r = self._approach_via_staging(side, above, q_a, ck, rec)
                if r.ok:
                    # the soft arm ends a fast move up to ~0.1 rad short of its goal: let it arrive before the line
                    # (GPU P4c s0, 2026-11-13 08:13: the line from the lagging pose went through the lip: 'collision
                    # along the line'); else the joint move to the planned start configuration
                    self.ex.settle(0.2)
                    r = self._line_from_commanded(side, tcp(x_rear + gap), rec, label="push: down behind the wall", ck=ck)
                    if not r.ok:
                        r = self.plan_and_go(side, q_a, label="push: down behind the wall (joint move)", ck=ck, slow=True, timeout=6.0)
                if r.ok:  # onto the wall at contact speed: the fingertips arrive nearly at rest (no bat)
                    r = self.linear(side, tcp(x_rear - 0.002), label="push: onto the wall", ck=ck)
                if r.ok:
                    # the hand ends ``push_over`` past the goal: the boat stops a few mm short of the fingertips (pad
                    # compliance, the soft arm's lag under the load; s4b: 6 mm short at 12 deg yaw)
                    over = float(self.fc.get("push_over", 0.003)) if end <= goal + 1e-6 else 0.0
                    for e in [end - over] * (over > 0) + list(np.arange(end, x_rear - 0.003, 0.01)):  # shallower if the line is blocked
                        r = self.linear(side, tcp(e), label="push", ck=ck, stroke=True, payload=self.mass, contact_tail=0.02)
                        if r.ok:
                            break
            self.note("pushed", ok=r.ok, gt_boat=self.gt_boat() if _DEBUG else None)
            self.refresh_frames()  # notes a furnace / bench shift > 2 mm (which motion moved it)
            with _Margin(self.checkers[side], SET_DOWN_MARGIN):
                r_out = self._retrace(side, rec.paths, ck, "push: back out the way in", careful=True)
            self.refresh_frames()
            if not r_out.ok:  # never plan a free-space move from inside the mouth (the boat and the hearth are close)
                return StepResult(False, f"push: the hand found no way back out of the mouth ({r_out.reason})")
            q_now = np.asarray(getattr(self.bench.refresh(), side).q, float)
            if self.checkers[side].in_collision(q_now, **ck):  # retrace incomplete: still within 8 mm of the furnace
                with _Margin(self.checkers[side], SET_DOWN_MARGIN):
                    self.plan_and_go(side, self.home, label="push: clear the view", ck=ck, timeout=10.0)
            else:
                self.plan_and_go(side, self.home, label="push: clear the view", ck=ck, timeout=10.0)
            if not r.ok:
                break
        seen = self.observe_boat_in_mouth(xy)
        if seen is not None:
            xy = seen["xy"]
            x_rear = xy[0] + s
        self.note("push_done", boat_x=round(float(xy[0]), 4), push_to_x=round(float(to_x), 4), err_mm=round(1e3 * float(xy[0] - to_x), 1),
                  yaw_deg=None if seen is None else round(float(np.degrees(seen["yaw"])), 1), **self._shift_note())
        self.park_side(side)
        ok = x_rear <= rear_max
        return StepResult(ok, "" if ok else f"push: boat rear at {x_rear:.3f}, door panel at -2.12", info={"rear_x": x_rear, "boat_x": float(xy[0])})

    def _approach_via_staging(self, side, above: Pose, q_a, ck, rec) -> StepResult:
        """The way in to ``above`` (2 cm over the push start, under the open door, a few mm over the lip): a
        free-space move at the planner's full 8 mm margin, straight to it or to a staging pose a few cm up / out from
        it and then a straight line in at the set-down margin. An RRT planned all the way at the 1 mm set-down margin grazed the furnace on
        the way back (GPU P4c s1 2026-11-13: furnace 6.0 mm; s4c on the old pad asset: launched 97 mm)."""
        pl, chk = self.planners[side], self.checkers[side]
        with _Margin(chk, PLAN_MARGIN):  # ``above`` itself is usually >= 8 mm clear (offline: env 10.1 mm at a 12 mm gap)
            q_up = pl.ik(above, q_a, collision_kwargs=ck)
            if q_up is not None:
                r = self.plan_and_go(side, q_up, label="push: behind the boat", ck=ck, timeout=10.0)
                if r.ok:
                    return r
        cart = type(pl).cartesian  # the planner's own method: these checks are not part of the recorded way in
        for dz, dx in ((0.04, 0.0), (0.03, 0.04), (0.06, 0.0), (0.0, 0.06), (0.05, 0.05)):
            T = above.matrix.copy()
            T[:3, 3] = self.lab_to_bench_vec(T, dx) + dz * UP
            with _Margin(chk, PLAN_MARGIN):
                q_s = pl.ik(Pose.from_matrix(T), q_a, collision_kwargs=ck)
            if q_s is None or cart(pl, q_s, above, step=0.004, **ck) is None:
                continue
            self.note("push_staging", up=dz, out=dx)
            with _Margin(chk, PLAN_MARGIN):
                r = self.plan_and_go(side, q_s, label="push: behind the boat", ck=ck, timeout=10.0)
            if not r.ok:
                return r
            self.ex.settle(0.2)
            return self._line_from_commanded(side, above, rec, label="push: in under the door", ck=ck)
        q_up = pl.ik(above, q_a, collision_kwargs=ck)
        return self.plan_and_go(side, q_up, label="push: behind the boat", ck=ck, timeout=10.0) \
            if q_up is not None else StepResult(False, "push: no approach above the start")

    def _line_from_commanded(self, side, target: Pose, rec, *, label, ck) -> StepResult:
        """A straight line (contact timing) planned from where the arm was COMMANDED to be (the end of the last
        recorded path), not from its measured joints: over the lip the soft loop's static sag left the hand 0.5 mm
        from the lab map at the 1 mm set-down margin, so the line from the measured pose was 'in collision' at its
        start although the commanded pose is clear (GPU P4c s0, 2026-11-13 08:26). Falls back to Transfer.linear."""
        pl = self.planners[side]
        q_meas = np.asarray(getattr(self.bench.refresh(), side).q, float)
        q_cmd = np.asarray(rec.paths[-1][1][-1], float) if rec.paths else q_meas
        if float(np.max(np.abs(q_cmd - q_meas))) < 0.15:
            path = pl.cartesian(q_cmd, target, step=0.004, **ck)
            if path is not None:
                return self.follow_path(side, [np.asarray(q, float) for q in path[1:]], label=label)
            self.note("linear_failed", label=label, side=side, status=getattr(pl, "last_status", ""), start="commanded")
        return self.linear(side, target, label=label, ck=ck)

    def _shift_note(self) -> dict:
        mv = self.refresh_frames() if self._refs is not None else {}
        return {"furnace_shift_mm": mv.get("furnace"), "bench_shift_mm": mv.get("bench")}

    def _retrace(self, side, paths, ck, label, *, careful: bool = False) -> StepResult:
        """Back out along recorded joint paths (_RecPaths), last first, each reversed: lines at stroke timing (the hand
        is empty and away from contact), RRT paths planned at the 1 mm set-down margin at contact timing (tight
        opening), others at free-space timing. A path the arm did not actually run (its end
        is not where the arm is) is skipped.

        ``careful`` (the push's way out of the furnace mouth): from rest, an RRT way in is replaced by a fresh plan out
        with the fingers counted and >= 3 mm clearance at contact timing (_out_of_mouth; if none, retraced as above);
        the furnace / bench frames are re-read after every path (a shift > 2 mm is noted with the path that made it).
        GPU P4c (praxis-data, 2026-11-14): 6 of 20 recorded runs shoved the furnace 3-26 mm on this way out, the
        forearm sweeping across the furnace front during the reversed RRT path, which was planned at the 1 mm
        set-down margin with the fingers ignored; its edges followed exactly (no blends, contact timing) shoved 6 of 6
        dev runs 11-46 mm, so the way out is planned afresh instead."""
        n = 0
        for kind, path, m_plan in reversed(paths):
            q_now = np.asarray(getattr(self.bench.refresh(), side).q, float)
            Q = np.asarray(path, float)
            d = np.max(np.abs(Q - q_now[None]), axis=1)
            k = int(len(Q) - 1 - np.argmin(d[::-1]))  # nearest waypoint (the latest on ties): a stroke stopped part-way
            if float(d[k]) > 0.2:  # the soft position loop ends a fast move up to ~0.11 rad short of its goal (s4b)
                self.note("retrace_skip", label=label, kind=kind, off_rad=round(float(d[k]), 3))
                continue
            rp = [Q[i] for i in range(k, -1, -1)]
            rp = rp[1:] if float(d[k]) < 1e-3 else rp
            if not rp:
                continue
            n += 1
            if kind == "line":
                r = self.follow_path(side, rp, label=label, stroke=True)
            else:
                r = None
                if careful:
                    self.ex.settle(0.2)  # from rest (the stroke before ends up to ~0.1 rad short of its goal, still moving)
                    q_now = np.asarray(getattr(self.bench.refresh(), side).q, float)
                    r = self._out_of_mouth(side, q_now, np.asarray(rp[-1], float), ck, label)
                if r is None:
                    pth = [q_now] + rp
                    # contact timing: these RRT paths were planned at the set-down margin (1 mm) through the mouth under
                    # the door; at free-space speed the soft arm's lag put the hand into the door (s4c, old pad asset:
                    # the furnace launched 97 mm)
                    traj = self.time_path(side, pth, ck=ck, slow=m_plan < 0.003)
                    rep = check_trajectory(self.models[side], traj, theta0=self.ex.monitors[side].theta if self.ex else None)
                    self.note("plan", label=label, side=side, waypoints=len(pth), duration=round(float(traj.duration), 2), plan_ms=0.0,
                              capacity_ok=rep.ok, peak_ratio=rep.peak_ratio.round(2).tolist(), retime=getattr(self.planners[side], "last_retime", None),
                              retrace=True)
                    r = self.ex.follow(side, traj) if rep.ok else StepResult(False, f"capacity check failed ({label}): {rep.detail}")
            if careful:
                self.note("retrace_segment", label=label, kind=kind, m_plan=round(float(m_plan), 4), **self._shift_note())
            if not r.ok:
                return r
        self.note("retraced", label=label, segments=n)
        return StepResult(True, "")

    def _out_of_mouth(self, side, q0, q_goal, ck, label) -> StepResult | None:
        """The push's way out of the furnace mouth to where the way in started, planned afresh with the fingers counted
        and real clearance (6, 4, then 3 mm), at contact timing. The way in is an RRT planned at the 1 mm set-down
        margin with the fingers ignored (they must reach the boat's wall): it passes the furnace front within ~1 mm,
        and retraced it shoved the furnace 3-26 mm in 6 of 20 recorded GPU runs (praxis-data, 2026-11-14).
        None if no such plan (start or goal inside the margin, no path): the caller retraces the recorded path."""
        pl, chk = self.planners[side], self.checkers[side]
        cko = {k: v for k, v in ck.items() if k != "ignore_env"}
        # a fixed joint goal: the angles nearest the start (goal_nearest_turn; bit for bit unchanged unless more than planner.GOAL_TURN_THRESHOLD away)
        q_goal = self.goal_nearest_turn(side, q0, np.asarray(q_goal, float), label=f"{label}: out of the mouth", site="furnace._out_of_mouth")
        for m in (0.006, 0.004, 0.003):
            with _Margin(chk, m):
                if chk.in_collision(q0, **cko) or chk.in_collision(q_goal, **cko):
                    continue
                t0 = time.monotonic()
                path = pl.plan(q0, q_goal, timeout=6.0, seed=len(self.events), **cko)
                if path is None:
                    continue
                traj = self.time_path(side, path, ck=cko, slow=True)
            rep = check_trajectory(self.models[side], traj, theta0=self.ex.monitors[side].theta if self.ex else None)
            self.note("plan", label=f"{label}: out of the mouth (replanned)", side=side, waypoints=len(path), margin=m,
                      duration=round(float(traj.duration), 2), plan_ms=round(1e3 * (time.monotonic() - t0), 1), capacity_ok=rep.ok,
                      peak_ratio=rep.peak_ratio.round(2).tolist(), retime=getattr(pl, "last_retime", None), retrace=True)
            return self.ex.follow(side, traj) if rep.ok else None
        self.note("out_of_mouth_fallback", label=label)
        return None

    def lab_to_bench_vec(self, T, d_lab_x: float):
        """Position of frame T moved ``d_lab_x`` metres along lab +x (toward the room), in the bench frame."""
        v = self.stage_T_world[:3, :3].T @ np.array([1.0, 0.0, 0.0])  # lab +x in the bench (world) frame
        return T[:3, 3] + d_lab_x * v

    def _box_spheres(self, T_boat):
        """The boat's walls (released, on the hearth) as spheres in the bench frame."""
        sz, h = 0.5 * self.bc["size"], self.bc["height"]
        pts = []
        for u in np.linspace(-sz + 0.01, sz - 0.01, 6):
            for v in (-sz + 0.01, sz - 0.01):
                pts += [(u, v, h - 0.01), (v, u, h - 0.01)]
        P_ = np.c_[np.array(pts), np.ones(len(pts))] @ T_boat.T
        return P_[:, :3], np.full(len(pts), 0.012)

    def park_side(self, side):
        q = np.asarray(getattr(self.bench.refresh(), side).q, float)
        if np.max(np.abs(q - self.home)) > 0.02:
            r = self.plan_and_go(side, self.home, label=f"park {side}", ck=self._ck_now(side))
            if not r.ok and "start in collision" in r.reason:
                # after the rocker press the arm is 7 mm from the fascia: back home at the 4 mm margin its approach
                # was planned with (_press_go; GPU P4c s2: the 8 mm park 'started in collision' even after backing out)
                with _Margin(self.checkers[side], 0.004):
                    self.plan_and_go(side, self.home, label=f"park {side}", ck=self._ck_now(side))

    def _ck_now(self, side) -> dict:
        """Collision context with the fingers as they are (Transfer's default models them open, 0.04: after the rocker
        press the closed fingers' open-finger spheres read 6 mm inside the fascia, so the park 'started in collision'
        and the arm stayed at the controls; GPU P4c s0/s1 2026-11-13)."""
        fq = float(getattr(self.bench.refresh(), side).gripper.position)
        return self._ck(side, avoid_balls=False, finger_q=max(fq, 0.0))

    def park(self) -> None:
        """Transfer.park with the fingers modelled as they are."""
        self.caption("observe: pole camera", cam="top")
        for side in ("left", "right"):
            self.park_side(side)

    # ------------------------------------------------------------------ controls
    def press_poses(self, p, sides=None):
        """A fingertip pose on the control at lab-bench point ``p`` (closed fingers, the tips toward the fascia, the
        hand level, pitched or yawed: the cell's mast stands right behind a level hand at the key row) and its
        free-space approach pose 6-9 cm out along -x; the first arm/orientation that reaches both. (side, pose, out)"""
        for side in sides or (self.door_arm, self.boat_arm):
            pl = self.planners[side]
            q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
            ck = {**self._ck(side, avoid_balls=False, finger_q=0.0), "ignore_env": "fingers"}
            for b_d, y_d in [(b, y) for y in (0, -30, 30, -20, -40, 20, 40, -50, 50) for b in (0, 30, 50, 70, -30, -50)]:
                bb, yy = math.radians(b_d), math.radians(y_d)  # pitch down (negative: from below), yaw about lab z (oblique)
                Zh = _rz(yy) @ (math.cos(bb) * FWD - math.sin(bb) * UP)
                for Xh0 in (UP, -UP, LAT, -LAT):
                    Xh = Xh0 - np.dot(Xh0, Zh) * Zh
                    if np.linalg.norm(Xh) < 0.5:
                        continue
                    Xh = Xh / np.linalg.norm(Xh)
                    pose = frame(Xh, Zh, p - PAD_X * Xh - TIP_BELOW_TCP * Zh)
                    q = pl.ik(pose, q0, collision_kwargs=ck, restarts=16)
                    if q is None:
                        continue
                    # the coarse finger spheres reach ~3 cm: the free-space approach ends 6-9 cm out from the fascia
                    full = self._ck(side, avoid_balls=False, finger_q=0.0)
                    for back in (0.06, 0.09):
                        # the way back out from the press configuration: the straight line if IK tracks it
                        # continuously, else the joint-space line to the nearest IK solution out there as long as
                        # the fingertip stays within 25 mm of the straight line, never past the fascia (near the wrist
                        # singularity the IK switches branch along the straight line)
                        out = Pose.from_matrix(_T_world(pose.matrix, -back * FWD))
                        path = pl.cartesian(q, out, step=0.002, **ck)
                        with _Margin(self.checkers[side], 0.004):  # the coarse finger spheres 6 cm off the fascia
                            if path is None:
                                q_o = pl.ik(out, q, collision_kwargs=full, restarts=16)
                                path = self._joint_line(side, q, q_o, pose.position, out.position, ck) if q_o is not None else None
                            if path is not None and not self.checkers[side].in_collision(np.asarray(path[-1]), **full):
                                yield side, pose, path
                                break

    def press_pose(self, p, sides=None):
        return next(self.press_poses(p, sides), (None, None, None))

    def _joint_line(self, side, qa, qb, pa, pb, ck, tol=0.025):
        """Joint-space interpolation qa -> qb (40 waypoints) if its fingertip path stays within ``tol`` of the
        straight segment pa -> pb, never goes past the press plane (+x lab) and is collision-free under ``ck``."""
        m, chk = self.models[side], self.checkers[side]
        Q = np.linspace(np.asarray(qa, float), np.asarray(qb, float), 40)
        P_ = np.array([m.tcp_pose(q).position for q in Q])
        u = np.asarray(pb, float) - np.asarray(pa, float)
        t = np.clip((P_ - pa) @ u / max(float(u @ u), 1e-12), 0, 1)
        dev = np.linalg.norm(P_ - (pa + t[:, None] * u), axis=1)
        beyond = float(np.max((P_ - pa) @ FWD))
        if dev.max() > tol or beyond > 0.001 or chk.in_collision_batch(Q, ck.get("finger_q", 0.0), ck.get("other_spheres"), ck.get("attached"),
                                                       ck.get("ignore_env", False), ck.get("dynamic")).any():
            return None
        return [q for q in Q]

    def press(self, aff_name: str, depth: float, *, hold: float = 0.3, label="press", until=None, max_hold: float = 60.0) -> StepResult:
        """Push a switch or key with the closed fingertips along -x (lab), ``depth`` past its rest surface."""
        p = self.aff(aff_name)[:3, 3]
        r = StepResult(False, f"{label}: unreachable")
        tried = 0
        for relax in (None, FOLDED_SELF_MARGIN):  # low, close controls may need the folded arm (sphere self check -3 mm)
            sm = {s_: self.checkers[s_].self_margin for s_ in ("left", "right")}
            try:
                if relax is not None:
                    for s_ in sm:
                        self.checkers[s_].self_margin = relax
                for side, best, out in self.press_poses(p):
                    tried += 1
                    self.note("press_plan", label=label, side=side, self_margin=relax, candidate=tried)
                    r = self._press_go(side, best, out, depth, hold=hold, label=label, until=until, max_hold=max_hold)
                    if r.ok or not r.reason.startswith("no collision-free path"):  # only an unplannable approach moves on
                        return r
                    if tried >= 4:
                        return r
            finally:
                for s_, v in sm.items():
                    self.checkers[s_].self_margin = v
        return r

    def _press_go(self, side, best, back_path, depth, *, hold, label, until, max_hold) -> StepResult:
        """``back_path``: joint waypoints of the straight line from the press pose back out (press_pose)."""
        ck = {**self._ck(side, avoid_balls=False, finger_q=0.0), "ignore_env": "fingers"}
        if self.ex is not None:
            self.grip(side, self.desc.arms[side].gripper.closed, label=f"{label}: close fingers", max_time=0.6)
        rec = _RecPaths(self.planners[side])
        with _Margin(self.checkers[side], 0.004), rec:  # as validated in press_pose
            r = self.plan_and_go(side, np.asarray(back_path[-1], float), label=f"{label}: approach", ck=self._ck(side, avoid_balls=False, finger_q=0.0),
                                 timeout=6.0)
        if not r.ok:
            return r
        r = self.follow_path(side, list(reversed(back_path)), label=f"{label}: to the fascia")
        if not r.ok:
            return r
        tgt = Pose.from_matrix(_T_world(best.matrix, depth * FWD))
        with _Margin(self.checkers[side], SET_DOWN_MARGIN), _SelfMargin(self.checkers[side], min(self.checkers[side].self_margin, FOLDED_SELF_MARGIN)):
            # the press stroke (<= 11 mm, straight into the switch): the hand touches the fascia, so no lab-map terms
            # (self and other-arm checks stay on)
            r = self.linear(side, tgt, label=f"{label}: push", ck={**ck, "ignore_env": True})
            if not r.ok:
                q_t = self.planners[side].ik(tgt, getattr(self.bench.refresh(), side).q, collision_kwargs={})
                if q_t is not None:
                    self.note("press_blocked", terms={k: round(float(v[0]), 4) for k, v in self.checkers[side].terms_batch(q_t[None], **ck).items()})
        m_ = self.machine()
        self.note("pressed", label=label, joints={k: round(v, 4) for k, v in (m_["joints"].items() if isinstance(m_["joints"], dict) else m_["joints"])
                                                   if k.startswith(("rocker", "key"))},
                  tcp_err_mm=round(1e3 * float(np.linalg.norm(self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).position - tgt.position)), 1))
        t0 = self.ex.t
        while True:
            self.ex.settle(min(hold, 0.25))
            if until is None:
                if self.ex.t - t0 >= hold:
                    break
            elif until() or self.ex.t - t0 > max_hold:
                break
        with _Margin(self.checkers[side], SET_DOWN_MARGIN), _SelfMargin(self.checkers[side], min(self.checkers[side].self_margin, FOLDED_SELF_MARGIN)):
            self.linear(side, best, label=f"{label}: release", ck={**ck, "ignore_env": True})
        r2 = self.follow_path(side, back_path, label=f"{label}: back out", stroke=True)
        if r2.ok and rec.paths:
            # back the way the approach came (it started from the park pose): 6-9 cm off the fascia the arm is ~7 mm
            # from the lab map, so the 8 mm park 'started in collision' and its straight-up escape went closer still
            # (GPU P4c s0-s3: the left arm stayed at the controls)
            with _Margin(self.checkers[side], 0.004):
                self._retrace(side, rec.paths, self._ck(side, avoid_balls=False, finger_q=0.0), f"{label}: back to the park pose")
        return StepResult(r.ok and r2.ok, "" if r.ok else r.reason)

    def run_steps(self, steps, verdict) -> dict:
        def step(name, r):
            verdict["steps"][name] = {"ok": bool(r.ok), "reason": r.reason}
            self.note("step", name=name, ok=bool(r.ok), reason=r.reason)
            return r.ok

        push = self.fc.get("push_to_x")
        if "push" not in steps:
            self.fc["push_to_x"] = None
        ok = True
        for s_ in steps:
            if not ok:
                break
            if s_ == "door":
                ok = step("open door", self.move_door(self.fc["door_open_lift"], "open the door"))
                self.park_side(self.door_arm)
            elif s_ == "load":
                ok = step("load boat", self.load_boat())
                self.park_side(self.boat_arm)
            elif s_ == "rocker":
                self.caption("switch on: press the rocker's 'I' half")
                ok = step("power on", self.press("rocker/aff_on", self.fc.get("rocker_depth", 0.011), hold=1.0, label="rocker I")) and bool(self.state()["power"])
                self.park()
        self.fc["push_to_x"] = push
        st = self.state()
        verdict.update(success=ok, final_state={k: st.get(k) for k in ("power", "setpoint_c", "chamber_temp_c", "door_open", "display")})
        return verdict

    def follow_path(self, side, path, *, label="path", stroke: bool = False) -> StepResult:
        """Follow given joint waypoints at contact speed (capacity-checked like every motion); ``stroke``: a move away
        from contact, timed like a gripped stroke (Transfer.time_stroke)."""
        from .capacity import CAPS, check_trajectory
        from .transfer import smooth_path_time

        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        path = [q0] + [np.asarray(q, float) for q in path]
        if stroke:
            traj, rep, mode, tcp_v = self.time_stroke(side, path, label=label)
        else:
            traj = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
            rep, mode, tcp_v = check_trajectory(self.models[side], traj, theta0=self.ex.monitors[side].theta if self.ex else None), "contact", None
        self.note("follow", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2), capacity_ok=rep.ok, timing=mode,
                  **({"tcp_mps": tcp_v} if tcp_v is not None else {}))
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        return self.ex.follow(side, traj)

    def set_setpoint(self, target: float) -> StepResult:
        """301 keys (manual 1.2.7): Page once -> SP display; hold Up (+1, repeat at 0.6 s, x10 after 3 s) until close,
        then single presses. The robot reads the controller's display (exowatt:setpoint_c / display)."""
        self.caption("controller: Page -> setpoint display")
        r = self.press("key_page/aff_page", KEY_DEPTH, hold=0.3, label="key Page")
        if not r.ok:
            return r
        sp = float(self.state()["setpoint_c"])
        self.note("setpoint", setpoint=sp, display=self.state().get("display"))
        if target - sp > 15:
            self.caption(f"controller: hold Up to {target:.0f} C")
            r = self.press("key_up/aff_up", KEY_DEPTH, label="key Up (hold)", until=lambda: float(self.state()["setpoint_c"]) >= target - 12, max_hold=90)
            if not r.ok:
                return r
        for _ in range(30):
            sp = float(self.state()["setpoint_c"])
            if abs(sp - target) < 0.5:
                break
            up = sp < target
            r = self.press("key_up/aff_up" if up else "key_down/aff_down", KEY_DEPTH, hold=0.3, label=f"key {'Up' if up else 'Down'}")
            if not r.ok:
                return r
        st = self.state()
        self.note("setpoint", setpoint=st["setpoint_c"], display=st.get("display"))
        return StepResult(abs(float(st["setpoint_c"]) - target) < 0.5, f"setpoint {st['setpoint_c']}")

    # ------------------------------------------------------------------ the task
    def run(self, ex: Executor, steps=None) -> dict:
        self.ex = ex
        self.events = []
        verdict = {"steps": {}}
        if steps is not None:  # a subset of the sequence (work-in-progress clips)
            return self.run_steps(steps, verdict)

        def step(name, r):
            verdict["steps"][name] = {"ok": bool(r.ok), "reason": r.reason}
            self.note("step", name=name, ok=bool(r.ok), reason=r.reason)
            return r.ok

        self.park()
        st0 = self.state()
        self.note("furnace_state", **{k: st0.get(k) for k in ("power", "setpoint_c", "chamber_temp_c", "door_open", "program_state")})
        ok = step("open door", self.move_door(self.fc["door_open_lift"], "open the door"))
        if ok:
            self.park_side(self.door_arm)
            ok = step("load boat", self.load_boat())
        if ok:
            ok = step("close door", self.close_door_any())
        if ok and not bool(self.state()["power"]):  # the 301's display is lit when the instrument switch is ON
            self.caption("switch on: press the rocker's 'I' half")
            ok = step("power on", self.press("rocker/aff_on", self.fc.get("rocker_depth", 0.011), hold=1.0, label="rocker I"))
            ok = ok and bool(self.state()["power"])
        if ok and abs(float(self.state()["setpoint_c"]) - float(self.fc["setpoint_c"])) >= 0.5:
            # only if the 301 is not already programmed (see lab_furnace.yaml preset_setpoint): its keys are 7 x 4 mm
            # caps flush with the bezel bars, too small for the Anvil fingertips; this works only with a stylus
            ok = step("setpoint", self.set_setpoint(float(self.fc["setpoint_c"])))
        self.park_side(self.door_arm)
        st = self.state()
        verdict.update(success=ok and bool(st["power"]) and not st["door_open"], final_state={k: st.get(k) for k in (
            "power", "setpoint_c", "chamber_temp_c", "heating", "door_open", "program_state", "sample_temp_c", "sample_count")})
        return verdict


def _noop():
    pass


def _tz(d: float) -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = d
    return T


def _T_world(M: np.ndarray, d) -> np.ndarray:
    M = np.array(M, float)
    M[:3, 3] += np.asarray(d, float)
    return M


def _tz_world(M: np.ndarray, dz: float) -> np.ndarray:
    M = np.array(M, float)
    M[2, 3] += dz
    return M


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def main(argv=None) -> int:
    from .run_transfer import Capture, VideoSink, look_at_optical, warm_camera  # noqa: F401 - shared harness bits

    import openyam_bench as yam

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="ws://127.0.0.1:8768")
    ap.add_argument("--config", default="robots/config/lab_furnace.yaml")
    ap.add_argument("--out", default="demo/runs/furnace")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-watch", action="store_true", help="skip the heat-up watch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", help="comma list: door,load,push,rocker (a subset; default: the whole sequence)")
    ap.add_argument("--title", default="OpenYAM, fully autonomous: loading the Carbolite furnace")
    ap.add_argument("--banner", default="contact physics only: door, switch and keys move because the fingers push them")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("websockets", "asyncio", "openyam_bench.client", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = yam.connect(a.target, timeout=120)
    bench.sim.pause()
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
    fl = FurnaceLoad(bench, cfg, stage_path=REPO / cfg["stage"])
    if a.video:
        h = cfg["hero"]
        if "hero" not in bench.cameras.names:
            eye, tgt = (W_S @ np.array([*h["eye"], 1.0]))[:3], (W_S @ np.array([*h["target"], 1.0]))[:3]
            bench.cameras.add("hero", mount="world", pose=look_at_optical(eye, tgt), width=1920, height=1080, hfov_deg=h["hfov_deg"], fps=30, depth=False)
        for c in ("hero", "top", "wrist_l", "wrist_r"):
            warm_camera(bench, c)
    t_wall = time.monotonic()
    fc = cfg["furnace"]
    bench.sim.reset(int(a.seed), home=False)
    if a.seed:  # scenario randomization: where the densetone sits on the boat's floor (it shifts the load)
        from .run_transfer import place_prop, random_quat

        rng = np.random.default_rng(a.seed)
        floor = np.array(fl.gt_boat())  # boat floor centre (scenario setup uses the twin's state)
        p = floor + np.array([*rng.uniform(-0.03, 0.03, 2), float(cfg["densetone"]["diameter"]) / 2 + 0.002])
        place_prop(bench, cfg["densetone"]["prop"], [*p.tolist(), *random_quat(rng)])
        log.info("seed %d: densetone at %s mm from the boat centre", a.seed, np.round(1e3 * (p[:2] - floor[:2]), 1).tolist())
    if fc.get("preset_setpoint"):  # scenario setup, not a robot action: the lab programmed the 301 (it keeps its setpoint)
        FurnaceLoad._req(fl, "machine.set", id=fc["machine"], name="setpoint_c", value=float(fc["setpoint_c"]))
    sink = VideoSink(out / "video" / "furnace.mp4", title=a.title) if a.video else None
    cap = Capture(bench, ["hero", "top", "wrist_l", "wrist_r"], sink=sink) if a.video else None
    ex = Executor(bench, capture=cap)
    if cap is not None:
        cap.overlay["trial"] = a.banner
        cap.active_robot_cam = "wrist_r"
    ex.settle(0.8)
    try:
        verdict = fl.run(ex, steps=a.steps.split(",") if a.steps else None)
        err = ""
    except Exception as e:  # noqa: BLE001
        log.exception("furnace run crashed")
        verdict, err = {"success": False, "steps": {}}, repr(e)
    watch = []
    if verdict.get("success") and not a.no_watch:
        fl._req("machine.set", id=cfg["furnace"]["machine"], name="time_scale", value=float(cfg["furnace"]["time_scale"]))
        if cap is not None:
            cap.overlay["caption"] = f"heating: thermal model x{cfg['furnace']['time_scale']} (1 s = {cfg['furnace']['time_scale'] / 60:.0f} min)"
            cap.active_robot_cam = "top"
        for _ in range(int(cfg["furnace"]["watch_s"])):
            ex.settle(1.0)
            s = fl.state()
            watch.append({"t_sim": round(ex.t, 2), "furnace_min": None, **{k: s.get(k) for k in ("chamber_temp_c", "sample_temp_c", "output_pct", "heating", "program_state")}})
            log.info("heat-up %s", watch[-1])
    if sink is not None:
        sink.close()
    # ground truth (scoring only)
    gt = {}
    if bench.simulated:
        bp = np.array(fl.gt_boat())  # boat floor centre (ball-site frames)
        dp = bench.world[cfg["densetone"]["prop"]].pose.position
        lab_b, lab_d = (np.linalg.inv(W_S) @ np.array([*bp, 1.0]))[:3], (np.linalg.inv(W_S) @ np.array([*dp, 1.0]))[:3]
        fc = cfg["furnace"]
        # boat: its rear edge behind the closed door's panel (inner face lab x -2.12), within the opening's width,
        # resting on the hearth (ball-site frames 18 mm above the hearth); ball inside it; door shut on the lip
        rear = lab_b[0] + 0.5 * cfg["boat"]["size"]
        st_end = fl.state()
        gt = {"boat_lab": np.round(lab_b, 4).tolist(), "ball_lab": np.round(lab_d, 4).tolist(), "boat_rear_x": round(float(rear), 4),
              "boat_in_furnace": bool(rear < -2.12 and 0.861 < lab_b[1] - 0.05 and lab_b[1] + 0.05 < 1.249 and abs(lab_b[2] - fc["hearth_z"] - 0.018) < 0.008),
              "ball_in_boat": bool(np.all(np.abs(lab_d[:2] - lab_b[:2]) < 0.046) and abs(lab_d[2] - lab_b[2]) < 0.01),
              "door_lift": round(fl.joint("door_lift"), 4), "power": st_end.get("power"),
              "heating_seen": bool(any(w.get("heating") for w in watch))}
        gt["success"] = bool(gt["boat_in_furnace"] and gt["ball_in_boat"] and gt["door_lift"] <= 0.004 and gt["power"]
                             and (gt["heating_seen"] or a.no_watch))
    mon = {s: ex.monitors[s].summary() for s in ("left", "right")}
    row = {"success_robot": bool(verdict.get("success")), "success_gt": gt.get("success"), "seed": a.seed, "gt": gt, "verdict": verdict, "sim_s": round(ex.t, 2), "wall_s": round(time.monotonic() - t_wall, 1),
           "peak_torque_ratio": {s: max(mon[s]["peak_tau_ratio"]) for s in mon}, "monitor": mon, "watch": watch, "error": err, "events": fl.events}
    (out / "run.json").write_text(json.dumps(row, indent=1, default=float))
    log.info("FURNACE success=%s gt=%s steps=%s final=%s", row["success_robot"], gt, verdict.get("steps"), verdict.get("final_state"))
    bench.close()
    return 0 if row["success_robot"] else 1


if __name__ == "__main__":
    sys.exit(main())
