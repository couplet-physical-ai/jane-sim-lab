"""Autonomous densetone transfer: pick a Denstone 57 ball at one station and put it in a fixture at the next.

Pipeline (zero human input; ground truth is used ONLY by :func:`score`):

1. Observe: both arms in the camera-clear pose; top (pole) camera RGB-D -> station table planes (RANSAC), ball
   detections (known-radius sphere RANSAC), place-fixture height map.
2. Choose the arm: the one with collision-free IK solutions for the pick, the place and both wrist-camera looks,
   and the cheapest joint-space cost.
3. Look closer: wrist camera straight above the ball (and later above the target) -> refined estimates.
4. Grasp: top-down, yaw chosen for IK + collision clearance; pre-grasp opening = ball + clearance; Cartesian descent
   to put the pads at the ball's equator with the fingertips just above the fixture floor; close with Anvil's gripper
   law (0.8 N*m feed-forward, Devbox default) and wait until the fingers stop on the ball; physics contact only.
5. Verify the grasp from the gripper itself (fingers stopped at the ball's width, like the real robot reads
   finger_joint1), lift, re-check.
6. Transport: collision-free joint-space plan (RRT-Connect + shortcut) with the ball attached to the TCP for
   collision checking (the physics grasp carries it), capacity-checked (motor torque/speed, grip force).
7. Place: Cartesian descent to a release height that clears every fixture wall under the fingers, open just
   enough to release, retreat.
8. Verify by perception (top + wrist camera): the ball rests in a free spot of the target fixture. Otherwise
   re-perceive it wherever it is and retry (pick again from there), up to ``retries`` times.

Dual-arm API (both arms at once)
    ``Transfer.parallel(left=..., right=..., label=...)`` runs one motion per arm CONCURRENTLY and returns one
    :class:`StepResult` (``info['arms'][side]`` per arm, ``info['mode']``, ``info['overlap_s']``,
    ``info['min_arm_clearance']``). Each arm's motion is one of

    - ``JointGoal(q)`` or a bare (6,) array: RRT-Connect plan to ``q``;
    - ``PoseGoal(pose)`` or a bare ``Pose``: collision-free IK closest to the current q, then a plan;
    - ``LineTo(pose)``: straight Cartesian TCP line, exact (like :meth:`Transfer.linear`);
    - ``JointPath(waypoints)`` or a bare (N,6) array: given joint waypoints, exact (like ``follow_path``);
    - ``Grip(position, torque=, speed=, max_time=)``: gripper command (the arm's joints hold);
    - a ``Trajectory``: executed as given; ``None``: the arm holds.

    Every spec takes ``holding=`` (carried payload: TCP payload mass for the capacity check + the ck's ``attached``
    spheres), ``slow=``, ``ck=`` (collision kwargs; default ``self._ck(side, holding=...)``), ``label=``, ``timeout=``.
    Safety: each arm is planned against the static lab map (the other arm left out when it moves too; an idle or
    gripper-only arm stays an obstacle), both are timed and capacity-checked, then the SYNCHRONIZED timeline (both
    trajectories sampled so no sphere moves > 3 mm per step, carried objects included) is checked for arm-arm
    sphere clearance >= the checker margin. On a conflict: delay one arm's start (smallest delay, best makespan),
    else re-plan the re-plannable arm around the other's swept volume (union of its spheres along its path, merged
    into the lab map), else run them one after the other with ordinary single-arm plans. Events: ``note('parallel',
    ...)`` with per-arm durations, delay, mode, overlap seconds and the planned + measured arm-arm clearance.

        r = tr.parallel(left=JointGoal(q_look), right=LineTo(pre_grasp, ck=ck_r), label="look + approach")
        r = tr.parallel(left=q_park, right=Grip(0.024))        # bare values work too
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from openyam_bench.control.trajectory import Trajectory
from openyam_bench.geometry import Pose

from . import dualarm as D
from . import perception as P
from .capacity import ARM_CAPACITY, CAPS, GRIPPER, accel_caps, check_trajectory, grip_check
from .executor import Executor, StepResult

log = logging.getLogger("lab_autonomy.transfer")

REPO = Path(__file__).resolve().parents[2]
ARM_URDF = REPO / "robots" / "vendor" / "openyam-bench" / "assets" / "openyam" / "urdf" / "openyam.urdf"
TCP_IN_HAND = 0.08  # m (specs gripper.tcp_in_hand)
TIP_IN_HAND = 0.1027  # m fingertip along hand +Z (specs)
TIP_BELOW_TCP = TIP_IN_HAND - TCP_IN_HAND
# The fine-tip fingers are slanted blades: near the tips (hand z 0.09-0.10) the pad faces span hand x 0.006..0.0245
# (collision hulls left/right_finger_c0/c1 sectioned at that height), so a small ball is centred on the pads, not on
# the TCP axis: ball centre at hand x = +0.015.
PAD_X = 0.015
GRIP_PRELOAD = float(os.environ.get("LAB_GRIP_PRELOAD", 0.002))  # m per finger: gripper target inside the ball's radius for a gentle grasp (see Transfer.pick)
GRIP_TOUCH = float(os.environ.get("LAB_GRIP_TOUCH", 0.0008))  # m per finger inside the ball: first, light stage of the close
GRIP_LIFT_OFF = 0.003  # m the lightly held ball is raised off its support before the full squeeze
GRIP_SPEED = float(os.environ.get("LAB_GRIP_SPEED", 0.02))  # m/s per finger: streamed closing speed for the grasp


@dataclass
class Station:
    name: str
    fixture: str
    center: np.ndarray  # world xy
    surface_z: float  # world z prior
    half_size: float


@dataclass
class Scene:
    """What perception currently believes (world frame)."""
    planes: dict = field(default_factory=dict)  # station -> Plane
    balls: list = field(default_factory=list)  # SphereDetection
    spots: list = field(default_factory=list)  # free place spots in the place fixture
    floor_z: dict = field(default_factory=dict)  # station -> fixture floor z
    hmaps: dict = field(default_factory=dict)
    t: float = 0.0


def _rot_down(yaw: float) -> np.ndarray:
    """Rotation with +Z pointing down (world -Z) and +X at ``yaw`` in the horizontal plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    X = np.array([c, s, 0.0])
    Z = np.array([0.0, 0.0, -1.0])
    Y = np.cross(Z, X)
    return np.stack([X, Y, Z], axis=1)


def _pose(R: np.ndarray, p) -> Pose:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return Pose.from_matrix(T)


@dataclass(kw_only=True)
class _Spec:
    holding: bool = False
    slow: bool = False
    ck: dict | None = None
    label: str = ""
    timeout: float = 4.0
    payload: float | None = None  # kg at the TCP for the capacity check (default: the densetone when holding)


@dataclass
class JointGoal(_Spec):
    """Planned joint move (RRT-Connect + shortcut) to ``q``."""
    q: object = None


@dataclass
class PoseGoal(_Spec):
    """Planned move to a TCP ``pose``: collision-free IK closest to the current configuration, then a plan."""
    pose: object = None


@dataclass
class LineTo(_Spec):
    """Straight Cartesian TCP line to ``pose`` (exact, like :meth:`Transfer.linear`; contact caps)."""
    pose: object = None


@dataclass
class JointPath(_Spec):
    """Given joint ``waypoints`` from the current configuration, followed exactly (contact caps by default, like
    ``follow_path``; the lab map is checked only if ``ck`` is given)."""
    waypoints: object = None
    slow: bool = field(default=True, kw_only=True)


@dataclass
class Grip:
    """Gripper command (the arm's joints hold): same law as :meth:`Executor.gripper`."""
    position: float = 0.0
    torque: float | None = None
    speed: float | None = None
    max_time: float = 2.0
    still_time: float = 0.25
    label: str = ""
    expect: float | None = None  # finger position when both fingers touch the object (force-commanded close checks it)


def as_motion(m):
    """Coerce a bare value to a motion spec: (6,) -> JointGoal, (N,6) -> JointPath, Pose -> PoseGoal."""
    if m is None or isinstance(m, (_Spec, Grip, Trajectory)):
        return m
    if isinstance(m, Pose):
        return PoseGoal(pose=m)
    a = np.asarray(m, float)
    if a.shape == (6,):
        return JointGoal(q=a)
    if a.ndim == 2 and a.shape[1] == 6:
        return JointPath(waypoints=a)
    raise TypeError(f"not a motion: {type(m).__name__} {getattr(a, 'shape', '')}")


def smooth_path_time(path, vmax, amax, rate_hz: float = 100.0) -> Trajectory:
    """One rest-to-rest quintic along a dense joint path (a Cartesian line), instead of stopping at every waypoint.
    The joint path is followed exactly (piecewise-linear in the path parameter), so its collision checks stay valid;
    the duration keeps every joint within ``vmax``/``amax`` (bounds use each joint's total travel, conservative)."""
    P = np.asarray(path, float)
    seg = np.abs(np.diff(P, axis=0))
    s = np.concatenate([[0.0], np.cumsum(np.max(seg / np.asarray(vmax), axis=1))])
    if s[-1] <= 1e-9:
        return Trajectory(np.array([0.0, 0.05]), np.array([P[0], P[-1]]))
    total = seg.sum(axis=0)
    T = float(max(np.max(1.875 * total / np.asarray(vmax)), np.max(np.sqrt(5.7735 * total / np.asarray(amax))), 0.1))
    t = np.linspace(0.0, T, max(3, int(np.ceil(T * rate_hz)) + 1))
    x = t / T
    b = (10 * x**3 - 15 * x**4 + 6 * x**5) * s[-1]
    Q = np.stack([np.interp(b, s, P[:, j]) for j in range(P.shape[1])], axis=1)
    return Trajectory(t, Q)


_DEBUG_GT = bool(int(__import__("os").environ.get("LAB_DEBUG_GT", "0")))
_LEGACY_RETIME = __import__("os").environ.get("LAB_RETIME", "") == "legacy"
_LEGACY_CAPS = (np.array([1.2, 1.2, 1.4, 2.5, 2.5, 3.0]), np.array([3.0, 3.0, 3.5, 8.0, 8.0, 10.0]))  # before 2026-11-12


class Transfer:
    def __init__(self, bench, cfg: dict, *, stage_path: str | Path, env_region=None, log_dir: Path | None = None, rgb_only: bool = False,
                 env_exclude: tuple[str, ...] = ()):
        from .collision import CollisionChecker, environment_from_usd
        from .planner import ArmPlanner
        from .robot_model import ArmModel

        self.bench, self.cfg, self.rgb_only = bench, cfg, rgb_only
        self.desc = bench.description
        self.stage_T_world = Pose.from_list(self.desc.stage_from_world).matrix
        self.world_T_stage = np.linalg.inv(self.stage_T_world)
        d = cfg["densetone"]
        self.r = float(d["diameter"]) / 2
        self.mass = float(d["mass"])
        self.mu = float(d.get("mu", 0.5))
        self.stations = {k: self._station(cfg[k]) for k in ("pick", "place") if k in cfg}
        self.log_dir = log_dir
        # robot models, environment (static lab geometry from the stage), planners
        t0 = time.monotonic()
        lo, hi = env_region or ((-0.45, -0.9, -0.95), (1.1, 0.9, 1.0))
        # the lab map: everything but the arms and the densetone (fixtures under /World/Props stay in it)
        self.env = environment_from_usd(str(stage_path), lo, hi, resolution=0.01, world_from_stage=self.world_T_stage,
                                        exclude_prefixes=("/World/Bench/left_arm", "/World/Bench/right_arm",
                                                          f"/World/Props/{cfg['densetone']['prop']}", *env_exclude))
        self.models, self.checkers, self.planners = {}, {}, {}
        for side in ("left", "right"):
            a = self.desc.arms[side]
            self.models[side] = ArmModel(str(ARM_URDF), a.base, side)
            self.checkers[side] = CollisionChecker(self.models[side], self.env, margin=0.008)
            self.planners[side] = ArmPlanner(self.checkers[side], a.chain(), a.base)
        log.info("environment + planners ready in %.1f s", time.monotonic() - t0)
        self._fk_wrist_extrinsics()
        cam = self.desc.cameras["wrist_l"]
        self.cam_in_hand = Pose.from_list(cam.mount_pose).matrix
        self.home = np.asarray(self.desc.arms["left"].home, float)
        self.ex: Executor | None = None
        self.events: list[dict] = []
        self.scene = Scene()

    def _fk_wrist_extrinsics(self) -> None:
        """Wrist camera extrinsics from the arm's own kinematics (FK of the measured joints to the URDF
        cam_wrist_optical frame), as on the real robot, instead of the pose the server reports. The server reads a
        camera's pose from its USD transform; under GPU dynamics PhysX writes the articulation's link poses to Fabric
        only, so an arm-mounted camera's USD pose stays where the arm started (measured: renders were live, poses
        stale, so every wrist depth point landed in the wrong place). On CPU the two agree to 0.00 mm / 0.000 deg
        (robots/tools/cam_fk_check.py). Patched once per camera object, so every module reading the wrist cams of
        this bench gets it."""
        import dataclasses

        for side in ("left", "right"):
            name = f"wrist_{side[0]}"
            try:
                cam = self.bench.cameras[name]
            except (KeyError, AttributeError, TypeError):
                continue
            if getattr(cam, "_fk_extrinsics", False):
                continue
            orig, model, bench = cam.read, self.models[side], self.bench

            def read(*a, _orig=orig, _side=side, _model=model, _bench=bench, **kw):
                fr = _orig(*a, **kw)
                st = getattr(_bench.refresh(), _side)
                T = _model.fk(np.asarray(st.q, float), float(st.gripper.position))["cam_wrist_optical"]
                return dataclasses.replace(fr, pose=Pose.from_matrix(T))

            cam.read = read
            cam._fk_extrinsics = True

    # ------------------------------------------------------------------ frames
    def _station(self, c: dict) -> Station:
        p = self.world_T_stage @ np.array([c["center"][0], c["center"][1], c["surface_z"], 1.0])
        return Station(c["station"], c["fixture"], p[:2], float(p[2]), float(c["half_size"]))

    def note(self, what: str, **kw) -> None:
        t = self.ex.t if self.ex else 0.0
        if _DEBUG_GT and self.bench.simulated:  # debugging only (LAB_DEBUG_GT=1): log the simulator's ball pose
            try:
                kw["_gt_ball"] = np.round(self.bench.world[self.cfg["densetone"]["prop"]].pose.position, 4).tolist()
            except Exception:  # noqa: BLE001
                pass
        self.events.append({"t": round(t, 3), "event": what, **kw})
        log.info("[t=%.2f] %s %s", t, what, {k: v for k, v in kw.items() if k != "detail"})
        if self.ex and self.ex.capture is not None:
            self.ex.capture.overlay["caption"] = kw.get("caption", self.ex.capture.overlay.get("caption", ""))

    def caption(self, text: str, cam: str | None = None) -> None:
        if self.ex and self.ex.capture is not None:
            self.ex.capture.overlay["caption"] = text
            if cam:
                self.ex.capture.active_robot_cam = cam

    # ------------------------------------------------------------------ collision context
    def _other_spheres(self, side: str):
        other = "right" if side == "left" else "left"
        st = self.bench.state
        a = getattr(st, other)
        c, r, _ = self.models[other].spheres_world(a.q, a.gripper.position)
        return (c, r)

    def _ck(self, side: str, *, holding: bool = False, avoid_balls: bool = True, finger_q: float | None = None) -> dict:
        kw = {"other_spheres": self._other_spheres(side)}
        if holding:
            kw["attached"] = (np.array([[PAD_X, 0.0, self._ball_below_tcp()]]), np.array([self.r]))  # ball centre in the TCP frame
        if avoid_balls and self.scene.balls and not holding:
            kw["dynamic"] = (np.array([b.center for b in self.scene.balls]), np.array([b.radius + 0.002 for b in self.scene.balls]))
        if finger_q is not None:
            kw["finger_q"] = finger_q
        return kw

    def _ball_below_tcp(self) -> float:
        """Ball centre distance below the TCP in a grasp (pads at the equator, tips just above the floor)."""
        return TIP_BELOW_TCP + self.tip_clear - self.r

    # m fingertip above the fixture floor at grasp. 8 mm (was 4): the open slanted blades narrow toward the palm, and
    # with the tips 4 mm up (soft-loop sag takes ~2 mm more) they pressed the ball's top; on GPU dynamics that
    # touch alone rolled the ball 5-11 mm out along -x before the pads closed (LAB_TRACE_FRAMES ball-in-hand traces).
    # 8 mm keeps the ball's equator in the pads' band (hand z 0.09-0.10) and its top clear of the blades.
    tip_clear = 0.008

    # ------------------------------------------------------------------ motion helpers
    def goal_nearest_turn(self, side: str, q0, q_goal, *, label: str, site: str) -> np.ndarray:
        """A fixed joint goal planned from ``q0`` (planner.nearest_turn_goal): each joint more than
        planner.GOAL_TURN_THRESHOLD from ``q0`` takes its 2 pi-equivalent angle nearest ``q0``, so an arm left wound by a
        policy (|q| > 2 pi since BAKEOFF A20) does not spin a held object a full turn back; noted as ``goal_nearest_turn``
        (label, side, site, joints, turns) ONLY when a goal changes (routines seed later plans from len(self.events)).
        Otherwise the goal comes back bit for bit and nothing is noted. Same pose: not a joint limit."""
        from .planner import GOAL_TURN_EVENT, log_goal_turn, nearest_turn_goal

        qg, joints, turns = nearest_turn_goal(q_goal, q0)
        log_goal_turn(site, side, label, q0, q_goal, joints)
        if joints:
            q0a, qga = np.asarray(q0, float), np.asarray(q_goal, float)
            kw = dict(label=label, side=side, site=site, joints=joints, turns=turns, q0=[round(float(q0a[j]), 4) for j in joints],
                      goal=[round(float(qga[j]), 4) for j in joints], planned=[round(float(qg[j]), 4) for j in joints])
            self.note(GOAL_TURN_EVENT, **kw)
            # every engagement of this routine object, kept apart from self.events, which run() resets: a DAgger take-over
            # backs off (parks) and then re-enters run() (GPU P5 s1 h2_p5_wound: the back-off's park dropped out of events)
            self.goal_turn_notes = [*getattr(self, "goal_turn_notes", []), {"t": round(float(self.ex.t), 3) if self.ex else 0.0, **kw}]
        return qg

    def plan_and_go(self, side: str, q_goal, *, holding=False, slow=False, label="move", ck=None, timeout: float = 4.0) -> StepResult:
        pl = self.planners[side]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = ck if ck is not None else self._ck(side, holding=holding)
        t0 = time.monotonic()
        # a joint goal a full turn or more away (IK unwraps toward its seed, so the wrist can accumulate turns; a policy
        # can leave it wound) would whirl the joint ~2 pi (carton: joint 6 at 11 rad/s lost the ball): the same angle
        # the nearest number of turns nearer (planner.nearest_turn_goal; was one turn, noted goal_unwound: the same
        # bits up to 3 pi, the same threshold; noted goal_nearest_turn now)
        q_goal = self.goal_nearest_turn(side, q0, np.asarray(q_goal, float).copy(), label=label, site="transfer.plan_and_go")
        path = pl.plan(q0, q_goal, timeout=timeout, seed=len(self.events), **ck)
        if path is None and pl.last_status == "start in collision":
            # the arm ends contact phases (release, retreat) inside the margin of the fixture / ball it just handled:
            # back straight up out of it, then plan
            terms = {k: round(float(v[0]), 4) for k, v in pl.checker.terms_batch(q0[None], **ck).items()}
            self.note("escape", label=label, side=side, terms=terms)
            tcp = self.models[side].tcp_pose(q0)
            esc = {k: v for k, v in ck.items() if k != "dynamic"}
            esc["ignore_env"] = "fingers"
            r = self.linear(side, tcp.translated(dz=0.05), holding=holding, label=f"{label}: back out", ck=esc)
            if r.ok:
                q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
                path = pl.plan(q0, np.asarray(q_goal, float), timeout=timeout, seed=len(self.events), **ck)
        if path is None:
            self.note("plan_failed", label=label, side=side, status=pl.last_status)
            return StepResult(False, f"no collision-free path ({label}: {pl.last_status})")
        traj = self.time_path(side, path, slow=slow, ck=ck, payload=self.mass if holding else 0.0)
        rep = check_trajectory(self.models[side], traj, payload_mass=self.mass if holding else 0.0,
                               theta0=self.ex.monitors[side].theta if self.ex else None)
        self.note("plan", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2),
                  plan_ms=round(1e3 * (time.monotonic() - t0), 1), capacity_ok=rep.ok, peak_ratio=rep.peak_ratio.round(2).tolist(),
                  retime=getattr(pl, "last_retime", None))
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        return self.ex.follow(side, traj)

    def linear(self, side: str, target: Pose, *, holding=False, label="linear", ck=None, speed=None, stroke: bool = False,
               payload: float | None = None, contact_tail: float = 0.0) -> StepResult:
        """Straight TCP line. Default timing = contact caps (CAPS.vmax_slow): use it for the last 1-2 cm INTO contact
        (wedge, wall, key, pan, seat). ``stroke=True``: a gripped stroke (door lift / lower, push once in contact,
        carries) at CAPS.vmax_stroke with the TCP <= CAPS.stroke_tcp_speed, if it passes check_trajectory with
        ``payload`` (kg; default: the ball when ``holding``); otherwise it falls back to the contact caps."""
        pl = self.planners[side]
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        ck = ck if ck is not None else self._ck(side, holding=holding, avoid_balls=False)
        path = pl.cartesian(q0, target, step=0.004, **ck)
        if path is None and "joint jump" in pl.last_status:  # near a wrist singularity: finer steps
            path = pl.cartesian(q0, target, step=0.0015, **ck)
        if path is None:
            self.note("linear_failed", label=label, side=side, status=getattr(pl, "last_status", ""))
            return StepResult(False, f"no straight-line path ({label})")
        load = float(payload) if payload is not None else (self.mass if holding else 0.0)
        theta0 = self.ex.monitors[side].theta if self.ex else None
        if stroke and contact_tail > 0 and len(path) > 3:
            # stroke timing, then the last ``contact_tail`` m (into contact / the final approach) at the contact caps
            m = self.models[side]
            P_ = m.link_transforms(np.asarray(path, float))[:, m.tcp_index, :3, 3]
            rem = np.linalg.norm(P_ - P_[-1], axis=1)
            k = int(np.argmax(rem <= contact_tail))
            if 1 <= k < len(path) - 1:
                head, rep_h, mode, tcp_v = self.time_stroke(side, path[:k + 1], payload=load, label=label)
                tail = smooth_path_time(path[k:], CAPS.vmax_slow, CAPS.amax_slow)
                t = np.concatenate([np.asarray(head.times, float), float(head.duration) + np.asarray(tail.times, float)[1:]])
                traj = Trajectory(t, np.concatenate([np.asarray(head.positions), np.asarray(tail.positions)[1:]]))
                rep = check_trajectory(m, traj, payload_mass=load, theta0=theta0)
                mode = f"{mode}+contact_tail"
            else:
                traj, rep, mode, tcp_v = self.time_stroke(side, path, payload=load, label=label)
        elif stroke:
            traj, rep, mode, tcp_v = self.time_stroke(side, path, payload=load, label=label)
        else:
            traj = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
            rep, mode, tcp_v = check_trajectory(self.models[side], traj, payload_mass=load, theta0=theta0), "contact", None
        self.note("linear", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2),
                  capacity_ok=rep.ok, peak_ratio=rep.peak_ratio.round(2).tolist(), timing=mode,
                  **({"tcp_mps": round(tcp_v, 3)} if tcp_v is not None else {}))
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        return self.ex.follow(side, traj)

    # ------------------------------------------------------------------ timing
    def time_stroke(self, side: str, path, *, payload: float = 0.0, label: str = "stroke"):
        """Timing of a GRIPPED stroke along a dense joint path (door lift / lower, push once in contact, carry):
        the faster of (a) CAPS.vmax_stroke/amax_stroke with the TCP peak <= CAPS.stroke_tcp_speed and (b) the contact
        caps, among those that pass check_trajectory with ``payload`` kg. Returns (traj, report, mode, tcp_peak_mps)."""
        theta0 = self.ex.monitors[side].theta if self.ex else None
        m = self.models[side]

        def tcp_peak(tr):
            P_ = m.link_transforms(np.asarray(tr.positions, float))[:, m.tcp_index, :3, 3]
            v = np.linalg.norm(np.gradient(P_, np.asarray(tr.times, float), axis=0), axis=1) if len(P_) > 1 else np.zeros(1)
            return float(v.max())

        tr_s = smooth_path_time(path, CAPS.vmax_stroke, CAPS.amax_stroke)
        v = tcp_peak(tr_s)
        if v > CAPS.stroke_tcp_speed:
            tr_s = Trajectory(np.asarray(tr_s.times, float) * (v / CAPS.stroke_tcp_speed), tr_s.positions)
        tr_c = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
        cands = sorted([(float(tr_s.duration), "stroke", tr_s), (float(tr_c.duration), "contact", tr_c)], key=lambda c: c[0])
        rep = None
        for _, mode, tr in cands:
            rep = check_trajectory(m, tr, payload_mass=payload, theta0=theta0)
            if rep.ok:
                return tr, rep, mode, round(tcp_peak(tr), 3)
            self.note("stroke_fallback", label=label, side=side, timing=mode, detail=rep.detail)
        return tr_c, rep, "contact", round(tcp_peak(tr_c), 3)

    def time_path(self, side: str, path, *, slow: bool = False, ck: dict | None = None, payload: float = 0.0) -> Trajectory:
        """Time a planned (RRT, shortcut) joint path at the controls-layer caps (``slow``: contact caps): corners
        blended (arcs re-checked against ``ck``, shrunk or dropped where they collide), time-optimal speed under
        per-joint vmax/amax, no stop at the waypoints (ArmPlanner.retime). With a ``payload`` (kg) the trajectory is
        slowed until the TCP acceleration is within ``CAPS.tcp_accel_hold`` (the grip check's design value)."""
        pl = self.planners[side]
        vmax, amax = (CAPS.vmax_slow, CAPS.amax_slow) if slow else (CAPS.vmax, CAPS.amax)
        if _LEGACY_RETIME:  # A/B only (LAB_RETIME=legacy): the old stop-at-every-waypoint quintic at the old caps
            pl.last_retime = {"legacy": True}
            return pl.time_parameterize(path, *((CAPS.vmax_slow, CAPS.amax_slow) if slow else _LEGACY_CAPS))
        if not slow:  # configuration-dependent: a stretched-out arm accelerates gently (position-loop lag budget)
            model, a_hi = self.models[side], np.asarray(amax, float)
            amax = lambda Q: np.minimum(a_hi[None], accel_caps(model, Q, payload))  # noqa: E731
        traj = pl.retime(path, vmax, amax, max_dev=CAPS.blend_dev, smooth=CAPS.smooth_s, **(ck or {}))
        if payload > 0 and len(traj.times) > 3:
            traj = self._limit_tcp_accel(side, traj, CAPS.tcp_accel_hold)
        return traj

    def _limit_tcp_accel(self, side: str, traj: Trajectory, limit: float) -> Trajectory:
        """Uniformly slow ``traj`` (time x f: speeds / f, accelerations / f^2) until the TCP's peak linear
        acceleration (FK, finite differences) is <= ``limit``."""
        m = self.models[side]
        P_ = m.link_transforms(np.asarray(traj.positions, float))[:, m.tcp_index, :3, 3]
        t = np.asarray(traj.times, float)
        A = np.gradient(np.gradient(P_, t, axis=0), t, axis=0)
        a = float(np.linalg.norm(A, axis=1).max())
        if a <= limit:
            return traj
        f = math.sqrt(a / limit)
        return Trajectory(t * f, traj.positions, np.asarray(traj.velocities) / f)

    def _exact_time(self, side: str, path, *, slow: bool = True) -> Trajectory:
        """Time a given joint path so it is followed EXACTLY: one smooth profile along a dense path (<= 0.1 rad
        between waypoints, e.g. a Cartesian line), else rest-to-rest per segment (sparse corners)."""
        P_ = np.asarray(path, float)
        vmax, amax = (CAPS.vmax_slow, CAPS.amax_slow) if slow else (CAPS.vmax, CAPS.amax)
        if len(P_) < 3 or np.max(np.abs(np.diff(P_, axis=0))) <= 0.1:
            return smooth_path_time(P_, vmax, amax)
        return self.planners[side].time_parameterize(P_, vmax, amax)

    # ------------------------------------------------------------------ dual arm
    ARM_ARM_RES = 0.003  # m: max sphere travel between two samples of the synchronized arm-arm check

    def _payload(self, spec) -> float:
        if getattr(spec, "payload", None) is not None:
            return float(spec.payload)
        return self.mass if getattr(spec, "holding", False) else 0.0

    @staticmethod
    def _kind(m) -> str | None:
        return None if m is None else {JointGoal: "joint", PoseGoal: "pose", LineTo: "line", JointPath: "path", Grip: "grip",
                                       Trajectory: "traj"}[type(m)]

    def _grip_spheres(self, side: str, st, target: float | None):
        """An arm that does not move as an obstacle: its spheres at the wider of its current and target opening."""
        a = getattr(st, side)
        f = float(a.gripper.position) if target is None else max(float(a.gripper.position), float(target))
        c, r, _ = self.models[side].spheres_world(a.q, f)
        return c, r

    def _plan_spec(self, side: str, m, kind: str, st, *, other_kind: str | None, other_grip: float | None) -> dict:
        """Plan + time + capacity-check one arm's motion WITHOUT executing it (no escape moves: see parallel())."""
        other = "right" if side == "left" else "left"
        pl = self.planners[side]
        q0 = np.asarray(getattr(st, side).q, float)
        out = {"side": side, "kind": kind, "spec": m, "q0": q0, "traj": None, "path": None, "ok": False, "reason": "",
               "label": getattr(m, "label", "") or kind, "replannable": kind in ("joint", "pose")}
        if kind == "grip":
            out.update(ok=True, finger=max(float(getattr(st, side).gripper.position), float(m.position)), attached=None)
            return out
        if kind == "traj":
            ck = {}
        elif m.ck is not None:
            ck = dict(m.ck)
        elif kind in ("line", "path"):
            ck = self._ck(side, holding=m.holding, avoid_balls=False)
        else:
            ck = self._ck(side, holding=m.holding)
        if other_kind in ("joint", "pose", "line", "path", "traj"):
            ck.pop("other_spheres", None)  # it moves too: arm-arm is checked on the synchronized timeline
        elif other_kind == "grip" and kind != "traj":
            ck["other_spheres"] = self._grip_spheres(other, st, other_grip)
        out["ck"] = ck
        out["finger"] = float(ck.get("finger_q", getattr(st, side).gripper.position))
        out["attached"] = ck.get("attached")
        t0 = time.monotonic()
        slow = getattr(m, "slow", False)
        if kind in ("joint", "pose"):
            if kind == "pose":
                q_goal = pl.ik(m.pose, q0, collision_kwargs=ck)
                if q_goal is None:
                    out["reason"] = f"no collision-free IK ({out['label']}: {pl.last_status})"
                    return out
            else:  # a fixed joint goal: the angles nearest the start (goal_nearest_turn; unchanged unless more than planner.GOAL_TURN_THRESHOLD away)
                q_goal = self.goal_nearest_turn(side, q0, np.asarray(m.q, float), label=out["label"], site="transfer._plan_spec")
            out["q_goal"] = q_goal
            path = pl.plan(q0, q_goal, timeout=m.timeout, seed=len(self.events), **ck)
            out["status"] = pl.last_status
            if path is None:
                out["reason"] = f"no collision-free path ({out['label']}: {pl.last_status})"
                return out
            traj = self.time_path(side, path, slow=slow, ck=ck, payload=self._payload(m))
            out["retime"] = getattr(pl, "last_retime", None)
        elif kind == "line":
            path = pl.cartesian(q0, m.pose, step=0.004, **ck)
            if path is None and "joint jump" in pl.last_status:
                path = pl.cartesian(q0, m.pose, step=0.0015, **ck)
            if path is None:
                out["reason"] = f"no straight-line path ({out['label']}: {pl.last_status})"
                return out
            traj = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
        elif kind == "path":
            path = [q0] + [np.asarray(q, float) for q in m.waypoints]
            if m.ck is not None and not pl.path_free(path, **ck):
                out["reason"] = f"joint path in collision ({out['label']})"
                return out
            traj = self._exact_time(side, path, slow=slow)
        else:  # an explicit trajectory
            path, traj = None, m
        out["path"], out["traj"] = path, traj
        out["plan_ms"] = round(1e3 * (time.monotonic() - t0), 1)
        rep = check_trajectory(self.models[side], traj, payload_mass=self._payload(m),
                               theta0=self.ex.monitors[side].theta if self.ex else None)
        out["peak_ratio"] = rep.peak_ratio.round(2).tolist()
        if not rep.ok:
            out["reason"] = f"capacity check failed ({out['label']}): {rep.detail}"
            return out
        out["ok"] = True
        return out

    def _timeline(self, p: dict, h: float) -> D.ArmTimeline:
        model = self.models[p["side"]]
        if p.get("traj") is None:
            return D.ArmTimeline.from_q(model, p["q0"][None], h, finger_q=p.get("finger", 0.04), attached=p.get("attached"))
        return D.ArmTimeline.build(model, p["traj"], h, finger_q=p["finger"], attached=p.get("attached"))

    def _replan_around(self, p: dict, q: dict, st) -> dict | None:
        """Re-plan arm ``p`` (joint/pose goal) around the swept volume of arm ``q``'s trajectory (union of its
        spheres along the whole path, merged into the lab map for this plan only)."""
        side = p["side"]
        h_sw = D.grid_step([q["traj"]], self.planners[q["side"]]._lever, res=0.01)
        C, r = D.swept_spheres(self.models[q["side"]], q["traj"], h_sw, finger_q=q["finger"], attached=q.get("attached"))
        sdf = D.swept_sdf(C, r)
        ck_ = self.checkers[side]
        env0 = ck_.env
        ck_.env = D.UnionSDF(env0, sdf)
        try:
            m = p["spec"]
            if p["kind"] == "pose":
                m = JointGoal(q=None, holding=m.holding, slow=m.slow, ck=m.ck, label=m.label, timeout=m.timeout, payload=m.payload)
                qg = self.planners[side].ik(p["spec"].pose, p["q0"], collision_kwargs=p["ck"])
                if qg is None:
                    return None
                m.q = qg
            else:
                m = JointGoal(q=p["q_goal"], holding=m.holding, slow=m.slow, ck=m.ck, label=m.label, timeout=max(m.timeout, 6.0), payload=m.payload)
            m.ck = p["ck"]
            out = self._plan_spec(side, m, "joint", st, other_kind=None, other_grip=None)
        finally:
            ck_.env = env0
        out["spec"] = p["spec"]
        out["kind"] = p["kind"]
        return out if out["ok"] else None

    def _run_single(self, p: dict) -> StepResult:
        """One arm's motion on its own (sequential fallback), with the other arm's CURRENT pose as an obstacle."""
        side, m, kind = p["side"], p["spec"], p["kind"]
        if kind == "grip":
            return self.ex.gripper(side, m.position, torque=m.torque, max_time=m.max_time, still_time=m.still_time, speed=m.speed,
                                   expect=m.expect)
        if kind == "traj":
            return self.ex.follow(side, m)
        ck = None
        if m.ck is not None:
            ck = dict(m.ck)
            if "other_spheres" in ck:
                self.bench.refresh()
                ck["other_spheres"] = self._other_spheres(side)
        if kind == "joint":
            return self.plan_and_go(side, m.q, holding=m.holding, slow=m.slow, label=p["label"], ck=ck, timeout=m.timeout)
        if kind == "pose":
            q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
            qg = self.planners[side].ik(m.pose, q0, collision_kwargs=ck if ck is not None else self._ck(side, holding=m.holding))
            if qg is None:
                return StepResult(False, f"no collision-free IK ({p['label']})")
            return self.plan_and_go(side, qg, holding=m.holding, slow=m.slow, label=p["label"], ck=ck, timeout=m.timeout)
        if kind == "line":
            return self.linear(side, m.pose, holding=m.holding, label=p["label"], ck=ck)
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        path = [q0] + [np.asarray(q, float) for q in m.waypoints]
        return self.ex.follow(side, self._exact_time(side, path, slow=m.slow))

    def measured_arm_clearance(self, i0: int = 0, i1: int | None = None) -> float:
        """Arm-arm clearance (sphere model, links only) over the executor's measured frames ``trace[i0:i1]``."""
        tr = self.ex.trace[i0:i1] if self.ex else []
        tr = [f for f in tr if isinstance(f, dict) and "left_q" in f]
        if not tr:
            return float("nan")
        tl = {s: D.ArmTimeline.from_q(self.models[s], np.array([f[f"{s}_q"] for f in tr]), 1.0,
                                      finger_q=np.array([max(0.0, f[f"{s}_g"]) for f in tr])) for s in ("left", "right")}
        return float(D.sync_clearance(tl["left"], tl["right"]).min())

    def parallel(self, left=None, right=None, *, label: str = "parallel", first: str | None = None,
                 allow_sequential: bool = True) -> StepResult:
        """Run one motion per arm CONCURRENTLY with arm-arm collision safety (see the module docstring).

        ``left`` / ``right``: JointGoal | PoseGoal | LineTo | JointPath | Grip | Trajectory | None (or bare values,
        :func:`as_motion`). ``first``: the arm that is never delayed and goes first if they must run one after the
        other (default: the longer motion). Returns a StepResult whose ``info`` has ``mode`` (parallel | delayed |
        replanned | sequential), ``arms`` (per-arm kind/duration/delay/ok/reason), ``overlap_s``,
        ``min_arm_clearance`` (planned, sphere model) and ``measured_arm_clearance`` (from the executed frames)."""
        assert self.ex is not None, "parallel() needs an executor (Transfer.run / self.ex = Executor(...))"
        specs = {"left": as_motion(left), "right": as_motion(right)}
        kinds = {s: self._kind(m) for s, m in specs.items()}
        active = [s for s in ("left", "right") if kinds[s] is not None]
        if not active:
            return StepResult(True, "", self.ex.t, self.ex.t, {"mode": "idle", "arms": {}})
        st = self.bench.refresh()
        t_plan = time.monotonic()
        P_ = {}
        for s in ("left", "right"):
            o = "right" if s == "left" else "left"
            if kinds[s] is None:
                P_[s] = {"side": s, "kind": None, "q0": np.asarray(getattr(st, s).q, float), "traj": None,
                         "finger": float(getattr(st, s).gripper.position), "attached": None, "ok": True}
                continue
            P_[s] = self._plan_spec(s, specs[s], kinds[s], st, other_kind=kinds[o],
                                    other_grip=specs[o].position if kinds[o] == "grip" else None)
        failed = {s: p for s, p in P_.items() if not p["ok"]}
        info = {"label": label, "arms": {}}
        mode, delay = "parallel", {"left": 0.0, "right": 0.0}
        order = [s for s in ("left", "right") if kinds[s] is not None]
        dur = {s: float(P_[s]["traj"].duration) if P_[s].get("traj") is not None else 0.0 for s in P_}
        if first in ("left", "right") and first in order:
            order.sort(key=lambda s: s != first)
        else:
            order.sort(key=lambda s: -dur[s])
        margin = min(self.checkers["left"].margin, self.checkers["right"].margin)
        dmin = None
        if failed:
            # an arm that starts inside a fixture's margin (end of a contact phase) needs plan_and_go's back-out move
            if allow_sequential and all("start in collision" in p["reason"] for p in failed.values()):
                mode = "sequential"
            else:
                why = "; ".join(f"{s}: {p['reason']}" for s, p in failed.items())
                self.note("parallel_failed", label=label, reason=why)
                return StepResult(False, why, self.ex.t, self.ex.t, {"mode": "plan_failed", "arms": {s: {"reason": p.get("reason", "")} for s, p in P_.items()}})
        else:
            lever = self.planners["left"]._lever
            h = D.grid_step([p.get("traj") for p in P_.values()], lever, res=self.ARM_ARM_RES)
            TL = {s: self._timeline(P_[s], h) for s in ("left", "right")}
            d0 = D.sync_clearance(TL["left"], TL["right"])
            dmin = float(d0.min())
            moving = [s for s in ("left", "right") if P_[s].get("traj") is not None]
            if dmin < margin:
                k_hit = int(np.argmax(d0 < margin))
                info["conflict_t"] = round(k_hit * h, 3)
                fdt = self.ex.spf * self.ex.dt
                cands = []
                if len(moving) == 2:
                    for a_, b_ in ((order[0], order[1]), (order[1], order[0])):
                        dl, c = D.find_delay(TL[a_], TL[b_], margin, step_s=fdt)
                        if dl is not None:
                            cands.append((max(dur[a_], dl + dur[b_]), dl, b_, c))
                if cands:
                    _, dl, b_, c = min(cands, key=lambda x: (x[0], x[1]))
                    delay[b_] = dl
                    P_[b_]["traj"] = D.delayed(P_[b_]["traj"], dl)
                    mode, dmin = "delayed", c
                else:
                    mode = "sequential"
                    for b_ in sorted([s for s in moving if P_[s]["replannable"]], key=lambda s: dur[s]):
                        a_ = "right" if b_ == "left" else "left"
                        if P_[a_].get("traj") is None:
                            continue  # a static other arm was already an obstacle in the plan
                        rp = self._replan_around(P_[b_], P_[a_], st)
                        if rp is None:
                            continue
                        h2 = D.grid_step([P_[a_]["traj"], rp["traj"]], lever, res=self.ARM_ARM_RES)
                        d2 = float(D.sync_clearance(self._timeline(P_[a_], h2), self._timeline(rp, h2)).min())
                        if d2 >= margin:
                            P_[b_] = rp
                            dur[b_] = float(rp["traj"].duration)
                            mode, dmin = "replanned", d2
                            break
                    if mode == "sequential" and not allow_sequential:
                        why = f"arm-arm conflict at t={info['conflict_t']} s (clearance {dmin * 1e3:.0f} mm) and no delay/replan resolves it"
                        self.note("parallel_failed", label=label, reason=why)
                        return StepResult(False, why, self.ex.t, self.ex.t, {"mode": "conflict", "arms": {}})
        info["plan_s"] = round(time.monotonic() - t_plan, 3)
        t0 = self.ex.t
        i0 = len(self.ex.trace)
        if mode == "sequential":
            res = {}
            ok, why = True, ""
            for s in order:
                r = self._run_single(P_[s])
                res[s] = r
                if not r.ok:
                    ok, why = False, f"{s}: {r.reason}"
                    break
            arms = {s: {"ok": r.ok, "reason": r.reason, "t_start": round(r.t_start, 3), "t_end": round(r.t_end, 3)} for s, r in res.items()}
            result = StepResult(ok, why, t0, self.ex.t)
        else:
            trajs = {s: P_[s]["traj"] for s in active if kinds[s] != "grip"}
            grips = {s: {"position": specs[s].position, "torque": specs[s].torque, "speed": specs[s].speed,
                         "max_time": specs[s].max_time, "still_time": specs[s].still_time, "expect": specs[s].expect}
                     for s in active if kinds[s] == "grip"}
            result = self.ex.follow_many(trajs, grippers=grips)
            arms = result.info.get("arms", {})
            for s in arms:
                arms[s]["t_start"] = round(t0 + delay[s], 3)
        # bookkeeping: per-arm durations, overlap, clearances
        for s in active:
            a = arms.setdefault(s, {})
            a.update(kind=kinds[s], delay=round(delay[s], 3), motion_s=round(dur[s], 3), label=P_[s].get("label", ""))
            if P_[s].get("path") is not None:
                a["waypoints"] = len(P_[s]["path"])
            if P_[s].get("retime"):
                a["retime"] = P_[s]["retime"]
        win = [(arms[s].get("t_start"), arms[s].get("t_end")) for s in active if arms.get(s, {}).get("t_end") is not None]
        overlap = max(0.0, min(w[1] for w in win) - max(w[0] for w in win)) if len(win) == 2 else 0.0
        meas = self.measured_arm_clearance(i0)
        self.last_parallel = {"t0": t0, "i0": i0, "trajs": {s: P_[s].get("traj") for s in active}}
        if mode != "sequential":  # how closely each arm tracked its plan (the soft Anvil position loop lags)
            fr = [f for f in self.ex.trace[i0:] if isinstance(f, dict) and "left_q" in f]
            for s in active:
                tj = P_[s].get("traj")
                if tj is not None and fr:
                    qp = D.sample_traj(tj, np.array([f["t"] for f in fr]) - t0)
                    arms[s]["track_err_rad"] = round(float(np.max(np.abs(np.array([f[f"{s}_q"] for f in fr]) - qp))), 4)
        info.update(mode=mode, arms=arms, overlap_s=round(overlap, 3), wall_s=round(self.ex.t - t0, 3),
                    sequential_s=round(sum(dur.values()), 3), min_arm_clearance=None if dmin is None else round(dmin, 4),
                    measured_arm_clearance=round(meas, 4) if np.isfinite(meas) else None)
        result.info = {**result.info, **info}
        self.note("parallel", label=label, mode=mode, ok=result.ok, reason=result.reason,
                  **{f"{s}_s": round(dur[s], 2) for s in active}, **{f"{s}_kind": kinds[s] for s in active},
                  delay={s: round(v, 2) for s, v in delay.items() if v}, overlap_s=round(overlap, 2),
                  duration=round(self.ex.t - t0, 2), plan_s=info["plan_s"], min_arm_clearance_mm=None if dmin is None else round(1e3 * dmin, 1),
                  measured_arm_clearance_mm=round(1e3 * meas, 1) if np.isfinite(meas) else None,
                  track_err_rad={s: arms[s].get("track_err_rad") for s in active if arms.get(s, {}).get("track_err_rad") is not None})
        return result

    def tcp_for_cam_look(self, target, height: float, yaw: float) -> Pose:
        """TCP pose that puts the wrist camera ``height`` straight above ``target`` looking down, image +X at ``yaw``."""
        cam = np.eye(4)
        cam[:3, :3] = _rot_down(yaw)
        cam[:3, 3] = np.asarray(target, float) + np.array([0, 0, height])
        hand = cam @ np.linalg.inv(self.cam_in_hand)
        tcp = hand @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, TCP_IN_HAND], [0, 0, 0, 1.0]])
        return Pose.from_matrix(tcp)

    def ik_any(self, side: str, poses: list[Pose], seed, **ck):
        pl = self.planners[side]
        for p in poses:
            q = pl.ik(p, np.asarray(seed, float), collision_kwargs=ck)
            if q is not None:
                return q, p
        return None, None

    # ------------------------------------------------------------------ perception
    FRESH_DISCARD = 4  # measured lag 2-4 reads on CPU, 1-2 on GPU (robots/tools/cam_lag_check.py)

    def read_fresh(self, cam: str):
        """Camera frame of the CURRENT sim state. With the twin paused, its RTX sensors lag the scene by up to two
        renders (measured on Isaac 6.2: after an arm move the wrist and pole depth change on the 3rd read, not
        before), so the first ``FRESH_DISCARD`` reads are thrown away. A real camera streams, so it has no such
        lag beyond its exposure."""
        for _ in range(self.FRESH_DISCARD):
            self.bench.cameras[cam].read(depth=True)
        return self.bench.cameras[cam].read(depth=True)

    def observe_top(self) -> Scene:
        """Top (pole) camera: station planes, balls, place spots."""
        fr = self.read_fresh("top")
        return self._update_scene(fr, "top")

    def _update_scene(self, fr, cam: str, scene: Scene | None = None) -> Scene:
        sc = scene or Scene()
        sc.t = self.ex.t if self.ex else 0.0
        pts, cols = P.deproject(fr)
        rng = np.random.default_rng(int(sc.t * 1000) % 2**31)
        balls = []
        for key, stn in self.stations.items():
            m = (np.abs(pts[:, 0] - stn.center[0]) < stn.half_size + 0.08) & (np.abs(pts[:, 1] - stn.center[1]) < stn.half_size + 0.08) \
                & (np.abs(pts[:, 2] - stn.surface_z) < 0.08)
            sp = pts[m]
            if len(sp) < 100:
                continue
            pl = P.fit_plane(sp[np.abs(sp[:, 2] - stn.surface_z) < 0.03], rng=rng)
            if pl is None:
                continue
            sc.planes[key] = pl
            above = sp[(sp @ pl.normal + pl.d) > 0.0015]
            # fixture floor: the dominant level 1-8 mm above the table inside the station region
            h = above @ pl.normal + pl.d
            lv = h[(h > 0.0015) & (h < 0.009)]
            if len(lv) > 30:
                hist, edges = np.histogram(lv, bins=np.arange(0.0015, 0.0095, 0.0005))
                # the LOWEST well-populated level, not the most populated one: clutter lying on the table round the
                # fixture (a cord bundle ~8 mm thick by the furnace staging spot) can outnumber the fixture's floor
                good = np.flatnonzero(hist >= max(30, 0.25 * hist.max()))
                k = int(good[0]) if len(good) else int(np.argmax(hist))
                sc.floor_z[key] = float(pl.z_at + 0.5 * (edges[k] + edges[k + 1]))
            dets = P.detect_spheres(sp, self.r, support=pl, rng=rng)
            for d_ in dets:
                d_.extra.update({"station": key, "camera": cam})
            balls += [d_ for d_ in dets if d_.inliers >= 12]
            # fixture height map from points within 4.5 cm of the table (fixture walls are 2-3 cm; excludes the
            # robot's own fingers hanging in a wrist view and anything held above)
            hm = P.height_map(sp[(sp @ pl.normal + pl.d) < 0.045], stn.center, stn.half_size, res=0.002)
            sc.hmaps[key] = hm
            if key == "place":
                if self.cfg["place"].get("kind") == "pockets":
                    # pocketed tray (lab-equip furnace_tray): ball seats = holes in the plate top
                    sc.spots, top = P.find_pockets(hm, table_z=pl.z_at, radius=self.r, balls=dets)
                    if top is not None:
                        sc.floor_z[key] = top
                    far = self.cfg["place"].get("fill_from")  # fill order: the pocket nearest this point first
                    if far is not None:
                        f = (self.world_T_stage @ np.array([far[0], far[1], 0.0, 1.0]))[:2]
                        sc.spots.sort(key=lambda s_: float(np.linalg.norm(s_["xy"] - f)))
                else:
                    fz = sc.floor_z.get(key, pl.z_at + 0.004)
                    sc.spots = P.find_place_spots(hm, floor_z=fz, radius=self.r, clearance=0.0015, balls=dets)
        sc.balls = balls
        self.scene = sc
        self.note("perceive", camera=cam, balls=[np.round(b.center, 4).tolist() for b in balls],
                  planes={k: round(v.z_at, 4) for k, v in sc.planes.items()}, floors={k: round(v, 4) for k, v in sc.floor_z.items()},
                  spots=[np.round(s["xy"], 4).tolist() for s in sc.spots[:4]])
        return sc

    def look_with_wrist(self, side: str, target, *, height=0.20, label="look") -> Scene | None:
        q0 = getattr(self.bench.refresh(), side).q
        poses = [self.tcp_for_cam_look(target, height, yaw) for yaw in np.radians([180, 150, 210, 120, 240, 90, 270, 0])]
        q, _ = self.ik_any(side, poses, q0, **self._ck(side))
        if q is None:
            self.note("look_unreachable", side=side, label=label)
            return None
        self.caption(f"{label}: wrist camera", cam=f"wrist_{side[0]}")
        r = self.plan_and_go(side, q, label=label)
        if not r.ok:
            return None
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        return self._update_scene(fr, f"wrist_{side[0]}", Scene(planes=dict(self.scene.planes), floor_z=dict(self.scene.floor_z)))

    # ------------------------------------------------------------------ grasp / place geometry
    def grasp_candidates(self, ball_c, yaws=None):
        """Top-down grasp poses around the ball: pads at the equator, fingertips ``tip_clear`` above the floor."""
        yaws = np.radians(np.arange(0, 360, 15)) if yaws is None else yaws  # not symmetric: the ball sits PAD_X ahead
        z_tcp = ball_c[2] + self._ball_below_tcp()
        out = []
        for y in yaws:
            R = _rot_down(y)
            p = np.array([ball_c[0], ball_c[1], z_tcp]) - R[:, 0] * PAD_X
            out.append((_pose(R, p), y))
        return out

    # Footprint of one open finger over its lowest 20 mm (fixture walls/rims are lower than that above the tips), in
    # the hand_tcp frame, from the Anvil finger collision hulls (URDF; robots/tools/finger_footprint.py):
    # x 0.0..24.5 mm (the pads sit around the ball, which is PAD_X = 15 mm ahead of the TCP), y from the inner face
    # (= per-finger opening) outwards 11.4 mm; +2 mm margin all round.
    FINGER_X = (-0.003, 0.0265)
    FINGER_Y = 0.0134

    @classmethod
    def finger_top(cls, center_xy, yaw, open_q, hmap) -> float:
        """Highest perceived surface under the two open fingers' footprint for a top-down grasp/release whose ball
        centre is ``center_xy`` at ``yaw`` (the ball sits PAD_X ahead of the TCP); -inf if no cell is seen. The height
        map is max-dilated by one cell first, so a 2 mm glass wall seen in only some cells still counts."""
        from scipy import ndimage

        if getattr(hmap, "_dil", None) is None:
            z = np.where(np.isfinite(hmap.z), hmap.z, -np.inf)
            hmap._dil = ndimage.maximum_filter(z, size=3, mode="constant", cval=-np.inf)
        zd = hmap._dil
        R = _rot_down(yaw)
        step = 0.5 * hmap.res
        xs = np.arange(cls.FINGER_X[0], cls.FINGER_X[1] + 1e-9, step) - PAD_X
        ys = np.arange(open_q, open_q + cls.FINGER_Y + 1e-9, step)
        X, Y = np.meshgrid(xs, ys)
        top = -np.inf
        for sgn in (-1, 1):
            P_ = np.asarray(center_xy)[None, :] + X.reshape(-1, 1) * R[:2, 0] + sgn * Y.reshape(-1, 1) * R[:2, 1]
            k = np.round((P_ - hmap.origin) / hmap.res).astype(int)
            ok = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < zd.shape[0]) & (k[:, 1] < zd.shape[1])
            if ok.any():
                top = max(top, float(zd[k[ok, 0], k[ok, 1]].max()))
        return top

    def release_tcp_z(self, spot_xy, floor_z, hmap, yaw, open_q) -> float:
        """TCP height for releasing into a spot: fingertips clear every cell under the open fingers by 3 mm, and the
        ball bottom no lower than 1 mm above the floor."""
        top = max(floor_z, self.finger_top(spot_xy, yaw, open_q, hmap))
        z_tips = top + 0.003
        return max(z_tips + TIP_BELOW_TCP, floor_z + 0.001 + self.r + self._ball_below_tcp())

    # ------------------------------------------------------------------ the task
    def park(self) -> None:
        """Both arms to the camera-clear observe pose (Anvil ready pose)."""
        self.caption("observe: pole camera", cam="top")
        for side in ("left", "right"):
            q = np.asarray(getattr(self.bench.refresh(), side).q)
            if np.max(np.abs(q - self.home)) > 0.02:
                self.plan_and_go(side, self.home, label=f"park {side}")

    def choose_arm(self, ball, spot, floor_z, hmap):
        best = None
        for side in ("left", "right"):
            q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
            ck = self._ck(side, avoid_balls=False, finger_q=self.r + 0.010)
            qg, pg = self.ik_any(side, [p for p, _ in self.grasp_candidates(ball.center)], q0, **{**ck, "ignore_env": "fingers"})
            if qg is None:
                continue
            pp = self.place_plan(side, spot, floor_z, hmap, qg)
            if pp is None:
                continue
            cost = float(np.sum(np.abs(qg - q0)) + np.sum(np.abs(pp[1] - qg)))
            if best is None or cost < best[0]:
                best = (cost, side)
        return None if best is None else best[1]

    def pick(self, side: str, ball) -> StepResult:
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        open_q = min(GRIPPER.max_opening_per_finger, self.r + 0.010)
        ck_open = self._ck(side, avoid_balls=False, finger_q=open_q)
        ck_open["dynamic"] = (np.array([ball.center]), np.array([self.r + 0.001]))
        cands = self.grasp_candidates(ball.center)
        # prefer the yaw closest to the current wrist yaw (least joint motion)
        q_g, p_g = None, None
        scored = []
        ck_g = {k: v for k, v in ck_open.items() if k != "dynamic"}
        ck_g["ignore_env"] = "fingers"  # the grasp pose is inside the fixture; its pre-grasp (7 cm up) is fully checked
        # the fingers go down to tip_clear above the floor: only yaws whose open fingers land on free fixture floor
        # (perceived height map: no wall or rim under them) are candidates
        hm = self.scene.hmaps.get("pick")
        floor = self.scene.floor_z.get("pick", ball.center[2] - self.r)
        for pose, yaw in cands:
            if hm is not None:
                top = self.finger_top(ball.center[:2], yaw, open_q, hm)
                if top > floor + self.tip_clear - 0.0015:
                    continue
            q = self.planners[side].ik(pose, q0, collision_kwargs=ck_g)
            if q is not None:
                scored.append((float(np.sum(np.abs(q - q0))), yaw, q, pose))
        if not scored:
            if hm is not None:
                tops = [round(1e3 * (self.finger_top(ball.center[:2], y, open_q, hm) - floor), 1) for _, y in cands]
                self.note("grasp_blocked", floor=round(floor, 4), finger_top_above_floor_mm=tops)
            return StepResult(False, "no collision-free grasp with both fingers clear of the fixture walls")
        scored.sort(key=lambda s: s[0])
        self.caption("grasp: approach", cam=f"wrist_{side[0]}")
        self.ex.gripper(side, open_q, max_time=0.8)
        why = "pre-grasp unreachable"
        for _, yaw, q_g, p_g in scored:  # least joint motion first; next grasp yaw if its approach is blocked
            pre = p_g.translated(dz=0.07)
            q_pre = self.planners[side].ik(pre, q_g, collision_kwargs=ck_open)
            if q_pre is None:
                continue
            r = self.plan_and_go(side, q_pre, label="pre-grasp", ck=ck_open)
            if r.ok:
                break
            why = r.reason
            if "capacity trip" in why or "thermal trip" in why:
                return r
        else:
            return StepResult(False, why)
        # final 7 cm: straight down between the fixture walls; the fingertip height comes from the perceived fixture
        # floor (tips 4 mm above it), so the lab SDF (1 cm voxels, conservative spheres) is not used for this segment
        ck_desc = dict(ck_open)
        ck_desc.pop("dynamic", None)
        ck_desc["ignore_env"] = "fingers"
        self.ex.frame_log = []
        # Close the loop on the hand: the soft position loop leaves the hand a few mm off its target (gravity sag,
        # 5-6 mm measured), so one pad would meet the ball long before the other and shove it. The wrist camera measures
        # the ball in the hand frame at the pre-grasp and again 2 cm above the grasp, and the descent target is moved
        # by the measured offset (where the ball should sit: PAD_X ahead of the TCP, between the pads).
        if self.recentre:
            p_g = self._recentre(side, p_g, ball, label="pre-grasp")
            r = self.linear(side, p_g.translated(dz=0.02), label="descend to hover", ck=ck_desc)
            if not r.ok:
                return r
            p_g = self._recentre(side, p_g, ball, label="hover")
        r = self.linear(side, p_g, label="descend", ck=ck_desc)
        if not r.ok:
            return r
        if self.recentre:  # the descent itself swings the soft arm 3-6 mm: measure once more at grasp height, side-step
            # Iterated: the soft arm keeps moving ~0.4 s after a short side-step ends and overshoots it (traces: a 1.1 mm
            # step became 2.9 mm), so settle, measure again, until the ball sits within 1 mm of the aim.
            for k in range(3):
                p_c = self._recentre(side, p_g, ball, label="grasp height" if k == 0 else f"grasp height ({k + 1})")
                if np.linalg.norm(p_c.position - p_g.position) <= 0.001:
                    break
                r = self.linear(side, p_c, label="centre on the ball", ck=ck_desc)
                if not r.ok:
                    return r
                p_g = p_c
                self.ex.settle(0.3)
        self.ex.settle(0.1)
        # Slow, gentle close. Anvil's law alone slams the fingers in at ~0.15 m/s: the first pad to touch rolls the 26 g
        # ball into the other pad, whose friction (pad mu 1.0) turns the spin into a climb, and the ball popped out
        # upward in ~1 grasp in 3 (LAB_DEBUG_GT traces, up to 5.8 m/s with the full squeeze). So the target is streamed
        # in at GRIP_SPEED, one position command per frame, like a teleop stream, and stops GRIP_PRELOAD inside the
        # ball instead of at Anvil's squeeze target (-0.003): the law ramps its 0.8 N*m feed-forward down linearly
        # within 3 mm of the target, leaving ~4-13 N per finger instead of ~25 N (the ball needs < 0.5 N).
        self.caption("grasp: slow, gentle close (Anvil gripper law, streamed target)")
        trace = []
        if self.two_stage:
            # Two-stage close (GPU, seed 1 of the gate): with some facets of the ball under the pads, the squeeze has
            # a component down and sideways. With the ball on the floor that loads the floor (the 116 g dish was dragged
            # 5-7 mm), and at the full squeeze the faceted three-way contact snapped and kicked the wrist (hand shoved
            # 4 cm along the closing axis, LAB_TRACE_PROPS traces). So: close to a light touch, lift the ball a few mm
            # off the floor, and squeeze to the preload in the air, as a technician tightens a pinch once it is up.
            g = self.ex.gripper(side, self.r - GRIP_TOUCH, torque=GRIPPER.feedforward_torque, max_time=2.5, speed=GRIP_SPEED)
            pos = g.info["position"]
            self.note("touch", side=side, finger=round(pos, 4), effort=round(g.info["effort"], 3), duration=round(g.t_end - g.t_start, 2))
            if pos >= self.r - 0.004:
                ck_up = self._ck(side, holding=True, avoid_balls=False)
                ck_up["ignore_env"] = "fingers"
                self.linear(side, p_g.translated(dz=GRIP_LIFT_OFF), holding=True, label="lift off the floor", ck=ck_up)
            trace = list(self.ex.prop_trace)  # the touch's prop rows (LAB_DEBUG_GT; the next gripper call starts anew)
        g = self.ex.gripper(side, self.r - GRIP_PRELOAD, torque=GRIPPER.feedforward_torque, max_time=2.5, speed=GRIP_SPEED)
        trace += self.ex.prop_trace
        pos = g.info["position"]
        tq = abs(float(g.info["effort"]))  # gripper motor torque, N*m (the law's feed-forward share at this opening)
        gc = grip_check(self.mass, self.mu, torque=tq)
        self.note("close", side=side, finger=round(pos, 4), effort=round(g.info["effort"], 3), grasped=g.info["grasped"], duration=round(g.t_end - g.t_start, 2),
                  squeeze_N=round(gc["squeeze_N"], 2), required_N=round(gc["required_N"], 2),
                  within_rating=bool(tq <= GRIPPER.safe_torque and tq <= GRIPPER.feedforward_torque + 1e-6))
        # the prop rows only (empty unless LAB_DEBUG_GT). Noted every time, as before (it used to carry the close's frame
        # log): the planner's seeds count self.events, so dropping the note would re-seed every later plan
        self.note("close_trace", trace=trace)
        if pos < self.r - 0.004:
            self.ex.gripper(side, open_q, max_time=0.6)
            self.linear(side, pre, label="retreat (missed)", ck={**ck_desc})
            return StepResult(False, f"grasp missed: fingers closed to {pos * 2e3:.1f} mm (ball {2e3 * self.r:.1f} mm)")
        self.caption("lift")
        ck_lift = self._ck(side, holding=True, avoid_balls=False)
        ck_lift["ignore_env"] = "fingers"
        r = self.linear(side, p_g.translated(dz=0.08), holding=True, label="lift", ck=ck_lift, stroke=self.fast_strokes)
        g2 = getattr(self.bench.refresh(), side).gripper
        held, n_ball, n_beyond = self.holding(side)
        self.note("hold_check", side=side, held=held, ball_px=n_ball, beyond_px=n_beyond, finger=round(g2.position, 4))
        if self.ex.frame_log:  # LAB_TRACE_FRAMES: the ball in the hand_tcp frame, frame by frame, descend -> lift
            rows = []
            for t_, ql, qr, gl, gr, bp, v in self.ex.frame_log:
                q_, g_ = (ql, gl) if side == "left" else (qr, gr)
                Tm = self.models[side].tcp_pose(np.asarray(q_, float)).matrix
                loc = (bp - Tm[:3, 3]) @ Tm[:3, :3]
                rows.append([round(t_, 3), round(float(g_), 4), *np.round(1e3 * loc, 1).tolist(), round(v, 3)])
            self.note("ball_in_hand_mm", side=side, rows=rows)
            self.ex.frame_log = []
        if self.ex.props_log:
            self.note("props_trace_mm", props=os.environ.get("LAB_TRACE_PROPS", ""), rows=self.ex.props_log)
            self.ex.props_log = []
        if g2.position < self.r - 0.004 or not held:
            self.ex.gripper(side, open_q, max_time=0.6)
            return StepResult(False, f"nothing between the fingers after the lift (wrist camera; fingers {2e3 * g2.position:.1f} mm)")
        self.held_yaw = yaw
        self.last_grasp = (p_g, q_pre)
        return StepResult(True, "", info={"yaw": yaw, "finger": g2.position})

    recentre = True
    # aim this much deeper than the pads' middle (hand x 15 mm; pads span 8-24 mm at the ball's height): on GPU the
    # faceted ball walks along the pads while they close, -6 .. +3.5 mm (gate traces), and past the pad's front edge
    # (x 8 mm) it is squeezed out
    aim_deeper = float(os.environ.get("LAB_AIM_DEEPER", 0.0035))
    fast_strokes = os.environ.get("LAB_FAST_STROKES", "1") != "0"  # lift / descend to release / retreat: gripped-stroke timing (time_stroke)
    two_stage = os.environ.get("LAB_TWO_STAGE", "0") == "1"  # off: the light touch lost a ball on the lift-off once (seed 1)

    def _recentre(self, side: str, p_target, ball, *, label: str, max_shift: float = 0.012):
        """Measure the ball in the hand frame with the wrist camera (sphere fit on the depth image) and return the
        grasp target shifted by the hand's offset from where the ball should sit (PAD_X ahead of the TCP, y = 0)."""
        self.ex.settle(0.1)
        fr = self.read_fresh(f"wrist_{side[0]}")
        q = np.asarray(getattr(self.bench.refresh(), side).q, float)
        T = self.models[side].tcp_pose(q).matrix
        pts, _ = P.deproject(fr, max_depth=0.45)
        crop = pts[np.linalg.norm(pts - np.asarray(ball.center), axis=1) < 0.026]  # around where the pole camera saw it
        dets = P.detect_spheres(crop, self.r, support=None, min_inliers=60, max_spheres=2, rng=np.random.default_rng(0)) \
            if len(crop) >= 150 else []
        dets = [d for d in dets if np.linalg.norm(d.center[:2] - np.asarray(ball.center)[:2]) < 0.02]
        self.note("recentre_pts", n=int(len(crop)), dets=[(np.round(d.center, 4).tolist(), int(d.inliers)) for d in dets])
        if not dets:
            self.note("recentre", side=side, label=label, seen=False)
            return p_target
        c = min(dets, key=lambda d: np.linalg.norm(d.center[:2] - np.asarray(ball.center)[:2])).center
        loc = (c - T[:3, 3]) @ T[:3, :3]
        # aim the ball 2.5 mm deeper than the pads' middle: GPU traces show a ball meeting the closing pads below
        # hand x ~14 mm is pushed out along -x over the slanted blades, one at 16-17 mm stays and is held
        err = np.array([loc[0] - (PAD_X + self.aim_deeper), loc[1], 0.0])
        d = (T[:3, :3] @ err)
        d[2] = 0.0
        n = float(np.linalg.norm(d))
        if n > max_shift:
            d *= max_shift / n
        self.note("recentre", side=side, label=label, seen=True, ball_in_hand_mm=np.round(1e3 * loc, 1).tolist(),
                  shift_mm=np.round(1e3 * d, 1).tolist())
        return p_target.translated(dx=float(d[0]), dy=float(d[1]))

    def holding(self, side: str) -> tuple[bool, int, int]:
        """Is the ball between the fingers? From the wrist camera's depth: in the hand frame, count the pixels in the
        gap between the pads (|y| < 7 mm, within 7 mm of the ball's x) that land on the ball's upper half (between
        the TCP and the ball centre); with empty fingers there are none. The finger position alone cannot
        tell: the gentle grasp's target is only GRIP_PRELOAD inside the ball."""
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.6)
        T = self.models[side].tcp_pose(np.asarray(getattr(self.bench.refresh(), side).q, float)).matrix
        loc = (pts - T[:3, 3]) @ T[:3, :3]  # into the hand_tcp frame (+Z toward the fingertips)
        zc = self._ball_below_tcp()
        gap = (np.abs(loc[:, 1]) < 0.007) & (np.abs(loc[:, 0] - PAD_X) < 0.007)
        on_ball = gap & (loc[:, 2] > zc - self.r - 0.006) & (loc[:, 2] < zc)
        beyond = gap & (loc[:, 2] > zc + self.r + 0.004)
        n_ball, n_beyond = int(on_ball.sum()), int(beyond.sum())
        # measured (Isaac 6.2, 28 mm ball): 1600-3800 ball pixels when held, 0 when the fingers are empty
        if n_ball > 300:
            return True, n_ball, n_beyond
        # the ball can sit a few mm off the nominal spot in the hand (GPU runs: held at 8 cm with 0 pixels in the
        # window): fit the ball itself near the pads - a 28 mm sphere between the pads (|y| < 8 mm) = held
        c_exp = T[:3, :3] @ np.array([PAD_X, 0.0, zc]) + T[:3, 3]
        crop = pts[np.linalg.norm(pts - c_exp, axis=1) < 0.032]
        dets = P.detect_spheres(crop, self.r, support=None, min_inliers=80, max_spheres=2, rng=np.random.default_rng(1)) if len(crop) >= 150 else []
        for d in dets:
            lc = (d.center - T[:3, 3]) @ T[:3, :3]
            if abs(lc[1]) < 0.008 and abs(lc[2] - zc) < 0.015 and -0.004 < lc[0] < 0.030:
                self.note("hold_fit", side=side, ball_in_hand_mm=np.round(1e3 * lc, 1).tolist(), inliers=int(d.inliers))
                return True, n_ball, n_beyond
        return False, n_ball, n_beyond

    def put_back(self, side: str) -> None:
        """A place that cannot be carried out: set the held ball back down where it was picked, then let go."""
        g = getattr(self.bench.refresh(), side).gripper
        if g.position < self.r - 0.004 or not getattr(self, "last_grasp", None):
            return  # not holding it
        p_g, q_pre = self.last_grasp
        self.caption("place not possible: putting the densetone back")
        r = self.plan_and_go(side, q_pre, holding=True, label="back to pick")
        if r.ok:
            ck = {**self._ck(side, holding=True, avoid_balls=False), "ignore_env": "fingers"}
            self.linear(side, p_g.translated(dz=0.002), holding=True, label="set down", ck=ck)
        self.ex.gripper(side, self.r + 0.010, max_time=0.8)
        self.ex.settle(0.2)
        self.linear(side, p_g.translated(dz=0.07), label="retreat", ck={**self._ck(side, avoid_balls=False, finger_q=self.r + 0.010), "ignore_env": "fingers"})

    def place_plan(self, side: str, spot: dict, floor_z: float, hmap, q0):
        """First feasible release for ``spot``: lowest release (least drop), then least joint motion from ``q0``; its
        pre-place (6 cm up) must be collision-free against the lab map too. Returns (yaw, q_rel, p_rel, pre, q_pre)."""
        open_q = self.r + 0.006
        cands = []
        for yaw in np.radians(np.arange(0, 360, 15)):
            z = self.release_tcp_z(spot["xy"], floor_z, hmap, yaw, open_q)
            R = _rot_down(yaw)
            pose = _pose(R, np.array([spot["xy"][0], spot["xy"][1], z]) - R[:, 0] * PAD_X)
            q = self.planners[side].ik(pose, q0, collision_kwargs={**self._ck(side, holding=True), "ignore_env": "fingers"})
            if q is not None:
                cands.append(((round(z, 4), float(np.sum(np.abs(q - q0)))), yaw, q, pose))
        cands.sort(key=lambda c: c[0])
        for _, yaw, q_rel, p_rel in cands:
            pre = p_rel.translated(dz=0.06)
            q_pre = self.planners[side].ik(pre, q_rel, collision_kwargs=self._ck(side, holding=True))
            if q_pre is not None:
                return yaw, q_rel, p_rel, pre, q_pre
        return None

    def place(self, side: str, spot: dict, floor_z: float, hmap) -> StepResult:
        q0 = np.asarray(getattr(self.bench.refresh(), side).q, float)
        open_q = self.r + 0.006
        pp = self.place_plan(side, spot, floor_z, hmap, q0)
        if pp is None:
            return StepResult(False, "no collision-free release / pre-place pose")
        yaw, q_rel, p_rel, pre, q_pre = pp
        self.caption("transport (collision-free plan, ball held by friction)", cam=f"wrist_{side[0]}")
        r = self.plan_and_go(side, q_pre, holding=True, label="transport")
        if not r.ok:
            return r
        self.caption("place: descend")
        ck_rel = self._ck(side, holding=True)
        ck_rel["ignore_env"] = "fingers"  # release height clears every fixture cell under the fingers (perceived height map)
        r = self.linear(side, p_rel, holding=True, label="descend to release", ck=ck_rel, stroke=self.fast_strokes, contact_tail=0.015)
        if not r.ok:
            return r
        self.ex.settle(0.1)
        self.note("at_release", spot=np.round(spot["xy"], 4).tolist(), tcp=np.round(self.models[side].tcp_pose(getattr(self.bench.refresh(), side).q).position, 4).tolist(), yaw=round(float(np.degrees(yaw)), 1))
        self.caption("place: release")
        self.ex.gripper(side, open_q, max_time=0.8)
        self.ex.settle(0.3)
        self.note("released")
        ck_ret = self._ck(side, avoid_balls=False, finger_q=open_q)
        ck_ret["ignore_env"] = "fingers"
        r = self.linear(side, pre, label="retreat", ck=ck_ret, stroke=self.fast_strokes)
        return StepResult(True, "", info={"release_z": float(p_rel.position[2]), "yaw": yaw})

    def verify(self, spot, floor_z, tol_xy=0.008) -> tuple[bool, object]:
        sc = self.observe_top()
        dets = [b for b in sc.balls if b.extra.get("station") == "place"]
        # a flat-floored fixture (the boat) holds the ball anywhere on its floor: a released ball may roll off the
        # chosen spot and still be placed. Pockets must hold it in the chosen seat.
        inside = None
        before = getattr(self, "place_hmap_before", None)
        if self.cfg["place"].get("kind") != "pockets" and "place" in sc.hmaps:
            hm = sc.hmaps["place"]
            if before is not None and before.z.shape == hm.z.shape:
                # the fixture as the pole camera saw it before this ball came (same station grid): cells enclosed by
                # walls that reach the ball-top band. From the map after the placement, the ball's own cap counted as
                # a 'wall' and so was always 'inside' (a ball on the bench beside the boat passed), and low clutter
                # round the boat (a cord band, ~18 mm) enclosed table area too
                inside = self._fixture_interior_before(before, floor_z)
            else:
                inside = P.fixture_interior(hm, floor_z=floor_z)
        ok = None
        for b in dets:
            if any(np.linalg.norm(b.center[:2] - o) < 0.012 for o in getattr(self, "place_before", [])):
                continue  # seen in the target fixture before this ball was carried over: not the ball just placed
            dxy = float(np.linalg.norm(b.center[:2] - spot["xy"]))
            dz = float(b.center[2] - (floor_z + self.r))
            within = dxy < tol_xy
            if inside is not None:
                i, j = hm.ij(b.center[:2])
                within |= bool(0 <= i < inside.shape[0] and 0 <= j < inside.shape[1] and inside[i, j])
            if within and abs(dz) < 0.004:
                ok = b
        # Change detection on the pole camera's height map of the target fixture: a ball placed since the plan is a
        # new bump whose top stands a ball's height (2r) above the floor, inside the fixture. Clutter that was already
        # there (a cord bundle across the boat: sphere fits on it came and went between views) does not change, and a
        # ball rolled into a corner, where the sphere fit can miss it, still shows. This decides; the fit is reported.
        # A cell counts when it now stands at the ball-top height (2r above the floor, +-6 mm) and rose by more than
        # that band's tolerance: what already stood there does not count. The rise was > r until 2026-11-15: the T1
        # boat sits on the scan's cord band (~18 mm above the boat floor, visual only: the ball rests on the floor
        # inside it), so a ball resting on the band rose only 8-10 mm there, its blob shrank to a part-cap (18 cells,
        # dev seed 1) and a placed ball failed verify (hold-out 900000 / 900007 nominal, DATASETS.md)
        if before is not None and "place" in sc.hmaps and sc.hmaps["place"].z.shape == before.z.shape:
            hm = sc.hmaps["place"]
            both = np.isfinite(hm.z) & np.isfinite(before.z)  # cells the pole camera saw both times
            new = both & (np.where(both, hm.z - before.z, 0.0) > self.CHANGE_RISE) & (np.abs(np.where(both, hm.z, 0.0) - (floor_z + 2 * self.r)) < 0.006)
            lab, n = ndimage.label(new)
            blobs, rejected = [], []
            for k in range(1, n + 1):
                cells = np.argwhere(lab == k)
                ext = (cells.max(axis=0) - cells.min(axis=0) + 1) * hm.res
                c_xy = hm.xy(*cells.mean(axis=0))
                i, j = hm.ij(c_xy)
                why = None
                if not 20 <= len(cells) <= 180:  # a 28 mm ball's top cap within 6 mm of its apex: ~100 cells at 2 mm
                    why = "size"
                # round, ball-sized: the cap is ~23 mm across. A nudged fixture's wall top (also ~2r above the floor)
                # shows as a long thin strip (P4a final clip: a strip 76 mm from the ball was taken for it)
                elif ext.max() > 2 * self.r + 0.006 or ext.min() < 0.008 or len(cells) < 0.45 * np.prod(ext / hm.res):
                    why = "shape"
                elif not (inside is None or bool(0 <= i < inside.shape[0] and 0 <= j < inside.shape[1] and inside[i, j])):
                    why = "outside"
                if why is None:
                    blobs.append((c_xy, len(cells)))
                elif len(cells) >= 8:  # diagnostics only: why a sizeable change blob was not taken
                    rejected.append({"why": why, "xy": np.round(c_xy, 4).tolist(), "n": int(len(cells)),
                                     "ext_mm": np.round(1e3 * ext, 1).tolist(), "fill": round(float(len(cells) / np.prod(ext / hm.res)), 2)})
            diag = self._verify_diag(hm, before, both, new, floor_z, ok)
            diag["rejected"] = rejected[:6]
            self._verify_dump(hm, before, inside, floor_z, spot, ok)
            best = None
            if blobs:  # the blob that agrees with the sphere fit, else the largest
                best = min(blobs, key=lambda b_: float(np.linalg.norm(b_[0] - ok.center[:2]))) if ok is not None \
                    else max(blobs, key=lambda b_: b_[1])
            self.note("verify_change", found=best is not None, xy=None if best is None else np.round(best[0], 4).tolist(),
                      cells=None if best is None else int(best[1]), fit=None if ok is None else np.round(ok.center, 4).tolist(),
                      diag=diag)
            if best is None:
                return False, None
            if ok is None or np.linalg.norm(ok.center[:2] - best[0]) > 0.015:
                ok = P.SphereDetection(np.array([best[0][0], best[0][1], floor_z + self.r]), self.r, int(best[1]), 0.0,
                                       support_z=floor_z, source="change", extra={"station": "place"})
            return True, ok
        return ok is not None, ok

    CHANGE_RISE = 0.006  # m: verify's change test, a cell's least rise to count as the new ball's cap (was r = 14 mm)

    def _fixture_interior_before(self, before, floor_z: float) -> np.ndarray:
        """Cells enclosed by the place fixture's walls in the pre-placement height map: walls = cells above the
        ball-top band's lower edge (2r - 6 mm over the floor; the boat's are ~27 mm), closed over small view gaps, holes
        filled (walls included). Low clutter (the cord band) is neither wall nor hole, so table beside the fixture is out."""
        z = before.z
        obs = np.isfinite(z)
        high = obs & (np.where(obs, z, -np.inf) > floor_z + 2 * self.r - 0.006)
        walls = ndimage.binary_closing(high, structure=np.ones((3, 3)), iterations=2)
        return ndimage.binary_fill_holes(walls)

    def _verify_diag(self, hm, before, both, new, floor_z, fit) -> dict:
        """Diagnostics only (verify_change note): the cap cells round the sphere fit (within 0.8 r of its centre) and
        which change test each one passes: seen now / before / both, risen by > r, at the 2r height."""
        if fit is None:
            return {}
        ii, jj = np.indices(hm.z.shape)
        c = (np.asarray(fit.center[:2]) - hm.origin) / hm.res
        disk = (ii - c[0]) ** 2 + (jj - c[1]) ** 2 <= (0.8 * self.r / hm.res) ** 2
        now, bef = np.isfinite(hm.z), np.isfinite(before.z)
        rise = both & (np.where(both, hm.z - before.z, 0.0) > self.r)
        at2r = now & (np.abs(np.where(now, hm.z, 0.0) - (floor_z + 2 * self.r)) < 0.006)
        zs = hm.z[disk & now]
        return {"disk": int(disk.sum()), "now": int((disk & now).sum()), "before": int((disk & bef).sum()),
                "both": int((disk & both).sum()), "rise": int((disk & rise).sum()), "at2r": int((disk & at2r).sum()),
                "new": int((disk & new).sum()), "zmax_mm": round(1e3 * (float(np.max(zs)) - floor_z), 1) if len(zs) else None,
                "before_z_mm": round(1e3 * (float(np.nanmedian(before.z[disk])) - floor_z), 1) if (disk & bef).any() else None}

    def _verify_dump(self, hm, before, inside, floor_z, spot, fit) -> None:
        """Debugging only (env LAB_VERIFY_DUMP=<dir>): the place height maps verify decided on, for offline checks.
        The simulator's ball pose is added when simulated (never read by the routine)."""
        d = os.environ.get("LAB_VERIFY_DUMP")
        if not d:
            return
        try:
            gt = np.full(3, np.nan)
            if self.bench.simulated:
                gt = np.asarray(self.bench.world[self.cfg["densetone"]["prop"]].pose.position, float)
            name = f"verify_{Path(str(self.cfg.get('stage', 'x'))).stem}_t{self.ex.t if self.ex else 0.0:.2f}.npz"
            Path(d).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(d) / name, after=hm.z, before=before.z, origin=hm.origin, res=hm.res,
                                inside=np.zeros(0) if inside is None else inside, floor_z=floor_z, r=self.r,
                                spot=np.asarray(spot["xy"], float), fit=np.full(3, np.nan) if fit is None else fit.center,
                                gt=gt, stage=str(self.cfg.get("stage", "")))
        except Exception as e:  # noqa: BLE001
            log.warning("verify dump failed: %s", e)

    def run(self, ex: Executor) -> dict:
        """One autonomous attempt sequence (with retries). Returns the robot's own verdict + log."""
        self.ex = ex
        if _DEBUG_GT and self.bench.simulated:
            ex.trace_prop = self.cfg["densetone"]["prop"]
        self.events = []
        self.scene = Scene()
        self.bad_spots: list[np.ndarray] = []
        retries = int(self.cfg.get("retries", 3))
        # worst case of the grasp: the ball's widest facets stop the fingers GRIP_PRELOAD - 0.5 mm short of the
        # target, so (GRIP_PRELOAD - 0.5 mm) / 3 mm of Anvil's 0.8 N*m feed-forward is applied (law ramp, within rating)
        gc = grip_check(self.mass, self.mu, torque=GRIPPER.feedforward_torque * min(1.0, (GRIP_PRELOAD - 0.0005) / 0.003))
        self.note("grip_check", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in gc.items()})
        self.park()
        sc = self.observe_top()
        target_spot, target_floor, target_hmap = None, None, None
        attempts = 0
        verdict = {"success": False, "reason": ""}
        while attempts < retries:
            attempts += 1
            stn = self.stations["pick"]
            pick_balls = sorted([b for b in sc.balls if b.extra.get("station") == "pick"
                                 and np.max(np.abs(b.center[:2] - stn.center[:2])) < stn.half_size],
                                key=lambda b: float(np.linalg.norm(b.center[:2] - stn.center[:2])))
            placed = [b for b in sc.balls if b.extra.get("station") == "place" and target_spot is not None
                      and np.linalg.norm(b.center[:2] - target_spot["xy"]) < 0.008]
            if placed:
                verdict = {"success": True, "reason": "", "arm": verdict.get("arm")}
                break
            if not pick_balls:
                if any(b.extra.get("station") == "place" for b in sc.balls) and target_spot is not None:
                    pass
                verdict["reason"] = "no densetone found at the pick station"
                break
            ball = pick_balls[0]
            if not sc.spots:
                verdict["reason"] = "no free spot found in the place fixture"
                break
            side = None
            for spot in [s_ for s_ in sc.spots if not any(np.linalg.norm(s_["xy"] - b_) < 0.006 for b_ in self.bad_spots)]:
                floor = spot.get("floor_z", sc.floor_z.get("place", self.stations["place"].surface_z + 0.004))
                side = self.choose_arm(ball, spot, floor, sc.hmaps["place"])
                if side is not None:
                    break
                self.note("spot_unreachable", spot=np.round(spot["xy"], 4).tolist())
            if side is None:
                verdict["reason"] = "no arm reaches both the pick and a free place spot"
                break
            self.place_before = [b_.center[:2].copy() for b_ in sc.balls if b_.extra.get("station") == "place"]
            self.place_hmap_before = sc.hmaps.get("place")
            self.note("plan_task", attempt=attempts, arm=side, ball=np.round(ball.center, 4).tolist(), spot=np.round(spot["xy"], 4).tolist(),
                      place_before=[np.round(c, 4).tolist() for c in self.place_before])
            hmap_place = sc.hmaps["place"]
            if self.cfg["place"].get("kind") == "pockets":
                # close look at the tray with the wrist camera: the pole camera sees the 13 mm pockets obliquely
                # (centroids biased up to ~9 mm toward the camera); straight down from 20 cm they are ~24 px wide
                tsc = self.look_with_wrist(side, np.array([*spot["xy"], floor + self.r]), label="inspect furnace tray")
                if tsc is not None:
                    near = [s_ for s_ in tsc.spots if np.linalg.norm(s_["xy"] - spot["xy"]) < 0.02]
                    if near:
                        spot = min(near, key=lambda s_: float(np.linalg.norm(s_["xy"] - spot["xy"])))
                        floor = spot["floor_z"]
                        hmap_place = tsc.hmaps["place"]
                        self.note("refine_place", arm=side, spot=np.round(spot["xy"], 4).tolist(), seat_z=round(spot["seat_z"], 4))
            # close look at the ball with the wrist camera -> refined pick estimate
            wsc = self.look_with_wrist(side, ball.center, label="inspect densetone")
            if wsc is not None:
                near = [b for b in wsc.balls if np.linalg.norm(b.center - ball.center) < 0.03]
                if near:
                    ball = near[0]
                    self.note("refine_pick", arm=side, ball=np.round(ball.center, 4).tolist())
            r = self.pick(side, ball)
            if not r.ok:
                self.note("pick_failed", reason=r.reason)
                self.park()
                sc = self.observe_top()
                continue
            r = self.place(side, spot, floor, hmap_place)
            if not r.ok:
                self.note("place_failed", reason=r.reason)
                if "release" in r.reason or "pre-place" in r.reason:
                    self.bad_spots.append(np.asarray(spot["xy"], float))
                self.put_back(side)
            self.park()
            target_spot = spot
            ok, b = self.verify(spot, floor)
            self.note("verify", ok=ok, ball=None if b is None else np.round(b.center, 4).tolist())
            verdict["arm"] = side
            if ok:
                verdict = {"success": True, "reason": "", "arm": side}
                break
            sc = self.scene  # re-perceived in verify: retry from wherever the ball is now
            verdict["reason"] = "placement not verified"
        verdict["attempts"] = attempts
        return verdict
