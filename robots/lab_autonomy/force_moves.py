"""Force-aware motion (CONTROLS LAYER): guarded moves, force-hold strokes and a spiral/tilt search, on the wrist
force/torque reading (``wrist.read``, robots/lab_autonomy/wrist_sense.py; measurement only, no limits in the server).

Every threshold, gain and stop condition lives here, in the controls layer. Nothing is clamped in the robot or
the server: the arm is commanded only through joint targets (``arm.servo``), one per frame, exactly as the routines'
other motions are, and the executor's capacity monitor keeps tripping as it always does.

    from lab_autonomy import force_moves as FM
    s = FM.WristSensor(bench)                 # one per bench
    s.tare(ex, "left")                        # the gripper's own load, gripper still and touching nothing
    s.contact(ex, "left")                     # external force on the gripper, bench world frame (N)
    FM.guarded_move(ex, "left", direction=(0, 0, -1), force=3.0)            # move until the push-back reaches 3 N
    FM.force_hold_move(ex, "left", normal=(0, 0, 1), stroke=(0.06, 0, 0), force=5.0)   # press 5 N and slide 6 cm
    FM.spiral_search(ex, "left", axis=(0, 0, -1), force=4.0, pitch=0.001, max_radius=0.006)  # find a hole

Each returns the executor's ``StepResult`` (``ok``, ``reason``, ``info`` with the measured forces and the TCP trace).

Force convention: the wrist reading is the load on the wrist (gripper weight + whatever pushes the gripper). The
**contact force** here = reading - the tare, in the bench world frame = the external force on the gripper (a bench
pushing the gripper up reads +z). The world-frame tare stays valid when the gripper turns (its weight is a world
vector); the gripper's acceleration adds m*a (~0.9 kg x a), small at these speeds.

Admittance (force hold): the commanded TCP depth beyond the first contact point is integrated each frame,
``depth += gain * (force - measured)``, so the arm's own joint stiffness turns depth into force. With the OpenYAM
gains the arm's TCP stiffness is a few hundred to a few thousand N/m, so the default gain (0.15 mm per N per frame,
on the force low-passed at 0.35 per frame) settles in about a second without overshoot.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("lab_autonomy.force")

__all__ = ["WristSensor", "CartesianArm", "guarded_move", "force_hold_move", "spiral_search", "sensor_for",
           "GUARD_SPEED", "HOLD_GAIN", "ABORT_FORCE"]

GUARD_SPEED = 0.01      # m/s along the direction of a guarded move
HOLD_GAIN = 0.00015     # m per N per frame: admittance integral gain (depth correction)
HOLD_ALPHA = 0.35       # per frame: low-pass of the measured force inside the admittance loop
HOLD_STEP = 0.002       # m: at most this much depth change per frame (controls-layer rate of the admittance loop)
ABORT_FORCE = 60.0      # N: any primitive stops and reports when the contact force exceeds this (controls-layer guard)
MAX_DEPTH = 0.03        # m: a force hold stops when it has pressed this far past the first touch (the surface gave way)
TARE_FRAMES = 6


@dataclass
class Reading:
    t: float
    force: np.ndarray        # N, gripper frame
    torque: np.ndarray       # N*m, gripper frame, about the wrist point
    R: np.ndarray            # gripper -> bench world rotation
    n: int = 1
    force_std: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def force_world(self) -> np.ndarray:
        return self.R @ self.force

    @property
    def torque_world(self) -> np.ndarray:
        return self.R @ self.torque


class WristSensor:
    """Client of the server's ``wrist.read`` op (one request per read). ``bias`` = the world-frame tare per arm."""

    def __init__(self, bench):
        self.bench = bench
        self.bias: dict[str, np.ndarray] = {}
        self.bias_torque: dict[str, np.ndarray] = {}
        self.last: dict[str, Reading] = {}

    def _request(self, arms):
        b = self.bench
        return b._l.run(b.aio._t.request("wrist.read", arms=list(arms)))

    def read(self, side: str) -> Reading:
        r = self._request([side])[side]
        R = r.get("R_world_hand")
        if R is None:  # the backend gave no rotation: FK of the measured joints (gripper axes = TCP axes)
            a = self.bench.arms[side]
            R = a.fk(a.q).matrix[:3, :3]
        rd = Reading(float(r.get("t") or 0.0), np.asarray(r["force"], float), np.asarray(r["torque"], float),
                     np.asarray(R, float), int(r.get("n", 1)), np.asarray(r.get("force_std", [0, 0, 0]), float))
        self.last[side] = rd
        return rd

    def tare(self, ex, side: str, frames: int = TARE_FRAMES) -> np.ndarray:
        """Average the world-frame wrist load over ``frames`` frames (gripper still, touching nothing)."""
        self.read(side)  # drop whatever accumulated before
        F, T = [], []
        for _ in range(max(1, int(frames))):
            ex.frame()
            rd = self.read(side)
            F.append(rd.force_world)
            T.append(rd.torque)
        self.bias[side] = np.mean(F, axis=0)
        self.bias_torque[side] = np.mean(T, axis=0)
        return self.bias[side]

    def contact_of(self, side: str, rd: Reading) -> np.ndarray:
        return rd.force_world - self.bias.get(side, np.zeros(3))

    def contact(self, ex, side: str) -> np.ndarray:
        """External force on the gripper now (bench world, N); reads the frame just stepped."""
        del ex
        return self.contact_of(side, self.read(side))


def sensor_for(ex) -> WristSensor:
    """One WristSensor per executor (kept on it), so tares survive between primitives."""
    s = getattr(ex, "_wrist_sensor", None)
    if s is None:
        s = WristSensor(ex.bench)
        ex._wrist_sensor = s
    return s


class CartesianArm:
    """TCP-pose commands over the joint servo: IK near the last command, one ``arm.servo`` per frame."""

    def __init__(self, ex, side: str):
        self.ex, self.side = ex, side
        self.arm = ex.bench.arms[side]
        self.st = ex.bench.refresh()
        self.q_cmd = np.asarray(getattr(self.st, side).q, float).copy()
        self.ik_fail = 0

    def measured(self) -> np.ndarray:
        return np.asarray(self.arm.fk(getattr(self.st, self.side).q).matrix, float)

    def commanded(self) -> np.ndarray:
        return np.asarray(self.arm.fk(self.q_cmd).matrix, float)

    def command(self, T: np.ndarray) -> bool:
        from openyam_bench.geometry import Pose

        target = self.arm.base.inverse() @ Pose.from_matrix(np.asarray(T, float))
        r = self.arm.chain.ik(target, self.q_cmd)
        if not getattr(r, "success", False):
            self.ik_fail += 1
            return False
        q = np.asarray(r.q, float)
        q = self.q_cmd + (q - self.q_cmd + np.pi) % (2 * np.pi) - np.pi  # the nearest turn of each joint
        self.q_cmd = q
        self.arm.servo(q)
        return True

    def step(self) -> dict:
        f = self.ex.frame()
        self.st = f["state"]
        return f


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("direction has zero length")
    return v / n


def _trip(f: dict, side: str) -> str:
    return str((f.get("trips") or {}).get(side) or "")


def _translated(T0: np.ndarray, d) -> np.ndarray:
    T = np.array(T0, float)
    T[:3, 3] = T[:3, 3] + np.asarray(d, float)
    return T


def _rot(axis, ang: float) -> np.ndarray:
    k = _unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _result(ok, reason, t0, t1, info):
    from .executor import StepResult

    return StepResult(bool(ok), reason, t0, t1, info)


def _setup(ex, side, arm, sensor, tare):
    arm = arm or CartesianArm(ex, side)
    sensor = sensor or sensor_for(ex)
    if tare or side not in sensor.bias:
        sensor.tare(ex, side)
    return arm, sensor


def guarded_move(ex, side: str, direction, *, force: float = 3.0, speed: float = GUARD_SPEED, max_travel: float = 0.10,
                 abort_force: float = ABORT_FORCE, tare: bool = True, arm=None, sensor=None, confirm: int = 1,
                 alpha: float = 1.0) -> object:
    """Move the TCP in a straight line along ``direction`` (bench world) at ``speed`` until the contact force against
    the motion (``-contact . direction``) reaches ``force`` N, or ``max_travel`` m. The arm then holds its last
    command (pressing lightly at the contact). ``alpha`` (per frame, 1 = none) low-passes the force the stop decides on
    and ``confirm`` frames in a row must be over ``force`` (the 60 N stop always reads the raw frame). info: contact
    (bool), force (N, along -direction, the decision value), force_raw, contact_force (world xyz), travel (m), tcp (the
    measured TCP at the stop), frames, trace [[t, travel, f_along]]."""
    arm, sensor = _setup(ex, side, arm, sensor, tare)
    u = _unit(direction)
    T0 = arm.commanded()
    t0 = ex.t
    dt = ex.spf * ex.dt
    s, trace, k = 0.0, [], 0
    fa, Fc, ff, hits, raw = 0.0, np.zeros(3), None, 0, 0.0
    while True:
        s = min(s + speed * dt, max_travel)
        if not arm.command(_translated(T0, s * u)):
            return _result(False, "no joint solution along the line", t0, ex.t,
                           {"contact": False, "travel": s, "trace": trace, "frames": k})
        f = arm.step()
        k += 1
        Fc = sensor.contact(ex, side)
        raw = float(-Fc @ u)
        ff = raw if ff is None else ff + alpha * (raw - ff)
        fa = ff
        trace.append([round(ex.t, 4), round(s, 5), round(raw, 3)])
        tr = _trip(f, side)
        if tr:
            return _result(False, f"capacity: {tr}", t0, ex.t, {"contact": fa >= force, "force": fa, "force_raw": raw,
                                                                "travel": s, "trace": trace, "frames": k})
        if float(np.linalg.norm(Fc)) > abort_force:
            return _result(False, f"contact force {np.linalg.norm(Fc):.1f} N over {abort_force:.0f} N", t0, ex.t,
                           {"contact": True, "force": fa, "force_raw": raw, "travel": s, "trace": trace, "frames": k})
        hits = hits + 1 if fa >= force else 0
        if hits >= max(1, int(confirm)):
            break
        if s >= max_travel - 1e-12:
            return _result(False, "no contact within the travel", t0, ex.t,
                           {"contact": False, "force": fa, "force_raw": raw, "travel": s, "trace": trace, "frames": k})
    tcp = arm.measured()[:3, 3]
    return _result(True, "", t0, ex.t, {"contact": True, "force": fa, "force_raw": raw, "contact_force": Fc.tolist(),
                                        "travel": s, "tcp": tcp.tolist(), "trace": trace, "frames": k})


class _Hold:
    """Admittance on the depth along ``press`` (unit, into the surface) from a reference pose. The measured force is
    low-passed first (``alpha`` per frame, 1 = none): the loop must not chase the contact's frame-to-frame jitter, or it
    feeds it (GPU smoke: a 5 N hold read 5.5 +- 4.8 N unfiltered at the full gain, 7.7 +- 1.9 N open loop)."""

    def __init__(self, press, force, gain, step, alpha: float = 1.0):
        self.u, self.F, self.gain, self.step, self.alpha = press, float(force), float(gain), float(step), float(alpha)
        self.depth = 0.0
        self.f = None

    def update(self, f_meas: float) -> float:
        self.f = f_meas if self.f is None else self.f + self.alpha * (f_meas - self.f)
        d = self.gain * (self.F - self.f)
        self.depth += max(-self.step, min(self.step, d))
        return self.depth


def force_hold_move(ex, side: str, normal, stroke, *, force: float = 5.0, speed: float = 0.02,
                    approach_force: float | None = None, approach_travel: float = 0.08, settle_s: float = 0.6,
                    hold_s: float = 0.3, lift: float = 0.01, gain: float = HOLD_GAIN, contact_min: float = 0.5,
                    max_depth: float = MAX_DEPTH, alpha: float = HOLD_ALPHA, abort_force: float = ABORT_FORCE,
                    tare: bool = True, arm=None, sensor=None) -> object:
    """Press the surface whose outward ``normal`` (bench world) is given with ``force`` N while the TCP slides by
    ``stroke`` (m, world; its normal component is ignored), then lift ``lift`` m off. First a guarded move along
    ``-normal`` finds the surface. info: force_mean / force_std / force_min / force_max over the stroke (N along the
    normal), touch_frac (share of stroke frames with more than ``contact_min`` N), trace [[t, x, y, z, f_normal]]
    (the measured TCP and the normal force every frame: the real contact trace), settle (s to reach the force)."""
    arm, sensor = _setup(ex, side, arm, sensor, tare)
    n = _unit(normal)
    g = guarded_move(ex, side, -n, force=approach_force if approach_force is not None else min(1.0, 0.3 * force),
                     max_travel=approach_travel, abort_force=abort_force, tare=False, arm=arm, sensor=sensor)
    if not g.ok:
        return _result(False, f"approach: {g.reason}", g.t_start, ex.t, {"approach": g.info})
    t0 = g.t_start
    dt = ex.spf * ex.dt
    T_ref = arm.commanded()
    v = np.asarray(stroke, float)
    v = v - (v @ n) * n
    L = float(np.linalg.norm(v))
    tdir = v / L if L > 1e-9 else np.zeros(3)
    hold = _Hold(-n, force, gain, HOLD_STEP, alpha)
    trace, s, fn, t_settle = [], 0.0, 0.0, None
    phase = "settle"
    t_phase = ex.t
    stroke_f: list[float] = []
    while True:
        depth = hold.update(fn)
        if phase == "stroke":
            s = min(s + speed * dt, L)
        if depth > max_depth:  # the surface gives way (a free part slid, a lid opened): stop, do not chase it
            return _result(False, f"pressed {1e3 * depth:.1f} mm past the first touch without holding {force:.1f} N", t0,
                           ex.t, {"approach": g.info, "trace": trace, "phase": phase, "depth": depth})
        if not arm.command(_translated(T_ref, s * tdir - depth * n)):
            return _result(False, "no joint solution on the stroke", t0, ex.t, {"approach": g.info, "trace": trace})
        f = arm.step()
        Fc = sensor.contact(ex, side)
        fn = float(Fc @ n)
        p = arm.measured()[:3, 3]
        trace.append([round(ex.t, 4), *np.round(p, 5).tolist(), round(fn, 3)])
        tr = _trip(f, side)
        if tr or float(np.linalg.norm(Fc)) > abort_force:
            why = f"capacity: {tr}" if tr else f"contact force {np.linalg.norm(Fc):.1f} N over {abort_force:.0f} N"
            return _result(False, why, t0, ex.t, {"approach": g.info, "trace": trace, "phase": phase})
        if phase == "settle":
            if t_settle is None and abs(fn - force) <= max(0.1 * force, 0.3):
                t_settle = ex.t - t_phase
            if ex.t - t_phase >= settle_s and t_settle is not None:
                phase, t_phase = "stroke", ex.t
            elif ex.t - t_phase >= 4.0 * settle_s + 2.0:
                return _result(False, f"force not reached ({fn:.2f} of {force:.2f} N)", t0, ex.t,
                               {"approach": g.info, "trace": trace, "phase": phase})
        elif phase == "stroke":
            stroke_f.append(fn)
            if s >= L - 1e-12:
                phase, t_phase = "hold", ex.t
        elif phase == "hold":
            stroke_f.append(fn)
            if ex.t - t_phase >= hold_s:
                break
    T_end = arm.commanded()
    for _ in range(max(1, int(round(0.3 / dt)))):  # lift off along the normal
        arm.command(_translated(T_end, (depth + lift) * n))
        arm.step()
    a = np.asarray(stroke_f, float)
    info = {"approach": g.info, "force_cmd": force, "force_mean": float(a.mean()), "force_std": float(a.std()),
            "force_min": float(a.min()), "force_max": float(a.max()), "touch_frac": float(np.mean(a > contact_min)),
            "settle": t_settle, "stroke": L, "depth": hold.depth, "trace": trace}
    return _result(True, "", t0, ex.t, info)


def spiral_search(ex, side: str, axis, *, force: float = 4.0, pitch: float = 0.001, max_radius: float = 0.006,
                  speed: float = 0.004, drop: float = 0.002, tilt: float = 0.0, approach_travel: float = 0.05,
                  settle_s: float = 0.4, gain: float = HOLD_GAIN, alpha: float = HOLD_ALPHA, confirm: int = 3,
                  abort_force: float = ABORT_FORCE, tare: bool = True, arm=None, sensor=None) -> object:
    """Search for a hole/socket: press along ``axis`` (bench world, the insertion direction) with ``force`` N and move
    the TCP sideways on an Archimedean spiral (``pitch`` m between turns, out to ``max_radius``, ``speed`` m/s along
    the path) until the TCP stays ``drop`` m past the first contact for ``confirm`` frames in a row (found; one deep
    frame is contact jitter, GPU smoke: a flat bench read a 2.2 mm 'sink' once), or the spiral ends. ``tilt`` (rad) leans
    the gripper toward the current search direction (a tilt search: the part's leading edge catches the chamfer).
    The arm keeps the found offset pressed at ``force``. info: found, offset (world xyz from the first contact),
    sink (m), path_len (m), frames, force_mean / force_std while searching, trace [[t, x, y, z, f_axis]]."""
    arm, sensor = _setup(ex, side, arm, sensor, tare)
    u = _unit(axis)
    g = guarded_move(ex, side, u, force=min(1.0, 0.3 * force), max_travel=approach_travel, abort_force=abort_force,
                     tare=False, arm=arm, sensor=sensor)
    if not g.ok:
        return _result(False, f"approach: {g.reason}", g.t_start, ex.t, {"approach": g.info, "found": False})
    t0 = g.t_start
    dt = ex.spf * ex.dt
    T_ref = arm.commanded()
    p_touch = arm.measured()[:3, 3]
    e1 = _unit(np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0]))
    e2 = np.cross(u, e1)
    hold = _Hold(u, force, gain, HOLD_STEP, alpha)
    theta, path, fa, t_set = 0.0, 0.0, 0.0, ex.t
    trace, fs = [], []
    b = pitch / (2 * math.pi)
    found, sink, off, deep = False, 0.0, np.zeros(3), 0
    while True:
        depth = hold.update(fa)
        searching = ex.t - t_set >= settle_s
        if searching:
            r = b * theta
            dtheta = speed * dt / math.sqrt(r * r + b * b)
            theta += dtheta
            path += speed * dt
        r = b * theta
        off = r * (math.cos(theta) * e1 + math.sin(theta) * e2)
        T = _translated(T_ref, off + depth * u)
        if tilt and r > 1e-6:
            radial = off / r
            T[:3, :3] = _rot(np.cross(u, radial), tilt) @ T[:3, :3]
        if not arm.command(T):
            return _result(False, "no joint solution on the spiral", t0, ex.t, {"approach": g.info, "found": False,
                                                                                 "trace": trace})
        f = arm.step()
        Fc = sensor.contact(ex, side)
        fa = float(-Fc @ u)
        p = arm.measured()[:3, 3]
        sink = float((p - p_touch) @ u)
        trace.append([round(ex.t, 4), *np.round(p, 5).tolist(), round(fa, 3)])
        if searching:
            fs.append(fa)
        tr = _trip(f, side)
        if tr or float(np.linalg.norm(Fc)) > abort_force:
            why = f"capacity: {tr}" if tr else f"contact force {np.linalg.norm(Fc):.1f} N over {abort_force:.0f} N"
            return _result(False, why, t0, ex.t, {"approach": g.info, "found": False, "trace": trace})
        deep = deep + 1 if (searching and sink >= drop) else 0
        if deep >= confirm:
            found = True
            break
        if r >= max_radius:
            break
    a = np.asarray(fs or [0.0], float)
    info = {"approach": g.info, "found": found, "offset": off.tolist(), "sink": sink, "path_len": path,
            "frames": len(trace), "force_cmd": force, "force_mean": float(a.mean()), "force_std": float(a.std()),
            "trace": trace}
    return _result(found, "" if found else "spiral ended without the part sinking", t0, ex.t, info)
