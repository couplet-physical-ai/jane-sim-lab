"""Controls-layer capacity limits for the OpenYAM arms and the Anvil gripper.

CONTRACT (openyam-bench): the robot model, the server and the shared motion code carry NO limits. The real motors
still have finite torque, speed and grip force, so an honest autonomy stack must respect them itself. This module is
that layer and the ONLY place where these numbers act:

- planning caps (joint speed/acceleration) used to time every trajectory;
- a pre-execution check of every planned trajectory: static gravity torque of arm + payload (from the URDF inertials)
  plus an inertial term, against each motor's peak torque, and a winding-heating (I^2 t) model against its rated
  (continuous, i.e. thermal) torque, started from the motor's current thermal state;
- a grip check: required squeeze for the payload (weight + acceleration, friction cone, safety factor) against the
  squeeze the Anvil gripper law produces at the configured feed-forward torque;
- a runtime monitor over the measured joint torques/velocities (the twin's ``arm.tau`` / ``arm.dq``) that cancels a
  motion that would exceed peak capacity (the e-stop belongs here, never in the server).

Numbers: robots/vendor/openyam-bench/specs/openyam.yaml + specs/motors.md (Damiao datasheets). The motor hardware
revision on the delivered arms is not published (ANVIL-ASK). J1-J3: DM-J4340P **V1.1** (12 N*m rated, 40 N*m peak,
56 rpm no-load at 24 V), the current generation. The older V1.0 (9 / 27 N*m) cannot be what ships: Anvil's own home
pose already loads J3 with 9.5 N*m of gravity (measured in the twin = URDF statics), above V1.0's continuous rating, so
a V1.0 arm would overheat idling at home. J4-J6 and the gripper: DM-J4310 V1.1 (3 N*m rated, 7 N*m peak, 200 rpm),
the LOWER of its two generations, since nothing settles it (V1.2 is 3.5 / 12.5 N*m).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["MotorCapacity", "ARM_CAPACITY", "GripperCapacity", "GRIPPER", "PlanningCaps", "CAPS", "TorqueReport",
           "check_trajectory", "grip_check", "Monitor", "thermal_step", "RATED_SPEED", "RATED_ACCEL", "accel_caps",
           "joint_inertia", "LAG_BUDGET"]


@dataclass(frozen=True)
class MotorCapacity:
    rated: np.ndarray  # N*m, continuous
    peak: np.ndarray  # N*m
    no_load_speed: np.ndarray  # rad/s at 24 V
    armature: np.ndarray  # kg*m^2 reflected rotor inertia
    source: str
    # first-order winding heating time constant [s]. NOT published by Damiao; 60 s is an assumption on the safe side
    # for 40-mm-class BLDC actuators (housing time constants are minutes). Rated torque = the torque whose steady-state
    # heating is the continuous limit, so the thermal state theta = filtered (tau/rated)^2 must stay <= 1.
    thermal_tau_s: float = 60.0


ARM_CAPACITY = MotorCapacity(
    rated=np.array([12.0, 12.0, 12.0, 3.0, 3.0, 3.0]),
    peak=np.array([40.0, 40.0, 40.0, 7.0, 7.0, 7.0]),
    no_load_speed=np.array([5.86, 5.86, 5.86, 20.94, 20.94, 20.94]),
    armature=np.array([0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018]),
    source="specs/motors.md: DM-J4340P-2EC V1.1 (J1-J3; V1.0 would exceed its rating at Anvil's home pose), DM-J4310-2EC V1.1 (J4-J6, lower revision)",
)


@dataclass(frozen=True)
class GripperCapacity:
    m_per_rad: float = 0.0174949  # specs gripper.pinion_effective_radius (finger travel per motor rad)
    feedforward_torque: float = 0.8  # N*m, Anvil default gripper_feedforward_torque (Devbox config)
    safe_torque: float = 3.0  # N*m, Anvil docs: up to 3 N*m is safe
    max_opening_per_finger: float = 0.05  # m, Anvil command range (open)
    pad_friction: float = 1.0  # specs pad_friction static (inferred); combined with the object's by the caller
    source: str = "specs/openyam.yaml gripper (squeeze = tau / (2 r)), anvil-loader gripper_feedforward_torque 0.8"

    def squeeze(self, torque: float) -> float:
        """Squeeze force on an object between the pads [N] for a motor torque [N*m] (F = tau / (2 r))."""
        return torque / (2.0 * self.m_per_rad)


GRIPPER = GripperCapacity()


def _rpm(x: float) -> float:
    return x * 2.0 * np.pi / 60.0


# Rated (continuous) output speed of each joint's motor, 24 V: specs/motors.md table "Rated speed [rpm]" (Damiao
# datasheets, confidence O): DM-J4340P-2EC 36 rpm = 3.770 rad/s (J1-J3), DM-J4310-2EC 120 rpm = 12.566 rad/s (J4-J6)
# (specs/openyam.yaml joint1..6 motor). The no-load speeds (56 / 200 rpm, ARM_CAPACITY.no_load_speed) are the
# runtime monitor's trip level, never a planning target.
RATED_SPEED = np.array([_rpm(36)] * 3 + [_rpm(120)] * 3)
# Upper bound of the free-space planning acceleration per joint: the joint's RATED torque (ARM_CAPACITY.rated: 12 / 3
# N*m) over its reflected rotor + conservative link inertia bound (armature 0.032 / 0.0018 kg*m^2 + the
# check_trajectory inertia bound): 10.7, 14.4, 43.6, 157, 298, 490 rad/s^2, i.e. accelerating never needs more than the
# continuous torque on top of gravity (the peak/thermal check of every trajectory still runs). The acceleration
# actually planned is configuration dependent and lower: accel_caps() below (position-loop tracking lag).
RATED_ACCEL = np.array([12.0, 12.0, 12.0, 3.0, 3.0, 3.0]) / (
    np.array([0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018])
    + np.array([5.1, 4.9, 3.6, 1.3, 1.1, 0.9]) * np.array([0.80, 0.70, 0.45, 0.20, 0.15, 0.12]) ** 2 / 3.0)


# The twin's (and Anvil's) joint position loop: MIT teleop gains (specs/motors.md anvil_teleop, kp N*m/rad), with
# velocity and gravity feed-forward. Accelerating a joint whose inertia (about its axis, configuration dependent:
# J1 sees ~1.1 kg*m^2 with the arm stretched out, ~0.15 folded) is I takes I*a of P-term torque, i.e. a lag of
# I*a/kp. LAG_BUDGET caps that lag, so a stretched-out arm accelerates gently and a folded one fast.
ANVIL_KP = np.array([40.0, 65.0, 65.0, 25.0, 12.0, 12.0])
LAG_BUDGET = 0.03  # rad


def joint_inertia(model, Q, payload_mass: float = 0.0, *, gyration: float = 0.03) -> np.ndarray:
    """(M,6) inertia each joint sees about its own axis at configurations ``Q`` (M,6): links beyond it as point
    masses at their COMs (URDF inertials) plus a rotational share m*k^2 (radius of gyration ``gyration``, the URDF
    rotational inertias are not parsed), a payload at the TCP, plus the motor's reflected rotor inertia."""
    Q = np.asarray(Q, float).reshape(-1, 6)
    T = model.link_transforms(Q)
    com = np.einsum("mlij,lj->mli", T[:, :, :3, :3], model.link_com) + T[:, :, :3, 3]
    tcp = T[:, model.tcp_index, :3, 3]
    out = np.zeros((len(Q), 6))
    for i, k in enumerate(model.arm_joint_ids):
        jt = model.joints[k]
        Tj = T[:, jt.child]
        z = np.einsum("mij,j->mi", Tj[:, :3, :3], jt.axis)
        p = Tj[:, :3, 3]
        sub = model._subtree[i]
        r = com[:, sub] - p[:, None]
        d2 = np.sum(np.cross(z[:, None], r) ** 2, axis=-1)
        m = model.link_mass[sub]
        out[:, i] = d2 @ m + gyration**2 * m.sum()
        if payload_mass:
            out[:, i] += payload_mass * np.sum(np.cross(z, tcp - p) ** 2, axis=-1)
    return out + ARM_CAPACITY.armature[None]


def accel_caps(model, Q, payload_mass: float = 0.0, *, lag: float | None = None, cap: MotorCapacity = ARM_CAPACITY) -> np.ndarray:
    """(M,6) joint acceleration caps at ``Q``: min(rated torque, kp * lag) / joint inertia. Never above the
    rated-torque bound; the position loop's tracking lag stays <= ``lag`` (LAG_BUDGET)."""
    I = joint_inertia(model, Q, payload_mass)
    budget = np.minimum(cap.rated, ANVIL_KP * (LAG_BUDGET if lag is None else lag))
    return budget[None] / I


@dataclass(frozen=True)
class PlanningCaps:
    """Joint speed/acceleration used to time planned motions.

    ``vmax``/``amax``: free-space moves at the motors' RATED speed (RATED_SPEED); ``amax`` = the rated-torque bound
    (RATED_ACCEL), tightened per configuration by :func:`accel_caps` (Transfer.time_path). ``smooth_s``: jerk-limited
    speed profile (moving average of the time-optimal one; the path is unchanged). ``*_slow``: contact approaches (unchanged). ``tcp_accel_hold``: while carrying, the
    TCP acceleration stays within the grip check's design acceleration (grip_check ``accel``), so the friction grip
    holds what it was checked for."""

    vmax: np.ndarray = field(default_factory=lambda: RATED_SPEED.copy())
    amax: np.ndarray = field(default_factory=lambda: RATED_ACCEL.copy())
    vmax_slow: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.4, 0.45, 0.8, 0.8, 1.0]))  # contact approaches
    amax_slow: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.2, 2.5, 2.5, 3.0]))
    lin_speed: float = 0.05  # m/s for Cartesian approach/retreat near contact
    # gripped strokes (door lift / lower, boat push once in contact, carries): the operator wants faster controls; a stroke
    # with the part already in the hand is not a contact approach. Joint caps as the pre-2026-11-12 free-space caps,
    # TCP capped at stroke_tcp_speed, and every stroke still passes check_trajectory (torque + thermal) with its payload.
    vmax_stroke: np.ndarray = field(default_factory=lambda: np.array([1.2, 1.2, 1.4, 2.5, 2.5, 3.0]))
    amax_stroke: np.ndarray = field(default_factory=lambda: np.array([3.0, 3.0, 3.5, 8.0, 8.0, 10.0]))
    stroke_tcp_speed: float = 0.30  # m/s peak TCP speed (quintic: ~0.16 m/s average over a stroke)
    tcp_accel_hold: float = 3.0  # m/s^2 (grip_check default accel)
    blend_dev: float = 0.12  # rad: max corner deviation of the blended free-space path (arcs re-checked)
    smooth_s: float = 0.0  # s: moving-average width on the time-optimal speed profile (jerk limit, softer stops)


CAPS = PlanningCaps()


@dataclass
class TorqueReport:
    ok: bool
    peak_ratio: np.ndarray  # max |tau| / peak per joint
    rated_ratio: np.ndarray  # max thermal state per joint (filtered (tau/rated)^2; 1 = continuous limit)
    worst_joint: int
    max_speed_ratio: float
    detail: str = ""


def thermal_step(theta: np.ndarray, tau: np.ndarray, dt: float, cap: MotorCapacity = ARM_CAPACITY) -> np.ndarray:
    """Advance the per-joint winding thermal state by ``dt`` seconds at torque ``tau`` (first-order I^2 t)."""
    a = min(1.0, dt / cap.thermal_tau_s)
    return theta + a * ((np.asarray(tau, float) / cap.rated) ** 2 - theta)


def check_trajectory(model, traj, *, payload_mass: float = 0.0, payload_offset_tcp=(0.0, 0.0, 0.0),
                     cap: MotorCapacity = ARM_CAPACITY, margin: float = 0.9, theta0=None) -> TorqueReport:
    """Pre-execution capacity check of a planned joint trajectory.

    tau(t) = gravity(q(t); arm + payload) + (armature + link inertia bound) * qdd(t). The link-inertia bound uses the
    arm mass at the farthest COM distance (conservative). Passes when peak |tau| <= margin * peak, joint speeds stay
    below ``margin`` x no-load speed, and the winding thermal state, started at ``theta0`` (the runtime monitor's
    state; default: steady state at the trajectory's first torque, i.e. the arm has been holding that pose), stays
    <= 1 (the continuous rating) over the trajectory. Holding the end pose afterwards is watched by the runtime
    monitor (thermal trip), which integrates the measured torques.
    """
    t = np.asarray(traj.times, float)
    Q = np.asarray(traj.positions, float)
    V = np.asarray(traj.velocities, float) if getattr(traj, "velocities", None) is not None else np.gradient(Q, t, axis=0)
    A = np.gradient(V, t, axis=0) if len(t) > 2 else np.zeros_like(Q)
    stride = max(1, len(t) // 200)
    idx = list(range(0, len(t), stride))
    tau = []
    for k in idx:
        g = np.asarray(model.gravity_torques(Q[k], payload_mass=payload_mass, payload_offset_tcp=payload_offset_tcp))
        tau.append(np.abs(g) + (cap.armature + _inertia_bound(model, payload_mass)) * np.abs(A[k]))
    tau = np.array(tau)
    peak = tau.max(axis=0)
    th = (tau[0] / cap.rated) ** 2 if theta0 is None else np.asarray(theta0, float).copy()
    th_max = th.copy()
    for i in range(1, len(idx)):
        th = thermal_step(th, tau[i], t[idx[i]] - t[idx[i - 1]], cap)
        th_max = np.maximum(th_max, th)
    pr = peak / cap.peak
    sr = float(np.max(np.abs(V) / cap.no_load_speed))
    ok = bool(np.all(pr <= margin) and np.all(th_max <= 1.0) and sr <= margin)
    wj = int(np.argmax(pr))
    return TorqueReport(ok, pr, th_max, wj, sr, f"peak {peak.round(2).tolist()} N*m, thermal {th_max.round(2).tolist()} of continuous, "
                        f"speed {sr:.0%} of no-load")


_IB_CACHE: dict = {}


def _inertia_bound(model, payload_mass: float) -> np.ndarray:
    """Upper bound of the inertia each joint sees from the links beyond it (sum m * r_max^2), cached per model."""
    key = (id(model), round(payload_mass, 4))
    if key not in _IB_CACHE:
        reach = np.array([0.80, 0.70, 0.45, 0.20, 0.15, 0.12])  # m: distance from each joint axis to the farthest mass
        mass_beyond = np.array([5.1, 4.9, 3.6, 1.3, 1.1, 0.9]) + payload_mass  # kg (URDF link masses, rounded up)
        _IB_CACHE[key] = mass_beyond * reach**2 / 3.0
    return _IB_CACHE[key]


def grip_check(mass: float, mu_object: float, *, accel: float = 3.0, safety: float = 2.0, gripper: GripperCapacity = GRIPPER,
               torque: float | None = None, combine: str = "max") -> dict:
    """Is the Anvil gripper's squeeze enough to hold ``mass`` by friction?

    Two flat pads squeeze with N each; friction holds up to 2 * mu * N against m * (g + a). The pad/object friction is
    combined like PhysX does for the finger_pad material (combine mode ``max`` in the asset)."""
    mu = max(gripper.pad_friction, mu_object) if combine == "max" else 0.5 * (gripper.pad_friction + mu_object)
    need = safety * mass * (9.81 + accel) / (2.0 * mu)
    tq = gripper.feedforward_torque if torque is None else torque
    have = gripper.squeeze(tq)
    torque_needed = need * 2.0 * gripper.m_per_rad
    return {"ok": have >= need and tq <= gripper.safe_torque, "squeeze_N": have, "required_N": need, "mu": mu,
            "torque_Nm": tq, "torque_needed_Nm": torque_needed, "margin": have / max(need, 1e-9)}


class Monitor:
    """Runtime capacity monitor over measured joint torque / speed (controls layer e-stop).

    ``update(arm_state)`` returns a reason string when a joint exceeds ``trip`` x peak torque or x no-load speed for
    ``n_trip`` consecutive samples; the caller then stops the arm (``arm.stop()``) and fails the step. Also records
    the peak utilisation for the episode metrics."""

    def __init__(self, cap: MotorCapacity = ARM_CAPACITY, trip: float = 1.0, n_trip: int = 3):
        self.cap, self.trip, self.n_trip = cap, trip, n_trip
        self.peak_tau = np.zeros(6)
        self.peak_dq = np.zeros(6)
        self.theta: np.ndarray | None = None  # winding thermal state (1 = continuous limit)
        self.peak_theta = np.zeros(6)
        self._over = 0

    def update(self, tau, dq, dt: float | None = None) -> str | None:
        tau, dq = np.abs(np.asarray(tau, float)), np.abs(np.asarray(dq, float))
        self.peak_tau = np.maximum(self.peak_tau, tau)
        self.peak_dq = np.maximum(self.peak_dq, dq)
        if self.theta is None:
            self.theta = (tau / self.cap.rated) ** 2  # it has been holding this pose
        elif dt:
            self.theta = thermal_step(self.theta, tau, dt, self.cap)
        self.peak_theta = np.maximum(self.peak_theta, self.theta)
        if np.any(self.theta > 1.0):
            j = int(np.argmax(self.theta))
            return f"thermal trip on joint{j + 1}: winding state {self.theta[j]:.2f} of continuous"
        over = np.any(tau > self.trip * self.cap.peak) or np.any(dq > self.trip * self.cap.no_load_speed)
        self._over = self._over + 1 if over else 0
        if self._over >= self.n_trip:
            j = int(np.argmax(np.maximum(tau / self.cap.peak, dq / self.cap.no_load_speed)))
            return f"capacity trip on joint{j + 1}: |tau| {tau[j]:.2f} N*m (peak {self.cap.peak[j]}), |dq| {dq[j]:.2f} rad/s"
        return None

    def summary(self) -> dict:
        return {"peak_tau_Nm": self.peak_tau.round(3).tolist(), "peak_tau_ratio": (self.peak_tau / self.cap.peak).round(3).tolist(),
                "peak_dq": self.peak_dq.round(3).tolist(), "peak_dq_ratio": (self.peak_dq / self.cap.no_load_speed).round(3).tolist(),
                "peak_thermal": self.peak_theta.round(3).tolist()}
