"""Actuators as recorded (jane-hegemon D103): the arm's motors deliver at most the torque the real motor and its driver
can, because the cell says so. Physics of the motor, not a limit: nothing stops, trips, latches or refuses here, and
no joint travel, speed or workspace is bounded. Off unless the stage's cell selects it.

The OpenYAM cell (robots/openyam_cell.usda) has a variant set ``actuators``: ``ideal`` (the vendor model as
before, the default up to lineage 9's world: drive ``maxForce = inf`` and the openyam-bench server sets every drive's max effort to 1e9) or ``recorded``
(the default from the lineage-10 world, lab branch world-l10; each driven joint's ``drive:*:physics:maxForce`` = the
recorded torque ceiling, with its source beside it in the cell file; robots/docs/actuators.md has the record table).

``gate(backend)`` (serve_lab.LabIsaacBackend, after the arms are set up) returns None, and nothing is touched, unless
an arm joint of the composed stage carries a finite authored drive ``maxForce``. Then ``Actuators``:

1. sets those drives' max effort in PhysX to the authored value (the server's 1e9 elsewhere: no change), and
2. makes the ceiling bound the motor's WHOLE torque, as the real driver does: the real motor computes
   ``tau = kp (q* - q) + kd (dq* - dq) + tau_ff`` and delivers at most the ceiling of that SUM. The openyam-bench
   server adds the gravity feed-forward (and the gripper's closing feed-forward) as a separate joint force, which a
   plain PhysX drive's max force does not include (measured on the lanes' Isaac 6.2: 40 N*m of joint force under a
   28 N*m drive accelerates the joint as 40). The cell's ``recorded`` variant therefore applies PhysX's drive
   performance envelope (``PhysxDrivePerformanceEnvelopeAPI``) to each driven joint, under which the max force bounds
   drive + joint force together (measured: 40 N*m applied -> 28 delivered), with neutral speed terms. The server's own
   control law then runs unchanged (``envelope`` True: nothing else is done here). Only for a cell that authors a
   ceiling WITHOUT the envelope API, the feed-forward goes into the drive's position target instead
   (``q*' = q* + tau_ff / kp``: the drive's force is then exactly ``kp (q* - q) + kd (dq* - dq) + tau_ff``), which
   bounds the sum too but moves where PhysX's static joint friction holds the arm inside its band (measured: a far
   empty rest 4.4 mm low against 1 mm), so the envelope is the variant's way.

The torque reading (``get_dof_projected_joint_forces``) is unchanged: with a ceiling in, it reads what the motor
delivers (a real motor's reading is bounded by its range too).

Not modelled (robots/docs/actuators.md, jane-hegemon docs/concepts/arm-give.md "Actuators as recorded (D103)"): the
torque-speed fall-off. PhysX's envelope speed terms do give a DC motor's droop while the motor drives (measured: J1
pushed hard levels off at 5.6 rad/s), but they take the same droop off its braking (measured: from 5.5 rad/s the drive
can hardly stop the joint, 5.3 -> 4.0 rad/s in 12 ticks against 4.7 -> 0 without), which a real motor does not do;
so the speed terms stay neutral. The ceiling binds before the droop below 2.4 rad/s on J1-J3 (at 28 N m) and 4 rad/s
on J4-J6 (at 10 N m).
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger("lab_robots.actuators")

CEILING_ATTRS = ("drive:angular:physics:maxForce", "drive:linear:physics:maxForce")
UNLIMITED = 1.0e9   # openyam_bench.server.isaac._UNLIMITED: what the server sets on every drive


def _authored_ceilings(be, side: str, names: list[str]) -> np.ndarray:
    """Per DOF of one arm: the composed stage's finite drive maxForce on the joint prim of that name, else nan."""
    root = be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
    by_name = {}
    for p in be._Usd.PrimRange(root):
        for at in CEILING_ATTRS:
            a = p.GetAttribute(at)
            if a and a.HasAuthoredValue():
                v = a.Get()
                if v is not None and math.isfinite(float(v)):
                    by_name[p.GetName()] = float(v)
    return np.array([by_name.get(n, np.nan) for n in names], float)


def gate(be) -> "Actuators | None":
    """None (nothing touched) unless the composed stage gives an arm drive a finite maxForce (cell actuators=recorded)."""
    caps, env = {}, True
    for side, a in be._arms.items():
        c = _authored_ceilings(be, side, list(a.view.dof_names))
        if np.isfinite(c).any():
            caps[side] = c
            env = env and _has_envelope(be, side, [n for n, v in zip(a.view.dof_names, c) if np.isfinite(v)])
    if not caps:
        return None
    return Actuators(be, caps, envelope=env)


def _has_envelope(be, side: str, names: list[str]) -> bool:
    """Every ceiling joint carries PhysX's drive performance envelope (then the max force bounds drive + joint force)."""
    root = be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
    seen = {}
    for p in be._Usd.PrimRange(root):
        if p.GetName() in names:
            seen[p.GetName()] = any(s.startswith("PhysxDrivePerformanceEnvelopeAPI") for s in p.GetAppliedSchemas())
    return bool(names) and all(seen.get(n, False) for n in names)


class Actuators:
    def __init__(self, be, caps: dict, envelope: bool = True):
        self.be = be
        self.caps = caps   # side -> per-DOF ceiling (nan = no ceiling on that DOF)
        self.envelope = envelope   # PhysX bounds drive + feed-forward itself: the server's control law runs unchanged

    def info(self) -> dict:
        out = {"variant": "recorded", "sum_bound": "PhysX drive performance envelope (neutral speed terms)" if self.envelope
               else "feed-forward in the drive target (q* + tau_ff/kp)"}
        for side, c in self.caps.items():
            a = self.be._arms[side]
            out[side] = {"arm_Nm": [None if not np.isfinite(v) else v for v in c[a.arm_idx]],
                         "gripper_N": [None if not np.isfinite(c[g]) else c[g] for g in a.grip_idx]}
        return out

    def install(self) -> None:
        """PhysX max effort = the authored ceiling on those DOFs (others keep the server's 1e9)."""
        for side, c in self.caps.items():
            a = self.be._arms[side]
            m = np.where(np.isfinite(c), c, UNLIMITED).astype(np.float32).reshape(1, -1)
            a.view.set_dof_max_efforts(m)
        log.info("actuators recorded: %s", self.info())

    def apply(self) -> None:
        """openyam_bench IsaacBackend._apply with the feed-forward inside the drive (see the module doc)."""
        from openyam_bench.control.gripper import gripper_feedforward

        be = self.be
        for side, a in be._arms.items():
            c = be._cmd.get(side)
            if c is None:
                continue
            n = a.num_dofs
            cap = self.caps.get(side, np.full(n, np.nan))
            q = a.view.get_dof_positions().numpy().reshape(-1)
            effort = np.zeros(n, np.float64)
            ff = np.zeros(n, np.float64)
            if be.gravity == "ff":
                g = a.view.get_dof_gravity_compensation_forces()
                g = (g.numpy() if hasattr(g, "numpy") else np.asarray(g)).reshape(-1)[-n:]
                ff[a.arm_idx] = g[a.arm_idx]
            pt = q.astype(np.float64).copy()
            if c.mode == "effort" and c.tau is not None:
                if not a.effort_mode:
                    stiff = np.zeros((1, n), np.float32)
                    damp = np.zeros((1, n), np.float32)
                    for gi in a.grip_idx:
                        stiff[0, gi], damp[0, gi] = a.grip_kp, a.grip_kd
                    a.view.set_dof_gains(stiffnesses=stiff, dampings=damp)
                    a.effort_mode = True
                tq = np.asarray(c.tau, float) + ff[a.arm_idx]
                lim = cap[a.arm_idx]
                effort[a.arm_idx] = np.where(np.isfinite(lim), np.clip(tq, -np.nan_to_num(lim), np.nan_to_num(lim)), tq)
                vt = None
            else:
                if a.effort_mode:
                    be._restore_gains(a)
                vt = np.zeros(n, np.float32)
                pt[a.arm_idx] = c.q
                vt[a.arm_idx] = c.dq
                kp = np.asarray(a.kp, float)
                fold = kp > 0
                ia = np.asarray(a.arm_idx)
                pt[ia[fold]] += ff[ia[fold]] / kp[fold]
                effort[ia[~fold]] += ff[ia[~fold]]
            d = be.description.arms[side].gripper
            share = 1.0 / max(1, len(a.grip_idx))
            for gi, s in zip(a.grip_idx, a.grip_sign):
                pt[gi] = s * c.gripper_q
                f = s * gripper_feedforward(s * float(q[gi]), c.gripper_q, c.gripper_torque, d.force_per_torque, d.error_threshold) * share
                if a.grip_kp > 0:
                    pt[gi] += f / a.grip_kp
                else:
                    effort[gi] = f
            a.view.set_dof_position_targets(pt.astype(np.float32).reshape(1, n))
            if vt is not None:
                a.view.set_dof_velocity_targets(vt.reshape(1, n))
            a.view.set_dof_efforts(effort.astype(np.float32).reshape(1, n))
