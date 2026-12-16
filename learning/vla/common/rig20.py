"""The model-neutral 20-D bimanual YAM representation of the Physical AI Lab cell (vla-data; bake-off shared code).

ONE module defines the frames every VLA candidate, the bake-off datasets and the bench's reference client use, so they
can never drift apart (import it, never copy it). Pure numpy + the vendored openyam_bench kinematics, no model.

Frames
------
* **bench frame**: openyam_bench ``world`` of the cell (the arm bracket origin; ``meta/rig.json`` "frame"). The two arm
  bases (``link0``) sit parallel at y = +0.3055 (left) / -0.3045 (right), x 0.0797, z 0.040.
* **rig frame** (the frame of every 20-D pose): the bench axes (x forward over the table, y = the robot's left, z up),
  origin at the MID-POINT of the two ``link0`` origins. ``T_rig<-bench`` is a pure translation.
* **TCP** (the end-effector of every 20-D pose): the grasp site between the finger pads (tool z out of the gripper,
  y along the finger axis), a rigid offset from the J6 flange ``link6``: ``T_link6<-tcp`` =
  ``openyam_bench.policies.praxis.rig.flange_to_grasp(arm)`` (~0.135 m along link6 z, Rz(-90 deg)), measured against
  the Menagerie i2rt_yam grasp site. ``T_rig<-tcp = T_rig<-bench @ T_bench<-link0 @ FK_link6(q) @ T_link6<-tcp``.

Vectors
-------
* ``eef20`` = per arm ``[x y z (m), r1..r6, grip]``, left block (0..9) then right (10..19). ``r1..r6`` = rot6d = the
  first two COLUMNS of R (``R[:,0]`` then ``R[:,1]``), back to R by Gram-Schmidt (``matrix_from_rot6d``).
* ``joints14`` = ``[L j1..j6 (rad), L grip, R j1..j6 (rad), R grip]`` (ALOHA order: joints, then gripper, per arm).
* ``grip`` = ``(0.05 - finger_joint1) / 0.053``: 0 open, ~0.94 closed on nothing, 1.0 = finger -3 mm (squeezed).
  Not clipped (measured values can be a little < 0 or > 1; the teacher's commanded squeeze reaches ~1.0).
* ``bench14`` = the simulator's own order ``BenchDescription.state_names()``: per arm ``finger_joint1`` (m) FIRST,
  then joint1..joint6; left then right. This is what the sim measures and takes as joint targets.

Functions (stable API; vla-data announces any change by agent mail first)
-------------------------------------------------------------------------
``Rig20.from_description(description=None, names=None)``; ``bench_to_joints14``, ``joints14_to_bench``,
``joints14_to_eef20`` (FK), ``eef20_to_tcp`` (rig 4x4), ``eef20_to_joints14`` (IK seeded on the joint configuration
predicted from the two previous rows, 2pi unwrapped: branch-continuous), ``eef20_to_bench_action``; module-level ``rot6d_from_matrix``,
``matrix_from_rot6d``, ``grip_from_finger``, ``finger_from_grip``. No limits or clamps anywhere (safety lives in the
controls layer).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
VENDOR = REPO / "robots" / "vendor" / "openyam-bench"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

SIDES = ("left", "right")
FINGER_OPEN, FINGER_SPAN = 0.05, 0.053
EEF20_NAMES = [f"{s}.{k}" for s in SIDES for k in ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip")]
JOINTS14_NAMES = [f"{s}.{k}" for s in SIDES for k in ("j1", "j2", "j3", "j4", "j5", "j6", "grip")]
GRIP_IDX_EEF20 = (9, 19)
GRIP_IDX_JOINTS14 = (6, 13)
EXTRAPOLATE = 0.8  # IK seed = q[t-1] + EXTRAPOLATE * (q[t-1] - q[t-2]) (branch continuity; eef20_to_joints14)
EXTRAPOLATE_RESET = 0.5  # rad: a row step larger than this on any joint (a branch / wrist-split jump) is not extrapolated


def grip_from_finger(finger) -> np.ndarray:
    return (FINGER_OPEN - np.asarray(finger, dtype=np.float64)) / FINGER_SPAN


def finger_from_grip(grip) -> np.ndarray:
    return FINGER_OPEN - FINGER_SPAN * np.asarray(grip, dtype=np.float64)


def rot6d_from_matrix(R) -> np.ndarray:
    """``(..., 3, 3)`` -> ``(..., 6)``: first column then second column of R."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def matrix_from_rot6d(r6) -> np.ndarray:
    """``(..., 6)`` -> ``(..., 3, 3)`` by Gram-Schmidt (exact for a stored rot6d, robust for a predicted one)."""
    r6 = np.asarray(r6, dtype=np.float64)
    a, b = r6[..., 0:3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(x * b, axis=-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def unwrap(q, ref) -> np.ndarray:
    """The 2*pi-equivalent of ``q`` closest to ``ref`` (continuous joints: same pose, no jump)."""
    q, ref = np.asarray(q, float), np.asarray(ref, float)
    return ref + (q - ref + np.pi) % (2 * np.pi) - np.pi


def _default_description():
    from openyam_bench.description import default_description

    return default_description()


@dataclass
class Rig20:
    description: object
    names: list  # bench14 state names
    idx: dict  # side -> (joint indices j1..j6 into bench14, finger index)
    chains: dict  # side -> Chain link0 -> link6
    bases: dict  # side -> T_bench<-link0
    T_rig_bench: np.ndarray
    T_l6_tcp: dict  # side -> T_link6<-tcp

    @classmethod
    def from_description(cls, description=None, names: list | None = None) -> "Rig20":
        from openyam_bench.control.kinematics import Chain
        from openyam_bench.policies.praxis.rig import FLANGE_LINK, flange_to_grasp

        description = description or _default_description()
        names = list(names or description.state_names())

        def find(s: str, j: str) -> int:
            for cand in (f"follower_{s[0]}_{j}", f"{s}_{j}"):
                if cand in names:
                    return names.index(cand)
            raise KeyError(f"no {s} {j} in state names {names}")

        idx = {s: ([find(s, f"joint{i}") for i in range(1, 7)], find(s, "finger_joint1")) for s in SIDES}
        chains, bases, fg = {}, {}, {}
        for s in SIDES:
            arm = description.arms[s]
            c = Chain.from_urdf(arm.urdf, arm.base_link, FLANGE_LINK)
            c.rest = np.asarray(arm.home, dtype=np.float64)
            chains[s] = c
            bases[s] = np.asarray(arm.base.matrix, dtype=np.float64)
            fg[s] = flange_to_grasp(arm)
        Bl, Br = bases["left"], bases["right"]
        if np.abs(Bl[:3, :3] - Br[:3, :3]).max() > 1e-6:
            raise ValueError("the two arm bases are not parallel: the rig frame needs one orientation")
        T_bench_rig = np.eye(4)
        T_bench_rig[:3, :3] = Bl[:3, :3]
        T_bench_rig[:3, 3] = 0.5 * (Bl[:3, 3] + Br[:3, 3])
        return cls(description, names, idx, chains, bases, np.linalg.inv(T_bench_rig), fg)

    # ---------------------------------------------------------------- joint spaces
    def bench_to_joints14(self, bench14) -> np.ndarray:
        b = np.atleast_2d(np.asarray(bench14, dtype=np.float64))
        out = np.zeros((b.shape[0], 14))
        for k, s in enumerate(SIDES):
            iq, ig = self.idx[s]
            out[:, 7 * k : 7 * k + 6] = b[:, iq]
            out[:, 7 * k + 6] = grip_from_finger(b[:, ig])
        return out

    def joints14_to_bench(self, j14) -> np.ndarray:
        j = np.atleast_2d(np.asarray(j14, dtype=np.float64))
        out = np.zeros((j.shape[0], len(self.names)))
        for k, s in enumerate(SIDES):
            iq, ig = self.idx[s]
            out[:, iq] = j[:, 7 * k : 7 * k + 6]
            out[:, ig] = finger_from_grip(j[:, 7 * k + 6])
        return out

    # ---------------------------------------------------------------- FK / IK
    def tcp_rig(self, side: str, q6) -> np.ndarray:
        """4x4 rig-frame TCP pose of one arm at joints ``q6``."""
        return self.T_rig_bench @ self.bases[side] @ self.chains[side].fk_matrix(np.asarray(q6, float)) @ self.T_l6_tcp[side]

    def link6_bench(self, side: str, q6) -> np.ndarray:
        """4x4 bench-frame flange (link6) pose (for checks against the sim's measured link6)."""
        return self.bases[side] @ self.chains[side].fk_matrix(np.asarray(q6, float))

    def joints14_to_eef20(self, j14) -> np.ndarray:
        j = np.atleast_2d(np.asarray(j14, dtype=np.float64))
        out = np.zeros((j.shape[0], 20))
        for k, s in enumerate(SIDES):
            for t in range(j.shape[0]):
                T = self.tcp_rig(s, j[t, 7 * k : 7 * k + 6])
                out[t, 10 * k : 10 * k + 3] = T[:3, 3]
                out[t, 10 * k + 3 : 10 * k + 9] = rot6d_from_matrix(T[:3, :3])
            out[:, 10 * k + 9] = j[:, 7 * k + 6]
        return out

    def bench_to_eef20(self, bench14) -> np.ndarray:
        return self.joints14_to_eef20(self.bench_to_joints14(bench14))

    def eef20_to_tcp(self, e20) -> dict:
        e = np.atleast_2d(np.asarray(e20, dtype=np.float64))
        out = {}
        for k, s in enumerate(SIDES):
            T = np.tile(np.eye(4), (e.shape[0], 1, 1))
            T[:, :3, :3] = matrix_from_rot6d(e[:, 10 * k + 3 : 10 * k + 9])
            T[:, :3, 3] = e[:, 10 * k : 10 * k + 3]
            out[s] = T
        return out

    def eef20_to_joints14(self, e20, seed_j14, restarts: int = 4, prev_seed_j14=None,
                          extrapolate: float = EXTRAPOLATE, reset: float = EXTRAPOLATE_RESET) -> tuple[np.ndarray, np.ndarray]:
        """IK row by row, branch-continuous. Each row's IK starts from the joint configuration PREDICTED from the two
        previous rows, ``q[t-1] + extrapolate * (q[t-1] - q[t-2])`` (the first row: ``seed_j14`` + extrapolate *
        (``seed_j14`` - ``prev_seed_j14``) when the row before the seed is given, else ``seed_j14``), and the solution is
        2pi-unwrapped to q[t-1]. Seeding on the previous row alone (extrapolate=0, the PraxisPolicy recipe)
        switches IK branch where the teacher's motion passes near a singularity (elbow folded / wrist j5 ~ 0): on
        bakeoff_v1's commanded rows it left the teacher's joint path (> 0.2 rad, mod 2pi) in 35 of 441 episodes (26 of
        40 P4b, mostly the door arm's retreat; 6 P1 at j5 = 0), extrapolate 0.8 in 3 of 441, at the same cost (tested
        0.5 / 0.8 / 1.0 / 1.5; 2026-11-14, vla-data). The velocity term is the previous step wrapped to (-pi, pi] and is
        dropped (seed = q[t-1]) after a step larger than ``EXTRAPOLATE_RESET`` on any joint, and each solution is
        2pi-unwrapped to q[t-1], not to the prediction: at the singular T2/T3 home wrist (j5 = 0) the solver can return
        a flipped / 2pi-equivalent branch once, and carrying that jump in the velocity (and unwrapping to the jumped
        prediction) ran away by 2pi per row (vla-cosmos: up to 47 rad on smooth model rows; 2026-11-15). Same 5 of 1,222
        bakeoff_v1 episodes off the teacher's path as before (bench-faithful 16-row chunks), no runaway on the repro.
        Solver numerics only: no limit or clamp on the joints.
        Returns ``(joints14 (T,14), ik_err_mm (T,2))`` (position residual per arm)."""
        from openyam_bench.geometry import Pose

        e = np.atleast_2d(np.asarray(e20, dtype=np.float64))
        tcp = self.eef20_to_tcp(e)
        seed = np.asarray(seed_j14, dtype=np.float64).reshape(-1)[:14]
        prev = None if prev_seed_j14 is None else np.asarray(prev_seed_j14, dtype=np.float64).reshape(-1)[:14]
        out = np.zeros((e.shape[0], 14))
        err = np.zeros((e.shape[0], 2))
        T_bench_rig = np.linalg.inv(self.T_rig_bench)
        for k, s in enumerate(SIDES):
            q = seed[7 * k : 7 * k + 6].copy()
            qp = None if prev is None else unwrap(prev[7 * k : 7 * k + 6], q)
            inv_base, inv_fg = np.linalg.inv(self.bases[s]), np.linalg.inv(self.T_l6_tcp[s])
            for t in range(e.shape[0]):
                T_base_l6 = inv_base @ T_bench_rig @ tcp[s][t] @ inv_fg
                if qp is None:
                    pred = q
                else:
                    dq = (q - qp + np.pi) % (2 * np.pi) - np.pi
                    pred = q if float(np.max(np.abs(dq))) > reset else q + extrapolate * dq
                r = self.chains[s].ik(Pose.from_matrix(T_base_l6), seed=pred, restarts=restarts)
                qp, q = q, unwrap(r.q, q)
                out[t, 7 * k : 7 * k + 6] = q
                err[t, k] = 1000.0 * float(r.position_error)
            out[:, 7 * k + 6] = e[:, 10 * k + 9]
        return out, err

    def eef20_to_bench_action(self, e20, seed_state14_bench, restarts: int = 4, prev_seed_state14_bench=None,
                              extrapolate: float = EXTRAPOLATE, reset: float = EXTRAPOLATE_RESET) -> tuple[np.ndarray, np.ndarray]:
        """20-D absolute rig-frame actions -> bench-order joint targets (finger_joint1 in m), IK seeded on
        ``seed_state14_bench`` (the last commanded or measured bench state) and, when given, the bench state one row
        before it (``prev_seed_state14_bench``: carries the joint velocity across chunk boundaries; see
        ``eef20_to_joints14``). Returns ``(bench14 (T,14), ik_err_mm)``."""
        seed = self.bench_to_joints14(seed_state14_bench)[0]
        prev = None if prev_seed_state14_bench is None else self.bench_to_joints14(prev_seed_state14_bench)[0]
        j, err = self.eef20_to_joints14(e20, seed, restarts=restarts, prev_seed_j14=prev, extrapolate=extrapolate, reset=reset)
        return self.joints14_to_bench(j), err

    def rig_json(self) -> dict:
        """Frame definitions for dataset metadata."""
        return {
            "rig_frame": "bench axes, origin at the mid-point of the two arm link0 origins",
            "T_rig_bench": self.T_rig_bench.round(9).tolist(),
            "T_link6_tcp": {s: self.T_l6_tcp[s].round(9).tolist() for s in SIDES},
            "arm_base_bench": {s: self.bases[s].round(9).tolist() for s in SIDES},
            "eef20_names": EEF20_NAMES, "joints14_names": JOINTS14_NAMES, "bench14_names": list(self.names),
            "rot6d": "first two columns of R (R[:,0], R[:,1]); back to R by Gram-Schmidt",
            "grip": "(0.05 - finger_joint1) / 0.053; 0 open, ~0.94 closed empty, 1 squeezed; unclipped",
            "code": "learning/vla/common/rig20.py",
        }
