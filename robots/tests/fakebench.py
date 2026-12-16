"""A minimal stand-in for the openyam_bench sync client, for offline tests of the execution layer.

Arms track a followed trajectory perfectly (q = the trajectory sampled at sim time), grippers move toward their
target at a fixed speed. Only what :mod:`lab_autonomy.executor` and the motion helpers of
:mod:`lab_autonomy.transfer` touch is implemented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class _Grip:
    position: float = 0.03
    effort: float = 0.0
    grasped: bool = False


@dataclass
class _ArmState:
    q: np.ndarray
    dq: np.ndarray = field(default_factory=lambda: np.zeros(6))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(6))
    mode: str = "hold"
    motion_id: int | None = None
    gripper: _Grip = field(default_factory=_Grip)


@dataclass
class _State:
    t: float
    left: _ArmState
    right: _ArmState


class _Gripper:
    def __init__(self, arm):
        self.arm, self.target, self.speed = arm, None, 0.15

    def set(self, pos, torque=None, wait=False):
        self.target = float(pos)


class _Arm:
    def __init__(self, bench, side, q0):
        self.bench, self.side = bench, side
        self.q = np.asarray(q0, float).copy()
        self.traj, self.t0 = None, 0.0
        self.gripper = _Gripper(self)
        self.g = 0.03
        self.tau = np.zeros(6)
        self.follows = []  # (sim time, trajectory) per follow() call

    def follow(self, traj, wait=False, approach=False):
        self.traj, self.t0 = traj, self.bench.t
        self.follows.append((self.bench.t, traj))
        return object()

    def stop(self):
        self.traj = None

    def _advance(self, t, dt):
        if self.traj is not None:
            q, dq = self.traj.sample(t - self.t0)
            self.q = q
            if t - self.t0 >= self.traj.duration:
                self.traj = None
        if self.gripper.target is not None:
            d = self.gripper.target - self.g
            self.g += float(np.clip(d, -self.gripper.speed * dt, self.gripper.speed * dt))

    def state(self):
        mode = "trajectory" if self.traj is not None else "hold"
        return _ArmState(self.q.copy(), np.zeros(6), self.tau.copy(), mode, None, _Grip(self.g))


class _Sim:
    def __init__(self, bench):
        self.b = bench

    def info(self):
        return {"dt": 1 / 240, "t": self.b.t}

    def pause(self):
        pass

    def step(self, n):
        for _ in range(int(n)):
            self.b.t += 1 / 240
            for a in self.b.arms.values():
                a._advance(self.b.t, 1 / 240)


class FakeBench:
    simulated = True

    def __init__(self, q_left, q_right):
        self.t = 0.0
        self.arms = {"left": _Arm(self, "left", q_left), "right": _Arm(self, "right", q_right)}
        self.sim = _Sim(self)
        self.cameras = {}
        self.state = self.refresh()

    def refresh(self):
        self.state = _State(self.t, self.arms["left"].state(), self.arms["right"].state())
        return self.state
