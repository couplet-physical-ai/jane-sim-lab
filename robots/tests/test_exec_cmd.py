"""Commanded targets in the executor's frames and in trace.json's exec rows (jane-hegemon L12 lane blow-up check):
additive fields, present only when the server's state carries them; old frames and rows unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROBOTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROBOTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROBOTS.parent))

from fakebench import FakeBench, _ArmState, _Grip, _State  # noqa: E402
from lab_autonomy.executor import Executor, commanded  # noqa: E402

HOME = np.array([0.0, 0.5, 0.6, 0.2, 0.0, 0.0])
OLD_KEYS = {"t", "left_q", "right_q", "left_tau", "right_tau", "left_g", "right_g"}


class _GripT(_Grip):
    target: float = 0.0


class TargetBench(FakeBench):
    """FakeBench whose state carries the server's commanded targets like openyam-bench's ArmState (q_target) and
    GripperState (target)."""

    def refresh(self):
        def arm(side):
            a = self.arms[side]
            s = a.state()
            s.q_target = s.q + 0.01   # a target that differs from the measured q
            g = _GripT(a.g)
            g.target = 0.012
            s.gripper = g
            return s
        self.state = _State(self.t, arm("left"), arm("right"))
        return self.state


def test_frame_records_commanded_targets():
    b = TargetBench(HOME, HOME)
    ex = Executor(b)
    ex.frame()
    f = ex.trace[-1]
    assert OLD_KEYS <= set(f)
    for s in ("left", "right"):
        assert np.allclose(f[f"{s}_q_cmd"], np.asarray(f[f"{s}_q"]) + 0.01)
        assert f[f"{s}_g_cmd"] == pytest.approx(0.012)


def test_old_state_adds_nothing():
    b = FakeBench(HOME, HOME)   # no q_target / gripper target: an older server
    ex = Executor(b)
    ex.frame()
    assert set(ex.trace[-1]) == OLD_KEYS
    assert commanded(_State(0.0, _ArmState(HOME.copy()), _ArmState(HOME.copy()))) == {}


def test_exec_row_additive():
    ep = pytest.importorskip("learning.eval.episode")
    pk = np.full(6, 40.0)
    old = {"t": 1.0, "left_q": HOME.tolist(), "right_q": HOME.tolist(), "left_tau": [0.0, 50.0, 0, 0, 0, 0],
           "right_tau": [0.0] * 6, "left_g": 0.03, "right_g": 0.03}
    r_old = ep.exec_row(old, pk)
    assert set(r_old) == {"t", "left_q", "right_q", "left_tau", "right_tau", "left_g", "right_g", "over_peak"}
    assert r_old["over_peak"] == {"left": [2], "right": []}
    new = dict(old, left_q_cmd=(HOME + 0.123456).tolist(), right_q_cmd=HOME.tolist(), left_g_cmd=0.0121, right_g_cmd=0.03)
    r_new = ep.exec_row(new, pk)
    assert {k: v for k, v in r_new.items() if not k.endswith("_cmd")} == r_old
    assert r_new["left_q_cmd"] == np.round(HOME + 0.123456, 4).tolist()
    assert r_new["left_g_cmd"] == 0.0121
