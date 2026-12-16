"""lab_autonomy/dyn_reflex.py (the per-tick reflex hook stub, P-3) against a fake backend, no Isaac: the gate, a
compiled reflex loaded in-process, held commands on a missed tick, apply_mit's targets and feed-forward, the
tracker's draw order (pinned to dyn/runtime/jldyn/tracker.py), the timing record.

    bash dyn/runtime/build.sh   # builds dyn/runtime/lib/jldyn_rs.abi3.so (Rust); or point JLDYN_SO at a build
    python -m pytest -q robots/tests/test_dyn_reflex.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for p in (ROOT / "vendor" / "openyam-bench",):
    if (p / "openyam_bench").exists():
        sys.path.insert(0, str(p))
        break
from lab_autonomy import dyn_reflex as D   # noqa: E402

# the dynamics lab (dyn/) ships in this repository; DYN_ROOT / JLDYN_SO override its location / the built reflex
DYN_ROOT = Path(os.environ.get("DYN_ROOT", ROOT.parent / "dyn"))
SO = os.environ.get("JLDYN_SO", str(DYN_ROOT / "runtime" / "lib" / "jldyn_rs.abi3.so"))
pytestmark = pytest.mark.skipif(not Path(SO).exists(), reason="no compiled reflex object")


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def numpy(self):
        return self.a


class View:
    def __init__(self, n):
        self.q, self.dq = np.zeros(n), np.zeros(n)
        self.set = {}

    def get_dof_positions(self):
        return _T(self.q)

    def get_dof_velocities(self):
        return _T(self.dq)

    def get_dof_gravity_compensation_forces(self):
        return _T(np.zeros(6 + len(self.q)))

    def set_dof_position_targets(self, x):
        self.set["pt"] = x.copy()

    def set_dof_velocity_targets(self, x):
        self.set["vt"] = x.copy()

    def set_dof_efforts(self, x):
        self.set["eff"] = x.copy()


def fake_be(spec):
    arm = NS(view=View(8), arm_idx=list(range(6)), grip_idx=[6, 7], grip_sign=[1, -1], num_dofs=8, effort_mode=False)
    ball = {"p": np.array([2.0, 0.0, 1.0])}
    be = NS(stage=NS(GetRootLayer=lambda: NS(customLayerData={D.KEY: json.dumps(spec)})), _arms={"right": arm},
            gravity="off", description=NS(arms={"right": NS(gripper=NS(force_per_torque=1.0, error_threshold=0.01))}),
            _props={"ball": "ball"}, _prop_state=lambda p: NS(pose=NS(position=ball["p"].copy())), _ball=ball)
    return be


SPEC = dict(so=SO, kind="aim", rate_hz=480, side="right", ball="ball", config={"q_hold": [0, 0.9, 1.0, -0.3, 0, 0]},
            tracker=dict(rate_hz=200, latency_s=0.02, sigma_m=0.002, dropout=0.01, outlier=0.002, outlier_r_m=0.05))


def drive(be, hook, steps=960, h=1 / 480):
    hook.reset(3)
    for k in range(steps):
        t = k * h
        be._ball["p"] = np.array([2.0 - 4.0 * t, 0.3 * t, 1.0 + 2.0 * t - 4.9 * t * t])
        hook.tick(t, h)
        D.apply_mit(be, hook)
        hook.after_step(t + h)


def test_gate_off_without_spec():
    be = fake_be(SPEC)
    be.stage = NS(GetRootLayer=lambda: NS(customLayerData={}))
    assert D.gate(be) is None


def test_hook_runs_compiled_reflex_and_applies_mit():
    be = fake_be(SPEC)
    hook = D.gate(be)
    assert hook.steps_between_calls(2, 1 / 240) == 1
    drive(be, hook)
    info = hook.info()
    assert info["ticks"] == 960 and info["missed"] == 0 and info["p99_us"] < info["budget_us"]
    pt = be._arms["right"].view.set["pt"].reshape(-1)
    assert abs(pt[1] - 0.9) < 1e-6 and abs(pt[0]) > 1e-3       # the reflex turned the base toward the ball


def test_missed_ticks_hold_the_last_command():
    be = fake_be({**SPEC, "drop_p": 0.5})
    hook = D.gate(be)
    hook.reset(1)
    seen = []
    for k in range(200):
        t = k / 480
        be._ball["p"] = np.array([2.0 - 4.0 * t, 0.3 * t, 1.0])
        before = None if hook.held is None else hook.held.copy()
        hook.tick(t, 1 / 480)
        hook.after_step(t + 1 / 480)
        if hook.last_applied == 0.0 and before is not None:
            seen.append(np.array_equal(before, hook.held))
    assert hook.missed > 50 and seen and all(seen)


def test_240_on_480_calls_every_second_step():
    hook = D.gate(fake_be({**SPEC, "rate_hz": 240}))
    assert hook.steps_between_calls(2, 1 / 240) == 2
    with pytest.raises(RuntimeError):
        D.gate(fake_be({**SPEC, "rate_hz": 300})).steps_between_calls(2, 1 / 240)


def test_tracker_draw_order_matches_runtime():
    sys.path.insert(0, str(DYN_ROOT / "runtime"))
    from jldyn.tracker import Tracker, TrackerSpec
    from jldyn import abi
    p = SPEC["tracker"]
    a = D._Tracker(p, np.random.default_rng(5))
    b = Tracker(TrackerSpec(**p), np.random.default_rng(5))
    oa, ob = np.zeros(D.OBS_LEN), abi.new_obs()
    for k in range(4800):
        t = k / 4800
        x = np.array([t, 0.0, 1.0])
        if a.due(t):
            a.capture(t, x)
        b.capture(t, x)
        if k % 10 == 0:
            a.deliver(t, oa)
            b.deliver(t, ob)
            assert oa[D.O_NSAMP] == ob[D.O_NSAMP] and np.array_equal(oa[D.O_SAMPLES:], ob[D.O_SAMPLES:])


def test_action_latency_applies_each_command_ceil_l_steps_later_and_frame_origin():
    """jh-l13-dyn-xeng: a command computed at the tick of step s is in force from step s + ceil(L f) (the dyn runtime
    host's rule); the tracker reports world minus frame_origin."""
    be0, be1 = fake_be(SPEC), fake_be({**SPEC, "action_latency_s": 0.0105, "frame_origin": [0.5, -0.2, 0.1]})
    h0, h1 = D.gate(be0), D.gate(be1)
    h0.reset(3)
    h1.reset(3)
    made, live = [], []
    for k in range(400):
        t = k / 480
        for be, hk in ((be0, h0), (be1, h1)):
            be._ball["p"] = np.array([2.0 - 4.0 * t, 0.3 * t, 1.0])
            hk.tick(t, 1 / 480)
        made.append(h1.cmd.copy())
        c = h1.command()
        live.append(None if c is None else np.r_[c[0], c[1], c[2], c[3], c[4]])
        for be, hk in ((be0, h0), (be1, h1)):
            hk.after_step(t + 1 / 480)
    assert h1.lat_steps == 6 and h1.info()["latency_steps"] == 6
    assert all(x is None for x in live[:6])
    for k in range(6, 400):
        assert np.array_equal(live[k], made[k - 6])
    # the tracker sees the ball shifted by the origin, so the aim reflex turns to a different bearing
    assert not np.array_equal(h0.cmd, h1.cmd)


def test_arm_states_recorded_every_tick_and_change_no_command():
    """arm_states (default on): every tick's dof positions and link poses are kept; the commands are the same as with
    the record off (reading only)."""
    cmds = {}
    for on in (True, False):
        be = fake_be({**SPEC, "arm_states": on})
        v = be._arms["right"].view
        v.dof_names = [f"j{i}" for i in range(8)]
        v.get_link_transforms = lambda v=v: _T(np.tile(np.r_[v.q[:3], 0, 0, 0, 1.0], (9, 1)))
        hook = D.gate(be)
        seen = []
        hook.reset(3)
        for k in range(480):
            t = k / 480
            be._ball["p"] = np.array([2.0 - 4.0 * t, 0.3 * t, 1.0 + 2.0 * t - 4.9 * t * t])
            v.q = v.q + 0.001 * (k % 7)
            hook.tick(t, 1 / 480)
            D.apply_mit(be, hook)
            hook.after_step(t + 1 / 480)
            seen.append(be._arms["right"].view.set["pt"].copy() if "pt" in v.set else None)
        cmds[on] = seen
        st = hook.states()
        if on:
            assert st["q"].shape == (480, 8) and st["t"].shape == (480,) and st["link_X"].shape == (480, 9, 7)
            assert np.allclose(st["q"][-1], v.q) and st["dof_names"][0] == "j0" and hook.info()["arm_states"] == 480
            hook.reset(4)
            assert len(hook.states()["t"]) == 0
        else:
            assert len(st["t"]) == 0 and hook.info()["arm_states"] is None
    assert all((a is None and b is None) or np.array_equal(a, b) for a, b in zip(cmds[True], cmds[False]))
