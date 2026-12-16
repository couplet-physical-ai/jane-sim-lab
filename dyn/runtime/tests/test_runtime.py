"""Runtime v0 tests (runtime.md section 3). Run: timeout 900 nice -n 15 venv/bin/python -m pytest -q tests/"""
from __future__ import annotations

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[2]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from jldyn import abi, compiled                           # noqa: E402
from jldyn.host import Host, RunConfig                     # noqa: E402
from jldyn.tasks.catch_cup import CupCatchTask             # noqa: E402
from jldyn.tracker import PROFILES, Tracker                # noqa: E402
from reflexes.aim import AimReflex, FaultyReflex, HoldReflex  # noqa: E402

HAVE_SO = compiled.SO.exists()
RC = dict(physics_hz=4800.0, tick_hz=480.0, tracker=PROFILES["nominal"], log_cmds=True)


@pytest.fixture(scope="module")
def q_ready():
    t = CupCatchTask()
    t.reset(0, 1 / 4800)
    return t.q_ready.tolist()


def run(rf, seed=3, **kw):
    return Host(CupCatchTask(), rf, RunConfig(**{**RC, **kw})).run(seed)


def cmds(r):
    return np.array([c for *_, c, _ in r["cmd_log"]]), np.array([h for *_, h in r["cmd_log"]])


# ---------------------------------------------------------------- acceptance: the demo's batch, bit for bit
def test_cupcatch_reproduces_demo_batch_seeds_0_3():
    import run_catch
    ref = json.load(open(os.path.join(DYN_ROOT, "demo/results/catch_batch_v2.json")))["attempts"]
    h = run_catch.make("demo")
    for s in range(4):
        r = h.run(s)
        assert r["success"] == ref[s]["success"] and r["first_inside_t"] == ref[s]["first_inside_t"]
        assert r["tau_peak"] == ref[s]["tau_peak"]


# ---------------------------------------------------------------- determinism
@pytest.mark.parametrize("via", ["py"] + (["pyo3", "c"] if HAVE_SO else []))
def test_determinism_same_seed_same_commands(q_ready, via):
    mk = (lambda: AimReflex(dict(q_hold=q_ready))) if via == "py" else (lambda: compiled.load("aim", dict(q_hold=q_ready), via))
    a, b = cmds(run(mk(), 5))[0], cmds(run(mk(), 5))[0]
    assert np.array_equal(a, b)
    c = cmds(run(mk(), 6))[0]
    assert not np.array_equal(a[:len(c)], c[:len(a)])   # another seed, another stream


def test_replay_two_fresh_instances(q_ready):
    """The dynamics decision replay: a logged observation stream fed to two fresh instances gives identical commands."""
    r = run(AimReflex(dict(q_hold=q_ready)), 4, log_obs=True)
    outs = []
    for _ in range(2):
        rf = AimReflex(dict(q_hold=q_ready))
        rf.reset(4)
        c = abi.new_cmd()
        outs.append(np.array([(rf.tick(o, c), c.copy())[1] for o in r["obs_log"]]))
    assert np.array_equal(outs[0], outs[1])
    assert np.array_equal(outs[0], cmds(r)[0])


@pytest.mark.skipif(not HAVE_SO, reason="build.sh not run")
def test_python_and_compiled_paths_agree_bit_for_bit(q_ready):
    cfg = dict(q_hold=q_ready)
    p = cmds(run(AimReflex(cfg)))[0]
    assert np.array_equal(p, cmds(run(compiled.load("aim", cfg, "pyo3")))[0])
    assert np.array_equal(p, cmds(run(compiled.load("aim", cfg, "c")))[0])


# ---------------------------------------------------------------- missed tick holds the last command
def test_missed_tick_holds_last_command(q_ready):
    r = run(AimReflex(dict(q_hold=q_ready)), 3, drop_p=0.3)
    log = r["cmd_log"]
    assert r["ticks"]["missed"] > 50
    for (k0, _, ok0, c0, h0), (k1, _, ok1, c1, h1) in zip(log, log[1:]):
        if ok1:
            assert np.array_equal(h1, c1)
        else:
            assert np.array_equal(h1, h0)        # the full command (q, dq, tau_ff) in force is unchanged


def test_hold_status_error_raise_nan_all_hold(q_ready):
    plan = {10: "raise", 11: "nan", 12: "err"}
    r = run(FaultyReflex(AimReflex(dict(q_hold=q_ready)), plan), 3, log_obs=True)
    log = r["cmd_log"]
    assert [log[k][2] for k in (9, 10, 11, 12, 13)] == [True, False, False, False, True]
    for k in (10, 11, 12):
        assert np.array_equal(log[k][4], log[9][4])
    assert [r["obs_log"][k][abi.O_LAST_APPLIED] for k in (10, 11, 12, 13, 14)] == [1.0, 0.0, 0.0, 0.0, 1.0]
    assert r["ticks"]["errors"] == 3


@pytest.mark.parametrize("via", ["py"] + (["c"] if HAVE_SO else []))
def test_hold_reflex_keeps_start_command(via):
    rf = HoldReflex({}) if via == "py" else compiled.load("hold", {}, "c")
    t = CupCatchTask()
    r = Host(t, rf, RunConfig(**RC)).run(2)
    start = t.start_command()
    assert all(np.array_equal(h, start) for *_, h in r["cmd_log"])
    assert r["ticks"]["holds"] == r["ticks"]["ticks"]


def test_action_latency_axis_runs(q_ready):
    """A command computed at t applies from t + L (queued per physics step); the episode runs to the same length."""
    a = run(AimReflex(dict(q_hold=q_ready)), 3)
    b = run(AimReflex(dict(q_hold=q_ready)), 3, action_latency_s=1 / 480)
    assert a["ticks"]["ticks"] == b["ticks"]["ticks"]


# ---------------------------------------------------------------- state survives across ticks, reset clears it
def test_state_across_ticks_and_reset(q_ready):
    rf = AimReflex(dict(q_hold=q_ready))
    r = run(rf, 3)
    c = cmds(r)[0]
    turned = np.nonzero(np.abs(c[:, 0] - q_ready[0]) > 1e-9)[0]
    assert len(turned) and turned[0] > 0          # the yaw moves only once >= 8 samples have built up across ticks
    assert rf.ticks == r["ticks"]["ticks"]
    again = cmds(run(rf, 3))[0]                    # same instance, reset by the host: no state leaks across episodes
    assert np.array_equal(c, again)


# ---------------------------------------------------------------- budget measured
@pytest.mark.skipif(not HAVE_SO, reason="build.sh not run")
def test_budget_measured_compiled_p99_under_budget(q_ready):
    r = run(compiled.load("aim", dict(q_hold=q_ready), "pyo3"), 3)
    T = r["ticks"]
    assert T["ticks"] > 1000 and T["p50_us"] > 0
    assert T["p99_us"] < T["budget_us"]


def test_deadline_mode_misses_slow_ticks(q_ready):
    class Slow(AimReflex):
        def tick(self, obs, cmd):
            import time
            st = super().tick(obs, cmd)
            if int(obs[abi.O_TICK]) % 50 == 7:
                time.sleep(0.003)
            return st
    r = run(Slow(dict(q_hold=q_ready)), 3, mode="deadline")
    assert r["ticks"]["missed"] >= r["ticks"]["ticks"] // 50 - 1


# ---------------------------------------------------------------- tracker model
def test_tracker_matches_demo_sensor():
    sys.path.insert(0, str(HERE / "jldyn" / "demo_a6c8c0e"))
    from stack import Sensor, SensorSpec
    a = Sensor(SensorSpec(), np.random.default_rng(7))
    b = Tracker(PROFILES["demo"], np.random.default_rng(7))
    obs = abi.new_obs()
    got = []
    for step in range(4000):
        t = step * 0.00025
        p = np.array([t, 2 * t, 1.0])
        a.capture(t, p)
        b.capture(t, p)
        if step % 8 == 0:
            b.deliver(t, obs)
            got += [(s[0], tuple(s[2:5])) for s in abi.samples(obs)]
    ref = [(tc, tuple(p)) for tc, p in a.read(1.0)]
    assert got == ref[:len(got)] and len(got) >= len(ref) - 3


def test_tracker_nominal_rate_latency_noise():
    tr = Tracker(PROFILES["nominal"], np.random.default_rng(1))
    obs = abi.new_obs()
    lat, err = [], []
    for step in range(48000):                    # 10 s at 4.8 kHz, delivered at 480 Hz
        t = step / 4800
        tr.capture(t, np.zeros(3))
        if step % 10 == 0:
            tr.deliver(t, obs)
            for s in abi.samples(obs):
                lat.append(t - s[0])
                err.append(s[2:5].copy())   # samples() is a view of the reused buffer
    err = np.array(err)
    assert 1900 < len(lat) < 2000                # 200 Hz, 1 % dropout
    assert 0.020 - 1e-9 <= min(lat) and max(lat) < 0.020 + 1 / 480 + 1e-9
    inl = np.abs(err).max(1) < 0.012
    assert abs(err[inl].std() - 0.002) < 0.0002
    assert 0 < (~inl).sum() < 15                  # 0.2 % outliers


# ---------------------------------------------------------------- tick replay (the proposed lab check)
@pytest.mark.skipif(not HAVE_SO, reason="build.sh not run")
def test_tick_replay_check(q_ready, tmp_path):
    from jldyn import replay
    cfg = dict(q_hold=q_ready)
    r = run(compiled.load("aim", cfg, "pyo3"), 4, log_obs=True)
    p = tmp_path / "log.npz"
    replay.save(p, r, cfg, "aim", 4)
    z = np.load(p)
    for via in ("pyo3", "c"):
        out = replay.replay(lambda: compiled.load("aim", cfg, via), z["obs"], 4, z["cmd"], z["status"])
        assert out["ok"] and out["deterministic"] and out["as_logged"], out
    bad = replay.replay(lambda: AimReflex(dict(q_hold=[0.1] + q_ready[1:])), z["obs"], 4, z["cmd"], z["status"], 1e9)
    assert bad["as_logged"] is False and not bad["ok"]
