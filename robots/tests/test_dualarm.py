"""Dual-arm execution tests (CPU only, no sim): the synchronized arm-arm check, start delays, swept-volume
re-planning, Executor.follow_many and Transfer.parallel against a fake bench.

Run from the repo root:
    PYTHONPATH=robots/vendor/openyam-bench:robots:robots/tests .venv/bin/python -m pytest robots/tests/test_dualarm.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from openyam_bench.control.trajectory import Trajectory
from openyam_bench.geometry import Pose

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakebench import FakeBench  # noqa: E402

from lab_autonomy import dualarm as D  # noqa: E402
from lab_autonomy.capacity import CAPS  # noqa: E402
from lab_autonomy.collision import CollisionChecker  # noqa: E402
from lab_autonomy.executor import Executor  # noqa: E402
from lab_autonomy.planner import ArmPlanner  # noqa: E402
from lab_autonomy.robot_model import ArmModel  # noqa: E402
from lab_autonomy.transfer import Grip, JointGoal, JointPath, Scene, Transfer, smooth_path_time  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "robots/vendor/openyam-bench/assets/openyam/urdf/openyam.urdf"
BASES = {"left": Pose((0.07974, 0.3055, 0.04001)), "right": Pose((0.07974, -0.3045, 0.04001))}
HOME = np.array([0.0, 0.55, 0.573, 0.2, 0.0, 0.0])
MID_L = np.array([-0.5, 2.0, 1.6, 0.2, 0.0, 0.0])  # left TCP at y ~ +0.01 (the middle of the cell)
MID_R = np.array([0.5, 2.0, 1.6, 0.2, 0.0, 0.0])  # right TCP at y ~ -0.01
OUT_L = np.array([0.4, 1.2, 0.8, 0.2, 0.0, 0.0])  # left, back out on its own side


@pytest.fixture(scope="module")
def models():
    return {s: ArmModel(URDF, BASES[s], s) for s in ("left", "right")}


@pytest.fixture(scope="module")
def lever(models):
    return ArmPlanner(CollisionChecker(models["left"], None)).__dict__["_lever"]


def _traj(path, slow=False):
    return smooth_path_time(path, CAPS.vmax_slow if slow else CAPS.vmax, CAPS.amax_slow if slow else CAPS.amax)


def test_sample_traj_matches_trajectory_sample():
    tr = _traj([HOME, MID_L, OUT_L])
    ts = np.linspace(-0.2, tr.duration + 0.2, 57)
    Q = D.sample_traj(tr, ts)
    for t, q in zip(ts, Q):
        assert np.allclose(q, tr.sample(t)[0], atol=1e-9)


def test_sync_check_detects_crossing_and_delay_resolves(models, lever):
    # left sweeps through the middle and back out; right goes to the middle: together they collide there
    tl, tr = _traj([HOME, MID_L, OUT_L]), _traj([HOME, MID_R])
    h = D.grid_step([tl, tr], lever, res=0.003)
    A = D.ArmTimeline.build(models["left"], tl, h, finger_q=0.03)
    B = D.ArmTimeline.build(models["right"], tr, h, finger_q=0.03)
    d = D.sync_clearance(A, B)
    assert d.min() < 0.0, d.min()  # spheres overlap at the same time
    # static check of each final pose against the other's final pose is clear: only the timing is wrong
    assert D.sync_clearance(D.ArmTimeline.from_q(models["left"], OUT_L[None], h, finger_q=0.03),
                            D.ArmTimeline.from_q(models["right"], MID_R[None], h, finger_q=0.03)).min() > 0.008
    dl, c = D.find_delay(A, B, 0.008)
    assert dl is not None and 0 < dl <= tl.duration and c >= 0.008
    # the delayed timeline really is clear (re-sampled independently from the delayed trajectory)
    tr_d = D.delayed(tr, dl)
    h2 = D.grid_step([tl, tr_d], lever, res=0.002)
    d2 = D.sync_clearance(D.ArmTimeline.build(models["left"], tl, h2, finger_q=0.03), D.ArmTimeline.build(models["right"], tr_d, h2, finger_q=0.03))
    assert d2.min() >= 0.008 - 0.004  # sampling at 2 mm vs 3 mm


def test_sync_check_sampling_is_fine_enough(models, lever):
    tl = _traj([HOME, MID_L])
    h = D.grid_step([tl], lever, res=0.003)
    A = D.ArmTimeline.build(models["left"], tl, h, finger_q=0.03)
    step = np.linalg.norm(np.diff(A.centers, axis=0), axis=-1).max()
    assert step <= 0.003 + 1e-6


def test_attached_object_counts(models, lever):
    # a carried 3 cm sphere 12 cm below the TCP of the left arm reaches the right arm earlier than the bare hand
    tl = _traj([HOME, MID_L])
    h = D.grid_step([tl], lever)
    A0 = D.ArmTimeline.build(models["left"], tl, h, finger_q=0.03)
    A1 = D.ArmTimeline.build(models["left"], tl, h, finger_q=0.03, attached=(np.array([[0.0, 0.0, 0.12]]), np.array([0.03])))
    B = D.ArmTimeline.from_q(models["right"], MID_R[None], h, finger_q=0.03)
    assert A1.centers.shape[1] == A0.centers.shape[1] + 1
    assert D.sync_clearance(A1, B).min() <= D.sync_clearance(A0, B).min()


def test_swept_sdf_covers_spheres(models, lever):
    tl = _traj([HOME, MID_L])
    C, r = D.swept_spheres(models["left"], tl, D.grid_step([tl], lever, res=0.01), finger_q=0.03)
    sdf = D.swept_sdf(C, r)
    k = np.random.default_rng(0).choice(len(C), 200, replace=False)
    assert np.all(sdf.distance(C[k]) < 0.0)  # every sphere centre is inside the swept volume
    env = D.UnionSDF(None, sdf)
    assert np.allclose(env.distance(C[k]), sdf.distance(C[k]))


# ------------------------------------------------------------------ execution against the fake bench
def _transfer(bench, models):
    tr = Transfer.__new__(Transfer)
    tr.bench, tr.models, tr.events, tr.scene, tr.r, tr.mass = bench, models, [], Scene(), 0.014, 0.026
    tr.cfg = {"densetone": {"prop": "none"}}
    tr.checkers = {s: CollisionChecker(models[s], None, margin=0.008) for s in models}
    tr.planners = {s: ArmPlanner(tr.checkers[s]) for s in models}
    tr.ex = Executor(bench)
    return tr


def test_follow_many_starts_both_arms_together(models):
    b = FakeBench(HOME, HOME)
    ex = Executor(b)
    tl, tr = _traj([HOME, OUT_L]), _traj([HOME, HOME + np.array([0.3, 0.2, 0, 0, 0, 0])])
    r = ex.follow_many({"left": tl, "right": tr})
    assert r.ok, r.reason
    (t_l, _), (t_r, _) = b.arms["left"].follows[0], b.arms["right"].follows[0]
    assert t_l == t_r  # both commanded at the same sim time
    assert r.t_end - r.t_start <= max(tl.duration, tr.duration) + 0.1
    assert np.allclose(b.arms["left"].q, OUT_L, atol=1e-6)
    assert set(r.info["arms"]) == {"left", "right"} and all(a["ok"] for a in r.info["arms"].values())


def test_follow_many_trip_on_one_arm_stops_both(models):
    b = FakeBench(HOME, HOME)
    ex = Executor(b)
    b.arms["right"].tau = np.array([0, 50.0, 0, 0, 0, 0])  # above J2's 40 N*m peak -> capacity trip after 3 frames
    ex.monitors["right"].theta = np.zeros(6)
    r = ex.follow_many({"left": _traj([HOME, OUT_L]), "right": _traj([HOME, MID_R])})
    assert not r.ok and "right" in r.reason
    assert b.arms["left"].traj is None and b.arms["right"].traj is None  # both stopped
    assert r.info["arms"]["left"]["ok"] is False


def test_follow_many_gripper_with_motion(models):
    b = FakeBench(HOME, HOME)
    ex = Executor(b)
    r = ex.follow_many({"left": _traj([HOME, OUT_L])}, grippers={"right": {"position": 0.01}})
    assert r.ok and abs(b.arms["right"].g - 0.01) < 1e-3
    assert r.info["arms"]["right"]["gripper"]


def test_parallel_overlaps_when_clear(models):
    b = FakeBench(HOME, HOME)
    tr = _transfer(b, models)
    qr = HOME + np.array([0.4, 0.3, 0.2, 0, 0, 0])
    r = tr.parallel(left=JointGoal(OUT_L), right=qr, label="test")
    assert r.ok, r.reason
    assert r.info["mode"] == "parallel"
    shorter = min(a["motion_s"] for a in r.info["arms"].values())
    assert shorter > 0.3 and r.info["overlap_s"] >= shorter - 0.05  # the shorter motion runs entirely inside the longer
    assert np.allclose(b.arms["left"].q, OUT_L, atol=1e-6) and np.allclose(b.arms["right"].q, qr, atol=1e-6)
    assert r.info["min_arm_clearance"] >= 0.008
    assert r.info["wall_s"] < r.info["sequential_s"]
    assert any(e["event"] == "parallel" for e in tr.events)


def test_parallel_delays_on_conflict(models):
    b = FakeBench(HOME, HOME)
    tr = _transfer(b, models)
    r = tr.parallel(left=JointPath([MID_L, OUT_L], slow=False), right=JointGoal(MID_R), label="cross")
    assert r.ok, r.reason
    assert r.info["mode"] in ("delayed", "replanned"), r.info["mode"]
    assert r.info["min_arm_clearance"] >= 0.008
    assert r.info["measured_arm_clearance"] >= 0.008 - 0.004


def test_parallel_conflicting_goals_fail_honestly(models):
    # both arms want the same spot: no delay or re-plan helps; the sequential fallback's second plan fails
    b = FakeBench(HOME, HOME)
    tr = _transfer(b, models)
    r = tr.parallel(left=JointGoal(MID_L), right=JointGoal(MID_R), label="same spot")
    assert not r.ok
    assert r.info["mode"] == "sequential"
    assert np.allclose(b.arms["left"].q, MID_L, atol=1e-6) or np.allclose(b.arms["right"].q, MID_R, atol=1e-6)


def test_parallel_gripper_and_idle(models):
    b = FakeBench(HOME, HOME)
    tr = _transfer(b, models)
    r = tr.parallel(left=Grip(0.012), right=None)
    assert r.ok and abs(b.arms["left"].g - 0.012) < 1e-3
    r = tr.parallel(left=Grip(0.02), right=JointGoal(HOME + np.array([0.3, 0.2, 0, 0, 0, 0])))
    assert r.ok and r.info["overlap_s"] > 0.1
