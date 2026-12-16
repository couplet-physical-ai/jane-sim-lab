"""Blended time-optimal retiming tests (CPU only): caps respected, path followed, collisions re-checked.

Run from the repo root:
    PYTHONPATH=robots/vendor/openyam-bench:robots .venv/bin/python -m pytest robots/tests/test_retime.py -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openyam_bench.geometry import Pose

from lab_autonomy.capacity import CAPS, RATED_SPEED, accel_caps
from lab_autonomy.collision import CollisionChecker
from lab_autonomy.planner import ArmPlanner, blended_path, time_optimal
from lab_autonomy.robot_model import ArmModel

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "robots/vendor/openyam-bench/assets/openyam/urdf/openyam.urdf"
W = np.array([[0, 0.55, 0.573, 0.2, 0, 0], [-0.5, 2.0, 1.6, 0.2, 0, 0], [0.4, 1.2, 0.8, 0.2, 0.3, 0], [0.6, 1.0, 0.9, -0.4, 0.3, 0.5]])


def _poly_dist(q, Wp):
    best = np.inf
    for a, b in zip(Wp[:-1], Wp[1:]):
        d = b - a
        t = np.clip((q - a) @ d / (d @ d), 0, 1)
        best = min(best, float(np.linalg.norm(q - (a + t * d))))
    return best


def test_caps_are_the_rated_speeds():
    # specs/motors.md: rated speed 36 rpm (DM-J4340P, J1-J3), 120 rpm (DM-J4310, J4-J6)
    assert np.allclose(CAPS.vmax, [36 * 2 * np.pi / 60] * 3 + [120 * 2 * np.pi / 60] * 3)
    assert np.allclose(RATED_SPEED, CAPS.vmax)
    assert np.all(CAPS.amax > 0) and np.all(CAPS.vmax_slow < CAPS.vmax)


@pytest.mark.parametrize("dev,smooth", [(0.0, 0.0), (0.05, 0.0), (0.12, 0.0), (0.12, 0.15), (0.0, 0.15)])
def test_time_optimal_respects_caps_and_follows_path(dev, smooth):
    vmax, amax = CAPS.vmax, CAPS.amax
    bp = blended_path(W, dev)
    tr = time_optimal(bp, vmax, amax, smooth=smooth)
    V = tr.velocities
    A = np.gradient(V, tr.times, axis=0)
    assert np.all(np.abs(V).max(0) <= vmax * (1 + 1e-6))
    # finite differences of a piecewise-constant acceleration overshoot only at the switches (2 % slack)
    assert np.all(np.abs(A).max(0) <= amax * 1.02)
    # rest to rest, exact end points
    assert np.allclose(tr.positions[0], W[0]) and np.allclose(tr.positions[-1], W[-1], atol=1e-9)
    assert np.allclose(V[0], 0) and np.allclose(V[-1], 0)
    # within the blend deviation of the waypoint polyline everywhere
    assert max(_poly_dist(q, W) for q in tr.positions) <= dev + 1e-6
    # the sampled trajectory matches its own interpolation (continuous, no jumps)
    assert np.max(np.abs(np.diff(tr.positions, axis=0))) < 0.06


def test_blending_removes_the_stops_and_is_faster():
    old = ArmPlanner.time_parameterize(W, CAPS.vmax, CAPS.amax)
    sharp = time_optimal(blended_path(W, 0.0), CAPS.vmax, CAPS.amax)
    blend = time_optimal(blended_path(W, 0.12), CAPS.vmax, CAPS.amax)
    assert blend.duration < sharp.duration < old.duration
    # no full stop at the interior waypoints when blended: the speed never drops to ~0 mid-path
    sp = np.linalg.norm(blend.velocities, axis=1)
    inner = sp[(blend.times > 0.2) & (blend.times < blend.duration - 0.2)]
    assert inner.min() > 0.05
    # a sharp corner stops there
    k = np.argmin([np.linalg.norm(q - W[1]) for q in sharp.positions])
    assert np.linalg.norm(sharp.velocities[k]) < 0.05


def test_retime_rechecks_arcs_against_obstacles():
    arm = ArmModel(URDF, Pose((0.07974, 0.3055, 0.04001)), "left")
    path = np.array([[0, 1.0, 1.0, 0, 0, 0], [0, 1.8, 1.0, 0, 0, 0], [1.2, 1.8, 1.0, 0, 0, 0]])  # lift, then swing
    ck = CollisionChecker(arm, None, margin=0.008)
    pl = ArmPlanner(ck)
    free = pl.retime(path, CAPS.vmax, CAPS.amax, max_dev=0.12, finger_q=0.04)
    assert pl.last_retime["blended"] == 1 and pl.last_retime["stops"] == 0
    # an obstacle point that the arm's spheres sweep on the corner's arc but >= 15 mm off the straight path's sweep
    bp = blended_path(path, 0.12)
    s0, s1 = bp.arc_span(bp.corner_piece[1])
    Q_arc = bp.eval(np.linspace(s0, s1, 15))[0]
    Q_line = np.vstack([np.linspace(a, b, 150) for a, b in zip(path[:-1], path[1:])])
    dirs = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    C = arm.spheres_world_batch(Q_arc, 0.04)
    cand = (C[:, :, None, :] + 0.9 * arm.sphere_radii[None, :, None, None] * dirs[None, None]).reshape(-1, 3)
    d_line = np.full(len(cand), np.inf)
    for Ql in np.array_split(Q_line, 10):
        Cl = arm.spheres_world_batch(Ql, 0.04).reshape(-1, 3)
        rl = np.tile(arm.sphere_radii, len(Ql))
        d_line = np.minimum(d_line, np.min(np.linalg.norm(Cl[:, None] - cand[None], axis=-1) - rl[:, None], axis=0))
    k = int(np.argmax(d_line))
    assert d_line[k] > 0.015, d_line[k]
    obstacle = {"finger_q": 0.04, "dynamic": (cand[k][None], np.array([0.001]))}
    assert not ck.in_collision_batch(Q_line, **obstacle).any()  # the straight (planned) path is free
    pl2 = ArmPlanner(ck)
    tr = pl2.retime(path, CAPS.vmax, CAPS.amax, max_dev=0.12, **obstacle)
    assert pl2.last_retime["shrunk"] == 1
    assert not ck.in_collision_batch(tr.positions, **obstacle).any()
    assert tr.duration >= free.duration - 1e-9


def test_accel_caps_follow_the_configuration():
    arm = ArmModel(URDF, Pose((0.07974, 0.3055, 0.04001)), "left")
    folded, stretched = np.array([0.0, 0.3, 1.0, 0.3, 0.0, 0.0]), np.array([0.95, 2.41, 2.30, -1.35, 0.82, 1.42])
    a = accel_caps(arm, np.array([folded, stretched]))
    assert a[1, 0] < 0.3 * a[0, 0]  # J1 with the arm stretched out sees ~7x the inertia
    assert np.all(a > 0) and np.all(a[:, 3:] > a[:, :3].max())  # the light wrist accelerates faster
    # a callable cap is honoured along the path (configuration-dependent TOPP)
    path = np.array([folded, stretched])
    fn = lambda Q: np.minimum(CAPS.amax[None], accel_caps(arm, Q))  # noqa: E731
    tr = time_optimal(blended_path(path, 0.0), CAPS.vmax, fn)
    A = np.gradient(tr.velocities, tr.times, axis=0)
    assert np.all(np.abs(A) <= fn(tr.positions) * 1.05 + 1e-6)
    assert tr.duration > time_optimal(blended_path(path, 0.0), CAPS.vmax, CAPS.amax).duration
