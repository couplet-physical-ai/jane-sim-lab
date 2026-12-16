"""Tests for lab_autonomy robot_model / collision / planner (CPU only, numpy + pxr, < 60 s).

Run from the repo root:
    PYTHONPATH=robots/vendor/openyam-bench:robots .venv/bin/python -m pytest robots/tests/test_planner.py -q
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from openyam_bench.control.kinematics import Chain
from openyam_bench.geometry import Pose

from lab_autonomy.collision import CollisionChecker, VoxelSDF, environment_from_usd
from lab_autonomy.planner import ArmPlanner
from lab_autonomy.robot_model import ArmModel

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "robots/vendor/openyam-bench/assets/openyam/urdf/openyam.urdf"
STAGE = ROOT / "robots/stages/standin_lab.usda"
LEFT_BASE = Pose((0.07974, 0.3055, 0.04001))
RIGHT_BASE = Pose((0.07974, -0.3045, 0.04001))
HOME = np.array([0.0, 0.55, 0.573, 0.2, 0.0, 0.0])
HOME_FINGER = 0.022


@pytest.fixture(scope="module")
def left():
    return ArmModel(URDF, LEFT_BASE, "left")


@pytest.fixture(scope="module")
def right():
    return ArmModel(URDF, RIGHT_BASE, "right")


@pytest.fixture(scope="module")
def chain():
    return Chain.from_urdf(URDF, "link0", "hand_tcp")


def test_fk_matches_chain(left, chain):
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, 6)
        T = left.fk(q, 0.03)["hand_tcp"]
        np.testing.assert_allclose(T, LEFT_BASE.matrix @ chain.fk_matrix(q), atol=1e-12)
    Q = rng.uniform(-np.pi, np.pi, (50, 6))
    Tb = left.link_transforms(Q)[:, left.tcp_index]
    for q, T in zip(Q, Tb):
        np.testing.assert_allclose(T, LEFT_BASE.matrix @ chain.fk_matrix(q), atol=1e-12)


def test_fingers_mirror(left):
    T0 = left.fk(np.zeros(6), 0.0)
    T1 = left.fk(np.zeros(6), 0.03)
    dl = T1["left_finger"][:3, 3] - T0["left_finger"][:3, 3]
    dr = T1["right_finger"][:3, 3] - T0["right_finger"][:3, 3]
    assert np.isclose(np.linalg.norm(dl), 0.03) and np.isclose(np.linalg.norm(dr), 0.03)
    np.testing.assert_allclose(dl, -dr, atol=1e-12)
    gap0 = np.linalg.norm(T0["left_finger"][:3, 3] - T0["right_finger"][:3, 3])
    gap1 = np.linalg.norm(T1["left_finger"][:3, 3] - T1["right_finger"][:3, 3])
    assert gap1 > gap0  # positive travel opens


def test_spheres_cover_meshes(left):
    rng = np.random.default_rng(2)
    for name in sorted(set(left.link_names[i] for i in left.sphere_link)):
        li = left.link_index[name]
        m = left.sphere_link == li
        C, R = left.sphere_centers_local[m], left.sphere_radii[m]
        for V, F in left.collision_meshes(name):
            tri = V[F]
            # random barycentric samples (not the fit's grid)
            u, v = rng.random((2, 400))
            flip = u + v > 1
            u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
            t = tri[rng.integers(len(tri), size=400)]
            P = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
            P = np.vstack([P, V])
            excess = (np.linalg.norm(P[:, None] - C[None], axis=2) - R[None]).min(axis=1)
            assert excess.max() <= 0.5e-3, (name, excess.max())


def test_gravity_torques(left):
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        tau = left.gravity_torques(q, payload_mass=0.3, payload_offset_tcp=(0.0, 0.0, 0.02))
        assert abs(tau[0]) < 1e-9  # joint1 axis is vertical
        eps = 1e-6
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            fd = (
                left.potential_energy(q + dq, payload_mass=0.3, payload_offset_tcp=(0, 0, 0.02))
                - left.potential_energy(q - dq, payload_mass=0.3, payload_offset_tcp=(0, 0, 0.02))
            ) / (2 * eps)
            assert abs(fd - tau[i]) < 1e-6, (i, fd, tau[i])
    # forearm held out horizontally: the shoulder (joint2) carries a real load
    assert np.abs(left.gravity_torques(HOME)[1]) > 0.2


def test_sdf_unit_cube():
    g = VoxelSDF((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), 0.02)
    g.add_box((0, 0, 0), (1.0, 1.0, 1.0))
    rng = np.random.default_rng(4)
    P = rng.uniform(-0.95, 0.95, (2000, 3))
    q = np.abs(P) - 0.5
    analytic = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    err = np.abs(g.distance(P) - analytic)
    assert err.max() <= 0.02, err.max()
    assert g.distance(np.array([[5.0, 0, 0]]))[0] > 100  # outside the grid = free


def _box_problem(left):
    """Start/goal on either side of a box placed at their TCP midpoint."""
    qs = np.array([0.6, 0.9, 0.9, 0.0, 0.0, 0.0])
    qg = np.array([-0.6, 0.9, 0.9, 0.0, 0.0, 0.0])
    ps, pg = left.tcp_pose(qs).position, left.tcp_pose(qg).position
    mid = 0.5 * (ps + pg)
    env = VoxelSDF(left.base_pose.position + (-0.3, -0.7, -0.15), left.base_pose.position + (0.8, 0.7, 0.8), 0.01)
    env.add_box(mid + (0.03, 0, 0), (0.12, 0.10, 0.25))
    return qs, qg, env


def test_planner_around_box(left):
    qs, qg, env = _box_problem(left)
    ck = CollisionChecker(left, env, margin=0.01)
    planner = ArmPlanner(ck)
    assert not ck.in_collision(qs) and not ck.in_collision(qg)
    assert not planner.edge_free(qs, qg), "the box must block the straight joint path"
    t0 = time.perf_counter()
    path = planner.plan(qs, qg, timeout=10.0, seed=0)
    dt = time.perf_counter() - t0
    print(f"\nplan: {dt * 1000:.0f} ms, {planner.last_status}")
    assert path is not None, planner.last_status
    np.testing.assert_allclose(path[0], qs)
    np.testing.assert_allclose(path[-1], qg)
    # independent dense validation: every waypoint and 2 mrad-spaced interpolation is free
    for a, b in zip(path[:-1], path[1:]):
        n = max(2, int(np.ceil(np.max(np.abs(b - a)) / 0.002)))
        Q = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
        assert not ck.in_collision_batch(Q).any()
    # deterministic for a seed
    path2 = planner.plan(qs, qg, timeout=10.0, seed=0)
    assert len(path2) == len(path) and all(np.allclose(a, b) for a, b in zip(path, path2))


def test_planner_budget_is_iterations_not_wall_time(left, monkeypatch, tmp_path):
    """The RRT budget is a count (timeout x ITERS_PER_S iterations, shortcut tries), so a slow / loaded CPU gets the
    same path; a smaller budget replays the same seeded search and stops earlier; the wall clock is only a safety net."""
    import json

    from lab_autonomy import planner as P

    qs, qg, env = _box_problem(left)
    planner = ArmPlanner(CollisionChecker(left, env, margin=0.01))
    log = tmp_path / "plans.jsonl"
    monkeypatch.setenv("LAB_PLAN_LOG", str(log))
    ref = planner.plan(qs, qg, timeout=10.0, seed=3)
    assert ref is not None, planner.last_status
    st = dict(planner.last_stats)
    assert st["max_iters"] == int(np.ceil(10.0 * P.ITERS_PER_S)) and 0 < st["it"] <= st["max_iters"]
    assert st["shortcut_tries"] == 100 and "wall_cap" not in st
    # a 'loaded box': every collision check 5 ms slower -> identical path (the old wall-clock budget gave fewer iterations)
    real = planner.checker.in_collision_batch

    def slow(*a, **k):
        time.sleep(0.005)
        return real(*a, **k)

    monkeypatch.setattr(planner.checker, "in_collision_batch", slow)
    slow_path = planner.plan(qs, qg, timeout=10.0, seed=3)
    assert slow_path is not None and planner.last_stats["it"] == st["it"]
    assert planner.last_stats["path_sha"] == st["path_sha"]
    assert all(np.array_equal(a, b) for a, b in zip(ref, slow_path)) and len(ref) == len(slow_path)
    monkeypatch.setattr(planner.checker, "in_collision_batch", real)
    # one iteration short of what it needed: a deterministic failure that keeps the 'no path within' wording
    assert planner.plan(qs, qg, seed=3, max_iters=st["it"] - 1) is None
    assert planner.last_status.startswith("no path within") and planner.last_stats["it"] == st["it"] - 1
    # the safety net: a wall cap that binds says so (nondeterministic)
    monkeypatch.setattr(P, "WALL_SAFETY", 0.0)
    assert planner.plan(qs, qg, timeout=10.0, seed=3) is None
    assert "WALL-TIME SAFETY CAP" in planner.last_status and planner.last_stats["wall_cap"] == "rrt"
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    assert len(rows) == 4 and rows[0]["path_sha"] == rows[1]["path_sha"] and rows[0]["in_sha"] == rows[1]["in_sha"]
    assert rows[0]["arm"] == "left" and rows[2]["ok"] is False


def test_ik_collision_free(left):
    qs, qg, env = _box_problem(left)
    planner = ArmPlanner(CollisionChecker(left, env, margin=0.01))
    target = left.tcp_pose(qg)
    q = planner.ik(target, qg + 0.2)
    assert q is not None
    dp, dr = left.tcp_pose(q).distance(target)
    assert dp < 1e-3 and dr < np.radians(1.0)
    assert not planner.checker.in_collision(q)


def test_cartesian_line(left):
    planner = ArmPlanner(CollisionChecker(left, None))
    q0 = np.array([0.0, 0.9, 0.9, 0.0, 0.3, 0.0])
    start = left.tcp_pose(q0)
    target = start.translated(0.08, -0.06, -0.05).rotated(yaw=0.3)
    path = planner.cartesian(q0, target, step=0.005)
    assert path is not None, planner.last_status
    a, b = start.position, target.position
    u = (b - a) / np.linalg.norm(b - a)
    pts = [left.tcp_pose(q).position for q in path]
    pts += [left.tcp_pose(0.5 * (p + q)).position for p, q in zip(path[:-1], path[1:])]
    for p in pts:
        d = (p - a) - np.dot(p - a, u) * u
        assert np.linalg.norm(d) < 1e-3
    assert left.tcp_pose(path[-1]).distance(target)[0] < 1e-3
    assert max(np.max(np.abs(q - p)) for p, q in zip(path[:-1], path[1:])) <= 0.1


def test_time_parameterize_limits():
    path = [np.zeros(6), np.array([1.0, -0.5, 0.3, 0.0, 0.2, 2.0]), np.array([0.2, 0.1, 0.3, 0.5, 0.2, 1.0])]
    vmax = np.array([1.0, 1.0, 1.5, 2.0, 2.0, 3.0])
    amax = np.array([3.0, 3.0, 4.0, 6.0, 6.0, 8.0])
    traj = ArmPlanner.time_parameterize(path, vmax, amax)
    dt = np.diff(traj.times)
    assert np.all(dt <= 0.01 + 1e-9)
    np.testing.assert_allclose(traj.positions[0], path[0])
    np.testing.assert_allclose(traj.positions[-1], path[-1])
    np.testing.assert_allclose(traj.velocities[[0, -1]], 0.0)
    assert np.all(np.abs(traj.velocities) <= 1.02 * vmax)
    acc = np.diff(traj.velocities, axis=0) / dt[:, None]
    assert np.all(np.abs(acc) <= 1.02 * amax)
    # limits are actually used (not trivially slow): some joint reaches >= 95 % of its vmax
    assert np.max(np.abs(traj.velocities) / vmax) > 0.95
    # passes through the interior waypoint
    assert np.min(np.linalg.norm(traj.positions - path[1], axis=1)) < 1e-9


@pytest.fixture(scope="module")
def lab_env():
    t0 = time.perf_counter()
    env = environment_from_usd(STAGE, (-0.4, -0.8, -0.95), (1.0, 0.8, 0.9), 0.01)
    print(f"\nenvironment_from_usd: {time.perf_counter() - t0:.2f} s {env.report['prims']}")
    return env


def test_environment_from_usd_stations(lab_env):
    # station tops: stage z 0.71..0.75 -> world -0.132..-0.092; centres (0.43, +-0.215)
    for y in (0.215, -0.215):
        assert lab_env.distance(np.array([[0.30, y, -0.112]]))[0] < 0
        assert lab_env.occupied(np.array([[0.30, y, -0.112]]))[0]
        above = lab_env.distance(np.array([[0.30, y, -0.03]]))[0]
        assert 0.04 < above < 0.08, above
    # free air in the workspace, the bracket bar occupied
    assert lab_env.distance(np.array([[0.4, 0.0, 0.3]]))[0] > 0.1
    assert lab_env.distance(np.array([[0.08, 0.0, 0.015]]))[0] < 0


def test_home_pose_collision_free(left, right, lab_env):
    cl = CollisionChecker(left, lab_env, margin=0.005)
    cr = CollisionChecker(right, lab_env, margin=0.005)
    ls = left.spheres_world(HOME, HOME_FINGER)[:2]
    rs = right.spheres_world(HOME, HOME_FINGER)[:2]
    assert not cl.in_collision(HOME, HOME_FINGER, other_spheres=rs), cl.terms_batch(HOME, HOME_FINGER, other_spheres=rs)
    assert not cr.in_collision(HOME, HOME_FINGER, other_spheres=ls), cr.terms_batch(HOME, HOME_FINGER, other_spheres=ls)
    assert cl.clearance(HOME, HOME_FINGER, other_spheres=rs) > 0.005


def test_attached_and_dynamic(left):
    ck = CollisionChecker(left, None, margin=0.01)
    tcp = left.tcp_pose(HOME).position
    assert not ck.in_collision(HOME)
    assert ck.in_collision(HOME, dynamic=(tcp[None] + (0.0, 0.0, 0.0), [0.02]))
    # a long rod in the gripper hits a world sphere the bare arm misses
    far = tcp + left.tcp_pose(HOME).rotation @ np.array([0.0, 0.0, 0.25])
    dyn = (far[None], [0.02])
    assert not ck.in_collision(HOME, dynamic=dyn)
    rod = (np.array([[0.0, 0.0, z] for z in np.arange(0.0, 0.26, 0.02)]), 0.015)
    assert ck.in_collision(HOME, dynamic=dyn, attached=rod)


def test_batch_speed(left, lab_env):
    ck = CollisionChecker(left, lab_env)
    Q = np.random.default_rng(5).uniform(-np.pi, np.pi, (512, 6))
    ck.in_collision_batch(Q)
    t0 = time.perf_counter()
    for _ in range(5):
        ck.in_collision_batch(Q)
    per = (time.perf_counter() - t0) / (5 * len(Q))
    print(f"\nin_collision_batch: {per * 1e6:.1f} us/config, {left.n_spheres} spheres, {len(ck._pairs)} self pairs")
    assert per < 1e-3
