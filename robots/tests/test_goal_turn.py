"""planner.nearest_turn_goal (the expert's nearest-turn goal rule) and its call sites (CPU only, stubs).

    PYTHONPATH=robots/vendor/openyam-bench:robots .venv/bin/python -m pytest robots/tests/test_goal_turn.py -q

The rule: a fixed joint goal more than GOAL_TURN_THRESHOLD from the start on some joint is planned to the 2 pi-equivalent
angle nearest the start (any number of turns, either sign, per joint); otherwise the goal is returned bit for bit.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from lab_autonomy import balance as B
from lab_autonomy import planner as P
from lab_autonomy import transfer as T

TWO_PI = 2 * np.pi


def _bits(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()


def test_rule_constant():
    assert P.GOAL_TURN_RULE == {"rule": "nearest_turn", "threshold_rad": P.GOAL_TURN_THRESHOLD, "version": 1}
    assert P.GOAL_TURN_THRESHOLD == TWO_PI - 0.35  # Transfer.plan_and_go's one-turn threshold (teacher audit: README)
    json.dumps(P.GOAL_TURN_RULE)  # recorded per episode


def test_noop_bitwise_below_threshold():
    rng = np.random.default_rng(0)
    thr = P.GOAL_TURN_THRESHOLD
    for _ in range(20000):
        q0 = rng.uniform(-9.0, 9.0, 6)
        d = rng.uniform(-1.0, 1.0, 6) * thr
        d[rng.integers(0, 6)] = thr * rng.choice([-1.0, 1.0])  # exactly at the threshold: not more than it, unchanged
        qg = q0 + d
        keep = np.abs(qg - q0) <= thr
        qg[~keep] = q0[~keep]  # (q0 + d - q0 can round past thr: keep only goals the rule must leave alone)
        out, joints, turns = P.nearest_turn_goal(qg, q0)
        assert joints == [] and turns == []
        assert out is qg  # a float64 array comes back itself
        assert _bits(out) == _bits(qg)


def test_noop_returns_float64_view_of_lists_and_float32():
    q0 = [0.1, -0.2, 0.3, 0.0, 1.0, -1.0]
    qg = [0.2, -0.1, 0.5, 2.0, -1.0, 1.0]
    out, joints, _ = P.nearest_turn_goal(qg, q0)
    assert joints == [] and out.dtype == np.float64 and _bits(out) == _bits(np.asarray(qg, float))
    g32 = np.asarray(qg, np.float32)
    out32, j32, _ = P.nearest_turn_goal(g32, q0)
    assert j32 == [] and _bits(out32) == _bits(np.asarray(g32, np.float64))  # what ArmPlanner.plan would have made of it


def test_multi_turn_and_sign():
    q0 = np.zeros(6)
    qg = np.array([4 * np.pi + 0.3, -6 * np.pi + 0.1, 2 * np.pi - 0.2, -(2 * np.pi - 0.2), np.pi + 0.5, -(np.pi + 0.5)])
    out, joints, turns = P.nearest_turn_goal(qg, q0, threshold=np.pi)  # the rule at its tightest threshold
    assert joints == [0, 1, 2, 3, 4, 5]
    assert turns == [2, -3, 1, -1, 1, -1]
    np.testing.assert_allclose(out, [0.3, 0.1, -0.2, 0.2, 0.5 - np.pi, np.pi - 0.5], atol=1e-12)
    assert np.all(np.abs(out - q0) <= np.pi + 1e-12)
    # same pose: every joint moved by whole turns only
    np.testing.assert_allclose((qg - out) / TWO_PI, np.round((qg - out) / TWO_PI), atol=1e-12)
    # the default threshold (2 pi - 0.35): a goal up to 2 pi - 0.35 away is planned as given
    out, joints, turns = P.nearest_turn_goal(qg, q0)
    assert joints == [0, 1, 2, 3] and turns == [2, -3, 1, -1] and _bits(out[4:]) == _bits(qg[4:])


def test_wound_start_home_goal():
    """DAgger 98_p4a_wound: left j6 at 6.619 rad (2 pi + 0.336); the park goal (home) is planned to home + 2 pi."""
    home = np.array([0.0, 1.2, -1.1, 0.0, 0.0, -0.478])
    q0 = home.copy()
    q0[5] = 6.619
    q0[1] += 0.3
    out, joints, turns = P.nearest_turn_goal(home, q0)
    assert joints == [5] and turns == [-1]
    assert out[5] == home[5] + TWO_PI and abs(out[5] - q0[5]) < 1.0
    assert _bits(out[:5]) == _bits(home[:5])  # other joints untouched (bit for bit)
    assert home[5] == -0.478  # input not modified
    q0[5] = -6.619 - TWO_PI  # wound the other way, two turns
    out, joints, turns = P.nearest_turn_goal(home, q0)
    assert joints == [5] and turns == [2] and abs(out[5] - q0[5]) < np.pi


def test_per_joint_only_far_joints_change():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        q0 = rng.uniform(-12, 12, 6)
        qg = rng.uniform(-12, 12, 6)
        out, joints, turns = P.nearest_turn_goal(qg, q0)
        far = np.flatnonzero(np.abs(qg - q0) > P.GOAL_TURN_THRESHOLD).tolist()
        assert joints == [j for j in far if round((qg[j] - q0[j]) / TWO_PI) != 0]
        rest = [j for j in range(6) if j not in joints]
        assert _bits(out[rest]) == _bits(qg[rest])
        for j, k in zip(joints, turns):
            assert out[j] == qg[j] - k * TWO_PI
            assert abs(out[j] - q0[j]) <= np.pi + 1e-9


def test_one_turn_matches_old_unwind_rule_bitwise():
    """Transfer.plan_and_go's one-turn rule (|d| > 2 pi - 0.35: goal -= sign(d) 2 pi): where it engages within three
    half-turns the shared rule gives the same bits (one turn = the same float subtraction)."""
    rng = np.random.default_rng(2)
    for _ in range(5000):
        q0 = rng.uniform(-8, 8, 6)
        d = rng.uniform(2 * np.pi - 0.35, 3 * np.pi - 1e-6, 6) * rng.choice([-1.0, 1.0], 6)
        qg = q0 + d
        old = qg.copy()
        far = np.abs(qg - q0) > 2 * np.pi - 0.35
        old[far] -= np.sign(qg[far] - q0[far]) * 2 * np.pi
        new, joints, _ = P.nearest_turn_goal(qg, q0, threshold=2 * np.pi - 0.35)
        assert joints == np.flatnonzero(far).tolist()
        assert _bits(new) == _bits(old)


def test_no_limit_semantics():
    """Not a limit: a far goal is never clamped, only moved by whole turns (same pose); no bound on q0 or the goal."""
    q0 = np.full(6, 1e3)
    qg = q0 + np.array([0.1, -0.1, 6.5, -6.5, 50.0, -50.0])
    out, joints, turns = P.nearest_turn_goal(qg, q0)
    assert joints == [2, 3, 4, 5]
    np.testing.assert_allclose(np.cos(out), np.cos(qg), atol=1e-9)
    np.testing.assert_allclose(np.sin(out), np.sin(qg), atol=1e-9)


def test_log_env(tmp_path, monkeypatch):
    fn = tmp_path / "goal_turn.jsonl"
    monkeypatch.setenv("LAB_GOAL_TURN_LOG", str(fn))
    q0, qg = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 6.6]), np.array([0.1, 0.2, 0.3, 0.4, 0.5, -0.478])
    P.log_goal_turn("site", "left", "park", q0, qg, [5])
    row = json.loads(fn.read_text().splitlines()[0])
    assert row["site"] == "site" and row["engaged"] == [5]
    assert [float.fromhex(h) for h in row["q0"]] == q0.tolist() and [float.fromhex(h) for h in row["q_goal"]] == qg.tolist()


# ---------------------------------------------------------------------------------------------- call sites (stubs)
def _transfer_stub():
    t = object.__new__(T.Transfer)
    t.events, t.ex = [], None
    return t


def test_transfer_note_only_when_engaged():
    t = _transfer_stub()
    q0 = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 6.6])
    g = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.3])  # j6 0.3 vs 6.6: 6.3 rad away -> 0.3 + 2 pi
    near = np.array([0.0, 0.5, -0.5, 0.0, 3.0, 6.0])
    out = t.goal_nearest_turn("left", q0, near, label="x", site="s")
    assert out is near and t.events == []
    out = t.goal_nearest_turn("left", q0, g, label="park", site="s")
    assert len(t.events) == 1
    ev = t.events[0]
    assert ev["event"] == P.GOAL_TURN_EVENT and ev["joints"] == [5] and ev["turns"] == [-1] and ev["side"] == "left"
    assert ev["label"] == "park" and ev["site"] == "s"
    assert out[5] == 0.3 + TWO_PI
    assert not hasattr(_transfer_stub(), "goal_turn_notes")  # nothing kept unless the rule changed a goal


def test_transfer_notes_survive_run_reset():
    """goal_turn_notes keeps every engagement although run() resets self.events (a DAgger take-over parks in the
    back-off, then re-enters run(): GPU P5 s1 h2_p5_wound)."""
    t = _transfer_stub()
    q0 = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 6.6])
    t.goal_nearest_turn("left", q0, np.zeros(6), label="resume: park left", site="transfer.plan_and_go")
    t.events = []  # run()
    t.goal_nearest_turn("left", q0, np.zeros(6), label="left arm parks", site="transfer._plan_spec")
    assert [e["event"] for e in t.events] == [P.GOAL_TURN_EVENT]
    assert [n["label"] for n in t.goal_turn_notes] == ["resume: park left", "left arm parks"]
    assert t.goal_turn_notes[0]["turns"] == [-1] and t.goal_turn_notes[0]["planned"] == [round(TWO_PI, 4)]
    from learning.data.goal_turn import goal_turn_fields

    assert goal_turn_fields(t.events, t.goal_turn_notes)["goal_turn_engaged"] == 2


class _Pl:
    def __init__(self):
        self.calls, self.last_status = [], ""

    def plan(self, q0, qg, *, timeout, seed, shortcut_tries=100, **ck):
        self.calls.append((np.asarray(q0, float).copy(), np.asarray(qg, float).copy(), seed))
        return [np.asarray(q0, float), np.asarray(qg, float)]

    def ik(self, *a, **k):
        self.last_status = "no IK"
        return None


def _balance_stub(home):
    st = object.__new__(B.BalanceStation)
    pl = _Pl()
    st.planners = {"right": pl}
    st.models = {"right": SimpleNamespace(tcp_pose=lambda q: SimpleNamespace(matrix=np.eye(4)))}
    st.events, st.ex, st.home, st._why = [], None, home, ""
    return st, pl


def test_balance_via_home_nearest_turn():
    home = np.array([0.0, 1.2, -1.1, 0.0, 0.0, -0.478])
    st, pl = _balance_stub(home)
    q0 = np.array([0.2, 1.0, -1.0, 0.1, 0.2, 2 * np.pi + 0.3])
    qg = np.array([0.3, 0.9, -0.9, 0.0, 0.1, 2 * np.pi + 0.5])  # already nearest q0 (plan_traj applied the rule)
    path = st._attempt_path("right", 5, q0, qg, {}, 6.0, 100)
    (s1, g1, _), (s2, g2, _) = pl.calls
    assert g1[5] == home[5] + TWO_PI and abs(g1[5] - q0[5]) < 1.0  # via home + 2 pi, not a turn back
    assert _bits(g2) == _bits(qg) and _bits(s2) == _bits(g1)
    assert [e["event"] for e in st.events] == [P.GOAL_TURN_EVENT]
    assert path[-1][5] == qg[5]


def test_balance_via_home_unchanged_bitwise():
    home = np.array([0.0, 1.2, -1.1, 0.0, 0.0, -0.478])
    st, pl = _balance_stub(home)
    q0 = np.array([0.2, 1.0, -1.0, 0.1, 0.2, 0.3])
    qg = np.array([0.3, 0.9, -0.9, 0.0, 0.1, 0.5])
    st._attempt_path("right", 5, q0, qg, {}, 6.0, 100)
    (s1, g1, k1), (s2, g2, k2) = pl.calls
    assert _bits(g1) == _bits(home) and _bits(s2) == _bits(home) and _bits(g2) == _bits(qg) and (k1, k2) == (7, 11)
    assert st.events == []


@pytest.mark.parametrize("wound", [False, True])
def test_balance_plan_traj_goal(wound, monkeypatch):
    """plan_traj plans attempts 0-1 to the goal nearest the start; unchanged (bitwise, no event, same seeds) if not wound."""
    home = np.zeros(6)
    st, pl = _balance_stub(home)
    q_start = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 2 * np.pi + 0.4 if wound else 0.4])
    st.bench = SimpleNamespace(refresh=lambda: SimpleNamespace(right=SimpleNamespace(q=q_start)))
    goal = np.array([0.2, 0.1, 0.2, 0.3, 0.6, -0.5])
    seen = {}

    def fake(side, q0, qg, ck, finger_q, holding, margin, skip, timeout, label, slow=False):
        seen["qg"] = qg
        return pl.plan(q0, qg, timeout=timeout, seed=len(st.events))

    st._plan_traj = fake
    st._ck = lambda side, **kw: {}
    st.checkers = {"right": SimpleNamespace(env=None, margin=0.008, self_margin=0.004,
                                            terms_batch=lambda Q, **ck: {"env": np.array([0.1])})}
    st.env_tight = None
    st.mesh_clear = lambda *a, **k: 0.5
    st.plan_traj("right", goal, finger_q=0.0, label="to the dish")
    if wound:
        assert seen["qg"][5] == goal[5] + TWO_PI and [e["event"] for e in st.events] == [P.GOAL_TURN_EVENT]
    else:
        assert _bits(seen["qg"]) == _bits(goal) and st.events == [] and pl.calls[0][2] == 0


class _PlanStop(_Pl):
    def plan(self, q0, qg, *, timeout, seed, shortcut_tries=100, **ck):
        self.calls.append((np.asarray(q0, float).copy(), np.asarray(qg, float).copy(), seed))
        self.last_status = "no path (stub)"
        return None


@pytest.mark.parametrize("j6", [0.3, 2 * np.pi + 0.3, -(4 * np.pi + 0.3)])
def test_plan_and_go_goal(j6):
    """Transfer.plan_and_go (was: one turn nearer above 2 pi - 0.35, noted goal_unwound): the shared rule, the same
    bits for the planner, one note (goal_nearest_turn) when it engages, none otherwise (same seeds for later plans)."""
    t = _transfer_stub()
    pl = _PlanStop()
    t.planners = {"left": pl}
    q0 = np.array([0.1, 0.4, -0.4, 0.0, 0.2, j6])
    t.bench = SimpleNamespace(refresh=lambda: SimpleNamespace(left=SimpleNamespace(q=q0)))
    home = [0.0, 0.6, -0.5, 0.0, 0.0, -0.478]
    r = t.plan_and_go("left", home, ck={}, label="park left")
    assert not r.ok
    (_, g, seed), = pl.calls
    old = np.asarray(home, float).copy()
    far = np.abs(old - q0) > TWO_PI - 0.35
    old[far] -= np.sign(old[far] - q0[far]) * TWO_PI  # the old rule
    ev = [e["event"] for e in t.events]
    if j6 == 0.3:
        assert _bits(g) == _bits(home) and seed == 0 and ev == ["plan_failed"]
    elif j6 > 0:
        assert _bits(g) == _bits(old) and g[5] == -0.478 + TWO_PI and seed == 1 and ev == [P.GOAL_TURN_EVENT, "plan_failed"]
    else:  # two turns: the old rule left it a turn away; now the nearest
        assert g[5] == -0.478 - 2 * TWO_PI and abs(g[5] - q0[5]) < np.pi and ev == [P.GOAL_TURN_EVENT, "plan_failed"]
        assert t.events[0]["turns"] == [2]
