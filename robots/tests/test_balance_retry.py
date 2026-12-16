"""BalanceStation._plan_traj's shortcut retry (SHORTCUT_RETRY): fewer shortcut tries on the same seed only after a
timed path failed the real-mesh check; a plan that passes with the planner's default is unchanged (CPU only, stubs).

    PYTHONPATH=robots/vendor/openyam-bench:robots .venv/bin/python -m pytest robots/tests/test_balance_retry.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from lab_autonomy import balance as B


class _Pl:
    def __init__(self):
        self.calls, self.last_status = [], ""

    def plan(self, q0, qg, *, timeout, seed, shortcut_tries=100, **ck):
        self.calls.append((seed, shortcut_tries))
        return [np.asarray(q0, float), (np.asarray(q0, float) + np.asarray(qg, float)) / 2, np.asarray(qg, float)]

    def ik(self, *a, **k):  # attempts 2-4 (from above): no IK here
        self.last_status = "no IK"
        return None


def _station(clear_mm):
    """``clear_mm(seed, tries)``: the real-mesh clearance of the last planned path."""
    st = object.__new__(B.BalanceStation)
    pl = _Pl()
    st.planners = {"right": pl}
    st.models = {"right": SimpleNamespace(tcp_pose=lambda q: SimpleNamespace(matrix=np.eye(4)))}
    st.events, st.ex, st.mass, st.home, st._why = [{}] * 5, None, 0.026, np.zeros(6), ""
    st.time_path = lambda side, path, **kw: SimpleNamespace(times=np.array([0.0, 1.0]), positions=np.array([path[0], path[-1]]),
                                                             velocities=np.zeros((2, 6)), duration=1.0)
    st.mesh_clear = lambda side, Q, fq, **kw: 1e-3 * clear_mm(*pl.calls[-1])
    return st, pl


def _run(st):
    return st._plan_traj("right", np.zeros(6), np.full(6, 0.5), {}, 0.0, True, 0.010, (), 18.0, "to the dish")


def test_pass_with_the_default_is_unchanged():
    st, pl = _station(lambda seed, tries: 12.0)
    assert _run(st) is not None
    assert pl.calls == [(5, 100)] and st.events == [{}] * 5  # one plan, default budget, no note (later seeds unchanged)


def test_real_mesh_fail_retries_the_same_seed_with_fewer_tries():
    st, pl = _station(lambda seed, tries: {100: 4.0, 25: 11.0}.get(tries, 0.0))
    assert _run(st) is not None
    assert pl.calls == [(5, 100), (5, 25)]
    assert st.events[-1]["event"] == "plan_shortcut_retry" and st.events[-1]["ok"] == [0, 25, 11.0]
    assert st.events[-1]["tight"] == [[0, 100, 4.0]]


def test_all_budgets_fail_then_next_attempt():
    st, pl = _station(lambda seed, tries: 15.0 if seed == 5 + 17 and tries == 8 else 2.0)
    assert _run(st) is not None
    assert pl.calls == [(5, 100), (5, 25), (5, 8), (22, 100), (22, 25), (22, 8)]
    st, pl = _station(lambda seed, tries: 2.0)
    assert _run(st) is None and "2.0 mm" in st._why
    # attempts 0-1 x 3 budgets, 2-4 no IK (no retry), 5: two plans per budget
    assert pl.calls == [(5, 100), (5, 25), (5, 8), (22, 100), (22, 25), (22, 8), (7, 100), (11, 100), (7, 25), (11, 25), (7, 8), (11, 8)]
    assert st.events[-1]["event"] == "plan_shortcut_retry" and st.events[-1]["ok"] is None and len(st.events[-1]["tight"]) == 9
