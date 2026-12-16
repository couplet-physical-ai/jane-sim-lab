"""Offline tests of the round-1 library (no sim, no network, no LLM).

    PYTHONPATH=.:robots python -m pytest learning/novel/library/test_r1.py -q
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from learning.novel.library import r1 as R

ROOT = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------------------------------------ clusters / accept
@pytest.mark.parametrize("reason,k", [
    ("no densetone found at the pick station", "no_ball"),
    ("no arm reaches both the pick and a free place spot", "no_arm"),
    ("withheld:T1.retry_after_pick_fail: no straight-line path (descend to hover)", "approach"),
    ("withheld:T1.retry_after_pick_fail: pre-grasp unreachable", "approach"),
    ("withheld:T1.retry_after_pick_fail: no collision-free path (pre-grasp: cartesian: collision", "approach"),
    ("withheld:T1.retry_after_pick_fail: no straight-line path (centre on the ball)", "approach"),
    ("withheld:T1.retry_after_pick_fail: nothing between the fingers after the lift (wrist camera; fingers 2.0 mm)", "slip"),
    ("withheld:T1.retry_after_pick_fail: grasp missed: fingers closed to 3.0 mm (ball 25.4 mm)", "slip"),
    ("withheld:T1.retry_after_pick_fail: no collision-free grasp with both fingers clear of the fixture walls", "walls"),
    ("withheld:T1.retry_after_verify_fail: placement not verified", "verify"),
    ("withheld:T1.put_back_bad_spot: no straight-line path (descend to release)", "place"),
    ("withheld:T1.recentre_iterate: ball still 12.0 mm off the aim after the grasp-height side-step", "recentre"),
    ("something new", "other"),
])
def test_cluster(reason, k):
    assert R.cluster(reason) == k


def _lib():
    sup = types.SimpleNamespace(ccfg={}, stask=None, bench=None)
    return R.R1(sup)


def test_accept_rules_fit_r0():
    lib = _lib()
    chk = "ball still {} mm off the aim after the grasp-height side-step (grasp height (2))"
    for mm in (1.0, 1.4, 2.6, 4.0):
        a = lib.accept("T1.recentre_iterate", chk.format(mm), {}, {}, "")
        assert a["go_on"] and a["confident"], (mm, a)
    a = lib.accept("T1.recentre_iterate", chk.format(12.0), {}, {}, "")
    assert not a["go_on"] and a["confident"]
    a = lib.accept("T1.recentre_iterate", chk.format(5.0), {}, {}, "")
    assert not a["confident"]
    assert lib.accept("door_topup", "open the door: top up", {}, {}, "") is None


def test_decide_routes_every_r0_cluster():
    lib = _lib()
    att = lambda r: {"reason": r, "withheld_fired": []}  # noqa: E731
    d = lib.decide("P4a", {"arm": "left"}, att("no densetone found at the pick station"), [], {}, {}, "")
    assert d["action"] == "REPLAN_TO_OBSERVED" and d["confident"] and callable(d["run"])
    d = lib.decide("P4a", {"arm": "left"}, att("withheld:T1.retry_after_pick_fail: no straight-line path (descend to hover)"),
                   [], {}, {}, "")
    assert d["action"] == "RETRY_STAGE" and d["reflex"] == "r1:approach:precheck"
    d = lib.decide("P4a", {"arm": "left"}, att("withheld:T1.retry_after_pick_fail: pre-grasp unreachable"), [], {}, {}, "")
    assert d["reflex"] == "r1:approach:precheck"
    d = lib.decide("P4a", {}, att("withheld:T1.retry_after_pick_fail: nothing between the fingers after the lift"), [], {}, {}, "")
    assert d["action"] == "REGRASP"
    d = lib.decide("P4a", {}, att("no arm reaches both the pick and a free place spot"), [], {}, {}, "")
    assert d["action"] == "RETRY_STAGE" and d["reflex"] == "r1:no_arm:enumerate"
    d = lib.decide("P4a", {}, att("withheld:T1.retry_after_pick_fail: no collision-free grasp with both fingers clear of the fixture walls"),
                   [], {}, {}, "")
    assert not d["confident"]
    assert lib.decide("P2", {}, att("x"), [], {}, {}, "") is None
    assert lib.decide("P4a", {}, att("something new"), [], {}, {}, "") is None
    assert lib.default_decide("P4a", {}, {})["action"] == "RETRY_STAGE"


def test_wide_yaw_filter_per_arm():
    lib = _lib()

    class St:
        def grasp_candidates(self, ball_c, yaws=None):
            return [(None, y) for y in np.radians(np.arange(0, 360, 15))]

        def choose_arm(self, *a):
            return "left"

        def observe_top(self):
            return None

        def pick(self, side, ball):
            return lib.cur_side

    st = St()
    lib._install(st)
    lib.bad_yaws = [("left", np.radians(135.0))]
    ys = [round(float(np.degrees(y))) for _, y in st.grasp_candidates(np.zeros(3))]
    assert len(ys) == 24  # no arm in hand: unfiltered
    lib.cur_side = "left"
    ys = [round(float(np.degrees(y))) for _, y in st.grasp_candidates(np.zeros(3))]
    assert 135 not in ys and 90 not in ys and 180 not in ys and 75 in ys and 195 in ys
    lib.cur_side = "right"
    assert len(st.grasp_candidates(np.zeros(3))) == 24
    lib.allowed["left"] = [np.radians(30.0), np.radians(300.0)]
    lib.cur_side = "left"
    assert sorted(round(float(np.degrees(y))) for _, y in st.grasp_candidates(np.zeros(3))) == [30, 300]
    lib.precheck = True  # the pre-check itself sees every candidate
    assert len(st.grasp_candidates(np.zeros(3))) == 24
    lib.precheck = False
    lib.cur_side = None
    assert st.pick("left", None) == "left" and lib.cur_side is None


# ------------------------------------------------------------------------------------------------ perception
def _real_perception(monkeypatch):
    spec = importlib.util.spec_from_file_location("lab_autonomy.perception", ROOT / "robots/lab_autonomy/perception.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "lab_autonomy.perception", mod)
    spec.loader.exec_module(mod)
    la = sys.modules.get("lab_autonomy")
    if la is None:
        la = types.ModuleType("lab_autonomy")
        monkeypatch.setitem(sys.modules, "lab_autonomy", la)
    monkeypatch.setattr(la, "perception", mod, raising=False)
    monkeypatch.setitem(sys.modules, "lab_autonomy.perception", mod)
    return mod


def _cap(c, r, n=900, rng=None):
    """Upper-cap points of a sphere as a camera above sees it (+ 0.3 mm noise)."""
    rng = rng or np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, n)
    ph = rng.uniform(0, np.radians(75), n)  # from the top down to 15 deg above the equator... and a bit below
    v = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], 1)
    return np.asarray(c) + r * v + rng.normal(0, 0.0003, (n, 3))


def _table(cxy, half, z, step=0.002):
    xs = np.arange(cxy[0] - half, cxy[0] + half, step)
    ys = np.arange(cxy[1] - half, cxy[1] + half, step)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)


def test_fit_sphere_free_measures_radius():
    for r in (0.0095, 0.0127):
        c = np.array([0.43, 0.14, 0.026 + r])
        f = R.fit_sphere_free(_cap(c, r), c + [0.003, -0.002, 0.004], 0.0125)
        assert f is not None
        cf, rf, rms = f
        assert abs(rf - r) < 0.0007 and np.linalg.norm(cf - c) < 0.001 and rms < 0.001


def test_find_balls_small_ball_and_bench_drop(monkeypatch):
    P = _real_perception(monkeypatch)
    z0 = 0.024
    pts = _table((0.44, 0.14), 0.25, z0)
    small = np.array([0.431, 0.140, z0 + 0.0095])             # a 19 mm ball in the dish
    dropped = np.array([0.50, -0.02, z0 + 0.0127])            # a 25.4 mm ball on the bench round it
    pts = np.vstack([pts, _cap(small, 0.0095), _cap(dropped, 0.0127, rng=np.random.default_rng(1))])
    pl = P.fit_plane(pts[np.abs(pts[:, 2] - z0) < 0.01], rng=np.random.default_rng(0))
    out = R.find_balls(pts, pl, (0.44, 0.14), 0.21)
    assert len(out) >= 2, out
    by = sorted(out[:3], key=lambda b: b["center"][0])
    assert np.linalg.norm(by[0]["center"][:2] - small[:2]) < 0.004 and abs(by[0]["r"] - 0.0095) < 0.0015
    assert np.linalg.norm(by[-1]["center"][:2] - dropped[:2]) < 0.004 and abs(by[-1]["r"] - 0.0127) < 0.0015
    # the place fixture is excluded
    out = R.find_balls(pts, pl, (0.44, 0.14), 0.21, exclude=[((0.50, -0.02), 0.03)])
    assert all(np.linalg.norm(b["center"][:2] - dropped[:2]) > 0.02 for b in out)


def test_find_balls_empty_table(monkeypatch):
    P = _real_perception(monkeypatch)
    pts = _table((0.44, 0.14), 0.2, 0.024)
    pl = P.fit_plane(pts, rng=np.random.default_rng(0))
    assert R.find_balls(pts, pl, (0.44, 0.14), 0.2) == []


# ------------------------------------------------------------------------------------------------ runtime (L2 off)
def test_r1_l2_off_end_to_end(tmp_path, monkeypatch):
    from learning.vla.jev import test_supervisor as T  # the fake lab_autonomy + routine
    from learning.novel import crystal as C

    monkeypatch.setattr(R, "_JUDGE", lambda frames, sensors=None: {"probs": {"CONTINUE": 1.0, "PAUSE": 0.0, "ABORT_STAGE": 0.0},
                                                                    "hand": 0.01, "confident": True})
    spec = {"task": "P4a", "out": str(tmp_path), "jev": {"mode": "jev", "period_s": 0.2},
            "crystal": {"library": "learning.novel.library.r1", "l2": "off"}}
    h = C.make_hook(spec)
    ex_ref = [None]
    ctx = types.SimpleNamespace(t0=None, video=None, status="")
    rt = T.Routine(ex_ref, True)  # first attempt: "placement not verified"
    h.on_start(ctx, T.Bench(), rt)
    ex = T.Ex(h, ctx)
    ex_ref[0] = ex
    h.before_policy(ctx, ex, rt)
    ctx.t0 = ex.t
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert v["success"] and rt.n == 2, (v, rt.n)
    assert out["llm_calls"] == 0 and out["library"] == "r1"
    assert out["attempts"][0]["jev_next"]["reflex"] == "r1:verify:search"
    assert out["events_l1"] == out["events_all"]


def test_low_pre_pose():
    class Pose:
        def __init__(self, position=(0, 0, 0), quat=(0, 0, 0, 1)):
            self.position, self.quat = np.asarray(position, float), np.asarray(quat, float)

        def translated(self, dx=0.0, dy=0.0, dz=0.0, *, local=False):
            return Pose(self.position + [dx, dy, dz], self.quat)

    p = R.low_pre_pose(Pose((0.4, 0.1, 0.05)))
    assert abs(p.translated(dz=0.07).position[2] - (0.05 + R.LOW_PRE)) < 1e-12   # the pre-grasp: lower
    assert abs(p.translated(dz=0.02).position[2] - 0.07) < 1e-12               # the hover: unchanged
    assert abs(p.translated(dx=0.01).position[0] - 0.41) < 1e-12
    q = R.low_pre_pose(p, 0.03)                                                # re-wrapping keeps one level
    assert type(q).__mro__[1] is Pose and abs(q.translated(dz=0.07).position[2] - 0.08) < 1e-12
