"""Offline tests of the Jev supervisor with a fake bench / executor / routine and a scripted fake Jev (no sim, no network).

    python -m pytest learning/vla/jev/test_supervisor.py -q
"""
from __future__ import annotations

import sys
import types

import numpy as np


# ---------------------------------------------------------------- fakes for lab_autonomy (no openyam_bench offline)
def _install_fake_lab_autonomy():
    la = types.ModuleType("lab_autonomy")
    tr = types.ModuleType("lab_autonomy.transfer")
    exm = types.ModuleType("lab_autonomy.executor")
    rs = types.ModuleType("lab_autonomy.resume")

    class Traj:
        def __init__(self, t, q):
            self.times, self.positions = np.asarray(t, float), np.asarray(q, float)
            self.duration = float(self.times[-1])

    class StepResult:
        def __init__(self, ok, reason="", t_start=0.0, t_end=0.0, info=None):
            self.ok, self.reason, self.t_start, self.t_end, self.info = ok, reason, t_start, t_end, info or {}

    def smooth_path_time(path, vmax, amax):
        P = np.asarray(path, float)
        return Traj(np.linspace(0, 0.1 * len(P), len(P)), P)

    tr.CAPS = types.SimpleNamespace(vmax_slow=1.0, amax_slow=1.0)
    tr.smooth_path_time, tr.Traj = smooth_path_time, Traj
    exm.StepResult = StepResult
    rs.back_off = lambda stask, ex: [{"side": "left", "move": "park", "ok": True}]
    la.transfer, la.executor, la.resume = tr, exm, rs
    sys.modules.update({"lab_autonomy": la, "lab_autonomy.transfer": tr, "lab_autonomy.executor": exm, "lab_autonomy.resume": rs})
    return tr, exm


TR, EXM = _install_fake_lab_autonomy()

from learning.vla.jev import supervisor as S  # noqa: E402


class Grip:
    position, effort, grasped = 0.012, 0.5, True


class Arm:
    def __init__(self):
        self.q, self.dq, self.gripper = np.zeros(6), np.zeros(6), Grip()


class Cam:
    def read(self, encoding="raw"):
        return types.SimpleNamespace(rgb=np.zeros((260, 416, 3), np.uint8))


class Cams(dict):
    @property
    def names(self):
        return list(self)


class Bench:
    def __init__(self):
        self.state = types.SimpleNamespace(left=Arm(), right=Arm())
        self.cameras = Cams(top=Cam(), wrist_l=Cam(), wrist_r=Cam())

    def refresh(self):
        return self.state


class Ex:
    def __init__(self, hook, ctx):
        self.t, self.hook, self.ctx = 0.0, hook, ctx
        self.capture = types.SimpleNamespace(overlay={"caption": "carry: ball to the boat"})
        self.stopped = 0

    def frame(self):
        self.t += 1 / 30
        self.hook.on_frame(self.ctx, self, self.t)
        return {"state": None, "trips": {}}

    def settle(self, s):
        for _ in range(max(1, int(round(s * 30)))):
            self.frame()

    def follow(self, side, traj, *, timeout_pad=2.0, on_frame=None):
        t0 = self.t
        while self.t < t0 + traj.duration:
            self.frame()
            why = on_frame({}) if on_frame else None
            if why:
                self.stopped += 1
                return EXM.StepResult(False, why, t0, self.t)
        return EXM.StepResult(True, "", t0, self.t)

    def follow_many(self, trajs, on_frame=None, *, grippers=None, timeout_pad=2.0):
        return EXM.StepResult(True, "", self.t, self.t)


class FakeJev:
    """Answers by sim time: PAUSE in [t_pause0, t_pause1), else CONTINUE; decide -> RETRY_STAGE."""

    def __init__(self, ex_ref, pause=(1.0, 2.0), lat_ms=150.0, abort_at=None):
        self.ex_ref, self.pause, self.lat, self.abort_at = ex_ref, pause, lat_ms, abort_at
        self.calls, self.errors = 0, 0
        self.configured = True

    def ask(self, state, questions, assets=None):
        self.calls += 1
        t = self.ex_ref[0].t
        if "go_on" in questions:
            return {"ok": True, "latency_ms": self.lat, "answers": {"go_on": {"choice": "GO_ON", "probabilities": {"GO_ON": 0.8, "STOP": 0.2}}}}
        if "next" in questions:
            return {"ok": True, "latency_ms": self.lat, "answers": {
                "next": {"choice": "RETRY_STAGE", "probabilities": {"RETRY_STAGE": 0.8}}, "hand": {"noul": 0.1},
                "ball": {"box": {"top": 0.4, "bottom": 0.5, "left": 0.2, "right": 0.3}, "confidence": 0.6}}}
        if "action" not in questions:
            return {"ok": True, "latency_ms": self.lat, "answers": {"hand": {"noul": 0.9 if self.pause[0] <= t < self.pause[1] else 0.1}}}
        if self.abort_at is not None and t >= self.abort_at:
            ch, probs, hand = "ABORT_STAGE", {"ABORT_STAGE": 0.9, "CONTINUE": 0.1}, 0.1
        elif self.pause[0] <= t < self.pause[1]:
            ch, probs, hand = "PAUSE", {"PAUSE": 0.9, "CONTINUE": 0.1}, 0.9
        else:
            ch, probs, hand = "CONTINUE", {"CONTINUE": 0.9, "PAUSE": 0.05}, 0.05
        return {"ok": True, "latency_ms": self.lat, "answers": {"action": {"choice": ch, "probabilities": probs}, "hand": {"noul": hand}}}


class Routine:
    def __init__(self, ex_ref, fail_first=False):
        self.ex_ref, self.fail_first, self.n = ex_ref, fail_first, 0
        self.results = []

    def run(self, ex):
        self.n += 1
        tr = TR.Traj(np.linspace(0, 3.0, 31), np.linspace(0, 1, 31)[:, None] * np.ones(6))
        r = ex.follow("left", tr)
        self.results.append((r.ok, r.reason))
        if self.fail_first and self.n == 1:
            return {"success": False, "reason": "placement not verified"}
        return {"success": bool(r.ok), "reason": r.reason}


def _setup(tmp_path, mode="jev", fail_first=False, **jk):
    spec = {"task": "P4a", "out": str(tmp_path), "jev": {"mode": mode, "period_s": 0.2, **jk}}
    h = S.make_hook(spec)
    ex_ref = [None]
    ctx = types.SimpleNamespace(t0=None, video=None, status="")
    bench = Bench()
    rt = Routine(ex_ref, fail_first)
    h.on_start(ctx, bench, rt)
    ex = Ex(h, ctx)
    ex_ref[0] = ex
    if h.jev is not None:
        h.jev = FakeJev(ex_ref, **({"abort_at": jk.pop("abort_at")} if "abort_at" in jk else {}))
        h.aj = S.JC.AsyncJev(h.jev)
    h.before_policy(ctx, ex, rt)
    ctx.t0 = ex.t
    return h, ctx, ex, rt


def test_pause_then_resume(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert v["success"], (v, rt.results)
    assert out["pauses"] >= 1 and out["pause_s"] > 0.3, out
    acts = [e["action"] for e in h.events]
    assert "pause" in acts and "resume" in acts, acts
    assert (tmp_path / "jev_events.json").exists() and (tmp_path / "jev_frames").is_dir()
    assert ex.t > 3.0 + 0.5  # the hold added time, the path still finished


def test_mainline_mode_no_jev(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path, mode="mainline", fail_first=True)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert not v["success"] and rt.n == 1 and out["calls"] == 0


def test_decide_retry(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path, fail_first=True)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert v["success"] and rt.n == 2, (v, rt.n)
    assert out["decisions"] == 1 and out["attempts"][0]["jev_next"]["action"] == "RETRY_STAGE"
    ev = [e for e in h.events if e["action"] == "retry stage"][0]
    assert ev["frames"] and ev["frames"][0]["cam"] == "top" and ev["frames"][0]["boxes"][0]["label"] == "ball"


def test_preroll_untouched(tmp_path):
    spec = {"task": "P4a", "out": str(tmp_path), "jev": {"mode": "jev"}}
    h = S.make_hook(spec)
    ctx = types.SimpleNamespace(t0=None, video=None, status="")
    rt = Routine([None])
    h.on_start(ctx, Bench(), rt)
    ex = Ex(h, ctx)
    v = rt.run(ex)  # ctx.t0 is None: the pre-roll path, the original run, no supervision
    assert v["success"] and h.attempts == [] and h.withheld_ids == []


def test_abort(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path, pause=None, abort_at=1.0) if False else _setup(tmp_path, abort_at=0.5, max_attempts=1)
    h.jev.pause = (99, 99)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert not v["success"] and "abort" in v["reason"], v
    assert out["aborts"] == 1


def test_vary_p4a_excludes_yaw_and_spot(tmp_path):
    from types import SimpleNamespace as NS

    yaw = np.radians(45.0)
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    sc = NS(spots=[{"xy": np.array([0.2, -0.09])}, {"xy": np.array([0.25, -0.1])}])
    st = NS(events=[{"event": "plan_task", "spot": [0.2, -0.09]}, {"event": "plan", "label": "pre-grasp"},
                    {"event": "pick_failed", "reason": "x"}, {"event": "place_failed", "reason": "y"}],
            models={"left": NS(tcp_pose=lambda q: NS(matrix=T))},
            grasp_candidates=lambda c, yaws=None: [(None, np.radians(a)) for a in range(0, 360, 15)],
            observe_top=lambda: sc)
    sup = S.JevSupervisor({"task": "P4a", "out": str(tmp_path), "jev": {"mode": "mainline"}})
    sup.stask, sup.bench = st, NS(refresh=lambda: NS(left=NS(q=[0.0] * 6)))
    out = sup._vary({"arm": "left"})
    assert out["exclude_yaw_deg"] == 45.0 and out["exclude_spot"] == [0.2, -0.09]
    ys = [round(np.degrees(y)) for _, y in st.grasp_candidates(None)]
    assert 45 not in ys and 30 in ys and 60 in ys and len(ys) == 23
    assert [list(s["xy"]) for s in st.observe_top().spots] == [[0.25, -0.1]]
    assert sup._vary({"arm": "left"})  # second call: wrappers not stacked
    assert len(st.grasp_candidates(None)) == 23


def test_look_wider_p4a(tmp_path):
    import dataclasses
    from types import SimpleNamespace as NS

    @dataclasses.dataclass
    class Stn:
        center: np.ndarray
        half_size: float

    def ball(x, y, z, stn="pick"):
        return NS(center=np.array([x, y, z]), extra={"station": stn})

    pl = NS(z_at=0.023)
    balls = [ball(0.0, 0.0, 0.037), ball(0.11, 0.0, 0.037), ball(0.11, 0.02, 0.054), ball(0.0, 0.23, 0.037),
             ball(0.2, 0.24, 0.05, "place")]
    st = NS(events=[], r=0.014, stations={"pick": Stn(np.array([0.0, 0.0]), 0.08), "place": Stn(np.array([0.0, 0.3]), 0.09)},
            grasp_candidates=lambda c, yaws=None: [], observe_top=lambda: NS(balls=list(balls), spots=[], planes={"pick": pl}))
    sup = S.JevSupervisor({"task": "P4a", "out": str(tmp_path), "jev": {"mode": "mainline"}})
    sup.stask, sup.ex = st, NS(t=1.0)
    v = {"reason": "no densetone found at the pick station"}
    assert "look_wider_m" not in sup._vary(v, {"action": "RETRY_STAGE"}, 1)
    assert len(st.observe_top().balls) == 5  # not engaged: untouched
    assert sup._vary(v, {"action": "REPLAN_TO_OBSERVED"}, 1)["look_wider_m"] == 0.06
    assert abs(st.stations["pick"].half_size - 0.14) < 1e-9
    kept = [tuple(np.round(b.center, 3)) for b in st.observe_top().balls]
    assert kept == [(0.0, 0.0, 0.037), (0.11, 0.0, 0.037), (0.2, 0.24, 0.05)]  # off-table + in-boat-region dropped
    assert "look_wider_m" not in sup._vary(v, {"action": "REGRASP"}, 2)  # once only


def test_accept_door_topup(tmp_path):
    """door_topup: the mainline fails the top-up its own way; with the Jev layer, GO_ON continues with no motion."""
    from learning.vla.jev import mainline_t3 as M3

    h, ctx, ex, rt = _setup(tmp_path)
    h.ex = ex
    assert h._accept("door_topup", "open the door: top up: door short") is True
    assert h.stats["accepted"] == 1 and h.calls[-1]["kind"] == "accept" and h.calls[-1]["go_on"]
    assert h._accept("exec_fallback", "x") is False  # only the configured ids
    assert h._accept("T1.recentre_iterate", "ball still 1.2 mm off the aim") is True
    assert "finger pads" in S.accept_q("ball")["go_on"]["criteria"]["GO_ON"]
    from learning.vla.jev import mainline_t1t2 as M12
    st = types.SimpleNamespace()
    assert M12._jev_accepts(st, "T1.recentre_iterate", "x") is False
    st._jev_accept = lambda w, r: True
    assert M12._jev_accepts(st, "T1.recentre_iterate", "x") is True
    st._jev_accept = lambda w, r: 1 / 0
    assert M12._jev_accepts(st, "T1.recentre_iterate", "x") is False

    class Furnace:
        def __init__(self):
            self.moves = []

        def parallel(self, **kw):
            self.moves.append(kw.get("label"))
            return EXM.StepResult(True, "")

        def note(self, *a, **k):
            pass

    for accept, want in ((None, False), (lambda w, r, *a: True, True), (lambda w, r, *a: False, False)):
        f, fired = Furnace(), []
        g = M3._Guard("P4b", f, lambda w, r: fired.append(w))
        g.accept = accept
        M3._install(g, "parallel", M3._motion_interceptor(g, "parallel"))
        r = f.parallel(label="open the door: top up")
        assert bool(r.ok) is want and f.moves == [] and fired == ["door_topup"], (accept, r.ok, f.moves, fired)
        assert len(g.fired) == (0 if want else 1) and len(g.accepted) == (1 if want else 0)
        assert f.parallel(label="open the door: lift").ok and f.moves == ["open the door: lift"]


def test_accepted_topup_does_not_fail_step(tmp_path):
    from learning.vla.jev import mainline_t3 as M3

    class Furnace:
        def parallel(self, **kw):
            return EXM.StepResult(True, "")

        def note(self, *a, **k):
            pass

        def move_door(self, lift, label):
            r = self.parallel(label=f"{label}: move door")
            r2 = self.parallel(label=f"{label}: top up")
            return r2 if not r2.ok else r

    for accept, want in ((lambda w, r, *a: True, True), (lambda w, r, *a: False, False)):
        f = Furnace()
        g = M3._Guard("P4b", f, lambda w, r: None)
        g.accept = accept
        M3._install(g, "parallel", M3._motion_interceptor(g, "parallel"))
        M3._install(g, "move_door", M3._step_wrapper(g, "move_door"))
        assert bool(f.move_door(0.3, "open the door").ok) is want
