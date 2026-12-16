"""Offline tests of the Crystallize runtime (no sim, no network): reuses the Jev supervisor test fakes.

    python -m pytest learning/novel/test_crystal.py -q
"""
from __future__ import annotations

import sys
import types

from learning.vla.jev import test_supervisor as T  # installs the fake lab_autonomy first
from learning.novel import crystal as C

S = T.S


def _setup(tmp_path, l2="on", lib="learning.novel.library.r0", fail_first=False):
    spec = {"task": "P4a", "out": str(tmp_path), "jev": {"mode": "jev", "period_s": 0.2},
            "crystal": {"library": lib, "l2": l2}}
    h = C.make_hook(spec)
    ex_ref = [None]
    ctx = types.SimpleNamespace(t0=None, video=None, status="")
    bench = T.Bench()
    rt = T.Routine(ex_ref, fail_first)
    h.on_start(ctx, bench, rt)
    ex = T.Ex(h, ctx)
    ex_ref[0] = ex
    if h.jev is not None:
        h.jev = T.FakeJev(ex_ref)
        h.aj = S.JC.AsyncJev(h.jev)
    h.before_policy(ctx, ex, rt)
    ctx.t0 = ex.t
    return h, ctx, ex, rt


def test_r0_l2_on_is_jev(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path, fail_first=True)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert v["success"] and rt.n == 2
    assert out["events"].get("decide:l2") == 1 and out["events"].get("pause:l2", 0) >= 1, out["events"]
    assert out["llm_calls"] > 0 and out["events_l1"] == 0
    assert out["questions"].get("monitor:l1", 0) == 0
    assert any(p.startswith("crystal_frames/") for c in h.calls for p in c.get("log", []))


def test_r0_l2_off_is_mainline(tmp_path):
    h, ctx, ex, rt = _setup(tmp_path, l2="off", fail_first=True)
    assert h.jev is None and h.aj is None
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert not v["success"] and rt.n == 1, (v, rt.n)
    assert out["llm_calls"] == 0 and out["events"] == {"decide:l1": 1}
    assert out["attempts"][0]["jev_next"]["action"] == "GIVE_UP"


class _Lib(C.Library):
    version = "test"

    def monitor(self, frames, sensors, stage):
        t = self.sup.ex.t if self.sup.ex is not None else 0.0
        hand = 0.9 if 1.0 <= t < 2.0 else 0.05
        return {"probs": {"PAUSE": hand, "CONTINUE": 1 - hand}, "hand": hand, "confident": True}

    def decide(self, task, verdict, att, history, sensors, frames, stage):
        ran = []
        return {"action": "RETRY_STAGE", "reflex": "test:retry", "confident": True, "run": lambda sup, ex: ran.append(1) or "ok"}


def test_l1_library_handles_everything(tmp_path):
    mod = types.ModuleType("learning.novel.library._t")
    mod.make = lambda sup: _Lib(sup)
    sys.modules["learning.novel.library._t"] = mod
    h, ctx, ex, rt = _setup(tmp_path, lib="learning.novel.library._t", fail_first=True)
    v = rt.run(ex)
    out = h.after_policy(ctx, ex, rt)
    assert v["success"] and rt.n == 2
    assert out["llm_calls"] == 0, out["questions"]
    assert out["events"].get("pause:l1", 0) >= 1 and out["events"].get("decide:l1") == 1
    assert out["events_l1"] == out["events_all"]
    assert out["attempts"][0].get("reflex_run") == "ok"
    assert out["pause_s"] > 0.3
