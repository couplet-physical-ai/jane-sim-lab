"""Offline tests of chaos-DR against the REAL chaos v2 registry (learning.chaos.v2, vla-bench) and of the worker /
record_ep glue it needs: serve_eval.py for chaos-DR servers (serve_rec.py otherwise, unchanged), stage layers, the
v2 rng names, task-bound instances, the frozen train_ok.json split, the episode-hook context.

    PYTHONPATH=.:robots:robots/vendor/openyam-bench .venv/bin/python -m pytest -q learning/data/tests
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from learning.data import chaos_dr as CD  # noqa: E402
from learning.data import chaos_dr_report as REP  # noqa: E402
from learning.data import randomize as R  # noqa: E402
from learning.data import worker as W  # noqa: E402

V2 = pytest.importorskip("learning.chaos.v2")
REG = "learning.chaos.v2"
FROZEN = json.loads((ROOT / "learning/chaos/v2/train_ok.json").read_text())
REC_TASKS = ("T1", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")  # recording ids (randomize.TASKS); T1 = v2's P4a


# ---------------------------------------------------------------------------------------------- worker: server + stage
def test_worker_server_script_serve_eval_only_for_chaos_dr():
    assert W.server_script(True) == ROOT / "learning/eval/serve_eval.py" and W.server_script(True).is_file()
    assert W.server_script(False) == ROOT / "learning/data/serve_rec.py"
    # nominal: byte-for-byte the command the worker always ran
    old = ["timeout", "7200", sys.executable, "-u", str(W.HERE / "serve_rec.py"), "serve", "--backend", "isaac", "--port", "8781",
           "--stage", str(ROOT / "x/ep.usda"), "--rosbridge-port", "0", "--no-teleop"]
    assert W.server_cmd(8781, "x/ep.usda") == old == W.server_cmd(8781, "x/ep.usda", W.server_script(False))
    cd = W.server_cmd(8791, "x/ep.usda", W.server_script(True))
    assert cd[4] == str(ROOT / "learning/eval/serve_eval.py") and cd[:4] + cd[5:] == [*old[:4], *old[5:9], "8791", *old[10:]]


def test_serve_eval_installs_the_v2_server_plugins():
    src = (ROOT / "learning/eval/serve_eval.py").read_text()
    assert "import serve_rec" in src and "learning.chaos.v2 import server_ops" in src
    from learning.chaos.v2 import server_ops

    assert len(server_ops.PLUGINS) >= 3  # hand body, sensing camera effects, scene, temporal stall ops


def test_worker_main_uses_the_script_and_the_wrapped_stage(monkeypatch, tmp_path):
    seen = {}

    def fake_start(port, stage, env, log, tries=4, script=W.SERVE_REC):
        seen.setdefault("calls", []).append((stage, script))
        return None  # server_start_failed: nothing else runs

    monkeypatch.setattr(W, "start_server", fake_start)
    for argv, script in ((["--seeds", "5"], W.SERVE_REC),
                         (["--seeds", "5", "--chaos-dr", REG + ":hand", "--chaos-dr-dev"], W.SERVE_EVAL)):
        out = tmp_path / script.stem
        monkeypatch.setattr(sys, "argv", ["worker.py", "--port", "8791", "--task", "P2", "--out", str(out), "--gen", str(tmp_path / "gen"), *argv])
        assert W.main() == 0
        stage, sc = seen["calls"][-1]
        assert sc == script
        (ep,) = [p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")]
        if script == W.SERVE_EVAL:  # the chaos hand's layer wraps the episode stage; chaos_dr.json names both
            assert "__hand" in Path(stage).name and ep.name.startswith("P2_s5_l1_dr-hand_")
            cj = json.loads((ep / "chaos_dr.json").read_text())
            assert cj["stage"] == stage and cj["server_script"] == "learning/eval/serve_eval.py"
        else:
            assert "__hand" not in stage and not (ep / "chaos_dr.json").exists()


# ---------------------------------------------------------------------------------------------- the real registry
def test_pool_is_exactly_the_frozen_train_ok_split_per_task():
    ok = set(FROZEN["train_ok"])
    assert len(ok) == 24 and ok.isdisjoint(FROZEN["unseen"])
    covered = set()
    for t in REC_TASKS:
        pool = CD.eligible(t, V2)
        ct = CD.chaos_task(V2, t)
        assert ct == ("P4a" if t == "T1" else t)
        assert set(pool) == {n for n, s in V2.SCENARIOS.items() if n in ok and ct in s.tasks}
        covered |= set(pool)
    assert covered == ok  # every train_ok scenario is drawable on some task


@pytest.mark.parametrize("unseen", ["hand_steal_relocate", "stall_long", "restart_late", "cmp_flicker_push", "compound", "occlusion_top"])
def test_unseen_scenarios_and_families_refused(unseen):
    with pytest.raises(CD.ChaosDRRefused, match="not train_ok"):
        CD.draw("P2", 5, REG, [unseen], dev=True)


def test_frozen_split_overrides_a_flipped_flag(monkeypatch):
    sc = V2.SCENARIOS["stall_long"]  # unseen in train_ok.json
    monkeypatch.setattr(sc, "train_ok", True)
    assert "stall_long" not in CD.eligible("P2", V2)
    with pytest.raises(CD.ChaosDRRefused, match="not train_ok"):
        CD.draw("P2", 5, REG, ["stall_long"], dev=True)


def test_build_binds_a_fresh_task_object_and_the_eval_rng_names():
    for t in REC_TASKS:
        for seed in range(0, 40):
            name, p = CD.draw(t, seed, REG, dev=True)
            d = CD.build(name, p)
            sc = d.scenario
            assert sc is not V2.SCENARIOS[name] and sc.task == CD.chaos_task(V2, t) and sc.train_ok is True
            assert p["scenarios"][0]["rng_run"] == [f"v2:{name}:run", seed] and p["scenarios"][0]["rng_stage"] == [f"v2:{name}", seed]
            a, b = d.run_rng().random(3), V2.scenario_rng(f"v2:{name}:run", seed).random(3)
            assert np.array_equal(a, b)  # = learning/eval/episode.py: scenario_rng(spec name "v2:<name>" + ":run", seed)
            assert d.record["registry_sha256"] == p["registry_sha256"] == CD.registry_sha256(V2)


def test_compound_v2_parts_are_bound_and_layers_chain(tmp_path):
    name, p = next((n, q) for n, q in (CD.draw("P2", s, REG, compound=1.0, dev=True) for s in range(0, 200))
                   if "+" in n and any(x.startswith("hand_") for x in n.split("+")) and any(x in ("extra_objects", "missing_object", "surface_slippery") for x in n.split("+")))
    d = CD.build(name, p)
    assert isinstance(d.scenario, CD.Compound) and all(s.task == "P2" for s in d.scenario.parts)
    params = R.sample("P2", p["seed"], 1)
    ov = d.scenario.server_overrides(params)
    spec, stage = W.episode_stage(d, params, tmp_path, ov)
    assert stage != spec["stage"] and Path(stage).is_file()
    assert isinstance(d.scenario.hooks({"policy": "scripted"}), list) and d.scenario.moved_stations == []


# ---------------------------------------------------------------------------------------------- record_ep hook context
class _Hk:
    name = "probe"

    def __init__(self, log, invalid=""):
        self.log, self.invalid = log, invalid

    def on_start(self, ctx, bench, stask):
        self.log.append("on_start")

    def before_policy(self, ctx, ex, stask):
        self.log.append("before_policy")
        return {"invalid": self.invalid} if self.invalid else None

    def on_frame(self, ctx, ex, t):
        self.log.append(("on_frame", t))

    def after_policy(self, ctx, ex, stask):
        self.log.append("after_policy")
        return {"n": 1}


class _Sc:
    name, fired = "x", False

    def __init__(self, log, invalid=""):
        self.h = _Hk(log, invalid)

    def hooks(self, spec):
        assert spec["policy"] == "scripted" and spec["plan_time_scale"] == 1.0
        return [self.h]

    def tick(self, bench, t):
        return {"armed": t} if t == 0.5 else None


def test_record_ep_chaos_ctx_runs_hooks_and_collects_tick_evidence():
    rec = pytest.importorskip("learning.data.record_ep")
    log: list = []
    sc = _Sc(log, invalid="chaos: preroll did not reach pick_from_t")
    ctx = rec.ChaosCtx(None, {"policy": "scripted", "plan_time_scale": 1.0}, sc)
    assert ctx.names() == ["probe"]
    ctx.run("on_start", None, None)
    hk = rec._Hook(None, [sc.tick], ctx)

    class Ex:
        t = 0.5

    hk.grab(Ex)
    assert ctx.events == [{"t": 0.5, "event": "chaos_tick", "info": {"armed": 0.5}}]
    assert ctx.run("before_policy", Ex, None) == {"probe": {"invalid": "chaos: preroll did not reach pick_from_t"}}
    assert ctx.run("after_policy", Ex, None) == {"probe": {"n": 1}} and ctx.run("after_settle", Ex, None) == {}
    assert log == ["on_start", ("on_frame", 0.5), "before_policy", "after_policy"]
    # nominal / --chaos: no context, ticks only (unchanged)
    hk0 = rec._Hook(None, [sc.tick])
    hk0.grab(Ex)
    assert hk0.ctx is None and hk0.n == 1


def test_survival_report_does_not_count_chaos_setup_failures(tmp_path):
    for i, (inv, ok) in enumerate((("chaos: preroll did not reach pick_from_t", False), (None, True), (None, False))):
        d = tmp_path / f"P2_s{700000 + i}_l1_dr-restart_early"
        d.mkdir()
        (d / "episode.json").write_text(json.dumps({"task": "P2", "seed": 700000 + i, "is_episode_successful": ok, "success_gt": ok,
                                                    "success_robot": ok, "error": "", "chaos_invalid": inv,
                                                    "chaos_dr": {"registry": REG, "scenario": "restart_early", "train_ok": True, "params": {}}}))
        with open(tmp_path / "_worker_box_8791.jsonl", "a") as f:
            f.write(json.dumps({"seed": 700000 + i, "task": "P2", "name": d.name, "chaos_dr": "restart_early", "rc": 1, "why": ""}) + "\n")
    eps, other = REP.collect([tmp_path])
    rows = REP.tabulate(eps, 0.3, 5)
    assert [(r["scenario"], r["n"], r["success"]) for r in rows] == [("restart_early", 2, 1)]
    assert [o["why"] for o in other] == ["chaos_invalid"]


def test_fired_of_reads_every_family_plan():
    assert CD.fired_of({"fired": False, "fire": {"skip": "no clear ready pose"}}) is False  # hand: skipped strike
    assert CD.fired_of({"fired": True}) is True
    assert CD.fired_of({"stalls": [[1.0, 9]], "fired": []}) is False and CD.fired_of({"fired": [{"k": 0}]}) is True
    assert CD.fired_of({"boundary": "pick_from_t", "preroll_reached": True}) is True
    assert CD.fired_of({"boundary": "pick_from_t"}) is None
    assert CD.fired_of({"draw": {}, "armed": {"t0": 1.0}}) is True and CD.fired_of({"draw": {}, "armed": None}) is False
    assert CD.fired_of({"mu_s": 0.1, "setup": {"t_sim_setup": 0.5}}) is True
    assert CD.fired_of({"scenario": "a+b", "parts": {"a": {}, "b": {}}, "a": {"fired": False}, "b": {"setup": {}}}) is True
    assert CD.fired_of(None) is None and CD.fired_of({}) is None


def test_survival_report_leaves_out_unfired_episodes(tmp_path):
    def ep(i, ok, fired):
        d = tmp_path / f"P5_s{700000 + i}_l1_dr-hand_knock_carried"
        d.mkdir()
        (d / "episode.json").write_text(json.dumps({"task": "P5", "seed": 700000 + i, "is_episode_successful": ok, "success_gt": ok,
                                                    "success_robot": ok, "error": "", "setup": {"chaos": {"fired": fired}},
                                                    "chaos_dr": {"registry": REG, "scenario": "hand_knock_carried", "train_ok": True, "params": {}}}))
    for i, (ok, fired) in enumerate([(True, False), (True, False), (False, True), (True, True)]):
        ep(i, ok, fired)
    (row,) = REP.tabulate(REP.collect([tmp_path])[0], 0.3, 5)
    assert (row["n"], row["success"], row["unfired"], row["decision"]) == (2, 1, 2, "undecided")
    for i in range(4, 9):
        ep(i, True, False)
    t2 = tmp_path / "only_unfired"
    t2.mkdir()
    for p in tmp_path.glob("P5_s*"):
        e = json.loads((p / "episode.json").read_text())
        if e["setup"]["chaos"]["fired"] is False:
            (t2 / p.name).mkdir()
            (t2 / p.name / "episode.json").write_text(json.dumps(e))
    rows = REP.tabulate(REP.collect([t2])[0], 0.3, 5)
    assert rows[0]["decision"] == "unfired" and rows[0]["n"] == 0
    kf = REP.keep_file(rows, {}, 0.3, 5, [t2])
    assert kf["drop"] == {"P5": ["hand_knock_carried"]} and kf["keep"] == {}
