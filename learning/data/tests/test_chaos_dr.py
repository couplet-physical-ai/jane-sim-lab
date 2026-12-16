"""Offline tests of chaos-DR recording (no Isaac, no video decode): learning/data/chaos_dr.py, the record_ep / worker
glue, aggregate.py's episode metadata and refusal rule, chaos_dr_report.py.

    PYTHONPATH=. python -m pytest -q learning/data/tests
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from learning.data import aggregate as A  # noqa: E402
from learning.data import chaos_dr as CD  # noqa: E402
from learning.data import chaos_dr_report as REP  # noqa: E402
from learning.data import randomize as R  # noqa: E402
from learning.data.tests import fake_chaos_registry as FAKE  # noqa: E402

REG = "learning.data.tests.fake_chaos_registry"
TRAIN = ("fake_bump", "fake_slip")


def drawn_names(task, seeds, **kw):
    return [CD.draw(task, s, REG, **kw)[0] for s in seeds]


# ---------------------------------------------------------------------------------------------- determinism
def test_draw_is_deterministic_per_seed():
    for s in (3000, 3001, 4567, 899999):
        assert CD.draw("T1", s, REG) == CD.draw("T1", s, REG)
        assert CD.draw("T1", s, REG, compound=0.5) == CD.draw("T1", s, REG, compound=0.5)
    names = drawn_names("T1", range(3000, 3200))
    assert set(names) == set(TRAIN)  # both train_ok scenarios drawn, never the held-out one
    # families are drawn uniformly (2 families here): roughly balanced
    assert 60 < names.count("fake_bump") < 140


def test_draw_records_reproduction_keys():
    name, p = CD.draw("T1", 3017, REG)
    assert p["registry"] == REG and len(p["registry_sha256"]) == 64
    assert p["seed"] == 3017 and p["task"] == "T1" and p["split"] == "train" and p["train_ok"] is True
    (sc,) = p["scenarios"]
    assert sc["name"] == name and sc["rng_stage"] == [name, 3017] and sc["rng_run"] == [name + ":run", 3017]
    assert sc["ranges"] == json.loads(json.dumps(FAKE.SCENARIOS[name].params))
    assert p["pick"]["pool"] == list(TRAIN) and json.loads(json.dumps(p)) == p  # JSON-clean


def test_single_draw_runs_exactly_the_scenarios_own_streams():
    """chaos-DR scenario X on seed s == what --chaos X would run on s: the scenario's own rng on the RECORDING seed."""
    seed = next(s for s in range(3000, 3100) if CD.draw("T1", s, REG)[0] == "fake_bump")
    d = CD.build(*CD.draw("T1", seed, REG))
    params = R.sample("T1", seed, 1)
    ov = d.scenario.server_overrides(params)
    info = d.scenario.setup(None, None, d.scenario_rng(d.scenario.name + ":run", seed), d.apply_overrides(params, ov))
    want = round(float(FAKE.scenario_rng("fake_bump:run", seed).uniform(1.0, 2.5)), 4)
    assert info["t_fire"] == want and 1.0 <= want <= 2.5
    # the magnitude differs across recording seeds (randomised within the documented range)
    other = next(s for s in range(seed + 1, seed + 200) if CD.draw("T1", s, REG)[0] == "fake_bump")
    assert round(float(FAKE.scenario_rng("fake_bump:run", other).uniform(1.0, 2.5)), 4) != want


# ---------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("fams", [["fake_hand"], ["hand"], ["bump", "hand"]])
def test_refuses_held_out_scenarios(fams):
    with pytest.raises(CD.ChaosDRRefused, match="not train_ok"):
        CD.draw("T1", 3000, REG, fams)


def test_refuses_unknown_family():
    with pytest.raises(CD.ChaosDRRefused, match="no scenario or family"):
        CD.draw("T1", 3000, REG, ["nope"])


@pytest.mark.parametrize("seed", [900000, 900049, 910000, 919999, 920500, 930000, 10**7])
def test_refuses_holdout_and_reserved_seeds_even_in_dev(seed):
    for kw in ({}, {"dev": True}, {"allow_eval_suite_for_dev": True}):
        with pytest.raises(CD.ChaosDRRefused, match="hold-out"):
            CD.draw("T1", seed, REG, **kw)


@pytest.mark.parametrize("seed", [0, 5, 999, 1000, 2999, -1])
def test_production_seeds_are_3000_to_899999(seed):
    with pytest.raises(CD.ChaosDRRefused):
        CD.draw("T1", seed, REG)
    assert CD.draw("T1", 3000, REG)[1]["split"] == "train"


def test_dev_mode_is_dev_seeds_only():
    assert CD.draw("T1", 5, REG, dev=True)[1]["split"] == "dev"
    for s in (1000, 3000):
        with pytest.raises(CD.ChaosDRRefused, match="dev seeds"):
            CD.draw("T1", s, REG, dev=True)


def test_eval_suite_v1_refused_unless_dev_flag():
    for s in (3000, 5):
        with pytest.raises(CD.ChaosDRRefused, match="EVAL suite"):
            CD.draw("T1", s, "learning.chaos")
        with pytest.raises(CD.ChaosDRRefused, match="EVAL suite"):
            CD.draw("T1", s, "learning.chaos", dev=True)
    with pytest.raises(CD.ChaosDRRefused, match="dev seeds"):
        CD.draw("T1", 3000, "learning.chaos", allow_eval_suite_for_dev=True)
    name, p = CD.draw("T1", 5, "learning.chaos", allow_eval_suite_for_dev=True)
    import learning.chaos as v1

    assert name in v1.SCENARIOS and p["eval_suite"] is True and p["train_ok"] is False and p["split"] == "dev"
    with pytest.raises(CD.ChaosDRRefused, match="no train_ok scenario applies to P1"):  # v1 is T1-only
        CD.draw("P1", 5, "learning.chaos", allow_eval_suite_for_dev=True)


def test_scenario_without_train_ok_or_task_declaration_is_never_drawn():
    mod = SimpleNamespace(__name__="fake_undeclared", __file__=None, SCENARIOS={
        "a": SimpleNamespace(name="a", tasks=None),                 # no train_ok
        "b": SimpleNamespace(name="b", train_ok=True),              # no tasks / applies_to
        "c": SimpleNamespace(name="c", train_ok=True, applies_to=lambda t: t == "P2")})
    with pytest.raises(CD.ChaosDRRefused, match="no train_ok scenario applies"):
        CD.draw("T1", 3000, mod)
    assert CD.draw("P2", 3000, mod)[0] == "c"
    with pytest.raises(CD.ChaosDRRefused, match="not train_ok"):
        CD.draw("P2", 3000, mod, ["a"])


# ---------------------------------------------------------------------------------------------- applicability
def test_per_task_applicability():
    assert set(drawn_names("P2", range(3000, 3060))) == {"fake_bump"}  # fake_slip is T1 / P1 only
    assert set(drawn_names("P1", range(3000, 3100))) == set(TRAIN)
    with pytest.raises(CD.ChaosDRRefused, match="no train_ok scenario applies to P2"):
        CD.draw("P2", 3000, REG, ["surface"])
    assert set(drawn_names("T1", range(3000, 3050), families=["surface"])) == {"fake_slip"}


def test_keep_list_narrows_the_pool():
    keep = {"T1": ["fake_bump"]}
    assert set(drawn_names("T1", range(3000, 3050), keep=keep)) == {"fake_bump"}
    with pytest.raises(CD.ChaosDRRefused, match="keep list"):
        CD.draw("P2", 3000, REG, keep=keep)


# ---------------------------------------------------------------------------------------------- compound
def test_compound_mode():
    for s in range(3000, 3040):
        single = CD.draw("T1", s, REG)[0]
        name, p = CD.draw("T1", s, REG, compound=1.0)
        assert p["mode"] == "compound" and name.split("+")[0] == single and set(name.split("+")) == set(TRAIN)
        assert [x["name"] for x in p["scenarios"]] == name.split("+")
    assert all("+" not in n for n in drawn_names("T1", range(3000, 3040)))  # off by default
    name, p = CD.draw("P2", 3000, REG, compound=1.0)  # only one family applies to P2: single, with a note
    assert name == "fake_bump" and p["mode"] == "single" and "note" in p


def test_compound_runs_both_hook_sets():
    seed = 3001
    d = CD.build(*CD.draw("T1", seed, REG, compound=1.0))
    scen = d.scenario
    assert isinstance(scen, CD.Compound) and scen.train_ok is True
    params = R.sample("T1", seed, 1)
    FAKE.CALLS.clear()
    ov = scen.server_overrides(params)
    assert ov["chaos"] == scen.name.replace("+", "__") and ov["env"] == {"FAKE_SLIP": "1"}
    assert 0.10 <= ov["ball"]["static_mu"] <= 0.20 and ov["ball"]["mass_kg"] == params["ball"]["mass_kg"]
    p_eff = d.apply_overrides(params, ov)
    info = scen.setup(None, None, None, p_eff)
    assert set(info["parts"]) == set(TRAIN)
    bump_t = round(float(FAKE.scenario_rng("fake_bump:run", seed).uniform(1.0, 2.5)), 4)
    assert info["parts"]["fake_bump"]["t_fire"] == bump_t
    for t in np.arange(0, 3.0, 1 / 30):
        scen.tick(None, float(t))
    scen.before_score(None)
    assert scen.plan["fake_bump"]["fired_at_s"] >= bump_t and scen.plan["fake_slip"]["static_mu"] == ov["ball"]["static_mu"]
    kinds = [c[1] for c in FAKE.CALLS]
    assert kinds.count("server_overrides") == 2 and kinds.count("setup") == 2 and kinds.count("before_score") == 2
    assert [c[0] for c in FAKE.CALLS if c[1] == "before_score"] == list(reversed(d.name.split("+")))


def test_build_refuses_changed_registry_and_mismatched_name():
    name, p = CD.draw("T1", 3000, REG)
    with pytest.raises(CD.ChaosDRRefused, match="source changed"):
        CD.build(name, {**p, "registry_sha256": "0" * 64})
    with pytest.raises(CD.ChaosDRRefused, match="does not match"):
        CD.build("fake_hand", p)


# ---------------------------------------------------------------------------------------------- runner glue
def _args(**kw):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chaos", default="")
    CD.add_args(ap)
    a = ap.parse_args([])
    a.__dict__.update(kw)
    return a


def test_worker_passthrough_round_trips():
    a = _args(chaos_dr=REG + ":bump,surface", chaos_dr_compound=0.25, chaos_dr_keep="/tmp/k.json", chaos_dr_dev=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--chaos", default="")
    CD.add_args(ap)
    b = ap.parse_args(CD.passthrough(a))
    assert vars(a) == vars(b)
    assert CD.passthrough(_args()) == []


def test_from_args_rules():
    assert CD.from_args("T1", 3000, _args()) is None
    with pytest.raises(CD.ChaosDRRefused, match="exclusive"):
        CD.from_args("T1", 3000, _args(chaos="nudge_ball", chaos_dr=REG))
    with pytest.raises(CD.ChaosDRRefused, match="without --chaos-dr"):
        CD.from_args("T1", 5, _args(allow_eval_suite_for_dev=True))
    assert CD.from_args("T1", 3000, _args(chaos_dr=REG + ":surface")).name == "fake_slip"


def test_record_ep_chaos_for(tmp_path):
    rec = pytest.importorskip("learning.data.record_ep")
    params = R.sample("T1", 3001, 1)
    a = _args(task="T1", seed=3001, out=str(tmp_path), chaos_dr=REG + ":surface")
    scen, rng_fn, p_eff, drawn = rec.chaos_for(a, params)
    assert scen.name == "fake_slip" and drawn.record["train_ok"] is True
    assert p_eff["ball"]["static_mu"] != params["ball"]["static_mu"] and 0.10 <= p_eff["ball"]["static_mu"] <= 0.20
    (tmp_path / "chaos_dr.json").write_text(json.dumps({"scenario": drawn.name, "params": drawn.params}))
    rec.chaos_for(a, params)  # the worker's staged draw matches
    (tmp_path / "chaos_dr.json").write_text(json.dumps({"scenario": "fake_bump", "params": drawn.params}))
    with pytest.raises(CD.ChaosDRRefused, match="differs"):
        rec.chaos_for(a, params)
    # --chaos (v1 eval) unchanged: the v1 scenario, v1's rng, v1's overrides; no chaos_dr
    import learning.chaos as v1

    b = _args(task="T1", seed=900003, out=str(tmp_path / "v1"), chaos="cart_offset")
    scen, rng_fn, p_eff, drawn = rec.chaos_for(b, R.sample("T1", 900003, 1))
    assert scen is v1.SCENARIOS["cart_offset"] and rng_fn is v1.scenario_rng and drawn is None
    assert p_eff["cart"] != R.sample("T1", 900003, 1)["cart"]
    assert rec.chaos_for(_args(task="T1", seed=3001, out=str(tmp_path)), params) == (None, None, params, None)


# ---------------------------------------------------------------------------------------------- aggregate round trip
def fake_episode(task, seed, drawn=None, chaos=None, ok=True):
    params = R.sample(task, seed, 1)
    e = {"task": task, "phase": R.TASKS[task]["phase"], "seed": seed, "level": 1, "split": R.split_of(seed),
         "prompt": params["prompt"], "chaos": chaos, **CD.episode_fields(drawn, chaos), "stage": "x.usda",
         "success_robot": ok, "success_gt": ok, "setup_ok": True, "is_episode_successful": ok, "error": "",
         "verdict": {"success": ok}, "gt": {"success": ok}, "setup": {"chaos": getattr(drawn and drawn.scenario, "plan", {})},
         "params": params, "subtasks": R.TASKS[task]["subtasks"], "subtask_bounds": {}, "rec": {"renders_per_row": 1}, "rec_t0": 0.0}
    return json.loads(json.dumps(e, default=float))  # as written to / read from episode.json


def test_metadata_round_trip_through_aggregate_episode_line():
    d = CD.build(*CD.draw("T1", 3005, REG, compound=1.0))
    e = fake_episode("T1", 3005, d)
    line = json.loads(json.dumps(A.episode_line(7, e, 120, "T1_s3005_l1_dr-x")))
    assert line["chaos_dr"] == json.loads(json.dumps(d.record)) and line["perturbed"] is True and line["chaos"] is None
    assert line["chaos_dr"]["scenario"] == d.name and line["chaos_dr"]["registry"] == REG and line["chaos_dr"]["train_ok"] is True
    # reproducible from the dataset metadata alone
    again = CD.build(line["chaos_dr"]["scenario"], line["chaos_dr"]["params"])
    assert again.name == d.name and again.params == line["chaos_dr"]["params"]
    nominal = A.episode_line(0, fake_episode("T1", 3005), 120, "n")
    assert nominal["chaos_dr"] is None and nominal["perturbed"] is False
    legacy = {k: v for k, v in fake_episode("T1", 900001, chaos="nudge_ball").items() if k not in ("chaos_dr", "perturbed")}
    assert A.episode_line(0, legacy, 120, "v1")["perturbed"] is True  # old episode.json: derived from chaos


def test_aggregate_refusal_rule():
    d = CD.build(*CD.draw("T1", 3005, REG))
    assert A.refusal(fake_episode("T1", 3005, d), 120, set(), None, 102) is None
    assert A.refusal(fake_episode("T1", 3005, d, ok=False), 120, set(), None, 102) is None  # -> _failed, same as nominal
    dev = CD.build(*CD.draw("T1", 5, "learning.chaos", allow_eval_suite_for_dev=True))
    assert A.refusal(fake_episode("T1", 5, dev), 120, set(), None, 102) == "split dev"
    forged = fake_episode("T1", 3005, d)
    forged["chaos_dr"]["train_ok"] = False
    assert A.refusal(forged, 120, set(), None, 102) == "chaos_dr not train_ok"
    assert A.refusal(fake_episode("T1", 3005, d), 120, {3005}, None, 102).startswith("split")
    assert A.refusal(fake_episode("T1", 3005, d), 50, set(), None, 102) == "50 rows"


def test_write_dataset_carries_chaos_dr(tmp_path):
    """aggregate.write_dataset end to end on 3-row fake episodes (empty mp4 placeholders, no video verification)."""
    eps = []
    for i, seed in enumerate((3005, 3006)):
        d = CD.build(*CD.draw("T1", seed, REG)) if i == 0 else None
        ep = tmp_path / f"ep{i}"
        (ep / "videos").mkdir(parents=True)
        n = 3
        vec = lambda k: pa.array([np.zeros(k, np.float32).tolist()] * n, pa.list_(pa.float32()))  # noqa: E731
        pq.write_table(pa.table({"timestamp": pa.array(np.arange(n, dtype=np.float32) / 15), "observation.state": vec(14), "action": vec(14)}),
                       ep / "rows.parquet")
        for v in A.VIEWS:
            (ep / "videos" / f"{v}.mp4").write_bytes(b"")
        (ep / "episode.json").write_text(json.dumps(fake_episode("T1", seed, d)))
        eps.append(A.load_episode(ep))
    res = A.write_dataset(eps, tmp_path / "ds", "t1_chaos_dr_test", True, verify_videos=False)
    assert res["episodes"] == 2
    lines = [json.loads(x) for x in (tmp_path / "ds/meta/episodes.jsonl").read_text().splitlines()]
    assert lines[0]["perturbed"] is True and lines[0]["chaos_dr"]["params"]["seed"] == 3005
    assert lines[1]["perturbed"] is False and lines[1]["chaos_dr"] is None
    assert json.loads((tmp_path / "ds/meta/info.json").read_text())["praxis_data"]["perturbed_episodes"] == 1


# ---------------------------------------------------------------------------------------------- survival report
def test_survival_report(tmp_path):
    run = tmp_path / "run"
    lines = []
    outcomes = {"fake_bump": [True, True, False, True, True, False], "fake_slip": [False, False, False, True, False, False]}
    seed = 3000
    for scen, oks in outcomes.items():
        for ok in oks:
            while CD.draw("T1", seed, REG)[0] != scen:
                seed += 1
            d = CD.build(*CD.draw("T1", seed, REG))
            name = f"T1_s{seed}_l1_dr-{scen}"
            (run / name).mkdir(parents=True)
            (run / name / "episode.json").write_text(json.dumps(fake_episode("T1", seed, d, ok=ok)))
            lines.append({"seed": seed, "task": "T1", "name": name, "chaos_dr": scen, "rc": 0 if ok else 1, "why": ""})
            seed += 1
    lines += [{"seed": 4000, "task": "P2", "name": "P2_s4000_l1_dr-fake_bump", "chaos_dr": "fake_bump", "rc": 124, "why": "episode_timeout"},
              {"seed": 4001, "task": "P2", "name": "P2_s4001_l1_dr-fake_bump", "chaos_dr": "fake_bump", "rc": None, "why": "server_start_failed"},
              {"seed": 900000, "task": "T1", "name": None, "rc": None, "why": "chaos_dr_refused"}]
    (run / "_worker_box_8781.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    eps, other = REP.collect([run])
    rows = {(r["task"], r["scenario"]): r for r in REP.tabulate(eps, 0.30, 5)}
    assert rows[("T1", "fake_bump")]["n"] == 6 and rows[("T1", "fake_bump")]["success"] == 4 and rows[("T1", "fake_bump")]["decision"] == "keep"
    assert rows[("T1", "fake_slip")]["rate"] == round(1 / 6, 4) and rows[("T1", "fake_slip")]["decision"] == "drop"
    assert rows[("P2", "fake_bump")]["timeout"] == 1 and rows[("P2", "fake_bump")]["decision"] == "undecided"
    assert sorted(o["why"] for o in other) == ["chaos_dr_refused", "server_start_failed"]
    keep_path = tmp_path / "keep.json"
    assert REP.main(["--run", str(run), "--keep-out", str(keep_path)]) == 0
    kf = json.loads(keep_path.read_text())
    assert kf["keep"] == {"P2": ["fake_bump"], "T1": ["fake_bump"]} and kf["drop"] == {"T1": ["fake_slip"]}
    assert kf["registries"][0]["registry"] == REG
    keep = CD.load_keep(keep_path)
    assert set(drawn_names("T1", range(3000, 3040), keep=keep)) == {"fake_bump"}
    lo, hi = REP.wilson(4, 6)
    assert lo < 4 / 6 < hi
