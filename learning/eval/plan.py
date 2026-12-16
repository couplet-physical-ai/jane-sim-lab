"""Build a batch plan (learning/eval/batch.py input) from praxis-data's hold-out list.

    python -m learning.eval.plan --task P4a --policies scripted praxis --praxis-url ws://<host>:8001/ws \
        --checkpoint r0-base [--n 20] [--chaos none dish_nudge ...] [--holdout learning/data/holdout/T1_P4a.json] \
        [--dev-seeds 0 1 2] --round 0 -o /tmp/plan.json

Every (policy, condition) pair gets the SAME hold-out entries in the same order. ``--dev-seeds`` runs the station
module's own seeded setup instead (harness checks only; never reported as hold-out results).

Tasks: P4a (T1), P1 P2 P7 (T2), P4b P4c P5 P6 (T3). The hold-out file is learning/data/holdout/<tier>_<task>.json
(every seed >= 900000, every entry for this task). T2 / T3 ``--dev-seeds`` get praxis-data's own params
(randomize.sample(task, seed, --level), as record_ep does without --params) so the episode stage and the setup match;
such specs carry ``"dev": true`` (batch.py lets them through; round.py needs --allow-dev).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import tasks as T


def plan_chaos_v2(a) -> int:
    """Every frozen chaos v2 cell (or the --task / --families subset) x every policy, same seeds and params for all."""
    from learning.chaos.v2.suite import load_frozen

    cells, params = load_frozen()
    if "vla" in a.policies and not a.vla:
        raise SystemExit("policy vla needs --vla MODEL=URL@CHECKPOINT")
    pols = [(p, v) for p0 in a.policies for (p, v) in ([("vla", parse_vla(x)) for x in a.vla] if p0 == "vla" else [(p0, None)])]
    eps = []
    for c in cells:
        if a.task not in ("all", c["task"]) or (a.families and c["family"] not in a.families):
            continue
        for seed in c["seeds"]:
            for pol, vla in pols:
                s = {"task": c["task"], "policy": pol, "seed": seed, "holdout_index": None, "params": params[f"{c['task']}:{seed}"],
                     "chaos": {"name": c["scenario"], "params": None}, "suite": "chaos_v2", "family": c["family"],
                     "train_ok": c.get("train_ok"),
                     "video": not a.no_video, "round": a.round}
                if pol == "praxis":
                    url = a.praxis_url.rstrip("/")
                    s["praxis"] = {"url": f"{url}/{a.checkpoint}" if url.endswith("/ws") else url, "checkpoint": a.checkpoint, "mapping": a.mapping}
                if vla is not None:
                    s["vla"] = vla
                eps.append(s)
    Path(a.out).write_text(json.dumps({"episodes": eps}, indent=1, default=str))
    print(f"{len(eps)} chaos v2 episodes -> {a.out}")
    return 0


def parse_vla(x: str) -> dict:
    """MODEL=URL@CHECKPOINT -> {model, url, checkpoint}; the URL selects the checkpoint (ws/<checkpoint_id>)."""
    model, _, rest = x.partition("=")
    url, _, ck = rest.rpartition("@")
    if not (model and url and ck):
        raise SystemExit(f"--vla {x!r}: want MODEL=URL@CHECKPOINT")
    url = url.rstrip("/")
    if url.endswith("/ws"):
        url = f"{url}/{ck}"
    return {"model": model, "url": url, "checkpoint": ck}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="P4a")
    ap.add_argument("--policies", nargs="+", default=["scripted"])
    ap.add_argument("--praxis-url", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--mapping", default="primary", help="the checkpoint's camera mapping (praxis-train ROUNDS.md)")
    ap.add_argument("--vla", nargs="*", default=[], metavar="MODEL=URL@CHECKPOINT",
                    help="vla-policy/1 servers for policy 'vla' (one plan entry per server), e.g. mr0=ws://127.0.0.1:8000/ws@mr0-r1")
    ap.add_argument("--n", type=int, default=0, help="first N hold-out entries (0 = all)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="only these hold-out seeds (with their hold-out params), e.g. dev seeds 900020 900021")
    ap.add_argument("--chaos", nargs="*", default=["none"], help="condition names ('none' = nominal), from learning.chaos.SCENARIOS")
    ap.add_argument("--chaos-params", default="", help="JSON {name: params} overrides")
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--dev-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--train-seeds", nargs="*", type=int, default=None,
                    help="Gate-0 / overfit replays: TRAINING seeds with the recorder's own params (randomize.sample(task, seed, "
                         "--level), P4a included), marked dev (never published)")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--horizon-s", type=float, default=None, help="override the task's Praxis/hold horizon (harness checks)")
    ap.add_argument("--level", type=int, default=1, help="T2/T3 --dev-seeds: randomize.sample level (the hold-out files are level 1)")
    ap.add_argument("--suite", default=None, choices=[None, "chaos_v2"],
                    help="a frozen suite instead of hold-out x --chaos: chaos_v2 = learning/chaos/v2/suite_cells.json (every cell's "
                         "seeds with its frozen params); --task 'all' or a task filters it, --families filters by family")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    if a.suite == "chaos_v2":
        return plan_chaos_v2(a)
    if a.task not in T.TASKS:
        raise SystemExit(f"unknown task {a.task}; known: {sorted(T.TASKS)}")
    spec_t = T.get(a.task)
    dev = a.dev_seeds is not None or a.train_seeds is not None
    if a.train_seeds is not None:  # the scene the demo was recorded in (same sampler, seed, level as record_ep)
        rz = T.randomizer()
        entries = [{"seed": s, "params": rz.sample(spec_t.rz_key or "T1", s, a.level), "index": None} for s in a.train_seeds]
    elif dev and spec_t.routine:  # T2 / T3: the recorder's own params for the seed (stage + setup must agree)
        rz = T.randomizer()
        entries = [{"seed": s, "params": rz.sample(spec_t.rz_key, s, a.level), "index": None} for s in a.dev_seeds]
    elif dev:
        entries = [{"seed": s, "params": None, "index": None} for s in a.dev_seeds]
    else:
        hs = T.load_holdout(a.task, a.holdout)
        if a.seeds:
            hs = [e for e in hs if int(e["seed"]) in set(a.seeds)]
            if len(hs) != len(set(a.seeds)):
                raise SystemExit(f"--seeds {a.seeds}: found {[int(e['seed']) for e in hs]} in the hold-out file")
        hs = hs[: a.n] if a.n else hs
        # praxis-data's entries ARE the params (randomize.sample output); older shape: {"seed", "params"}
        entries = [{"seed": int(e["seed"]), "params": e.get("params", e if "cart" in e else None), "index": i} for i, e in enumerate(hs)]
        if any(x["params"] is None for x in entries):
            raise SystemExit("hold-out entries without params")
        low = [x["seed"] for x in entries if x["seed"] < 900000]  # (load_holdout checks it too)
        if low:
            raise SystemExit(f"hold-out seeds below 900000: {low[:5]}")
    cps = json.loads(a.chaos_params) if a.chaos_params else {}
    if "vla" in a.policies and not a.vla:
        raise SystemExit("policy vla needs --vla MODEL=URL@CHECKPOINT")
    pols = [(p, v) for p0 in a.policies for (p, v) in ([("vla", parse_vla(x)) for x in a.vla] if p0 == "vla" else [(p0, None)])]
    eps = []
    for cond in a.chaos:
        for e in entries:
            for pol, vla in pols:
                s = {"task": a.task, "policy": pol, "seed": e["seed"], "holdout_index": e["index"], "params": e["params"],
                     "chaos": None if cond == "none" else {"name": cond, "params": cps.get(cond)}, "video": not a.no_video, "round": a.round}
                if a.horizon_s:
                    s["horizon_s"] = a.horizon_s
                if dev and (spec_t.routine or a.train_seeds is not None):
                    s["dev"] = True
                if pol == "praxis":
                    if not a.praxis_url or not a.checkpoint:
                        raise SystemExit("praxis needs --praxis-url and --checkpoint")
                    url = a.praxis_url.rstrip("/")
                    if url.endswith("/ws"):  # adapter-bank bridge: the URL selects the checkpoint (ws/<checkpoint_id>)
                        url = f"{url}/{a.checkpoint}"
                    s["praxis"] = {"url": url, "checkpoint": a.checkpoint, "mapping": a.mapping}
                if vla is not None:
                    s["vla"] = vla
                eps.append(s)
    Path(a.out).write_text(json.dumps({"episodes": eps}, indent=1, default=str))
    print(f"{len(eps)} episodes -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
