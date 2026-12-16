"""The frozen chaos v2 suite: which (scenario, task) cells, which seeds, which params (vla-bench).

    python -m learning.chaos.v2.suite --list                 # cells + seeds (from the registry and the allocation rule)
    python -m learning.chaos.v2.suite --freeze               # write suite_cells.json + suite_params.json (frozen params)
    python -m learning.eval.plan ... --suite chaos_v2 [--families hand sensing] [--tasks P4a]   (plan.py reads the frozen files)

Allocation rule (pre-registered, independent of every result): per family, ``CELLS_PER_FAMILY`` (scenario, task) cells
of ``K`` seeds each. The family's scenarios (sorted by name) take turns; each turn a scenario takes the applicable task
the family has the fewest cells on so far (ties: TASK_ORDER rotated by the scenario's index), never the same pair twice,
until the family has its cells (or runs out of pairs). Seeds are numbered 910000 + i in the order (family, scenario,
task, k). Params = ``randomize.sample(task_key, seed, level=1)`` written once into
suite_params.json at the freeze (later randomize changes cannot move the suite). The freeze also records the scenario
code hash (sha256 of every learning/chaos/v2/*.py) so a changed scenario is detected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import FAMILIES, SCENARIOS, SEED_BASE

HERE = Path(__file__).resolve().parent
CELLS_JSON = HERE / "suite_cells.json"
PARAMS_JSON = HERE / "suite_params.json"
K = 2
CELLS_PER_FAMILY = 16  # 32 episodes per family per policy (~190 per policy for 6 families): bench capacity (Nov 14)
TASK_ORDER = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")):
        if f.name == "suite.py" or f.name.startswith("test_"):  # tests are not scenario code
            continue
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def family_pairs(fam: str) -> list[tuple[str, str]]:
    """The family's (scenario, task) cells by the allocation rule (see the module docstring)."""
    names = sorted(n for n, sc in SCENARIOS.items() if sc.family == fam)
    count = {t: 0 for t in TASK_ORDER}
    taken: set = set()
    out: list[tuple[str, str]] = []
    progress = True
    while len(out) < CELLS_PER_FAMILY and progress:
        progress = False
        for j, n in enumerate(names):
            if len(out) >= CELLS_PER_FAMILY:
                break
            rot = TASK_ORDER[j % len(TASK_ORDER):] + TASK_ORDER[: j % len(TASK_ORDER)]
            free = [t for t in rot if t in SCENARIOS[n].tasks and (n, t) not in taken]
            if not free:
                continue
            t = min(free, key=lambda x: (count[x], rot.index(x)))  # the family's least-covered task, rotation breaks ties
            taken.add((n, t))
            count[t] += 1
            out.append((n, t))
            progress = True
    return sorted(out, key=lambda p: (p[0], TASK_ORDER.index(p[1])))


def build_cells() -> list[dict]:
    cells, i = [], 0
    for fam in FAMILIES:
        for name, t in family_pairs(fam):
            sc = SCENARIOS[name]
            seeds = list(range(SEED_BASE + i, SEED_BASE + i + K))
            i += K
            cells.append({"family": fam, "scenario": f"v2:{name}", "task": t, "seeds": seeds, "train_ok": sc.train_ok,
                          "severity": sc.severity})
    return cells


def load_frozen() -> tuple[list[dict], dict]:
    if not CELLS_JSON.exists() or not PARAMS_JSON.exists():
        raise SystemExit("chaos v2 suite is not frozen (no suite_cells.json / suite_params.json)")
    cells = json.loads(CELLS_JSON.read_text())
    params = json.loads(PARAMS_JSON.read_text())
    import os

    frozen, now = cells["meta"]["code_hash"], code_hash()
    if frozen != now and os.environ.get("VLA_CHAOS_V2_ALLOW_CHANGED") != "1":
        raise SystemExit(f"chaos v2 scenario code changed since the freeze (code_hash {now} != frozen {frozen}): a change "
                         "voids the suite for every policy (README Freeze); refusing to plan")
    # BAKEOFF A18: the frozen params are covered too (sha256 of their canonical JSON, recorded at the freeze)
    want, have = cells["meta"].get("params_sha256"), params_sha256(params)
    if want != have:
        raise SystemExit(f"chaos v2 suite_params.json does not match the freeze (params_sha256 {have} != frozen {want}; a "
                         "pre-A18 freeze has none): refusing to plan")
    return cells["cells"], params


def params_sha256(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()[:16]


def eval_params(task: str, seed: int) -> dict:
    """randomize.sample(task_key, seed, 1) for an evaluation seed; refuses unless it samples like the hold-out (A18:
    nominal Praxis views, hold-out placement ranges)."""
    from learning.data import randomize as R

    p = R.sample("T1" if task == "P4a" else task, seed, 1)
    if p.get("split") != "holdout":
        raise SystemExit(f"{task}:{seed} samples as split={p.get('split')!r}, not like the hold-out (randomize EVAL_SEEDS, A18)")
    return p


TRAIN_OK_JSON = HERE / "train_ok.json"


def check_train_ok() -> None:
    """The seen/unseen split is FINAL (train_ok.json, 2026-11-15, before vla-data's chaos-DR recording): the registry must
    match it exactly; a scenario added later must be unseen."""
    from learning.chaos.v2 import SCENARIOS

    fz = json.loads(TRAIN_OK_JSON.read_text())
    ok, no = set(fz["train_ok"]), set(fz["unseen"])
    bad = [n for n, s in SCENARIOS.items() if bool(getattr(s, "train_ok", False)) != (n in ok)]
    gone = sorted(ok - set(SCENARIOS))
    if bad or gone:
        raise SystemExit(f"train_ok differs from the frozen split train_ok.json: flipped {sorted(bad)}, missing {gone}")
    new = sorted(set(SCENARIOS) - ok - no)
    if new:
        print(f"note: scenarios added after the train_ok freeze (unseen): {new}")


def freeze() -> dict:
    import sys

    sys.path.insert(0, str(HERE.parents[2]))
    check_train_ok()
    cells = build_cells()
    params = {}
    for c in cells:
        for s in c["seeds"]:
            params[f"{c['task']}:{s}"] = eval_params(c["task"], s)
    params = json.loads(json.dumps(params, default=str))
    meta = {"code_hash": code_hash(), "params_sha256": params_sha256(params), "k": K, "cells_per_family": CELLS_PER_FAMILY, "n_cells": len(cells),
            "n_episodes": sum(len(c["seeds"]) for c in cells),
            "per_family": {f: sum(len(c["seeds"]) for c in cells if c["family"] == f) for f in FAMILIES}}
    CELLS_JSON.write_text(json.dumps({"meta": meta, "cells": cells}, indent=1))
    PARAMS_JSON.write_text(json.dumps(params, indent=0, default=str))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--refreeze-params", action="store_true",
                    help="BAKEOFF A18: keep the frozen cells + code hash, regenerate the params (eval seeds sampled like the "
                         "hold-out) and record their params_sha256")
    a = ap.parse_args(argv)
    if a.freeze:
        print(json.dumps(freeze(), indent=1))
        return 0
    if a.refreeze_params:
        cj = json.loads(CELLS_JSON.read_text())
        params = {f"{c['task']}:{s}": eval_params(c["task"], s) for c in cj["cells"] for s in c["seeds"]}
        params = json.loads(json.dumps(params, default=str))
        cj["meta"]["params_sha256"] = params_sha256(params)
        cj["meta"]["params_refrozen"] = "BAKEOFF A18 (eval seeds sampled like the hold-out)"
        CELLS_JSON.write_text(json.dumps(cj, indent=1))
        PARAMS_JSON.write_text(json.dumps(params, indent=0, default=str))
        print(json.dumps(cj["meta"], indent=1))
        return 0
    cells = build_cells()
    for c in cells:
        print(f"{c['family']:9s} {c['scenario']:36s} {c['task']:4s} {c['seeds'][0]}..{c['seeds'][-1]} train_ok={c['train_ok']}")
    per = {f: sum(len(c["seeds"]) for c in cells if c["family"] == f) for f in FAMILIES}
    per_task = {t: sum(len(c["seeds"]) for c in cells if c["task"] == t) for t in TASK_ORDER}
    print("per task", per_task)
    print(f"{len(cells)} cells, {sum(len(c['seeds']) for c in cells)} episodes per policy; per family {per}; code {code_hash()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
