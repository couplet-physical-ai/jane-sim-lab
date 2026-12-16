"""Teacher survival under chaos-DR: success per (task, scenario) from a recording run, and the keep list (vla-data).

    python learning/data/chaos_dr_report.py --run ~/praxis-data/eps/chaos_dr_survey [--run ...] \\
        [--min-success 0.30] [--min-n 5] [--keep-out keep.json] [--md report.md] [--json]

Reads every ``<run>/*/episode.json`` and every ``<run>/_worker_*.jsonl`` (the worker's one line per seed). The teacher
"survives" a perturbation when the episode is a valid demonstration: ``is_episode_successful`` (robot verdict AND GT
AND clean setup AND machine_ok AND no crash), the same label aggregate.py splits _success / _failed on. Per (task,
scenario): N, successes, rate with a Wilson 95 % interval, GT-only / robot-only successes, crashes, and episode
timeouts (the worker killed record_ep: no episode.json; counted as teacher failures, the teacher did not finish).
Server start failures are infrastructure and refused draws never ran: both are listed, neither is counted; nor is a
chaos setup failure (episode.json ``chaos_invalid``: e.g. the restart pre-roll did not reach its boundary).

Episodes whose perturbation never happened (``chaos_dr.fired_of`` on ``setup.chaos`` is False: a chaos-hand trigger
that found no clear strike, ...) are listed per cell ("not fired") and not counted; a cell that never fired in
--min-n tries is dropped ("unfired").

Decision (single scenarios): keep when rate >= --min-success (default 0.30); drop when below with N >= --min-n;
"undecided" (N < --min-n) stays in the keep list so it keeps being sampled until it has the N. Compound draws ("a+b")
are reported but decide nothing. The keep file feeds ``--chaos-dr-keep`` (learning/data/chaos_dr.py): the draw pool
per task becomes the kept scenarios only (a scenario never tried in the survey is not in it).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from learning.data import chaos_dr as CD  # noqa: E402

NOMINAL = "(nominal)"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def scenario_of(e: dict) -> str:
    dr = e.get("chaos_dr")
    if dr:
        return str(dr.get("scenario"))
    if e.get("chaos"):
        return f"v1:{e['chaos']}"
    return NOMINAL


def collect(runs: list[Path]) -> tuple[dict, list[dict]]:
    """name -> outcome dict (episode.json wins over the worker line), and the uncounted lines (infra / refused)."""
    lines: dict[str, dict] = {}
    other: list[dict] = []
    for run in runs:
        for jl in sorted(run.glob("_worker_*.jsonl")):
            for raw in jl.read_text(errors="ignore").splitlines():
                try:
                    r = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not r.get("name"):
                    other.append(r)  # refused draw: nothing ran
                    continue
                lines[r["name"]] = r  # last line per episode (restarts re-run a seed without episode.json)
    out: dict[str, dict] = {}
    invalid: set = set()
    for run in runs:
        for ej in sorted(run.glob("*/episode.json")):
            try:
                e = json.loads(ej.read_text())
            except Exception:  # noqa: BLE001
                continue
            name = ej.parent.name
            dr = e.get("chaos_dr") or {}
            if e.get("chaos_invalid"):  # a chaos SETUP failure (restart pre-roll short of its boundary): the teacher never ran
                other.append({"name": name, "task": e.get("task"), "seed": e.get("seed"), "chaos_dr": dr.get("scenario"),
                              "why": "chaos_invalid", "error": e.get("chaos_invalid")})
                invalid.add(name)
                continue
            out[name] = {"name": name, "task": e.get("task"), "seed": e.get("seed"), "scenario": scenario_of(e),
                         "registry": dr.get("registry"), "registry_sha256": (dr.get("params") or {}).get("registry_sha256"),
                         "train_ok": dr.get("train_ok"), "ok": bool(e.get("is_episode_successful")),
                         "gt": e.get("success_gt") is True, "robot": bool(e.get("success_robot")), "crash": bool(e.get("error")),
                         "timeout": False, "fired": CD.fired_of((e.get("setup") or {}).get("chaos")) if dr else None}
    for name, r in lines.items():
        if name in out or name in invalid:
            continue
        if r.get("why") == "episode_timeout" or r.get("rc") == 124:
            task = r.get("task") or name.split("_s", 1)[0]
            scen = r.get("chaos_dr") or (f"v1:{r['chaos']}" if r.get("chaos") else None)
            if scen is None and "_dr-" in name:
                scen = name.split("_dr-", 1)[1]
            out[name] = {"name": name, "task": task, "seed": r.get("seed"), "scenario": scen or NOMINAL, "registry": None,
                         "registry_sha256": None, "train_ok": None, "ok": False, "gt": False, "robot": False, "crash": False, "timeout": True,
                         "fired": None}
        else:
            other.append(r)
    return out, other


def tabulate(eps: dict, min_success: float = 0.30, min_n: int = 5) -> list[dict]:
    cells: dict[tuple, list] = {}
    for e in eps.values():
        cells.setdefault((e["task"], e["scenario"]), []).append(e)
    rows = []
    for (task, scen), es_all in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        # an episode whose perturbation never happened (chaos_dr.fired_of False: e.g. a hand trigger with no clear
        # strike) tests nothing: listed, not counted (it is still a valid nominal demonstration)
        es = [e for e in es_all if e.get("fired") is not False]
        unfired = len(es_all) - len(es)
        n, k = len(es), sum(e["ok"] for e in es)
        rate = k / n if n else 0.0
        lo, hi = wilson(k, n)
        if scen == NOMINAL or scen.startswith("v1:"):
            decision = "-"
        elif "+" in scen:
            decision = "compound"
        elif n == 0 and unfired >= min_n:
            decision = "unfired"  # never happened on this task in min_n tries: not worth production time
        elif n < min_n:
            decision = "undecided"
        else:
            decision = "keep" if rate >= min_success else "drop"
        rows.append({"task": task, "scenario": scen, "n": n, "success": k, "rate": round(rate, 4), "wilson95": [round(lo, 4), round(hi, 4)],
                     "gt_only": sum(e["gt"] and not e["ok"] for e in es), "robot_only": sum(e["robot"] and not e["gt"] for e in es),
                     "crash": sum(e["crash"] for e in es), "timeout": sum(e["timeout"] for e in es), "unfired": unfired,
                     "seeds": sorted(int(e["seed"]) for e in es if e["seed"] is not None), "decision": decision})
    return rows


def keep_file(rows: list[dict], eps: dict, min_success: float, min_n: int, runs: list[Path]) -> dict:
    keep: dict[str, list] = {}
    drop: dict[str, list] = {}
    for r in rows:
        if r["decision"] in ("keep", "undecided"):
            keep.setdefault(r["task"], []).append(r["scenario"])
        elif r["decision"] in ("drop", "unfired"):
            drop.setdefault(r["task"], []).append(r["scenario"])
    regs = sorted({(e["registry"], e["registry_sha256"]) for e in eps.values() if e["registry"]}, key=str)
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": [str(r) for r in runs],
            "registries": [{"registry": a, "registry_sha256": b} for a, b in regs], "rule": f"keep rate >= {min_success} "
            f"(is_episode_successful), drop below with N >= {min_n}, undecided (N < {min_n}) kept", "min_success": min_success,
            "min_n": min_n, "keep": {k: sorted(v) for k, v in sorted(keep.items())}, "drop": {k: sorted(v) for k, v in sorted(drop.items())}}


def markdown(rows: list[dict], other: list[dict]) -> str:
    out = ["| Task | Scenario | N | Teacher success | Rate | Wilson 95% | GT only | Crash | Timeout | Not fired | Decision |",
           "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in rows:
        lo, hi = r["wilson95"]
        out.append(f"| {r['task']} | {r['scenario']} | {r['n']} | {r['success']} | {100 * r['rate']:.0f}% | {100 * lo:.0f}-{100 * hi:.0f}% "
                   f"| {r['gt_only']} | {r['crash']} | {r['timeout']} | {r.get('unfired', 0)} | {r['decision']} |")
    if other:
        why: dict[str, int] = {}
        for o in other:
            why[o.get("why") or "?"] = why.get(o.get("why") or "?", 0) + 1
        out.append("")
        out.append("Not counted: " + ", ".join(f"{k} {v}" for k, v in sorted(why.items())))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="recording run dir (episode dirs + _worker_*.jsonl); repeatable")
    ap.add_argument("--min-success", type=float, default=0.30)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--keep-out", default="", help="write the keep file (for --chaos-dr-keep)")
    ap.add_argument("--md", default="", help="write the markdown table here too")
    ap.add_argument("--json", action="store_true", help="print the rows as JSON instead of markdown")
    a = ap.parse_args(argv)
    runs = [Path(r).expanduser() for r in a.run]
    eps, other = collect(runs)
    rows = tabulate(eps, a.min_success, a.min_n)
    md = markdown(rows, other)
    print(json.dumps(rows, indent=1) if a.json else md)
    if a.md:
        Path(a.md).expanduser().write_text(md + "\n")
    if a.keep_out:
        kf = keep_file(rows, eps, a.min_success, a.min_n, runs)
        Path(a.keep_out).expanduser().write_text(json.dumps(kf, indent=1) + "\n")
        print(f"keep file: {a.keep_out} ({sum(len(v) for v in kf['keep'].values())} kept, {sum(len(v) for v in kf['drop'].values())} dropped)",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
