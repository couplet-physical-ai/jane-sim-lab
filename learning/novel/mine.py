"""L3 step 1: mine the L2 log. Every question the LLM (Jev) answered, with what the robot saw, what Jev said, what
the robot did next and how it ended, plus every L1 answer (for audits). Writes the round's dataset + a digest the L3
agent reads.

    python -m learning.novel.mine RUN_DIR [RUN_DIR ...] -o runs/robo-novel/l3/r0 [--hide-conditions]

Outputs:
  calls.jsonl      one row per question (kind monitor/accept/decide/hold, src l1/l2, the answer, frame paths, sensors,
                   stage, failure reason, withheld ids, what came next, row outcome)
  episodes.jsonl   one row per episode (task, seed, pool, success, failure mode, attempts, Jev/L1 accounting)
  digest.md        clusters of decision points (task x failure kind x Jev action) with next-attempt outcomes, accept asks
                   (check text, readings, Jev's GO_ON, outcome), pause stats, hurts
Condition names (chaos scenario ids) are replaced by an opaque hash with --hide-conditions (the agent never sees the
chaos definitions; it sees what the robot saw and the outcome).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def _cond_id(c: str, hide: bool) -> str:
    if not hide or c == "nominal":
        return c
    return "cond-" + hashlib.sha1(c.encode()).hexdigest()[:6]


def failure_kind(reason: str) -> str:
    """A coarse, text-only key for the routine's own failure reason (numbers stripped)."""
    r = str(reason or "").lower()
    m = re.match(r"withheld:([\w.]+):", r)
    if m:
        return "withheld:" + m.group(1)
    r = re.sub(r"[-+]?\d+(\.\d+)?", "#", r)
    r = re.sub(r"\s+", " ", r).strip()
    return r[:70] or "(no reason)"


def episode_dirs(roots: list[str]) -> list[Path]:
    out = []
    for r in roots:
        out += [p.parent for p in Path(r).glob("**/result.json")]
    return sorted(set(out))


def mine(roots: list[str], out: Path, hide: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    calls_f = open(out / "calls.jsonl", "w")
    eps_f = open(out / "episodes.jsonl", "w")
    clusters = defaultdict(lambda: Counter())
    accepts = defaultdict(lambda: Counter())
    acc_rows = []
    totals = Counter()
    n_ep = 0
    for d in episode_dirs(roots):
        try:
            r = json.loads((d / "result.json").read_text())
        except Exception:  # noqa: BLE001
            continue
        if not r.get("valid", True):
            continue
        hr = (r.get("hook_results") or {})
        h = hr.get("crystal") or hr.get("jev") or {}
        succ = bool(r.get("success_referee", r.get("success_gt")))
        cond = _cond_id(str(r.get("condition") or "nominal"), hide)
        key = {"task": r["task"], "cond": cond, "seed": r["seed"], "dir": str(d)}
        atts = h.get("attempts") or []
        ep = {**key, "success": succ, "failure_mode": r.get("failure_mode_referee") or r.get("failure_mode"),
              "attempts": [{k: a.get(k) for k in ("n", "success", "reason", "jev_next", "reflex_run", "vary")} for a in atts],
              "withheld_fired": [w.get("id") for w in h.get("withheld_fired") or []],
              "questions": h.get("questions"), "events": h.get("events"), "llm_calls": h.get("llm_calls", h.get("calls")),
              "library": h.get("library"), "l2": h.get("l2"), "sim_s": r.get("sim_s"), "wall_s": r.get("wall_s")}
        eps_f.write(json.dumps(ep) + "\n")
        n_ep += 1
        totals["episodes"] += 1
        totals["success"] += succ
        calls = []
        cf = d / "jev_calls.jsonl"
        if cf.exists():
            calls = [json.loads(x) for x in cf.read_text().splitlines() if x.strip()]
        n_dec = 0
        for c in calls:
            c = dict(c)
            c.update(key)
            c["row_success"] = succ
            c.setdefault("src", "l2")
            if c["kind"] == "decide":
                # what happened next: the attempt after this decision point
                n_dec += 1
                nxt = atts[n_dec] if n_dec < len(atts) else None
                c["next_attempt"] = None if nxt is None else {"success": nxt.get("success"), "reason": nxt.get("reason")}
                fk = failure_kind(c.get("failure", ""))
                c["failure_kind"] = fk
                ch = c.get("choice") or "?"
                clusters[(r["task"], fk)][f"{c['src']}:{ch}"] += 1
                clusters[(r["task"], fk)][f"{c['src']}:{ch}:next_ok" if (nxt or {}).get("success") else f"{c['src']}:{ch}:next_fail"] += 1
                clusters[(r["task"], fk)]["row_ok" if succ else "row_fail"] += 1
            if c["kind"] == "accept":
                ak = f"{c.get('id')}|{failure_kind(c.get('check', ''))[:50]}"
                accepts[(r["task"], ak)][f"{c['src']}:{'GO_ON' if c.get('go_on') else 'STOP'}"] += 1
                accepts[(r["task"], ak)]["row_ok" if succ else "row_fail"] += 1
                acc_rows.append({"task": r["task"], "id": c.get("id"), "check": c.get("check"), "p_go_on": c.get("p_go_on"),
                                 "go_on": c.get("go_on"), "src": c["src"], "row_success": succ,
                                 "door_mm": ((c.get("sensors") or {}).get("furnace_door_lift_mm"))})
            totals[f"q:{c['kind']}:{c['src']}"] += 1
            calls_f.write(json.dumps(c, default=str) + "\n")
    calls_f.close()
    eps_f.close()
    # digest
    L = [f"# L2 log digest ({out})", "", f"episodes {totals['episodes']}, success {totals['success']}", "",
         "## questions by kind / source", ""]
    L += [f"- {k[2:]}: {v}" for k, v in sorted(totals.items()) if k.startswith("q:")]
    L += ["", "## decision points (task | failure kind): answers and next-attempt outcomes", "",
          "| task | failure kind | counts |", "|---|---|---|"]
    for (t, fk), c in sorted(clusters.items(), key=lambda x: -sum(v for k, v in x[1].items() if k.count(":") == 1)):
        L.append(f"| {t} | {fk} | {', '.join(f'{k} {v}' for k, v in sorted(c.items()))} |")
    L += ["", "## inline accept asks (task | id | check kind)", "", "| task | ask | counts |", "|---|---|---|"]
    for (t, ak), c in sorted(accepts.items()):
        L.append(f"| {t} | {ak} | {', '.join(f'{k} {v}' for k, v in sorted(c.items()))} |")
    (out / "digest.md").write_text("\n".join(L) + "\n")
    (out / "accepts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in acc_rows))
    return {"episodes": n_ep, **totals}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--show-conditions", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(mine(a.runs, Path(a.out), hide=not a.show_conditions), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
