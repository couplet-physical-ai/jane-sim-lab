"""Benchmark statistics: Wilson 95% interval, per-cell aggregation, markdown tables. Pure Python + stdlib (runs anywhere)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (proportions, 0..1). n = 0 gives (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def cell_key(r: dict) -> tuple:
    return (r.get("tier"), r.get("task"), r.get("condition") or "nominal", r.get("policy"), r.get("checkpoint") or "-")


def aggregate(rows: list[dict]) -> list[dict]:
    """One cell per (tier, task, condition, policy, checkpoint). ``valid`` rows only (infra failures are listed,
    not scored). Success = the row's ``success`` (scripted: robot verdict AND ground truth; Praxis: ground truth)."""
    cells: dict[tuple, list] = defaultdict(list)
    for r in rows:
        cells[cell_key(r)].append(r)
    out = []
    for key, rs in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        valid = [r for r in rs if r.get("valid", True)]
        n, k = len(valid), sum(bool(r.get("success")) for r in valid)
        k_gt = sum(bool(r.get("success_gt")) for r in valid)
        k_strict = sum(bool(r.get("success_strict")) for r in valid)
        lo, hi = wilson(k, n)
        fails = Counter(r.get("failure_mode") or "unknown" for r in valid if not r.get("success"))
        ok_times = [r.get("time_to_complete_s") for r in valid if r.get("success")]
        out.append({
            "tier": key[0], "task": key[1], "condition": key[2], "policy": key[3], "checkpoint": key[4],
            "n": n, "successes": k, "success_pct": round(100 * k / n, 1) if n else None,
            "wilson95_pct": [round(100 * lo, 1), round(100 * hi, 1)],
            "successes_gt_only": k_gt, "successes_strict": k_strict,
            "strict_pct": round(100 * k_strict / n, 1) if n else None,
            "strict_wilson95_pct": [round(100 * x, 1) for x in wilson(k_strict, n)],
            "mean_time_to_complete_s": _mean(ok_times),
            "mean_episode_sim_s": _mean([r.get("sim_s") for r in valid]),
            "mean_peak_torque_ratio": _mean([r.get("peak_torque_ratio_max") for r in valid]),
            "max_station_drift_mm": max([r.get("station_drift_mm") or 0.0 for r in valid], default=None),
            "top_failure_modes": fails.most_common(3),
            "progress": {k: (sum(bool((r.get("progress") or {}).get(k)) for r in valid)
                             if all((r.get("progress") or {}).get(k) is not None for r in valid) else None)
                         for k in ("touched", "lifted", "carried", "near_boat", "success")},
            "station_drift_gt3_eps": sum(1 for r in valid if (r.get("station_drift_mm") or 0.0) > 3.0),
            "finger_traced_eps": sum(1 for r in valid if r.get("finger_overopen")),
            "finger_overopen_eps": sum(1 for r in valid if (r.get("finger_overopen") or {}).get("frames")),
            "finger_overopen_max_mm": max([(r.get("finger_overopen") or {}).get("max_mm") or 0.0 for r in valid if (r.get("finger_overopen") or {}).get("frames")], default=None),
            "capacity_trip_eps": sum(1 for r in valid if sum((r.get("capacity_trips") or {}).values()) > 0),
            "capacity_trip_frames": sum(sum((r.get("capacity_trips") or {}).values()) for r in valid),
            "peak_torque_ratio_max": max([r.get("peak_torque_ratio_max") or 0.0 for r in valid], default=None),
            "median_min_boat_mm": _median([(r.get("progress") or {}).get("min_boat_mm") for r in valid]),
            "invalid": len(rs) - n,
            "seeds": sorted(r.get("seed") for r in valid),
        })
        parts = _parts(valid)
        if parts:  # T2 / T3 rows only (P4a cells are unchanged)
            out[-1]["progress_parts"] = parts
    return out


def _parts(valid: list[dict]) -> dict:
    """T2 / T3: episodes passing each named part of the routine's GT (row progress.checks, subtask order)."""
    keys: list[str] = []
    for r in valid:
        for k in ((r.get("progress") or {}).get("checks") or {}):
            if k not in keys:
                keys.append(k)
    return {k: sum(bool(((r.get("progress") or {}).get("checks") or {}).get(k)) for r in valid) for k in keys}


def progress_parts_markdown(cells: list[dict]) -> str:
    L = ["| task | condition | policy | checkpoint | N | parts passed |", "|---|---|---|---|---|---|"]
    for c in cells:
        if c.get("progress_parts"):
            pp = ", ".join(f"{k} {v}/{c['n']}" for k, v in c["progress_parts"].items())
            L.append(f"| {c['task']} | {c['condition']} | {c['policy']} | {c['checkpoint']} | {c['n']} | {pp} |")
    return "\n".join(L) + "\n"


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]), 1) if xs else None


def progress_markdown(cells: list[dict]) -> str:
    """Sub-goal funnel per cell: how far each episode got (touched -> lifted -> carried -> near boat -> success)."""
    L = ["| task | condition | policy | checkpoint | N | touched | lifted ≥2 cm | carried (>6 cm up) | within 60 mm of boat | success | median closest approach to boat mm |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        pr = c.get("progress") or {}
        f = lambda k: "-" if pr.get(k) is None else f"{pr[k]}/{c['n']}"
        L.append(f"| {c['task']} | {c['condition']} | {c['policy']} | {c['checkpoint']} | {c['n']} | {f('touched')} | {f('lifted')} | "
                 f"{f('carried')} | {f('near_boat')} | {f('success')} | {c.get('median_min_boat_mm') if c.get('median_min_boat_mm') is not None else '-'} |")
    return "\n".join(L) + "\n"


def safety_markdown(cells: list[dict]) -> str:
    """Station disturbance and actuator load per cell (any policy can shove the station or over-drive a joint)."""
    L = ["| task | condition | policy | checkpoint | N | episodes with a station object moved > 3 mm | max station drift mm | episodes with over-peak-torque frames (frames) | max peak torque / rating | finger opening > 44 mm (episodes / traced, max mm) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        L.append(f"| {c['task']} | {c['condition']} | {c['policy']} | {c['checkpoint']} | {c['n']} | {c.get('station_drift_gt3_eps', '-')}/{c['n']} | "
                 f"{c.get('max_station_drift_mm') if c.get('max_station_drift_mm') is not None else '-'} | {c.get('capacity_trip_eps', '-')} ({c.get('capacity_trip_frames', '-')}) | "
                 f"{c.get('peak_torque_ratio_max') if c.get('peak_torque_ratio_max') is not None else '-'} | "
                 f"{(str(c.get('finger_overopen_eps')) + '/' + str(c.get('finger_traced_eps')) + (' (' + str(c.get('finger_overopen_max_mm')) + ')' if c.get('finger_overopen_max_mm') else '')) if c.get('finger_traced_eps') else 'not traced'} |")
    return "\n".join(L) + "\n"


def fmt_pct(c: dict) -> str:
    if not c["n"]:
        return "-"
    lo, hi = c["wilson95_pct"]
    return f"{c['success_pct']:.0f}% [{lo:.0f}-{hi:.0f}]"


def fmt_strict(c: dict) -> str:
    if not c["n"]:
        return "-"
    lo, hi = c["strict_wilson95_pct"]
    return f"{c['successes_strict']}/{c['n']} = {c['strict_pct']:.0f}% [{lo:.0f}-{hi:.0f}]"


def markdown(cells: list[dict], title: str = "") -> str:
    lines = []
    if title:
        lines += [f"## {title}", ""]
    lines += ["| tier | task | condition | policy | checkpoint | N | success | % [Wilson 95%] | GT-only | strict: success + station ≤3 mm, % [Wilson] | mean time s | top failure modes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        fm = ", ".join(f"{m} ×{k}" for m, k in c["top_failure_modes"]) or "-"
        t = c["mean_time_to_complete_s"]
        lines.append(f"| {c['tier']} | {c['task']} | {c['condition']} | {c['policy']} | {c['checkpoint']} | {c['n']} | {c['successes']}/{c['n']} | "
                     f"{fmt_pct(c)} | {c['successes_gt_only']}/{c['n']} | {fmt_strict(c)} | {t if t is not None else '-'} | {fm} |")
    return "\n".join(lines) + "\n"
