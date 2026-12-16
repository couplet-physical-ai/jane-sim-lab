"""Wrong-station metric (BAKEOFF.md §4): did the policy go to a station that is not part of the commanded task?

    from learning.eval.stations import wrong_station
    ws = wrong_station("P2", exec_trace, snap0, drift_mm, bench.description, t0)

An episode is wrong-station if
  (a) visit:   a TCP (either arm; the rig20 grasp site from the 30 Hz executor joint trace) is within ``R_M`` of a
               non-task station's reference points (props: the body origin; machines: every affordance frame), at the
               episode's own start positions, for >= ``DWELL_S`` in total after the policy started; or
  (b) disturb: a non-task station object moved > ``DISTURB_MM`` by the end (the episode's drift_mm; machines = median
               affordance displacement).
Scenario-moved objects (a chaos hook that shoves a station) are passed in ``exclude`` and never count.

Calibration (once, on scripted nominal rows only, before any candidate row exists; frozen with BAKEOFF.md amendments):
``python -m learning.eval.stations --calibrate <runs dir>`` prints, per task and station, the scripted teacher's closest
approach and dwell under R, so R / DWELL_S can be set where the teacher never triggers it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# key object of each station (prop or machine id in the lab stage)
STATIONS = ("sample_dish", "alumina_boat_crucible", "denstone_carton_open", "bench_scale_ne", "furnace_carbolite",
            "handheld_tc_probe", "thermal_analyzer_gray", "moisture_analyzer_white", "digital_caliper")
OWN: dict[str, tuple[str, ...]] = {
    "P4a": ("sample_dish", "alumina_boat_crucible"),
    "P1": ("denstone_carton_open", "sample_dish"),
    "P2": ("bench_scale_ne", "sample_dish"),
    "P7": ("bench_scale_ne", "sample_dish"),
    "P4b": ("furnace_carbolite", "alumina_boat_crucible"),
    "P4c": ("furnace_carbolite", "alumina_boat_crucible"),
    "P5": ("furnace_carbolite", "alumina_boat_crucible"),
    "P6": ("handheld_tc_probe", "sample_dish", "thermal_analyzer_gray"),
}
R_M = 0.060
DWELL_S = 0.3
# Calibrated 2026-11-15 05:40Z (BAKEOFF A16) on the scripted teacher's valid nominal rows (ref1 + ref1_p2p7fix +
# ref_oldplan_p2p7, 123 rows): its TCP never came within 191 mm of a non-task station (dwell 0 s), so R 60 mm / 0.3 s
# keep a > 3x margin; its largest end drift of a non-task station was 14.9 mm (P7 caliper; P5 sample dish 10-14 mm in
# 7/10 successes), apart from one 1.27 m caliper knock-over (P7 900009, a real disturbance, flagged). Rule: DISTURB_MM =
# the smallest multiple of 5 mm >= 1.5 x that largest drift (gross displacements > 100 mm excluded) = 25 mm.
# Separate from the STRICT metric (unchanged: every station object within 3 mm of its start, station_drift_mm <= 3).
DISTURB_MM = 25.0
GROSS_MM = 100.0
FPS = 30.0
VERSION = "ws-2 (A16: R 60 mm, dwell 0.3 s, disturb 25 mm; calibrated on scripted nominal rows)"


def own_stations(task: str) -> tuple[str, ...]:
    """A lab-day step id like 'P2@3' or 'labday:P2' maps to its task."""
    t = task.split("@")[0].split(":")[-1]
    return OWN[t]


def station_points(snap0: dict) -> dict[str, np.ndarray]:
    """name -> (K, 3) reference points in the bench frame, for every station present in the snapshot."""
    out = {}
    props, mach = snap0.get("props") or {}, snap0.get("machines") or {}
    for s in STATIONS:
        if s in mach and len(mach[s]):
            out[s] = np.asarray(mach[s], float).reshape(-1, 3)
        elif s in props:
            out[s] = np.asarray(props[s], float).reshape(1, 3)
    return out


def tcp_tracks(exec_trace: list[dict], description, t0: float | None) -> tuple[np.ndarray, dict]:
    """(t (F,), {side: (F, 3) TCP positions in the bench frame}) from the executor trace (left_q / right_q = 6 joints)."""
    from learning.vla.common.rig20 import Rig20

    rig = Rig20.from_description(description)
    T_bench_rig = np.linalg.inv(rig.T_rig_bench)
    fr = [f for f in exec_trace if "left_q" in f and (t0 is None or f["t"] >= t0 - 1e-9)]
    t = np.array([f["t"] for f in fr], float)
    out = {}
    for s in ("left", "right"):
        P = np.zeros((len(fr), 3))
        for i, f in enumerate(fr):
            q = np.asarray(f[f"{s}_q"], float)[:6]
            P[i] = (T_bench_rig @ rig.tcp_rig(s, q))[:3, 3]
        out[s] = P
    return t, out


def approach(t, tracks: dict, pts: dict) -> dict:
    """Per station: closest TCP distance (m), dwell (s) within R_M, first time within R_M."""
    res = {}
    for name, P in pts.items():
        d = np.full(len(t), np.inf)
        for s, X in tracks.items():
            if len(X):
                d = np.minimum(d, np.min(np.linalg.norm(X[:, None, :] - P[None, :, :], axis=2), axis=1))
        inside = d < R_M
        res[name] = {"min_mm": round(1e3 * float(d.min()), 1) if len(d) else None,
                     "dwell_s": round(float(inside.sum()) / FPS, 3),
                     "first_s": round(float(t[np.argmax(inside)] - t[0]), 2) if inside.any() else None}
    return res


def wrong_station(task: str, exec_trace: list[dict], snap0: dict, drift_mm: dict, description, t0: float | None,
                  exclude: tuple = ()) -> dict:
    own = set(own_stations(task))
    pts = station_points(snap0 or {})
    t, tracks = tcp_tracks(exec_trace, description, t0)
    near = approach(t, tracks, pts) if len(t) else {}
    others = [s for s in pts if s not in own and s not in exclude]
    visit = sorted(s for s in others if near.get(s, {}).get("dwell_s", 0.0) >= DWELL_S)
    disturb = sorted(s for s in others if isinstance(drift_mm.get(s), (int, float)) and drift_mm[s] > DISTURB_MM)
    first = [(near[s]["first_s"], s) for s in visit if near[s]["first_s"] is not None]
    mx = max_other_drift(drift_mm, others)
    return {"wrong_station": bool(visit or disturb), "visit": visit, "disturb": disturb,
            "first": min(first)[1] if first else (disturb[0] if disturb else None),
            "first_s": min(first)[0] if first else None, "own": sorted(own), "present": sorted(pts),
            "approach": near, "R_mm": R_M * 1e3, "dwell_s": DWELL_S, "disturb_mm": DISTURB_MM, "version": VERSION,
            "exclude": sorted(exclude), "max_other_drift_mm": mx[0], "max_other_station": mx[1]}


def max_other_drift(drift_mm: dict | None, others) -> tuple[float | None, str | None]:
    """The largest end displacement (mm) among the non-task, non-excluded stations, reported with every row next to the
    binary flag (A16), so the report can show the distribution."""
    d = drift_mm or {}
    vals = [(float(d[s]), s) for s in others if isinstance(d.get(s), (int, float))]
    if not vals:
        return None, None
    v, s = max(vals)
    return round(v, 2), s


def rescore(ws: dict | None, drift_mm: dict | None) -> dict | None:
    """Re-apply the current thresholds to a row's stored result (rows scored under ws-1, disturb 3 mm). The stored
    disturb list was taken at a lower threshold over the same non-task, non-excluded stations, so the current list is
    the subset still above DISTURB_MM; visits use the stored dwell. Rows already at this version come back unchanged."""
    if not isinstance(ws, dict) or "wrong_station" not in ws or ws.get("version") == VERSION:
        return ws
    if float(ws.get("disturb_mm") or 0.0) > DISTURB_MM:
        return ws  # computed at a higher threshold: cannot be lowered from the stored fields
    d = drift_mm or {}
    disturb = sorted(x for x in ws.get("disturb") or [] if isinstance(d.get(x), (int, float)) and d[x] > DISTURB_MM)
    visit = sorted(x for x in ws.get("visit") or [] if ((ws.get("approach") or {}).get(x) or {}).get("dwell_s", 0.0) >= DWELL_S)
    out = dict(ws)
    others = [x for x in (ws.get("present") or []) if x not in set(ws.get("own") or []) and x not in set(ws.get("exclude") or [])]
    mx = max_other_drift(d, others)
    out.update({"max_other_drift_mm": mx[0], "max_other_station": mx[1]})
    out.update({"wrong_station": bool(visit or disturb), "visit": visit, "disturb": disturb, "disturb_mm": DISTURB_MM,
                "dwell_s": DWELL_S, "version": VERSION, "rescored_from": ws.get("version")})
    if not visit:
        out["first"], out["first_s"] = (disturb[0] if disturb else None), None
    return out


def calibrate(root: Path) -> dict:
    """Scripted rows under ``root``: per task, per station, the max dwell and min distance (rows carry wrong_station)."""
    agg: dict = {}
    for rp in sorted(root.rglob("result.json")):
        r = json.loads(rp.read_text())
        ws = r.get("wrong_station") or {}
        if r.get("policy") != "scripted" or not ws.get("approach"):
            continue
        a = agg.setdefault(r["task"], {"n": 0, "stations": {}, "flagged": []})
        a["n"] += 1
        if ws.get("wrong_station"):
            a["flagged"].append({"seed": r["seed"], "visit": ws["visit"], "disturb": ws["disturb"]})
        for s, v in ws["approach"].items():
            b = a["stations"].setdefault(s, {"own": s in ws["own"], "min_mm": [], "dwell_s": []})
            b["min_mm"].append(v["min_mm"])
            b["dwell_s"].append(v["dwell_s"])
    # end drift of non-task stations (DISTURB_MM rule: smallest 5 mm multiple >= 1.5 x the largest non-gross drift)
    drifts = []
    for rp in sorted(root.rglob("result.json")):
        r = json.loads(rp.read_text())
        ws = r.get("wrong_station") or {}
        if r.get("policy") != "scripted" or not r.get("valid") or r.get("condition") not in (None, "nominal"):
            continue
        own = set(ws.get("own") or [])
        drifts += [(float(v), r["task"], k, r.get("seed")) for k, v in (r.get("drift_mm") or {}).items()
                   if k in STATIONS and k not in own and isinstance(v, (int, float))]
    small = [x for x in drifts if x[0] <= GROSS_MM]
    top = max(small) if small else (0.0, None, None, None)
    agg["_disturb"] = {"pairs": len(drifts), "max_non_gross_mm": round(top[0], 2), "at": top[1:],
                       "gross": sorted([x for x in drifts if x[0] > GROSS_MM], reverse=True)[:10],
                       "rule_mm": 5.0 * float(np.ceil(1.5 * top[0] / 5.0))}
    for k, a in agg.items():
        if k.startswith("_"):
            continue
        for b in a["stations"].values():
            b["min_mm"] = min(x for x in b["min_mm"] if x is not None) if any(x is not None for x in b["min_mm"]) else None
            b["dwell_s"] = max(b["dwell_s"])
    return agg


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--calibrate":
        print(json.dumps(calibrate(Path(sys.argv[2])), indent=1))
    else:
        print(__doc__)
