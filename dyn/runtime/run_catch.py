"""Batch runner: the cup catch through the runtime, seeded, 4 processes, the demo's batch summary.

    python run_catch.py --profile demo|p3-240|p3-480 [--reflex py|...] [--n 100] [--first 0] [--out results/x.json]

profiles: demo   = the plates' settings: physics 4 kHz, reflex 500 Hz, tracker 120 Hz / 15 ms / 2.5 mm / 1 %
          p3-240 = P-3 rates: physics 4.8 kHz, reflex 240 Hz, tracker nominal 200 Hz / 20 ms / 2 mm / 1 % / 0.2 % outl.
          p3-480 = physics 4.8 kHz, reflex 480 Hz, tracker nominal
"""
from __future__ import annotations

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(DYN_ROOT, "demo"))
from jldyn.host import Host, RunConfig            # noqa: E402
from jldyn.tracker import PROFILES                # noqa: E402

PROFILE = {
    "demo": dict(physics_hz=4000.0, tick_hz=500.0, tracker="demo"),
    "p3-240": dict(physics_hz=4800.0, tick_hz=240.0, tracker="nominal"),
    "p3-480": dict(physics_hz=4800.0, tick_hz=480.0, tracker="nominal"),
}


def make(profile: str, reflex: str = "py", **kw):
    from jldyn.tasks.catch_cup import CupCatchTask
    p = PROFILE[profile]
    tr = PROFILES[p["tracker"]]
    cfg = RunConfig(physics_hz=p["physics_hz"], tick_hz=p["tick_hz"], tracker=tr, **kw)
    rcfg = dict(model_dt=1.0 / p["physics_hz"], tracker_sigma_m=tr.sigma_m)
    if reflex == "py":
        from reflexes.cupcatch import CupCatchReflex
        rf = CupCatchReflex(rcfg)
    else:
        raise ValueError(reflex)
    return Host(CupCatchTask(), rf, cfg)


_H = {}


def _one(a):
    profile, reflex, seed, kw = a
    key = (profile, reflex, json.dumps(kw, sort_keys=True))
    if key not in _H:
        _H[key] = make(profile, reflex, **kw)
    r = _H[key].run(seed)
    ns = r.pop("tick_ns")
    r["tick_us_sample"] = None
    return r, ns


def summarize(rs, all_ns):
    sys.path.insert(0, str(HERE / "jldyn" / "demo_a6c8c0e"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("demo_batch", os.path.join(DYN_ROOT, "demo/batch.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    S = b.summarize(rs)
    x = np.concatenate(all_ns) / 1e3
    S["tick_us"] = dict(n=int(len(x)), p50=round(float(np.percentile(x, 50)), 1), p90=round(float(np.percentile(x, 90)), 1),
                        p99=round(float(np.percentile(x, 99)), 1), max=round(float(x.max()), 1))
    S["missed_ticks"] = int(sum(r["ticks"]["missed"] for r in rs))
    S["overruns"] = int(sum(r["ticks"]["overruns"] for r in rs))
    S["budget_us"] = rs[0]["ticks"]["budget_us"]
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="demo")
    ap.add_argument("--reflex", default="py")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--latency", type=float, default=0.0)
    ap.add_argument("--mode", default="measure")
    a = ap.parse_args()
    kw = dict(action_latency_s=a.latency) if a.latency else {}
    if a.mode != "measure":
        kw["mode"] = a.mode
    jobs = [(a.profile, a.reflex, s, kw) for s in range(a.first, a.first + a.n)]
    with Pool(min(a.procs, 4)) as pool:
        out = pool.map(_one, jobs, chunksize=1)
    rs = [r for r, _ in out]
    S = summarize(rs, [ns for _, ns in out])
    S.update(profile=a.profile, reflex=rs[0]["reflex"], seeds=[a.first, a.first + a.n - 1], latency_s=a.latency, mode=a.mode)
    o = a.out or f"results/catch_{a.profile}_{a.reflex}.json"
    os.makedirs(os.path.dirname(HERE / o), exist_ok=True)
    json.dump(dict(summary=S, attempts=rs), open(HERE / o, "w"), indent=1, default=float)
    print(json.dumps(S))
    print("failures:", [r["seed"] for r in rs if not r["success"]])
