"""Eval cards for the teacher-DAgger students vs the compiled reflex vs do-nothing, in the reflex's own world,
deadline mode 240 Hz, P-4 nominal tracker, seeds 0-99 (the reflexes.md acceptance seeds), action latency L.

  python teach/eval_teach.py --task hard --student runs/x/student_r6.npz --lats 0,0.005,0.01,0.02 --out card.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teach as TE          # noqa: E402
from run_dagger import _get  # noqa: E402


class DoNothing(TE.abi.Reflex):
    name = "do-nothing (start command held)"

    def __init__(self, task):
        super().__init__({})
        self.task = task

    def tick(self, obs, cmd):
        cmd[:] = self.task.start_command()
        return TE.ST_NEW


def one(a):
    task, who, lat, seed, student, tick_hz = a
    tk = _get(("task", task), lambda: TE.make_task(task))
    if who == "compiled":
        rf = _get(("teacher", task, lat, "tracker"), lambda: TE.make_compiled(task, lat, TE.PROFILES["nominal"].sigma_m))
        res, _, _ = TE.run_episode(tk, None, lat, seed, teacher=rf, teacher_mode="tracker", tick_hz=tick_hz)
    elif who == "privileged":
        rf = _get(("teacher", task, lat, "privileged"), lambda: TE.make_compiled(task, lat, TE.PERFECT.sigma_m))
        res, _, _ = TE.run_episode(tk, None, lat, seed, teacher=rf, teacher_mode="privileged", tick_hz=tick_hz)
    elif who == "zero":
        res, _, _ = TE.run_episode(tk, DoNothing(tk), lat, seed, tick_hz=tick_hz)
    else:
        net = _get(("net", student), lambda: TE.NumpyMLP.load(student))
        res, _, _ = TE.run_episode(tk, TE.LearnedCmdReflex(task, lat, net), lat, seed, tick_hz=tick_hz)
    return res


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def summary(rs):
    n = len(rs)
    k = sum(r["success"] for r in rs)
    tm = np.array([r["tau_motor_peak"] for r in rs])
    over = ~np.array([r["within_ceilings"] for r in rs])
    return dict(attempts=n, successes=int(k), rate=round(k / n, 3), wilson95=wilson(k, n),
                over_ceiling_attempts=int(over.sum()),
                over_ceiling_successes=int(sum(r["success"] and not r["within_ceilings"] for r in rs)),
                tau_peak_p50=np.round(np.percentile(tm, 50, 0), 1).tolist(),
                tau_peak_p99=np.round(np.percentile(tm, 99, 0), 1).tolist(),
                tick_p99_us_max=max(r["ticks"]["p99_us"] for r in rs), missed=int(sum(r["ticks"]["missed"] for r in rs)),
                failures_never_inside=int(sum((not r["success"]) and r.get("first_inside_t", 0) is None for r in rs)),
                success_seeds=[r["seed"] for r in rs if r["success"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hard")
    ap.add_argument("--student", default="")
    ap.add_argument("--who", default="student,compiled,zero")
    ap.add_argument("--lats", default="0,0.005,0.01,0.02")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tick", type=float, default=240.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"task": a.task, "student": a.student, "tick_hz": a.tick, "mode": "deadline", "tracker": "nominal",
           "seeds": [a.first, a.first + a.n - 1], "rows": {}}
    if a.student:
        import hashlib
        out["student_sha256"] = hashlib.sha256(open(a.student, "rb").read()).hexdigest()
    with Pool(a.procs) as pool:
        for who in a.who.split(","):
            for L in [float(x) for x in a.lats.split(",")]:
                rs = pool.map(one, [(a.task, who, L, s, a.student, a.tick) for s in range(a.first, a.first + a.n)],
                              chunksize=1)
                S = summary(rs)
                out["rows"].setdefault(who, {})[str(int(round(L * 1000)))] = S
                print(who, int(round(L * 1000)), "ms", json.dumps({k: v for k, v in S.items() if k != "success_seeds"}),
                      flush=True)
                json.dump(out, open(a.out, "w"), indent=1)
