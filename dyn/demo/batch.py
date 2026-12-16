"""Seeded batch: N attempts, grouped into episodes of K = 5 attempts (ladder.md 1.4), honest rates.

    python batch.py TASK N [OUT.json] [FIRST_SEED]

Run score per episode s = 1/2 mean(c) + 1/2 mean of the worst ceil(K/3) attempts; the batch reports the attempt
success rate, a Wilson 95 % interval, the mean run score, and every attempt's record (failures included).
Each attempt starts from the ready pose (the 1 s re-serve gap of the ladder spec is not simulated).
"""
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

K = 5


def _one(args):
    task, seed = args
    mod = __import__(task)
    r = mod.run(seed)
    r.pop("frames", None)
    r.pop("dbg", None)
    r.pop("launcher_pose", None)
    return r


def credit(r):
    return float(r.get("credit", 1.0 if r["success"] else 0.0))


def summarize(rs):
    n = len(rs)
    k = sum(r["success"] for r in rs)
    p = k / n
    z = 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    eps = []
    for i in range(0, n - n % K, K):
        cs = sorted(credit(r) for r in rs[i:i + K])
        w = math.ceil(K / 3)
        eps.append(0.5 * np.mean(cs) + 0.5 * np.mean(cs[:w]))
    return dict(attempts=n, successes=k, success_rate=round(p, 4), wilson95=[round(c - h, 4), round(c + h, 4)],
                mean_credit=round(float(np.mean([credit(r) for r in rs])), 4),
                episodes=len(eps), run_score_mean=round(float(np.mean(eps)), 4),
                run_score_min=round(float(np.min(eps)), 4))


if __name__ == "__main__":
    task, n = sys.argv[1], int(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else f"results/{task}_batch.json"
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    with Pool(int(os.environ.get("JH_NPROC", "4"))) as pool:
        rs = pool.map(_one, [(task, s) for s in range(s0, s0 + n)])
    S = summarize(rs)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(dict(summary=S, attempts=rs), open(out, "w"), indent=1, default=float)
    print(json.dumps(S))
    print("failures:", [r["seed"] for r in rs if not r["success"]])
