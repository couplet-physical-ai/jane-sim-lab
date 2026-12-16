"""Tick replay: the dynamics form of the lab's decision replay (runtime.md section 7, the proposed lab check).

A logged observation stream (from Host(..., log_obs=True, log_cmds=True), saved with `save`) is put through two fresh
instances of a reflex: the check passes when both give the same commands as each other AND as the log, bit for bit
(determinism), and the call time p99 is under the tick budget.

    python -m jldyn.replay LOG.npz --kind aim --config '{"q_hold": [...]}' [--via pyo3|c] [--budget-us 1041.7]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import abi


def save(path, res: dict, config: dict, kind: str, seed: int) -> None:
    obs = np.array(res["obs_log"])
    cmd = np.array([c for _, _, _, c, _ in res["cmd_log"]])
    st = np.array([s for _, s, _, _, _ in res["cmd_log"]])
    np.savez_compressed(path, obs=obs, cmd=cmd, status=st, meta=json.dumps(dict(kind=kind, config=config, seed=seed)))


def replay(make, obs: np.ndarray, seed: int, cmd_ref=None, status_ref=None, budget_us: float = 1041.7) -> dict:
    outs, sts, ns = [], [], []
    for _ in range(2):
        rf = make()
        rf.reset(seed)
        c = abi.new_cmd()
        o = abi.new_obs()
        out = np.zeros((len(obs), abi.CMD_LEN))
        st = np.zeros(len(obs), int)
        for i, row in enumerate(obs):
            o[:] = row
            t0 = time.perf_counter_ns()
            st[i] = rf.tick(o, c)
            ns.append(time.perf_counter_ns() - t0)
            out[i] = c
        outs.append(out)
        sts.append(st)
    same = bool(np.array_equal(outs[0], outs[1]) and np.array_equal(sts[0], sts[1]))
    as_logged = None if cmd_ref is None else bool(np.array_equal(outs[0], cmd_ref) and
                                                  (status_ref is None or np.array_equal(sts[0], status_ref)))
    x = np.array(ns) / 1e3
    p99 = float(np.percentile(x, 99))
    return dict(ticks=len(obs), deterministic=same, as_logged=as_logged, p50_us=round(float(np.percentile(x, 50)), 2),
                p99_us=round(p99, 2), budget_us=budget_us, ok=bool(same and as_logged is not False and p99 < budget_us))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--via", default="pyo3")
    ap.add_argument("--budget-us", type=float, default=1041.7)
    a = ap.parse_args()
    z = np.load(a.log)
    meta = json.loads(str(z["meta"]))
    from . import compiled
    r = replay(lambda: compiled.load(meta["kind"], meta["config"], a.via), z["obs"], meta["seed"], z["cmd"], z["status"],
               a.budget_us)
    print(json.dumps(r))
    sys.exit(0 if r["ok"] else 3)
