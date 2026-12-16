"""Plate batches from the COMPILED real-time reflexes (research/L13/dynamics/reflexes.md), DEADLINE mode, on the
per-tick runtime host (dyn branch jh-l13-dyn-reflex; this repository's dyn/runtime, or $JH_RUNTIME).

    python rt_batch.py --task lob|hard|trap --tick 480 --latency 0.01 --out DIR [--n 100] [--first 0] [--procs 4]

The batch is run_reflex.py's cell, unchanged (same make(): physics 4.8 kHz, nominal tracker 200 Hz / 20 ms / 2 mm,
the reflex told the action latency, deadline mode, every attempt counted). The ONLY addition is a state recorder in
the world's post_step (outside the timed reflex call): full qpos at 240 Hz, the model's body poses after reset
(launcher placement), the first ball contact with the cup / hand, and whether the reflex ever commanded a move
(from the host's own command log, written after the timed call). Renders replay these recorded states only.
Writes DIR/summary.json (run_reflex's summary + per-attempt results) and DIR/s<seed>.npz per attempt.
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

RT = Path(os.environ.get("JH_RUNTIME", os.path.join(DYN_ROOT, "runtime")))
sys.path.insert(0, str(RT))
import run_reflex as RR   # noqa: E402

LOG_HZ = 240
OUT = None


def _recorder(host):
    task = host.task
    orig_reset, orig_post = task.reset, task.post_step
    rec = {}

    def reset(seed, dt):
        m, d = orig_reset(seed, dt)
        import mujoco
        rec.clear()
        rec.update(every=int(round(1.0 / (LOG_HZ * dt))), frames=[], body_pos=m.body_pos.copy(),
                   body_quat=m.body_quat.copy(), first_touch=None, dt=dt)
        bg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        skip = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("floor", "tabletop")}
        rec["bg"], rec["skip"] = bg, skip
        return m, d

    def post_step(step, t):
        orig_post(step, t)
        d = task.d
        if step % rec["every"] == 0:
            rec["frames"].append(d.qpos.copy())
        if rec["first_touch"] is None:
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = c.geom1, c.geom2
                if rec["bg"] in (g1, g2):
                    o = g2 if g1 == rec["bg"] else g1
                    if o not in rec["skip"]:
                        rec["first_touch"] = t
                        break

    task.reset, task.post_step = reset, post_step
    return rec


_H = {}


def _one(a):
    task, tick, latency, seed, out = a
    key = (task, tick, latency)
    if key not in _H:
        h = RR.make(task, tick, latency, "deadline", {})
        h.cfg.log_cmds = True
        _H[key] = (h, _recorder(h))
    h, rec = _H[key]
    r = h.run(seed)
    log = r.pop("cmd_log")
    from jldyn.abi import C_Q, NJ
    q0 = h.task.start_command()[C_Q:C_Q + NJ]
    dev = [float(np.max(np.abs(c[3][C_Q:C_Q + NJ] - q0))) for c in log if c[2]]
    r["cmd_max_dev_rad"] = round(max(dev, default=0.0), 4)
    r["first_move_tick"] = next((k for (k, st, ok, cmd, _) in log
                                 if ok and np.max(np.abs(cmd[C_Q:C_Q + NJ] - q0)) > 1e-3), None)
    r["first_touch_t"] = rec["first_touch"]
    r["launch"] = {k: (np.asarray(v).tolist() if isinstance(v, (np.ndarray, list, tuple)) else v)
                   for k, v in h.task.L.items()}
    np.savez_compressed(os.path.join(out, f"s{seed:04d}.npz"), frames=np.array(rec["frames"]),
                        body_pos=rec["body_pos"], body_quat=rec["body_quat"], log_hz=LOG_HZ)
    ns = r.pop("tick_ns")
    cpu = r.pop("tick_cpu_ns")
    b = r["ticks"]["budget_us"] * 1e3
    ov = np.nonzero(ns > b)[0]
    r["overrun_ticks"] = [dict(k=int(i), wall_us=round(ns[i] / 1e3, 1), cpu_us=round(cpu[i] / 1e3, 1)) for i in ov]
    return r, (ns, cpu)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--tick", type=int, default=480)
    ap.add_argument("--latency", type=float, default=0.01)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a.task, a.tick, a.latency, s, a.out) for s in range(a.first, a.first + a.n)]
    with Pool(min(a.procs, 4)) as pool:
        res = pool.map(_one, jobs, chunksize=1)
    rs = [r for r, _ in res]
    S = RR.summarize(rs, [x for _, x in res])
    S.update(task=a.task, tick_hz=a.tick, latency_s=a.latency, mode="deadline", seeds=[a.first, a.first + a.n - 1],
             reflex=rs[0]["reflex"], physics_hz=RR.PHYS, tracker="nominal", log_hz=LOG_HZ,
             overrun_wall_us_max=max([o["wall_us"] for r in rs for o in r["overrun_ticks"]], default=0.0))
    json.dump(dict(summary=S, attempts=rs), open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(S))
    print("failures:", [r["seed"] for r in rs if not r["success"]])
