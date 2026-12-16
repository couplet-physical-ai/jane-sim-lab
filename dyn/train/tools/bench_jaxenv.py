"""Full on-device env (jaxenv.py): env-steps/s with a zero policy at several env counts, and the ladder metric of the
zero policy and the scripted expert (unbiased: first m attempts per env) next to the CPU VecEnv's.
  python tools/bench_jaxenv.py --family r1-trap --ns 4096,16384 --eval_n 512 --m 3"""
import argparse, json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dyntrain.spec import make_spec
from dyntrain.jaxenv import JaxVecEnv
from dyntrain.vecenv import VecEnv, expert_r1
from dyntrain.ppo import evaluate
ap = argparse.ArgumentParser(); ap.add_argument("--family", default="r1-trap"); ap.add_argument("--ns", default="4096,16384")
ap.add_argument("--eval_n", type=int, default=512); ap.add_argument("--m", type=int, default=3); ap.add_argument("--cpu_threads", type=int, default=8)
a = ap.parse_args(); spec = make_spec(a.family); out = {"family": a.family, "speed": [], "agree": {}}
for n in [int(x) for x in a.ns.split(",")]:
    e = JaxVecEnv(spec, n, seed=1); z = np.zeros((n, e.nu), np.float32); e.step(z)
    t = time.time(); k = 30
    for _ in range(k):
        e.step(z)
    dt = time.time() - t
    out["speed"].append({"n": n, "env_steps_per_s": round(n * k / dt), "physics_steps_per_s": round(n * k * spec.nsub / dt)})
    print(json.dumps(out["speed"][-1]), flush=True)
for be in ("jax", "cpu"):
    for pol in ("zero", "expert") if a.family.startswith("r1") else ("zero",):
        e = JaxVecEnv(spec, a.eval_n, seed=90_000) if be == "jax" else VecEnv(spec, a.eval_n, seed=90_000, nthread=a.cpu_threads)
        fn = (lambda o, e=e: expert_r1(e)) if pol == "expert" else (lambda o, e=e: np.zeros((a.eval_n, e.nu)))
        c, r = evaluate(e, fn, a.eval_n * a.m)
        out["agree"][f"{be}_{pol}"] = {"attempts": len(c), "mean_credit": round(float(np.mean(c)), 4)}
        print(be, pol, out["agree"][f"{be}_{pol}"], flush=True)
print("RESULT", json.dumps(out))
