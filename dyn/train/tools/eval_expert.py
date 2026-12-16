"""Ladder metric of the scripted R1 expert and of the zero policy on the EVAL stream (CPU).  python tools/eval_expert.py"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv, expert_r1, expert_r2
from dyntrain.ppo import evaluate
spec = make_spec(sys.argv[1] if len(sys.argv) > 1 else "r1-trap")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
out = {}
for label in ("expert", "zero"):
    ev = VecEnv(spec, n, seed=90_000, dr_level=0.0, nthread=3)
    fn = (lambda o, ev=ev: (expert_r1 if spec.family.startswith('r1') else expert_r2)(ev)) if label == "expert" else (lambda o: np.zeros((n, ev.nu)))
    c, r = evaluate(ev, fn, 120)
    out[label] = {"attempts": len(c), "mean_credit": round(float(np.mean(c)), 4), "runs": len(r),
                  "mean_run_score": round(float(np.mean(r)), 4) if r else None}
print(json.dumps(out))
