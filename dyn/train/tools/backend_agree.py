"""CPU MuJoCo vs MJX through the FULL VecEnv (launcher, resets, judge), same seed, same policy: per-step ball-position
deviation and the attempt credits per env, over several attempts (bench_mjx's equivalence covers one attempt).
  python tools/backend_agree.py --family r1-trap --n 8 --steps 600 --policy zero|expert"""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv, expert_r1, expert_r2
ap = argparse.ArgumentParser(); ap.add_argument("--family", default="r1-trap"); ap.add_argument("--n", type=int, default=8)
ap.add_argument("--steps", type=int, default=600); ap.add_argument("--policy", default="zero"); a = ap.parse_args()
spec = make_spec(a.family)
E = {b: VecEnv(spec, a.n, seed=90_000, backend=b, nthread=2) for b in ("cpu", "mjx")}
cred = {b: [[] for _ in range(a.n)] for b in E}; dev = []; first = None
for k in range(a.steps):
    for b, e in E.items():
        act = (expert_r1(e) if a.family.startswith("r1") else expert_r2(e)) if a.policy == "expert" else np.zeros((a.n, e.nu))
        _, _, d, info = e.step(act)
        for i in np.nonzero(d)[0]:
            cred[b][i].append(round(float(e.attempts[i][-1]) if e.attempts[i] else -1, 2))
    bc = E["cpu"].be.state[:, 1:4]; bm = np.asarray(E["mjx"].be.d.qpos[:, :3])
    dd = float(np.abs(bc - bm).max()); dev.append(dd)
    if first is None and dd > 1e-3:
        first = {"step": k, "cpu": bc[np.argmax(np.abs(bc - bm).max(1))].round(4).tolist(),
                 "mjx": bm[np.argmax(np.abs(bc - bm).max(1))].round(4).tolist()}
print(json.dumps({"policy": a.policy, "first_dev_over_1mm": first, "dev_max": max(dev),
                  "credits_cpu": cred["cpu"], "credits_mjx": cred["mjx"]}))
