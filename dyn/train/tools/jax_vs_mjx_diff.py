"""Per-step diff: the jitted env (jaxenv.JaxVecEnv) vs VecEnv on the MJX-physics backend, SAME launch / DR state
(copied from the jitted env), same scripted expert actions. Prints the first step where ball or tool position differ
by > 1 mm, and the attempt outcomes of both. Air on or off.
  python tools/jax_vs_mjx_diff.py --family r2-catch --n 8 --steps 150 [--air 0]"""
import argparse, dataclasses, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax.numpy as jnp
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv, expert_r1, expert_r2
from dyntrain.jaxenv import JaxVecEnv

ap = argparse.ArgumentParser(); ap.add_argument("--family", default="r2-catch"); ap.add_argument("--n", type=int, default=8)
ap.add_argument("--steps", type=int, default=150); ap.add_argument("--air", type=int, default=0)
ap.add_argument("--policy", default="expert"); ap.add_argument("--other", default="mjx"); a = ap.parse_args()
spec = make_spec(a.family)
spec = dataclasses.replace(spec, air=bool(a.air))
J = JaxVecEnv(spec, a.n, seed=90_000)
V = VecEnv(spec, a.n, seed=90_000, backend=a.other, nthread=2)
# copy the jitted env's task state + DR draws into the VecEnv
V.ts = {k: np.asarray(v).astype(np.float64) if np.asarray(v).dtype == np.float32 else np.asarray(v)
        for k, v in J.st["ts"].items()}
V.R = {k: np.asarray(v, dtype=np.float64) for k, v in J.st["R"].items()}
V.be.apply_dr(np.arange(a.n), V.R)
V.be.reset_robot(np.ones(a.n, bool))
from dyntrain import task as T
_, qpos, qvel, _ = T.ball_override(np, spec, V.ts, 0.0)
V.be.set_ball(np.ones(a.n, bool), qpos, np.zeros_like(qvel))
ex = expert_r1 if a.family.startswith("r1") else expert_r2
TR = []; first = None; outs = {"jax": [], "mjx": []}; maxdev = []
for k in range(a.steps):
    aj = ex(J) if a.policy == "expert" else np.zeros((a.n, J.nu))
    av = ex(V) if a.policy == "expert" else np.zeros((a.n, V.nu))
    if k == 0:
        print("action diff", float(np.abs(aj - av).max()))
    _, _, dj, _ = J.step(aj)
    _, _, dv, _ = V.step(av)
    bj = np.asarray(J.st["d"].qpos[:, :3]); qv = np.asarray(V.be.d.qpos) if a.other == "mjx" else V.be.state[:, 1:1 + V.be.nq]; bv = qv[:, :3]
    tj = np.asarray(J.st["d"].qpos[:, 7:]); tv = qv[:, 7:]
    TR.append((bj.copy(), bv.copy(), tj.copy(), tv.copy(), np.asarray(J.st["d"].qvel[:, :3]).copy(), (np.asarray(V.be.d.qvel) if a.other == "mjx" else V.be.state[:, 1 + V.be.nq:1 + V.be.nq + V.be.nv])[:, :3].copy()))
    db, dt_ = np.abs(bj - bv).max(1), np.abs(tj - tv).max(1)
    maxdev.append((float(db.max()), float(dt_.max())))
    for i in np.nonzero(dj)[0]:
        outs["jax"].append((k, int(i), float(J.attempts[i][-1]) if J.attempts[i] else None))
    for i in np.nonzero(dv)[0]:
        outs["mjx"].append((k, int(i), float(V.attempts[i][-1]) if V.attempts[i] else None))
    if first is None and (db.max() > 1e-3 or dt_.max() > 1e-3):
        i = int(np.argmax(np.maximum(db, dt_)))
        first = {"step": k, "env": i, "ball_jax": bj[i].round(4).tolist(), "ball_mjx": bv[i].round(4).tolist(),
                 "tool_jax": tj[i].round(4).tolist(), "tool_mjx": tv[i].round(4).tolist(),
                 "rel_jax": bool(np.asarray(J.st["ts"]["released"])[i]), "rel_mjx": bool(V.ts["released"][i]),
                 "t_jax": float(np.asarray(J.st["ts"]["t"])[i]), "t_mjx": float(V.ts["t"][i])}
    if any(dj) or any(dv):
        break_after = True
np.savez("/tmp/t3trace_%s.npz" % a.other, *[np.array([t[j] for t in TR]) for j in range(6)])
print(json.dumps({"first_dev_over_1mm": first, "dev_first10": maxdev[:10], "outcomes": outs}, ))
