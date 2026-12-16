"""Env smoke: throughput and attempt credits for fixed policies (zero = stage stays home, random, oracle = reads the
TRUE launcher state, a solvability check of the env, never a policy input)."""
import argparse, time, json
import numpy as np
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv


def oracle_action(env):
    ts, sc = env.ts, env.scale
    home = env.be.home
    if env.rung == "r1":
        p0, v0 = ts["p0"][:, :2], ts["v0"][:, :2]
        u = v0 / (np.linalg.norm(v0, axis=-1, keepdims=True) + 1e-9)
        s = ((home[:2] - p0) * u).sum(-1, keepdims=True)
        tgt = p0 + s * u
        return (tgt - home[:2]) / sc
    aux = ts.get("aux")
    # R2: the catch-box point the launcher aimed at is not in ts; integrate the drag-free path to the cup height
    p0, v0 = ts["p0"], ts["v0"]
    zc = home[2] + 0.06
    a, b, c = -4.905, v0[:, 2], p0[:, 2] - zc
    t = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    tgt = p0 + v0 * t[:, None]
    tgt[:, 2] = home[2] - 0.0
    return (tgt - home) / sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="r1-trap")
    ap.add_argument("--pace", default="slow")
    ap.add_argument("--policy", default="zero")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--dr", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    spec = make_spec(a.family, a.pace)
    env = VecEnv(spec, a.n, seed=a.seed, dr_level=a.dr, nthread=a.threads)
    rng = np.random.default_rng(a.seed + 1)
    credits, runs = [], []
    t0 = time.time()
    for _ in range(a.steps):
        if a.policy == "zero":
            act = np.zeros((a.n, env.nu))
        elif a.policy == "random":
            act = rng.uniform(-1, 1, (a.n, env.nu))
        else:
            act = oracle_action(env)
        _, _, _, info = env.step(act)
        credits += info["credits"]
        runs += info["runs"]
    dt = time.time() - t0
    out = {"family": a.family, "pace": a.pace, "policy": a.policy, "dr": a.dr, "n": a.n,
           "env_steps": a.n * a.steps, "env_steps_per_s": round(a.n * a.steps / dt, 1),
           "physics_steps_per_s": round(a.n * a.steps * spec.nsub / dt, 1), "attempts": len(credits),
           "mean_credit": round(float(np.mean(credits)), 4) if credits else None,
           "runs": len(runs), "mean_run_score": round(float(np.mean(runs)), 4) if runs else None}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
