"""(1) Equivalence: the same task definition on the CPU MuJoCo backend and the MJX backend, same seed, same actions:
ball trajectory deviation and attempt credits. (2) Throughput of the MJX physics chunk (one policy step = S physics
sub-steps) for growing env counts: physics steps / s and env-steps / s (the number section 4 of training-loop.md
rests on). Run on the GPU box first thing; on the devbox CPU only (1) with a small n.

  python bench_mjx.py --family r1-trap --equiv_n 4 --equiv_steps 150 --bench_n 1024,4096,8192 --bench_iters 20
"""
import argparse, json, time
import numpy as np
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="r1-trap")
    ap.add_argument("--equiv_n", type=int, default=4)
    ap.add_argument("--equiv_steps", type=int, default=150)
    ap.add_argument("--bench_n", default="")
    ap.add_argument("--bench_iters", type=int, default=20)
    ap.add_argument("--policy", default="zero", help="zero | sine (same open-loop actions on both backends)")
    a = ap.parse_args()
    import jax
    out = {"family": a.family, "jax_devices": [str(d) for d in jax.devices()]}
    spec = make_spec(a.family)
    if a.equiv_n > 0:
        envs = {b: VecEnv(spec, a.equiv_n, seed=4242, backend=b, nthread=2) for b in ("cpu", "mjx")}
        dev, cred = [], {"cpu": [], "mjx": []}
        t_m = time.time()
        for k in range(a.equiv_steps):
            act = np.zeros((a.equiv_n, envs["cpu"].nu)) if a.policy == "zero" else \
                np.sin(0.05 * k + np.arange(envs["cpu"].nu))[None].repeat(a.equiv_n, 0)
            res = {}
            for b, e in envs.items():
                _, _, d, info = e.step(act)
                res[b] = e.tool_p.copy(), d
                cred[b] += info["credits"]
            # ball positions after the step (both envs auto-reset on the same steps if they agree)
            bc = envs["cpu"].be.state[:, 1:4]
            bm = np.asarray(envs["mjx"].be.d.qpos[:, :3])
            dev.append(np.abs(bc - bm).max())
        dev = np.array(dev)
        out["equivalence"] = {"n": a.equiv_n, "policy_steps": a.equiv_steps,
                              "ball_pos_dev_m_max": float(dev.max()), "ball_pos_dev_m_median": float(np.median(dev)),
                              "first_step_dev_over_1mm": int(np.argmax(dev > 1e-3)) if (dev > 1e-3).any() else None,
                              "credits_cpu": cred["cpu"], "credits_mjx": cred["mjx"],
                              "wall_s_both": round(time.time() - t_m, 1)}
        print(json.dumps(out["equivalence"]), flush=True)
    if a.bench_n:
        from dyntrain.backends.mjx_backend import MjxBackend
        from dyntrain.scene import build_mjcf
        out["throughput"] = []
        for n in [int(x) for x in a.bench_n.split(",")]:
            be = MjxBackend(build_mjcf(spec), n, spec.family[:2], spec.ball.restitution_table)
            ctrl = np.zeros((n, spec.nsub, be.nu))
            t0 = time.time()
            be.step(ctrl)                                   # compile
            t_c = time.time() - t0
            t0 = time.time()
            for _ in range(a.bench_iters):
                be.step(ctrl)
            dt = time.time() - t0
            row = {"n_envs": n, "compile_s": round(t_c, 1), "env_steps_per_s": round(n * a.bench_iters / dt),
                   "physics_steps_per_s": round(n * a.bench_iters * spec.nsub / dt)}
            out["throughput"].append(row)
            print(json.dumps(row), flush=True)
    print("RESULT", json.dumps(out))


if __name__ == "__main__":
    main()
