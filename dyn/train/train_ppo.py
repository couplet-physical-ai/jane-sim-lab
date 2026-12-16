"""Train PPO on a rung, then evaluate the trained policy (mean action) against the zero-action baseline on EVAL seeds
(disjoint from the train seeds). Writes runs/<name>/{curve.csv, curve.png, policy.pt, manifest.json, eval.json}.

  python train_ppo.py --family r1-trap --minutes 8 --n 64 --threads 3 --name r1-cpu-smoke
"""
import argparse, json, os, time
import numpy as np
import torch
from dyntrain.spec import make_spec
from dyntrain.vecenv import VecEnv as _VecEnv


def VecEnv(spec, n, seed, dr_level=0.0, nthread=4, backend="cpu"):
    if backend == "arm" and spec.family.startswith("r2"):   # R2 cup on the recorded arm (dyntrain/armr2env.py)
        from dyntrain.armr2env import ArmR2Env
        return ArmR2Env(spec, n, seed, dr_level, nthread=nthread)
    if backend == "arm":     # the recorded 6-joint lab arm with the mounted blocker (dyntrain/armenv.py), CPU MuJoCo
        from dyntrain.armenv import ArmR1Env
        return ArmR1Env(spec, n, seed, dr_level, nthread=nthread)
    if backend == "jax":     # everything on the device (dyntrain/jaxenv.py)
        from dyntrain.jaxenv import JaxVecEnv
        return JaxVecEnv(spec, n, seed, dr_level)
    return _VecEnv(spec, n, seed=seed, dr_level=dr_level, nthread=nthread, backend=backend)
from dyntrain import task as T
from dyntrain.ppo import train, evaluate

TRAIN_SEED_BASE, EVAL_SEED_BASE = 10_000, 90_000   # train cells vs eval cells: disjoint launcher / DR streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="r1-trap")
    ap.add_argument("--pace", default="slow")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--dr", type=float, default=0.0, help="DR level 0 (nominal) .. 1 (full public ranges)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--eval_attempts", type=int, default=300)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/ckpt.pt (spot reclaim)")
    ap.add_argument("--eval_n", type=int, default=0, help="envs for evaluation (0 = --n)")
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--backend", default="cpu", help="cpu (MuJoCo, threads) | mjx (MuJoCo MJX physics on the GPU)")
    ap.add_argument("--bc_steps", type=int, default=0, help="policy steps of scripted-expert data for a BC warm start (0 = none)")
    ap.add_argument("--bc_epochs", type=int, default=10)
    ap.add_argument("--dagger_rounds", type=int, default=4)
    ap.add_argument("--log_std0", type=float, default=-1.0)
    ap.add_argument("--algo", default="ppo", help="ppo | es (parameter-space ES fine-tune of the warm-started actor)")
    ap.add_argument("--es_P", type=int, default=32)
    ap.add_argument("--es_R", type=int, default=8)
    ap.add_argument("--es_sigma", type=float, default=0.02)
    ap.add_argument("--es_lr", type=float, default=0.002)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic_warmup", type=int, default=0)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--history", type=int, default=0, help="tracker samples in the observation (0 = spec default 8)")
    ap.add_argument("--est_window", type=float, default=0.0, help="> 0: LS ball estimate over the last W s as an input")
    ap.add_argument("--act_delay", default="0,0", help="action latency U[lo,hi] s per attempt, training (the latency axis)")
    ap.add_argument("--eval_latencies", default="", help="e.g. 0,0.005,0.01,0.02: eval cards at fixed action latency")
    ap.add_argument("--init_from", default="", help="run dir: warm start from its policy.pt + obs norm (transfer; "
                    "replaces DAgger when --bc_steps 0)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, a.threads))
    spec = make_spec(a.family, a.pace)
    if a.history:
        spec.tracker.history = a.history
    spec.tracker.est_window = a.est_window
    spec.act_delay = tuple(float(x) for x in a.act_delay.split(","))
    name = a.name or f"{a.family}-{a.pace}-dr{a.dr}-s{a.seed}-{time.strftime('%H%M%S')}"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", name)
    env = VecEnv(spec, a.n, seed=TRAIN_SEED_BASE + a.seed, dr_level=a.dr, nthread=a.threads, backend=a.backend)
    extra = {"family": a.family, "pace": a.pace, "spec_sha": spec.sha(), "spec": json.loads(spec.to_json()),
             "dr_level": a.dr, "dr_ranges_public": T.DR_FULL, "train_seed": TRAIN_SEED_BASE + a.seed,
             "train_cells": "launcher + DR draws from the public 1A spec, train stream only; no first-time task",
             "backend": a.backend, "n_envs": a.n}
    init = None
    if a.bc_steps > 0:
        from dyntrain.vecenv import expert_r1, expert_r2
        expert_fn = expert_r1 if a.family.startswith("r1") else expert_r2

        def init(net, norm):
            """Warm start by DAgger on a scripted expert (privileged teacher: the launcher state; the student sees only
            its tracker observation). Round 0 rolls the expert (with action noise); rounds 1.. roll the STUDENT and
            label every visited state with the expert's action, so the student learns to recover from its own
            mistakes (plain BC compounded errors through tool velocity / previous-action inputs: 0.00 credit,
            19:3xZ). The obs-normalizer is set from round 0 and frozen during DAgger."""
            benv = VecEnv(spec, a.n, seed=TRAIN_SEED_BASE + 500 + a.seed, dr_level=a.dr, nthread=a.threads,
                          backend=a.backend)
            rng = np.random.default_rng(a.seed)
            O, A_ = [], []
            steps = max(1, a.bc_steps // a.n)
            opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
            hist = []
            for rnd in range(a.dagger_rounds + 1):
                o = benv.observe()
                cr = []
                for _ in range(steps):
                    ex = expert_fn(benv).astype(np.float32)
                    O.append(o); A_.append(ex)
                    if rnd == 0:
                        act = ex + 0.3 * rng.standard_normal(ex.shape)
                    else:
                        with torch.no_grad():
                            act = net.pi(torch.as_tensor(norm(o).astype(np.float32), device=a.device)).cpu().numpy()
                    o, _, _, info = benv.step(act)
                    cr += info["credits"]
                if rnd == 0:
                    _o = np.concatenate(O)
                    norm.update(_o[np.isfinite(_o).all(1)])
                Xn, Yn = np.concatenate(O), np.concatenate(A_)
                ok = np.isfinite(Xn).all(1) & np.isfinite(Yn).all(1)   # a blown-up env row must not poison BC (NaN mse, 23:2xZ)
                X = torch.as_tensor(norm(Xn[ok]).astype(np.float32), device=a.device)
                Y = torch.as_tensor(Yn[ok], device=a.device)
                for ep in range(a.bc_epochs):
                    perm = torch.randperm(len(X), device=a.device)
                    for k in range(0, len(X), 2048):
                        idx = perm[k:k + 2048]
                        loss = ((net.pi(X[idx]) - Y[idx]) ** 2).mean()
                        opt.zero_grad(); loss.backward(); opt.step()
                hist.append({"round": rnd, "samples": int(len(X)), "mse": round(float(loss.detach()), 5),
                             "rollout_credit": round(float(np.mean(cr)), 4) if cr else None, "n_attempts": len(cr)})
                print("DAGGER", json.dumps(hist[-1]), flush=True)
            with torch.no_grad():
                net.log_std.fill_(a.log_std0)
            extra["warm_start"] = {"method": "DAgger on the scripted expert (privileged launcher state)", "rounds": hist,
                                   "seed_stream": TRAIN_SEED_BASE + 500 + a.seed}
    if a.algo == "es":
        from dyntrain.ppo import ActorCritic, RunningNorm
        from dyntrain.es import es_train
        import hashlib
        torch.manual_seed(a.seed)
        os.makedirs(out, exist_ok=True)
        net = ActorCritic(env.obs_dim, env.nu, tuple(int(h) for h in a.hidden.split(',')))
        norm = RunningNorm(env.obs_dim)
        if a.init_from:
            ck = torch.load(os.path.join(a.init_from, "policy.pt"), map_location="cpu", weights_only=False)
            net.load_state_dict(ck["state_dict"])
            norm.mean, norm.var, norm.count = (np.asarray(x) if i < 2 else x for i, x in enumerate(ck["norm"]))
            with torch.no_grad():
                net.log_std.fill_(a.log_std0)
            src = json.load(open(os.path.join(a.init_from, "manifest.json")))
            extra["warm_start"] = {"method": "transfer: weights + obs norm of another run", "from": a.init_from,
                                   "from_sha256": src.get("sha256")}
            init = (lambda net, norm: None) if init is None else init
        if init is not None:
            init(net, norm)
        net0 = {k: v.clone() for k, v in net.state_dict().items()}
        eenv = VecEnv(spec, 2 * a.es_P * a.es_R, seed=TRAIN_SEED_BASE + 700 + a.seed, dr_level=a.dr,
                      nthread=a.threads, backend=a.backend)
        t_es = time.time()
        curve = es_train(eenv, net, norm, a.minutes, out, P=a.es_P, R=a.es_R, sigma=a.es_sigma, lr=a.es_lr,
                         seed=a.seed, log=lambda m: print(m, flush=True))
        wpath = os.path.join(out, "policy.pt")
        torch.save({"state_dict": net.state_dict(), "norm": (norm.mean, norm.var, norm.count)}, wpath)
        sha = hashlib.sha256(open(wpath, "rb").read()).hexdigest()
        extra.update({"algo": "ES (antithetic, rank-normalized, Adam) from the warm start", "es": vars(a),
                      "es_wall_s": round(time.time() - t_es, 1), "sha256": sha})
        json.dump(extra, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=str)
        curve = []
    else:
      net, norm, curve, sha = train(env, a.minutes, out, seed=a.seed, device=a.device, T=a.T, lr=a.lr, critic_warmup=a.critic_warmup, epochs=a.epochs, minibatches=a.minibatches, manifest_extra=extra,
                                 hidden=tuple(int(h) for h in a.hidden.split(',')), init=init, resume=a.resume)

    def pol(o):
        with torch.no_grad():
            return net.pi(torch.as_tensor(norm(o).astype(np.float32), device=a.device)).cpu().numpy()
    res = {}
    from dyntrain.vecenv import expert_r1, expert_r2
    exp_fn = expert_r1 if a.family.startswith("r1") else expert_r2
    labels = ["trained", "zero", "expert"]
    warm_fn = None
    if a.algo == "es" and init is not None:
        from dyntrain.ppo import ActorCritic
        wnet = ActorCritic(env.obs_dim, env.nu, tuple(int(h) for h in a.hidden.split(',')))
        wnet.load_state_dict(net0)

        def warm_fn(o):
            with torch.no_grad():
                return wnet.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
        labels.append("warm_start")
    for label in labels:
        en = a.eval_n or a.n
        ev = VecEnv(spec, en, seed=EVAL_SEED_BASE + a.seed, dr_level=a.dr, nthread=a.threads, backend=a.backend)
        fn = {"trained": pol, "zero": lambda o, en=en: np.zeros((en, env.nu)), "expert": lambda o, ev=ev: exp_fn(ev),
              "warm_start": warm_fn}[label]
        c, r = evaluate(ev, fn, a.eval_attempts)
        res[label] = {"attempts": len(c), "mean_credit": round(float(np.mean(c)), 4),
                      "runs": len(r), "mean_run_score": round(float(np.mean(r)), 4) if r else None}
    res["sha256"] = sha
    res["env_steps"] = curve[-1][1] if curve else 0
    json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
    print("EVAL", json.dumps(res), flush=True)
    if a.eval_latencies:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        from eval_policy import latency_cards
        lat = latency_cards(spec, net, norm, [float(x) for x in a.eval_latencies.split(",")], a.eval_n or a.n,
                            a.eval_attempts, a.seed, a.threads, a.backend, a.device)
        json.dump(lat, open(os.path.join(out, "eval_latency.json"), "w"), indent=1)
        print("EVAL_LAT", json.dumps(lat), flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c = np.array([[r[1], r[3], r[5]] for r in curve], float)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(c[:, 0], c[:, 1], label="attempt credit (training policy, sampled)")
        ax.plot(c[:, 0], c[:, 2], ".", ms=3, label="run score of K=5 (ladder metric)")
        ax.axhline(res["zero"]["mean_credit"], color="grey", lw=1, label="zero-action baseline (eval)")
        if "expert" in res:
            ax.axhline(res["expert"]["mean_credit"], color="tab:green", lw=1, ls=":", label="scripted expert (eval)")
        ax.axhline(res["trained"]["mean_credit"], color="k", lw=1, ls="--", label="trained, mean action (eval)")
        ax.set_xlabel("env steps")
        ax.set_ylabel("credit")
        ax.set_title(f"{a.family} {a.pace} DR {a.dr}: PPO smoke ({a.minutes} min)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "curve.png"), dpi=110)
    except Exception as e:
        print("plot failed", e)


if __name__ == "__main__":
    main()
