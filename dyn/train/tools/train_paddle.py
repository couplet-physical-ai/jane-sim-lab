"""R4-floor paddle rung (dyntrain/paddleenv.py, event-law ball-paddle impacts): DAgger from the privileged scripted expert,
then ES, then eval cards (trained / expert / do-nothing at action latency 0 / 20 ms) with the impact log for the
second-engine cross-check (tools/paddle_xcheck.py).

  python tools/train_paddle.py --seed 0 --minutes 15 --name paddle-s0
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.paddleenv import PaddleEnv, expert_paddle          # noqa: E402
from dyntrain.ppo import ActorCritic, RunningNorm, evaluate      # noqa: E402
from dyntrain.es import es_train                                 # noqa: E402

TRAIN, EVAL = 10_000, 90_000


def audit(ev):
    """Contact audit (prereg Amendment 16): per attempt through its end, the deepest penetration of each pair the task
    can touch: paddle disc vs table top, paddle disc vs floor, ball vs floor / table at the judged landing (the ball-
    paddle face is the event law: no penetration by construction; the stage carries no geometry in this stand-in)."""
    A = np.array(ev.audit_log) if ev.audit_log else np.zeros((0, 5))
    out = {"attempts": int(len(A))}
    for j, name in enumerate(("paddle_table", "paddle_floor", "ball_landing")):
        x = A[:, j] if len(A) else np.zeros(0)
        out[name] = dict(deepest_mm=round(float(x.max() * 1000), 2) if len(x) else 0.0,
                         attempts_over_1mm=int((x > 0.001).sum()))
    out["rim_crossings"] = f"{int((A[:, 4] > 0).sum()) if len(A) else 0} of {len(A)} attempts (a fault: the rim is not modelled)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--bc_steps", type=int, default=102400)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--es_P", type=int, default=16)
    ap.add_argument("--es_R", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=1280)
    ap.add_argument("--name", default="paddle-s0")
    ap.add_argument("--act_delay", default="0,0.02")
    ap.add_argument("--recard", default="", help="run dir: only re-card its saved policy on the current env (trained / zero)")
    ap.add_argument("--weights", default="policy.pt", help="--recard: which saved weights (policy.pt | warm_start.pt)")
    ap.add_argument("--eval_off", type=int, default=0, help="--recard: eval stream offset (fresh attempts: > 0)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.recard:
        env = PaddleEnv(8, 0)
        ck = torch.load(os.path.join(a.recard, a.weights), map_location="cpu", weights_only=False)
        net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
        norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
        res = {}
        for L in (0.0, 0.02):
            ev = PaddleEnv(256, EVAL + a.seed + a.eval_off, (L, L) if L > 0 else (0.0, 0.0))
            ev.log_impacts = L == 0.0

            def fn(o):
                with torch.no_grad():
                    return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
            c, r = evaluate(ev, fn, a.attempts)
            if ev.log_impacts:
                np.save(os.path.join(a.recard, f"impacts_recard_{a.weights.replace('.pt', '')}_off{a.eval_off}.npy"),
                        np.array([np.concatenate(x) for x in ev.impacts]))
            cc = np.array(c)
            res[f"trained@{int(L * 1000)}ms"] = dict(attempts=len(cc), inner=round(float((cc == 1).mean()), 4),
                                                     outer=round(float((cc == 0.5).mean()), 4), mean_credit=round(float(np.mean(c)), 4),
                                                     paddle_table_touch=round(float(np.mean(ev.ptouch_log)), 4), audit=audit(ev))
        res["weights"] = a.weights
        res["sha256"] = hashlib.sha256(open(os.path.join(a.recard, a.weights), "rb").read()).hexdigest()
        res["eval_stream"] = EVAL + a.seed + a.eval_off
        res["env_switches"] = {k: v for k, v in os.environ.items() if k.startswith("DYN_")}
        nm = "recard_with_table_contact.json" if a.weights == "policy.pt" and a.eval_off == 0 else \
            f"recard_{a.weights.replace('.pt', '')}_off{a.eval_off}_{a.attempts}.json"
        json.dump(res, open(os.path.join(a.recard, nm), "w"), indent=1)
        print("RECARD", a.recard, json.dumps(res), flush=True)
        return
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", a.name)
    os.makedirs(out, exist_ok=True)
    lat = tuple(float(x) for x in a.act_delay.split(","))
    env = PaddleEnv(a.n, TRAIN + a.seed, lat)
    torch.manual_seed(a.seed)
    net = ActorCritic(env.obs_dim, env.nu)
    norm = RunningNorm(env.obs_dim)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    O, A_, hist = [], [], []
    steps = a.bc_steps // a.n
    for rnd in range(a.rounds + 1):
        o, cr = env.observe(), []
        for _ in range(steps):
            ex = expert_paddle(env).astype(np.float32)
            O.append(o); A_.append(ex)
            if rnd == 0:
                act = ex + 0.1 * rng.standard_normal(ex.shape)
            else:
                with torch.no_grad():
                    act = net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
            o, _, _, info = env.step(act)
            cr += info["credits"]
        if rnd == 0:
            norm.update(np.concatenate(O))
        X = torch.as_tensor(norm(np.concatenate(O)).astype(np.float32)); Y = torch.as_tensor(np.concatenate(A_))
        for ep in range(10):
            perm = torch.randperm(len(X))
            for k in range(0, len(X), 2048):
                i = perm[k:k + 2048]
                loss = ((net.pi(X[i]) - Y[i]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        hist.append(dict(round=rnd, samples=len(X), mse=round(float(loss), 5), rollout_credit=round(float(np.mean(cr)), 4) if cr else None))
        print("DAGGER", json.dumps(hist[-1]), flush=True)
    with torch.no_grad():
        net.log_std.fill_(-1.0)
    net0 = {k: v.clone() for k, v in net.state_dict().items()}
    torch.save({"state_dict": net0, "norm": (norm.mean, norm.var, norm.count)}, os.path.join(out, "warm_start.pt"))
    eenv = PaddleEnv(2 * a.es_P * a.es_R, TRAIN + 700 + a.seed, lat)
    curve = es_train(eenv, net, norm, a.minutes, out, P=a.es_P, R=a.es_R, sigma=0.005, lr=0.001, seed=a.seed,
                     log=lambda m: print(m, flush=True))
    wp = os.path.join(out, "policy.pt")
    torch.save({"state_dict": net.state_dict(), "norm": (norm.mean, norm.var, norm.count)}, wp)
    sha = hashlib.sha256(open(wp, "rb").read()).hexdigest()
    wnet = ActorCritic(env.obs_dim, env.nu); wnet.load_state_dict(net0)
    res = {"sha256": sha, "dagger": hist, "es_iters": len(curve), "contact_mode": "event law for ball-paddle impacts (P-1 (ii), Amendment 15)"}
    for L in (0.0, 0.02):
        for label in ("trained", "warm_start", "expert", "zero"):
            ev = PaddleEnv(256, EVAL + a.seed, (L, L) if L > 0 else (0.0, 0.0))
            ev.log_impacts = label in ("trained", "expert") and L == 0.0
            n_ = net if label == "trained" else wnet

            def fn(o, ev=ev, n_=n_, label=label):
                if label == "expert":
                    return expert_paddle(ev)
                if label == "zero":
                    return np.zeros((ev.n, 5))
                with torch.no_grad():
                    return n_.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
            c, r = evaluate(ev, fn, a.attempts)
            c = np.array(c)
            res[f"{label}@{int(L * 1000)}ms"] = dict(attempts=len(c), mean_credit=round(float(c.mean()), 4),
                                                   inner=round(float((c == 1).mean()), 4), outer=round(float((c == 0.5).mean()), 4),
                                                   run_score=round(float(np.mean(r)), 4) if r else None,
                                                   paddle_table_touch=round(float(np.mean(ev.ptouch_log)), 4) if ev.ptouch_log else 0.0,
                                                   audit=audit(ev))
            if ev.log_impacts:
                np.save(os.path.join(out, f"impacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
            print("CARD", label, L, json.dumps(res[f"{label}@{int(L * 1000)}ms"]), flush=True)
    json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
    json.dump({"args": vars(a), "sha256": sha, "env": "dyntrain/paddleenv.py R4-floor slow, stand-in stage + mounted paddle"},
              open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
