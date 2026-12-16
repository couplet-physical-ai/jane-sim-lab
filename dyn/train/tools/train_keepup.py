"""R5 keep-up rung (dyntrain/keepupenv.py, event-law ball-paddle impacts, fixed paddle world): DAgger from the privileged
scripted expert, then ES, then eval cards (trained / warm start / expert / do-nothing at action latency 0 / 20 ms) with
the impact log for the second-engine cross-check (tools/paddle_xcheck3d.py) and the per-attempt contact audit.

  python tools/train_keepup.py --seed 0 --minutes 20 --name keepup-s0
  python tools/train_keepup.py --seed 0 --recard runs/keepup-s0 --attempts 256          # re-card the saved policy
  python tools/train_keepup.py --audit_only --attempts 256 --name keepup-audit           # world audit, no training
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.keepupenv import KeepUpEnv, expert_keepup          # noqa: E402
from dyntrain.ppo import ActorCritic, RunningNorm, evaluate      # noqa: E402
from dyntrain.es import es_train                                 # noqa: E402

TRAIN, EVAL = 20_000, 95_000
FAULTS = {0: "none", 1: "apex out of band / zone", 2: "double touch", 3: "ball on table / floor", 4: "time limit",
          5: "paddle-table touch (failed attempt)", 6: "rim crossing", 9: "reached N"}


def audit(ev):
    """Contact audit (prereg Amendments 16 / 17) of every pair the keep-up world can touch, per attempt through its end:
    paddle disc vs table top, paddle disc vs floor (spring-damper contacts: deepest penetration), ball vs table / floor
    at the judged landing (one 0.5 ms judge step past the plane), ball vs paddle face (the event law: no penetration by
    construction), ball vs the face's rim (NOT modelled: passes counted), the serve holder and the stand-in stage carry
    no geometry (no pair)."""
    A = np.array(ev.audit_log) if ev.audit_log else np.zeros((0, 5))
    out = {"attempts": int(len(A))}
    for j, name in enumerate(("paddle_table", "paddle_floor", "ball_landing")):
        x = A[:, j] if len(A) else np.zeros(0)
        out[name] = dict(deepest_mm=round(float(x.max() * 1000), 2) if len(x) else 0.0,
                         attempts_over_1mm=int((x > 0.001).sum()), attempts_touching=int((x > 0).sum()))
    out["ball_rim_pass_attempts"] = int((A[:, 3] > 0).sum()) if len(A) else 0
    out["ball_paddle_face"] = "event law (no penetration by construction)"
    return out


def card(ev, c, r):
    c = np.array(c)
    # bounces kept per attempt, from the credits evaluate() returned (its unbiased first-m-per-env set; a failed attempt,
    # paddle-table touch, is 0): c = log(1 + L) / log(1 + N) inverted exactly
    L = np.rint(np.expm1(c * np.log1p(ev.N))).astype(int)
    F = np.array(ev.fault_log)        # fault mix over every finished attempt (incl. the extra ones past m per env)
    return dict(attempts=int(len(c)), mean_credit=round(float(c.mean()), 4), run_score=round(float(np.mean(r)), 4) if r else None,
                attempts_logged=int(len(L)), L_median=float(np.median(L)), L_p10=float(np.percentile(L, 10)),
                L_mean=round(float(L.mean()), 2), share_ge5=round(float((L >= 5).mean()), 4),
                share_ge10=round(float((L >= 10).mean()), 4), share_ge20=round(float((L >= 20).mean()), 4),
                faults={FAULTS[int(k)]: int((F == k).sum()) for k in np.unique(F)},
                paddle_table_touch=round(float(np.mean(ev.ptouch_log)), 4), audit=audit(ev),
                rim_crossings=f"{int(sum(1 for x in ev.audit_log if x[3] > 0))} of {len(ev.audit_log)} attempts",
                rim_crossing_then_counted_bounce=int(sum(1 for x in ev.audit_log if x[3] > 1)))


def policy_fn(net, norm):
    if os.environ.get("DYN_POLICY_EXACT", "0") == "1":
        # cross-box exact inference (train6): float32 matmul kernels differ in their last bits across CPU ISAs (AVX512
        # Xeon vs AVX2 EPYC vs SVE), which 20-bounce rallies amplify; here the MLP runs in float64 and its action is
        # rounded to 1e-9, so a last-bit difference changes an action only when it sits on a rounding edge
        import copy
        net64 = copy.deepcopy(net).double()

        def fn(o):
            with torch.no_grad():
                y = net64.pi(torch.as_tensor(norm(o).astype(np.float64))).numpy()
            return np.round(y, 9)
        return fn

    def fn(o):
        with torch.no_grad():
            return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--bc_steps", type=int, default=409600)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--es_P", type=int, default=16)
    ap.add_argument("--es_R", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=768)
    ap.add_argument("--eval_n", type=int, default=256)
    ap.add_argument("--name", default="keepup-s0")
    ap.add_argument("--act_delay", default="0,0.02")
    ap.add_argument("--recard", default="")
    ap.add_argument("--audit_only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a.audit_only:
        out = os.path.join(root, "runs", a.name); os.makedirs(out, exist_ok=True)
        res = {}
        rng = np.random.default_rng(a.seed)
        for label in ("expert", "zero", "random"):
            ev = KeepUpEnv(a.eval_n, EVAL + 500 + a.seed)
            ev.log_impacts = label == "expert"
            fn = {"expert": lambda o, ev=ev: expert_keepup(ev), "zero": lambda o, ev=ev: np.zeros((ev.n, 5)),
                  "random": lambda o, ev=ev: rng.uniform(-1.5, 1.5, (ev.n, 5))}[label]
            c, r = evaluate(ev, fn, a.attempts)
            res[label] = card(ev, c, r)
            if ev.log_impacts:
                np.save(os.path.join(out, f"impacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
            print("AUDIT", label, json.dumps(res[label]), flush=True)
        json.dump(res, open(os.path.join(out, "world_audit.json"), "w"), indent=1)
        return
    if a.recard:
        env = KeepUpEnv(8, 0)
        ck = torch.load(os.path.join(a.recard, "policy.pt"), map_location="cpu", weights_only=False)
        net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
        norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
        sha = hashlib.sha256(open(os.path.join(a.recard, "policy.pt"), "rb").read()).hexdigest()
        res = {"sha256": sha}
        for L in (0.0, 0.02):
            ev = KeepUpEnv(a.eval_n, EVAL + a.seed, (L, L) if L > 0 else (0.0, 0.0))
            c, r = evaluate(ev, policy_fn(net, norm), a.attempts)
            res[f"trained@{int(L * 1000)}ms"] = card(ev, c, r)
            print("RECARD", L, json.dumps(res[f"trained@{int(L * 1000)}ms"]), flush=True)
        json.dump(res, open(os.path.join(a.recard, f"recard_{a.attempts}.json"), "w"), indent=1)
        return
    out = os.path.join(root, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    lat = tuple(float(x) for x in a.act_delay.split(","))
    env = KeepUpEnv(a.n, TRAIN + a.seed, lat)
    torch.manual_seed(a.seed)
    net = ActorCritic(env.obs_dim, env.nu)
    norm = RunningNorm(env.obs_dim)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    O, A_, hist = [], [], []
    steps = a.bc_steps // a.n
    t0 = time.time()
    for rnd in range(a.rounds + 1):
        o, cr, Ls = env.observe(), [], []
        for _ in range(steps):
            ex = expert_keepup(env).astype(np.float32)
            O.append(o); A_.append(ex)
            if rnd == 0:
                act = ex + 0.1 * rng.standard_normal(ex.shape)
            else:
                with torch.no_grad():
                    act = net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
            o, _, _, info = env.step(act)
            cr += info["credits"]; Ls += info["L"]
        if rnd == 0:
            norm.update(np.concatenate(O))
        X = torch.as_tensor(norm(np.concatenate(O)).astype(np.float32)); Y = torch.as_tensor(np.concatenate(A_))
        for ep in range(8):
            perm = torch.randperm(len(X))
            for k in range(0, len(X), 4096):
                i = perm[k:k + 4096]
                loss = ((net.pi(X[i]) - Y[i]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        hist.append(dict(round=rnd, samples=len(X), mse=round(float(loss), 5), wall_s=round(time.time() - t0),
                         rollout_credit=round(float(np.mean(cr)), 4) if cr else None,
                         rollout_L_median=float(np.median(Ls)) if Ls else None, rollout_attempts=len(cr)))
        print("DAGGER", json.dumps(hist[-1]), flush=True)
    with torch.no_grad():
        net.log_std.fill_(-1.0)
    net0 = {k: v.clone() for k, v in net.state_dict().items()}
    torch.save({"state_dict": net0, "norm": (norm.mean, norm.var, norm.count)}, os.path.join(out, "warm_start.pt"))
    curve = []
    if a.minutes > 0:
        eenv = KeepUpEnv(2 * a.es_P * a.es_R, TRAIN + 700 + a.seed, lat)
        curve = es_train(eenv, net, norm, a.minutes, out, P=a.es_P, R=a.es_R, sigma=0.005, lr=0.001, seed=a.seed,
                         log=lambda m: print(m, flush=True))
    wp = os.path.join(out, "policy.pt")
    torch.save({"state_dict": net.state_dict(), "norm": (norm.mean, norm.var, norm.count)}, wp)
    sha = hashlib.sha256(open(wp, "rb").read()).hexdigest()
    wnet = ActorCritic(env.obs_dim, env.nu); wnet.load_state_dict(net0)
    res = {"sha256": sha, "dagger": hist, "es_iters": len(curve),
           "contact_mode": "event law for ball-paddle impacts (P-1 (ii), Amendment 15)", "world": "keepupenv R5-keepup " + env.pace,
           "N": env.N}
    for L in (0.0, 0.02):
        for label in ("trained", "warm_start", "expert", "zero"):
            ev = KeepUpEnv(a.eval_n, EVAL + a.seed, (L, L) if L > 0 else (0.0, 0.0))
            ev.log_impacts = label in ("trained", "expert") and L == 0.0
            if label == "expert":
                fn = lambda o, ev=ev: expert_keepup(ev)
            elif label == "zero":
                fn = lambda o, ev=ev: np.zeros((ev.n, 5))
            else:
                fn = policy_fn(net if label == "trained" else wnet, norm)
            c, r = evaluate(ev, fn, a.attempts)
            res[f"{label}@{int(L * 1000)}ms"] = card(ev, c, r)
            if ev.log_impacts:
                np.save(os.path.join(out, f"impacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
            print("CARD", label, L, json.dumps(res[f"{label}@{int(L * 1000)}ms"]), flush=True)
            json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
    json.dump({"args": vars(a), "sha256": sha, "env": "dyntrain/keepupenv.py R5-keepup, stand-in stage + mounted paddle",
               "env_switches": {k: v for k, v in os.environ.items() if k.startswith("DYN_")}},
              open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("DONE", json.dumps({k: v for k, v in res.items() if k != "dagger"}), flush=True)


if __name__ == "__main__":
    main()
