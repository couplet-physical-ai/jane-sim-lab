"""R6a-volley WALL RALLY rung (dyntrain/wallenv.py, slow tier; event-law ball-paddle impacts, the wall bounce by the same
law with WORKING wall coefficients, G-WALL open): DAgger from the privileged scripted expert (ES only with --minutes > 0;
the ship gate keeps the better of warm start / ES), then eval cards (trained / warm start / expert / do-nothing at action
latency 0 / 20 ms) with the paddle AND wall impact logs for the second-engine cross-checks (tools/paddle_xcheck3d.py,
tools/paddle_xcheck3d.py --surface wall) and the per-attempt contact audit (incl. stage reach and contact force).

  python tools/train_wall.py --seed 0 --name wall-s0
  python tools/train_wall.py --seed 0 --recard runs/wall-s0 --attempts 384          # re-card the saved policy
  python tools/train_wall.py --audit_only --attempts 256 --name wall-audit           # world audit, no training
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.wallenv import WallEnv as KeepUpEnv, expert_wall as expert_keepup, FAULTS, TRAVEL   # noqa: E402
from dyntrain.ppo import ActorCritic, RunningNorm      # noqa: E402
from dyntrain.es import es_train                                 # noqa: E402

TRAIN, EVAL = 30_000, 97_000


def audit(ev):
    """Contact audit (prereg Amendments 16 / 17) of every pair the wall world can touch, per attempt through its end:
    paddle disc vs table top / floor / wall (spring-damper contacts: deepest penetration and the peak contact force; any
    touch fails the attempt), ball vs table / floor at the judged landing (one 0.5 ms judge step past the plane), ball vs
    paddle face and ball vs wall (the event law: no penetration by construction), ball vs the face's rim (NOT modelled:
    a crossing is a fault), ball past the wall's extent (a fault). The serve feeder and the stand-in stage carry no
    geometry (no pair). Stage reach: the paddle centre vs the drawn stage's working travel box (reported, not enforced)."""
    A = np.array(ev.audit_log, dtype=float) if ev.audit_log else np.zeros((0, 15))
    out = {"attempts": int(len(A))}
    for j, name in enumerate(("paddle_table", "paddle_floor", "paddle_wall", "ball_landing")):
        x = A[:, j] if len(A) else np.zeros(0)
        out[name] = dict(deepest_mm=round(float(x.max() * 1000), 2) if len(x) else 0.0,
                         attempts_over_1mm=int((x > 0.001).sum()), attempts_touching=int((x > 0).sum()))
    F = A[:, 5] if len(A) else np.zeros(0)
    out["paddle_contact_force_N"] = dict(attempts_with_force=int((F > 0).sum()),
                                         median_of_touching=round(float(np.median(F[F > 0])), 1) if (F > 0).any() else 0.0,
                                         max=round(float(F.max()), 1) if len(F) else 0.0,
                                         note="stand-in stage: no recorded force capacity; any paddle touch fails the attempt")
    out["ball_rim_crossing_attempts"] = int((A[:, 4] > 0).sum()) if len(A) else 0
    out["ball_paddle_face"] = "event law (no penetration by construction)"
    out["ball_wall"] = "event law, working wall coefficients (table line e 0.99 - 0.0306 v_n, mu 0.25); G-WALL open"
    out["stage_reach"] = dict(travel_box_offsets=[TRAVEL[0].round(3).tolist(), TRAVEL[1].round(3).tolist()],
                              attempts_outside=int(A[:, 6].sum()) if len(A) else 0,
                              max_excursion_xyz_m=A[:, 7:10].max(0).round(3).tolist() if len(A) else None,
                              paddle_hits=len(ev.hit_reach_log),
                              hits_outside=int(sum(1 for h in ev.hit_reach_log if not h[0])))
    return out


def evaluate_tj(env, policy_fn, attempts):
    """ppo.evaluate (the same unbiased first-m-per-env set, the same credits and runs) that ALSO returns the judge's
    "travel judged" credits (train7: an attempt whose paddle carriage left the stage's travel box by > 5 mm at any time
    fails) and the per-attempt carriage excess, for the same attempts."""
    from dyntrain.spec import run_score
    n = env.n
    m = max(1, -(-attempts // n))
    per, tj, tx = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
    obs = env.observe()
    while min(len(x) for x in per) < m:
        obs, _, done, info = env.step(policy_fn(obs))
        for i, c, ct, e in zip(np.nonzero(done)[0], info["credits"], info["credits_tj"], info["texc"]):
            if len(per[i]) < m:
                per[i].append(c); tj[i].append(ct); tx[i].append(e)
    credits = [c for x in per for c in x]
    K = env.spec.K
    runs = [run_score(x[j:j + K]) for x in per for j in range(0, len(x) - K + 1, K)]
    env._tj = ([c for x in tj for c in x], [e for x in tx for e in x])
    return credits, runs


def _q(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    return dict(n=int(len(x)), p10=round(float(np.percentile(x, 10)), 2), median=round(float(np.median(x)), 2),
                p90=round(float(np.percentile(x, 90)), 2), max=round(float(x.max()), 2))


def pace_travel(ev):
    """train7 additions to every card: the honest pace (m/s; serve = the feeder's release speed, paddle_in = the ball
    reaching the paddle (absolute / relative to the moving face), paddle_out = leaving it, wall_in = reaching the wall,
    spin at the hit rad/s) over every finished and unfinished attempt of the eval, and the stage-travel judge line."""
    out = {"pace_m_s": {k: _q(v) for k, v in ev.pace_log.items()}}
    if getattr(ev, "_tj", None) is not None:
        ctj, tx = ev._tj
        tx = np.array(tx)
        out["stage_travel"] = dict(attempts=int(len(tx)), inside=int((tx <= 0).sum()),
                                   within_5mm=int((tx <= 0.005).sum()), max_excess_m=round(float(tx.max()), 4) if len(tx) else 0.0,
                                   median_excess_m=round(float(np.median(tx)), 4) if len(tx) else 0.0,
                                   travel_judged_credit=round(float(np.mean(ctj)), 4) if len(ctj) else None,
                                   tol_m=0.005, action_interface_margin_m=ev.travel_act)
    return out


def card(ev, c, r):
    c = np.array(c)
    # bounces kept per attempt, from the credits evaluate() returned (its unbiased first-m-per-env set; a failed attempt,
    # paddle-table touch, is 0): c = log(1 + L) / log(1 + N) inverted exactly
    L = np.rint(np.expm1(c * np.log1p(ev.N))).astype(int)
    A = np.array(ev.audit_log, dtype=float) if ev.audit_log else np.zeros((0, 15))
    F = np.array(ev.fault_log)        # fault mix over every finished attempt (incl. the extra ones past m per env)
    return dict(attempts=int(len(c)), mean_credit=round(float(c.mean()), 4), run_score=round(float(np.mean(r)), 4) if r else None,
                attempts_logged=int(len(L)), L_median=float(np.median(L)), L_p10=float(np.percentile(L, 10)),
                L_mean=round(float(L.mean()), 2), share_ge3=round(float((L >= 3).mean()), 4),
                share_ge5=round(float((L >= 5).mean()), 4),
                share_ge10=round(float((L >= 10).mean()), 4), share_geN=round(float((L >= ev.N).mean()), 4),
                paddle_exit_speed_min_median=round(float(np.median(A[A[:, 12] < 90, 12])), 2) if (A[:, 12] < 90).any() else None,
                faults={FAULTS[int(k)]: int((F == k).sum()) for k in np.unique(F)},
                paddle_table_touch=round(float(np.mean(ev.ptouch_log)), 4), audit=audit(ev),
                rim_crossings=f"{int(sum(1 for x in ev.audit_log if x[4] > 0))} of {len(ev.audit_log)} attempts", **pace_travel(ev))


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
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--bc_steps", type=int, default=409600)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--es_P", type=int, default=16)
    ap.add_argument("--es_R", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=384)
    ap.add_argument("--eval_n", type=int, default=128)
    ap.add_argument("--name", default="wall-s0")
    ap.add_argument("--labels", default="trained,expert,zero")
    ap.add_argument("--act_delay", default="0,0.02")
    ap.add_argument("--recard", default="")
    ap.add_argument("--recard_tag", default="")
    ap.add_argument("--huber", type=float, default=0.0, help="DAgger fit: smooth-L1 loss with this beta (0 = MSE)")
    ap.add_argument("--clip", type=float, default=0.0, help="DAgger fit: gradient-norm clip (0 = off, as 6b30b0c)")
    ap.add_argument("--bad_w", type=float, default=1.0, help="train9: DAgger fit weight of the states between a PERTURBED "
                    "wall rebound and the next paddle hit (RECOVER tier; 1 = unchanged)")
    ap.add_argument("--audit_only", action="store_true")
    ap.add_argument("--all_lat", action="store_true", help="recard: every label at 0 AND 20 ms (default: only trained at 20 ms)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a.audit_only:
        out = os.path.join(root, "runs", a.name); os.makedirs(out, exist_ok=True)
        res = {}
        rng = np.random.default_rng(a.seed)
        for label in ("expert", "zero", "random"):
            ev = KeepUpEnv(a.eval_n, EVAL + 500 + a.seed)
            ev.log_impacts = label in ("expert", "random")
            fn = {"expert": lambda o, ev=ev: expert_keepup(ev), "zero": lambda o, ev=ev: np.zeros((ev.n, 5)),
                  "random": lambda o, ev=ev: rng.uniform(-1.5, 1.5, (ev.n, 5))}[label]
            c, r = evaluate_tj(ev, fn, a.attempts)
            res[label] = card(ev, c, r)
            if ev.log_impacts:
                np.save(os.path.join(out, f"impacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
                np.save(os.path.join(out, f"wallimpacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.wall_impacts]))
            print("AUDIT", label, json.dumps(res[label]), flush=True)
        json.dump(res, open(os.path.join(out, "world_audit.json"), "w"), indent=1)
        return
    if a.recard:
        env = KeepUpEnv(8, 0)
        ck = torch.load(os.path.join(a.recard, "policy.pt"), map_location="cpu", weights_only=False)
        net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
        norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
        sha = hashlib.sha256(open(os.path.join(a.recard, "policy.pt"), "rb").read()).hexdigest()
        exact = os.environ.get("DYN_POLICY_EXACT", "0") == "1"
        tag = ("_exact" if exact else "") + (f"_{a.recard_tag}" if a.recard_tag else "")
        res = {"sha256": sha, "policy_exact": exact, "env_switches": {k: v for k, v in os.environ.items() if k.startswith("DYN_")}}
        for L in (0.0, 0.02):
            for label in a.labels.split(","):
                if L > 0 and label != "trained" and not a.all_lat:
                    continue
                ev = KeepUpEnv(a.eval_n, EVAL + a.seed, (L, L) if L > 0 else (0.0, 0.0))
                ev.log_impacts = L == 0.0
                fn = {"trained": policy_fn(net, norm), "expert": lambda o, ev=ev: expert_keepup(ev),
                      "zero": lambda o, ev=ev: np.zeros((ev.n, 5))}[label]
                c, r = evaluate_tj(ev, fn, a.attempts)
                key = f"{label}@{int(L * 1000)}ms"
                res[key] = card(ev, c, r)
                if ev.log_impacts:
                    np.save(os.path.join(a.recard, f"impacts_{label}{tag}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
                    np.save(os.path.join(a.recard, f"wallimpacts_{label}{tag}.npy"), np.array([np.concatenate(x) for x in ev.wall_impacts]))
                print("RECARD", key, json.dumps(res[key]), flush=True)
                json.dump(res, open(os.path.join(a.recard, f"recard{tag}_{a.attempts}.json"), "w"), indent=1)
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
    W_ = []        # train9: per-sample flag, the state lies between a perturbed wall rebound and the next paddle hit
    steps = a.bc_steps // a.n
    t0 = time.time()
    for rnd in range(a.rounds + 1):
        o, cr, Ls = env.observe(), [], []
        for _ in range(steps):
            ex = expert_keepup(env).astype(np.float32)
            O.append(o); A_.append(ex)
            if a.bad_w != 1.0:
                st_ = env.st
                W_.append(((st_["walls"] > 0) & (st_["walls"] % env.BAD_K == 0) & ~st_["to_wall"]).astype(np.float32))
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
        Wt = torch.as_tensor(1.0 + (a.bad_w - 1.0) * np.concatenate(W_)) if a.bad_w != 1.0 else None
        for ep in range(8):
            perm = torch.randperm(len(X))
            for k in range(0, len(X), 4096):
                i = perm[k:k + 4096]
                if Wt is not None:  # train9: weighted fit (the perturbed-rebound states count bad_w times)
                    pe = torch.nn.functional.smooth_l1_loss(net.pi(X[i]), Y[i], beta=a.huber, reduction="none") if a.huber > 0 \
                        else (net.pi(X[i]) - Y[i]) ** 2
                    loss = (pe.mean(1) * Wt[i]).sum() / Wt[i].sum()
                elif a.huber > 0:     # robust fit: a few huge expert labels (plans to far-away hit points) cannot dominate
                    loss = torch.nn.functional.smooth_l1_loss(net.pi(X[i]), Y[i], beta=a.huber)
                else:
                    loss = ((net.pi(X[i]) - Y[i]) ** 2).mean()
                opt.zero_grad(); loss.backward()
                if a.clip > 0:      # train6: s1's DAgger fit diverged at round 6 (mse 8.7) without it
                    torch.nn.utils.clip_grad_norm_(net.pi.parameters(), a.clip)
                opt.step()
        hist.append(dict(round=rnd, samples=len(X), weighted_share=round(float((Wt > 1).float().mean()), 4) if Wt is not None else None, mse=round(float(loss), 5), label_absmax=round(float(Y.abs().max()), 2),
                         label_share_over_5=round(float((Y.abs() > 5).any(1).float().mean()), 5), wall_s=round(time.time() - t0),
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
           "contact_mode": "event law for ball-paddle impacts (P-1 (ii), Amendment 15); ball-wall by the same law, working wall coefficients (G-WALL open)", "world": "wallenv R6a-volley " + env.pace,
           "N": env.N}
    for L in (0.0, 0.02):
        for label in a.labels.split(","):
            if L > 0 and label in ("warm_start", "zero") and a.minutes <= 0:
                continue
            ev = KeepUpEnv(a.eval_n, EVAL + a.seed, (L, L) if L > 0 else (0.0, 0.0))
            ev.log_impacts = label in ("trained", "expert") and L == 0.0
            if label == "expert":
                fn = lambda o, ev=ev: expert_keepup(ev)
            elif label == "zero":
                fn = lambda o, ev=ev: np.zeros((ev.n, 5))
            else:
                fn = policy_fn(net if label == "trained" else wnet, norm)
            c, r = evaluate_tj(ev, fn, a.attempts)
            res[f"{label}@{int(L * 1000)}ms"] = card(ev, c, r)
            if ev.log_impacts:
                np.save(os.path.join(out, f"impacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.impacts]))
                np.save(os.path.join(out, f"wallimpacts_{label}.npy"), np.array([np.concatenate(x) for x in ev.wall_impacts]))
            print("CARD", label, L, json.dumps(res[f"{label}@{int(L * 1000)}ms"]), flush=True)
            json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
    json.dump({"args": vars(a), "sha256": sha, "env": "dyntrain/wallenv.py R6a-volley, stand-in stage + mounted paddle",
               "env_switches": {k: v for k, v in os.environ.items() if k.startswith("DYN_")}},
              open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("DONE", json.dumps({k: v for k, v in res.items() if k != "dagger"}), flush=True)


if __name__ == "__main__":
    main()
