"""Eval cards for a saved policy (runs/<name>/policy.pt + manifest.json): trained / zero / scripted expert on the EVAL
seed stream (90,000 + seed, disjoint from training), optionally at fixed ACTION LATENCIES (the P-13 axis: a command
computed at t applies from t + L). Each env's first m attempts (unbiased), 1,280 attempts = 256 envs x 5 by default.

  python tools/eval_policy.py runs/<name> --latencies 0,0.005,0.01,0.02 --n 256 --attempts 1280 --backend cpu
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.spec import spec_from_dict, make_spec
from dyntrain.ppo import ActorCritic, RunningNorm, evaluate

EVAL_SEED_BASE = 90_000


def make_env(spec, n, seed, threads, backend):
    if backend == "arm" and spec.family.startswith("r2"):   # R2 cup on the recorded arm (dyntrain/armr2env.py)
        from dyntrain.armr2env import ArmR2Env
        return ArmR2Env(spec, n, seed, 0.0, nthread=threads)
    if backend == "arm":
        from dyntrain.armenv import ArmR1Env
        return ArmR1Env(spec, n, seed, 0.0, nthread=threads)
    if backend == "jax":
        from dyntrain.jaxenv import JaxVecEnv
        return JaxVecEnv(spec, n, seed, 0.0)
    from dyntrain.vecenv import VecEnv
    return VecEnv(spec, n, seed=seed, dr_level=0.0, nthread=threads, backend=backend)


def load_policy(run_dir, device="cpu"):
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    spec = spec_from_dict(man["spec"]) if "spec" in man else make_spec(man["family"], man.get("pace", "slow"))
    ck = torch.load(os.path.join(run_dir, "policy.pt"), map_location=device, weights_only=False)
    sd = ck["state_dict"]
    hidden = tuple(sd[k].shape[0] for k in sorted(k for k in sd if k.startswith("pi.") and k.endswith(".weight"))
                   [:-1]) if False else None
    ws = [k for k in sd if k.startswith("pi.") and k.endswith(".weight")]
    ws.sort(key=lambda k: int(k.split(".")[1]))
    hidden = tuple(sd[k].shape[0] for k in ws[:-1])
    obs_dim, act_dim = sd[ws[0]].shape[1], sd[ws[-1]].shape[0]
    net = ActorCritic(obs_dim, act_dim, hidden)
    net.load_state_dict(sd)
    norm = RunningNorm(obs_dim)
    norm.mean, norm.var, norm.count = ck["norm"]
    return spec, net, norm, man


def policy_fn(net, norm, device="cpu"):
    """The trained policy's mean action. DYN_POLICY_EXACT=1 (train9 for the arm tools, as train_wall.py since train6):
    the MLP in float64 and its action rounded to 1e-9, so float32 kernel differences across CPU ISAs cannot change it."""
    if os.environ.get("DYN_POLICY_EXACT", "0") == "1":
        net64 = copy.deepcopy(net).double().cpu()

        def fn(o):
            with torch.no_grad():
                return np.round(net64.pi(torch.as_tensor(norm(o).astype(np.float64))).numpy(), 9)
        return fn

    def fn(o):
        with torch.no_grad():
            return net.pi(torch.as_tensor(norm(o).astype(np.float32), device=device)).cpu().numpy()
    return fn


def expert_fn(exp_fn, ev):
    """The scripted expert; DYN_EXPERT_EXACT=1 rounds its action to 1e-9 (as wallenv's expert since train8)."""
    if os.environ.get("DYN_EXPERT_EXACT", "0") == "1":
        return lambda o, ev=ev: np.round(exp_fn(ev), 9)
    return lambda o, ev=ev: exp_fn(ev)


def latency_cards(spec, net, norm, latencies, n, attempts, seed, threads, backend, device="cpu",
                  labels=("trained", "zero", "expert")):
    from dyntrain.vecenv import expert_r1, expert_r2
    exp_fn = expert_r1 if spec.family.startswith("r1") else expert_r2
    out = {"policy_exact": os.environ.get("DYN_POLICY_EXACT", "0") == "1",
           "expert_exact": os.environ.get("DYN_EXPERT_EXACT", "0") == "1",
           "env_switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith("DYN_")},
           "eval_seed": EVAL_SEED_BASE + seed, "n_envs": n, "attempts_target": attempts, "tracker": vars(spec.tracker),
           "by_latency_ms": {}}
    for L in latencies:
        sp = copy.deepcopy(spec)
        sp.act_delay = (L, L) if L > 0 else (0.0, 0.0)
        row = {}
        for label in labels:
            t0 = time.time()
            ev = make_env(sp, n, EVAL_SEED_BASE + seed, threads, backend)
            if label == "trained":
                fn = policy_fn(net, norm, device)
            elif label == "zero":
                fn = lambda o: np.zeros((n, ev.nu))
            else:
                fn = expert_fn(exp_fn, ev)
            c, r = evaluate(ev, fn, attempts)
            row[label] = {"attempts": len(c), "mean_credit": round(float(np.mean(c)), 4), "runs": len(r),
                          "mean_run_score": round(float(np.mean(r)), 4) if r else None,
                          "wall_s": round(time.time() - t0, 1)}
            if hasattr(ev, "tau_log"):
                from dyntrain.armenv import torque_report
                row[label]["torque"] = torque_report(ev.tau_log)
            if hasattr(ev, "fail_log"):          # Amendment 17 judge fails, per reason
                import collections
                cnt = collections.Counter(w for w, _ in ev.fail_log)
                row[label]["amendment17_fails"] = {"attempts": len(ev.fail_log), "table_strike": cnt.get("table_strike", 0),
                                                   "self_contact": cnt.get("self_contact", 0),
                                                   "tool_table": cnt.get("tool_table", 0),
                                                   "tool_force": cnt.get("tool_force", 0),
                                                   "credit_lost_tool_table": round(sum(c for w, c in ev.fail_log if w == "tool_table"), 2),
                                                   "credit_lost": round(sum(c for w, c in ev.fail_log if w), 2)}
            if getattr(ev, "range_log", None):        # joint-range ruling (10:2xZ Dec 2): judged, never in the model
                X = np.array([r for r, _, _ in ev.range_log]); C = np.array([c for _, c, _ in ev.range_log])
                O = np.array([o for _, _, o in ev.range_log])
                row[label]["joint_range"] = {"attempts": int(len(X)), "inside": int((~O).sum()),
                                             "raw_successes": int((C > 0).sum()), "raw_successes_inside": int(((C > 0) & ~O).sum()),
                                             "max_excess_deg_per_joint": [round(float(v), 2) for v in X.max(0)],
                                             "attempts_out_per_joint": [int(v) for v in (X > 0.5).sum(0)]}
            if getattr(ev, "tool_force_log", None):   # RULING 08:10Z Dec 2: the stop tool may touch the table, force reported
                F = np.array([f for f, _ in ev.tool_force_log]); C = np.array([c for _, c in ev.tool_force_log])
                tch = F > 0
                row[label]["tool_table_force"] = {"attempts": int(len(F)), "touching": int(tch.sum()),
                                                  "touching_successes": int((tch & (C > 0)).sum()),
                                                  "peak_N_median": round(float(np.median(F[tch])), 1) if tch.any() else 0.0,
                                                  "peak_N_p90": round(float(np.percentile(F[tch], 90)), 1) if tch.any() else 0.0,
                                                  "peak_N_max": round(float(F.max()), 1),
                                                  "judge_figure_N": float(os.environ.get("DYN_TOOL_FORCE_JUDGE", "0")) or None,
                                                  "share_over_69N": round(float((F > 69).mean()), 4),
                                                  "share_over_131N": round(float((F > 131).mean()), 4),
                                                  "commanded_clearance_m": float(os.environ.get("DYN_TOOL_CLEAR", "0.0015"))}
            print("LAT", int(round(L * 1000)), label, json.dumps(row[label]), flush=True)
        out["by_latency_ms"][str(int(round(L * 1000)))] = row
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--latencies", default="0")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--attempts", type=int, default=1280)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--labels", default="trained,zero,expert")
    ap.add_argument("--out", default="eval_latency.json")
    ap.add_argument("--phys_hz", type=float, default=0.0, help="judge eval mode: physics rate (e.g. 7680 = the P-1 "
                    "judge rate; the 50 Hz decision period becomes round(rate / 50) sub-steps: 154 at 7680 = 20.05 ms)")
    ap.add_argument("--seed", type=int, default=-1, help="eval stream seed (default: the run's training seed)")
    ap.add_argument("--pace", default="", help="override the rung's pace (e.g. mid = the ladder's faster rung-1 condition)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(a.threads, 4)))
    spec, net, norm, man = load_policy(a.run_dir)
    if a.pace:
        spec.pace = a.pace
    if a.phys_hz > 0:
        spec.phys_dt = 1.0 / a.phys_hz
    seed = a.seed if a.seed >= 0 else int(man.get("train_seed", 10_000)) - 10_000
    res = latency_cards(spec, net, norm, [float(x) for x in a.latencies.split(",")], a.n, a.attempts, seed,
                        a.threads, a.backend, labels=tuple(a.labels.split(",")))
    res["policy_sha256"] = man.get("sha256")
    res["phys_hz"] = round(1.0 / spec.phys_dt, 1)
    res["substeps_per_decision"] = spec.nsub
    res["run"] = os.path.basename(os.path.abspath(a.run_dir))
    json.dump(res, open(os.path.join(a.run_dir, a.out), "w"), indent=1)
    print("DONE", json.dumps(res["by_latency_ms"]))
