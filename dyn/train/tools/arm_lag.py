"""Where the recorded arm's servo lag comes from (R2 cup catch on the arm, Amendment-17 world): per decision, the cup
position error is split along the action interface's chain
    goal (the policy's / expert's cup target, action x scale)
      -> low-pass target (ACTION_ALPHA first-order filter, the interface)             : "low-pass" term
      -> IK joint target, through forward kinematics (LM IK, 3 iterations)           : "IK" term
      -> the actual cup at the end of the decision (ramped joint reference, the
         recorded position servos, the action latency)                              : "joint tracking" term
and reported against time since release, and in the catch phase (ball within 0.15 m of the cup, descending), at
action latency 0 and 20 ms. Nothing is changed in the world or the interface.

  DYN_LAB_SCENE=... python tools/arm_lag.py --who expert,trained --run runs/r2arm-catch-s1 --attempts 64
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.spec import make_spec                               # noqa: E402
from dyntrain.vecenv import expert_r2                             # noqa: E402
from dyntrain.armr2env import ArmR2Env                            # noqa: E402
from dyntrain.ppo import ActorCritic, RunningNorm                 # noqa: E402
from dyntrain import armenv as A                                  # noqa: E402


def fk_cup(env, q):
    kd, m = env.kd, env.m0
    out = np.zeros((len(q), 3))
    for i in range(len(q)):
        kd.qpos[:6] = q[i]
        mujoco.mj_kinematics(m, kd)
        out[i] = kd.site_xpos[env.site]
    return out


def run(env, fn, attempts, lat):
    inner = getattr(env, "env", env)
    rows = []     # (t_since_release, goal_lp, ik, track, total, catch_phase)
    fin, credits = 0, []
    t_rel = None
    while fin < attempts:
        o = env.observe()
        a = fn(o)
        released_before = inner.ts["released"].copy()
        t_before = inner.ts["t"].copy()
        o, r, d, info = env.step(a)
        goal = inner._world(np.asarray(a, float) * inner.scale)
        tgt = inner._world(inner.prev_target)
        ik = fk_cup(inner, inner.qdes)
        act = inner.tool_p + np.array([0, 0, A.TABLE_Z])
        ball = inner.state[:, 1 + inner.bq:1 + inner.bq + 3]
        bvz = inner.state[:, 1 + inner.nq + inner.bv + 2]
        if not hasattr(inner, "_trel"):
            inner._trel = np.full(inner.n, np.nan)
        newly = inner.ts["released"] & ~released_before
        inner._trel = np.where(newly, t_before, inner._trel)
        keep = ~d & inner.ts["released"]
        ts = inner.ts["t"] - inner._trel
        near = (np.linalg.norm(ball - act, axis=1) < 0.15) & (bvz < 0)
        for i in np.nonzero(keep)[0]:
            rows.append((ts[i], np.linalg.norm(goal[i] - tgt[i]), np.linalg.norm(tgt[i] - ik[i]),
                         np.linalg.norm(ik[i] - act[i]), np.linalg.norm(goal[i] - act[i]), bool(near[i]),
                         *(ik[i] - act[i]), *(goal[i] - tgt[i])))
        for i in np.nonzero(d)[0]:
            inner._trel[i] = np.nan
        credits += info["credits"]
        fin += int(d.sum())
    R = np.array(rows, float)
    out = {"latency_ms": int(lat * 1000), "attempts": fin, "mean_credit": round(float(np.mean(credits)), 4),
           "decisions": int(len(R))}
    names = ("lowpass_mm", "ik_mm", "joint_tracking_mm", "total_mm")
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2]
    out["by_time_since_release"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if s.any():
            out["by_time_since_release"].append({"t": f"{lo:.1f}-{hi:.1f}", "n": int(s.sum()),
                                                 **{k: round(float(np.median(R[s, j + 1]) * 1000), 1) for j, k in enumerate(names)}})
    c = R[:, 5] > 0
    if c.any():
        out["catch_phase"] = {"n": int(c.sum()), **{k: round(float(np.median(R[c, j + 1]) * 1000), 1) for j, k in enumerate(names)},
                              **{k + "_p90": round(float(np.percentile(R[c, j + 1], 90) * 1000), 1) for j, k in enumerate(names)},
                              "tracking_vec_mean_mm_xyz": [round(float(x) * 1000, 1) for x in R[c, 6:9].mean(0)],
                              "lowpass_vec_mean_mm_xyz": [round(float(x) * 1000, 1) for x in R[c, 9:12].mean(0)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", default="expert,trained")
    ap.add_argument("--run", default="")
    ap.add_argument("--attempts", type=int, default=64)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--latencies", default="0,0.02")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="arm_lag.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    spec = make_spec("r2-catch", "slow")
    spec.tracker.history = 24
    spec.tracker.est_window = 0.3
    res = {"env_switches": {k: v for k, v in os.environ.items() if k.startswith("DYN_")}}
    for who in a.who.split(","):
        for L in (float(x) for x in a.latencies.split(",")):
            spec.act_delay = (L, L)
            env = ArmR2Env(spec, a.n, 95_000 + a.seed, nthread=a.threads)
            if who == "expert":
                fn = lambda o, env=env: expert_r2(env)
            else:
                ck = torch.load(os.path.join(a.run, "policy.pt"), map_location="cpu", weights_only=False)
                net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
                norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
                fn = lambda o, net=net, norm=norm: net.pi(torch.as_tensor(norm(o).astype(np.float32))).detach().numpy()
            t0 = time.time()
            r = run(env, fn, a.attempts, L)
            r["wall_s"] = round(time.time() - t0)
            res[f"{who}@{int(L * 1000)}ms"] = r
            print("LAG", who, int(L * 1000), json.dumps(r), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
