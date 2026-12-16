"""R1 stop on the arm: the blocker-table FORCE study (train6, Dec 2). Runs a policy (or the expert) on the arm world and,
at EVERY physics step (0.5 ms) of every attempt, records the blocker-table (and -floor) contact: summed normal force,
penetration depth, the joint torques the motors apply at that state (servo actuator force + the gravity load the model
carries as gravcomp) and J^T F of the contact force (the torque that balances it), and the ball-blocker normal force (its
50 ms window mean, for the sustained-pressing rule). Full dynamics per state (mj_setState + mj_forward). Reports per
attempt: peak, time above 50 / 69 / 131 N, the longest run above 50 N, the peak's contact solref / solimp, depth at the
peak and F / depth (the pair's effective stiffness), torques at the peak vs the recorded ceilings.

  DYN_TOOL_TABLE_FAILS=0 DYN_ARM_IK=lm DYN_ARM_IK_WE=10 DYN_ARM_REF=ramp \\
    python tools/r1_force.py runs/r1a17-s0 --who trained --n 64 --attempts 64 --out force_s0.json
"""
import argparse, json, os, sys, time
import numpy as np
import mujoco
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.eval_policy import load_policy, make_env, EVAL_SEED_BASE      # noqa: E402
from dyntrain.armenv import CEIL                                       # noqa: E402
from dyntrain.vecenv import expert_r1                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--who", default="trained")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--attempts", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    spec, net, norm, man = load_policy(a.run_dir)
    spec.act_delay = (0.0, 0.0)
    ev = make_env(spec, a.n, EVAL_SEED_BASE + a.seed, a.threads, "arm")
    m = ev.m0
    fd = mujoco.MjData(m)
    f6 = np.zeros(6)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
    tool = np.array([nm == "blocker" for nm in names])
    robot = np.array([("left_arm/" in nm) or nm in ("cup", "blocker") for nm in names])
    ballg = m.geom("ball").id
    worldg = np.array([(not r) and g != ballg for g, r in enumerate(robot)])
    blk_body = m.body("blocker").id
    jac = np.zeros((3, m.nv))
    buf = [[] for _ in range(a.n)]
    dt = spec.phys_dt

    def hook(st):
        for i in range(st.shape[0]):
            for k in range(st.shape[1]):
                mujoco.mj_setState(m, fd, st[i, k], ev.sp)
                if os.environ.get("DYN_TOOLF_CTRL", "1") == "1":
                    fd.ctrl[:] = ev._ctrl_last[i, k]      # FULLPHYSICS has no ctrl: set the sub-step's servo command
                mujoco.mj_forward(m, fd)
                F, depth, Fb, Fvec, info = 0.0, 0.0, 0.0, np.zeros(3), None
                for j in range(fd.ncon):
                    c = fd.contact[j]
                    g1, g2 = c.geom
                    if (tool[g1] and worldg[g2]) or (tool[g2] and worldg[g1]):
                        mujoco.mj_contactForce(m, fd, j, f6)
                        F += abs(f6[0])
                        depth = max(depth, -c.dist)
                        sgn = 1.0 if tool[g2] else -1.0      # force on geom2 from geom1 along the frame normal
                        Fvec += sgn * f6[0] * c.frame[:3]
                        info = (c.solref.tolist(), c.solimp.tolist(), int(c.dim))
                    elif (tool[g1] and g2 == ballg) or (tool[g2] and g1 == ballg):
                        mujoco.mj_contactForce(m, fd, j, f6)
                        Fb += abs(f6[0])
                if F > 0:
                    mujoco.mj_jacBodyCom(m, fd, jac, None, blk_body)
                    tau_bal = jac[:, :6].T @ Fvec          # joint torques the contact force exerts (on the blocker)
                    tau_m = fd.actuator_force[:6] + fd.qfrc_gravcomp[:6]
                else:
                    tau_bal = tau_m = None
                buf[i].append((F, depth, Fb, tau_bal, tau_m, info))
    ev.audit_fn = hook
    if a.who == "trained":
        def fn(o):
            with torch.no_grad():
                return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
    else:
        fn = lambda o: expert_r1(ev)
    rows = []
    per_env = [0] * a.n
    m_per = max(1, -(-a.attempts // a.n))
    obs = ev.observe()
    t0 = time.time()
    while min(per_env) < m_per:
        obs, _, done, info = ev.step(fn(obs))
        for jdx, i in enumerate(np.nonzero(done)[0]):
            B = buf[i]
            buf[i] = []
            if per_env[i] >= m_per:
                continue
            per_env[i] += 1
            F = np.array([b[0] for b in B]); D = np.array([b[1] for b in B]); Fb = np.array([b[2] for b in B])
            k = int(np.argmax(F)) if len(F) else 0
            win = max(1, int(round(0.05 / dt)))
            Fb50 = np.convolve(Fb, np.ones(win) / win, mode="valid").max() if len(Fb) >= win else (Fb.mean() if len(Fb) else 0.0)
            F50 = np.convolve(F, np.ones(win) / win, mode="valid").max() if len(F) >= win else (F.mean() if len(F) else 0.0)
            above = F > 50
            runs, cur = [], 0
            for x in above:
                cur = cur + 1 if x else 0
                runs.append(cur)
            r = dict(credit=float(info["credits"][jdx]), raw_credit=float(info["raw"][jdx]), fail=info["fail"][jdx] if info.get("fail") else "",
                     steps=len(F), touching_steps=int((F > 0).sum()), peak_N=round(float(F.max()), 1) if len(F) else 0.0,
                     t_peak_s=round(k * dt, 4), median_while_touching_N=round(float(np.median(F[F > 0])), 1) if (F > 0).any() else 0.0,
                     time_over_50N_s=round(float(above.sum() * dt), 4), longest_over_50N_s=round(max(runs) * dt if runs else 0.0, 4),
                     time_over_69N_s=round(float((F > 69).sum() * dt), 4), time_over_131N_s=round(float((F > 131).sum() * dt), 4),
                     max_50ms_mean_table_N=round(float(F50), 1), depth_at_peak_mm=round(float(D[k] * 1000), 3) if len(D) else 0.0,
                     max_depth_mm=round(float(D.max() * 1000), 3) if len(D) else 0.0,
                     stiffness_at_peak_N_per_mm=round(float(F[k] / max(D[k] * 1000, 1e-6)), 1) if len(F) and F[k] > 0 else None,
                     ball_blocker_peak_N=round(float(Fb.max()), 2) if len(Fb) else 0.0,
                     ball_blocker_max_50ms_mean_N=round(float(Fb50), 3),
                     contact_at_peak=B[k][5] if len(B) and B[k][5] else None,
                     tau_motor_at_peak=np.round(B[k][4], 2).tolist() if len(B) and B[k][4] is not None else None,
                     tau_balance_at_peak=np.round(B[k][3], 2).tolist() if len(B) and B[k][3] is not None else None,
                     series_every_5ms=[round(float(x), 1) for x in F[::10]])
            rows.append(r)
    P = np.array([r["peak_N"] for r in rows])
    tch = P > 0
    tm = np.array([r["tau_motor_at_peak"] for r in rows if r["tau_motor_at_peak"] is not None])
    out = dict(run=os.path.basename(os.path.abspath(a.run_dir)), who=a.who, attempts=len(rows), wall_s=round(time.time() - t0),
               commanded_clearance_m=float(os.environ.get("DYN_TOOL_CLEAR", "0.0015")),
               mean_credit=round(float(np.mean([r["credit"] for r in rows])), 4),
               mean_raw_credit=round(float(np.mean([r["raw_credit"] for r in rows])), 4),
               fails={k: sum(1 for r in rows if r["fail"] == k) for k in set(r["fail"] for r in rows)},
               touching=int(tch.sum()), peak_N_median=round(float(np.median(P[tch])), 1) if tch.any() else 0.0,
               peak_N_max=round(float(P.max()), 1), share_peak_over_50=round(float((P > 50).mean()), 4),
               share_peak_over_69=round(float((P > 69).mean()), 4), share_peak_over_131=round(float((P > 131).mean()), 4),
               time_over_50N_median_s=round(float(np.median([r["time_over_50N_s"] for r in rows])), 4),
               longest_over_50N_median_s=round(float(np.median([r["longest_over_50N_s"] for r in rows])), 4),
               max_50ms_mean_table_N_median=round(float(np.median([r["max_50ms_mean_table_N"] for r in rows])), 1),
               depth_at_peak_mm_median=round(float(np.median([r["depth_at_peak_mm"] for r in rows if r["peak_N"] > 0])), 3) if tch.any() else 0.0,
               stiffness_N_per_mm_median=round(float(np.median([r["stiffness_at_peak_N_per_mm"] for r in rows if r["stiffness_at_peak_N_per_mm"]])), 1) if tch.any() else None,
               ball_blocker_50ms_mean_max_N=round(float(max(r["ball_blocker_max_50ms_mean_N"] for r in rows)), 3),
               tau_motor_at_peak_median_abs=np.round(np.median(np.abs(tm), 0), 2).tolist() if len(tm) else None,
               share_peaks_over_a_ceiling=round(float((np.abs(tm) > CEIL).any(1).mean()), 4) if len(tm) else None,
               ceilings_Nm=CEIL.tolist(), env_switches={k: v for k, v in os.environ.items() if k.startswith("DYN_")},
               rows=rows)
    json.dump(out, open(a.out, "w"), indent=1)
    print("FORCE", json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
