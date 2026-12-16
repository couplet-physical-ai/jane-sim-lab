"""R1 stop on the arm: WHERE and WHEN the blocker presses the table above the contact-force figure (train8 diagnosis, Dec 2).

Builds on tools/r1_force.py (the same streams as the eval_policy card: EVAL_SEED_BASE + seed, n envs, first attempts per
env). At EVERY physics step (0.5 ms) of every attempt: the blocker-table force (summed normal), the ball-blocker force,
the blocker's position and velocity, the commanded blocker target of that decision (after the approach profile), the
ball position, the motor torques (servo + gravcomp) and J^T F. Per attempt it reports: the peak and its time, the time
above 69 N (total, longest run), the largest 50 ms mean (the sustained rule) vs the peak rule, the PHASE at the peak:
  travel   - the blocker is still more than 1 cm (xy) from its commanded target;
  landing  - within 1 cm, and within 150 ms of first getting there (the arrival / settling transient);
  hold     - within 1 cm, later, before the ball reaches the blocker;
  ball     - from 10 ms before to 100 ms after the first ball-blocker contact;
  after    - later (the arm moving on / folding back);
the WORKSPACE at the peak (blocker xy relative to home and to the arm base, reach, J2 / J3 angles), the blocker's
vertical speed, the commanded clearance at that instant (the lift profile's height) and the motor torques.
Saves qpos every 2 ms per attempt (npz) for frames; `--render` makes the frame sheets (MUJOCO_GL=egl, on a box).

  DYN_TOOL_TABLE_FAILS=0 DYN_TOOL_FORCE_JUDGE=69 DYN_TOOL_CLEAR=0.005 DYN_TOOL_LIFT=0.02 DYN_ARM_IK=lm DYN_ARM_IK_WE=10 \\
    DYN_ARM_REF=ramp python tools/r1_press.py runs/r1lift-s0 --who trained --n 128 --attempts 128 --out press_s0
  MUJOCO_GL=egl python tools/r1_press.py runs/r1lift-s0 --render press_s0/press_trained.npz --out press_s0
"""
import argparse, json, os, sys, time
import numpy as np
import mujoco
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.eval_policy import load_policy, make_env, EVAL_SEED_BASE      # noqa: E402
from dyntrain.armenv import CEIL                                       # noqa: E402
from dyntrain.vecenv import expert_r1                                  # noqa: E402

FIG = 69.0


def attempt_facts(bp, bv, cp, dxy, home, base, dt):
    """Per attempt (pressing or clean): the final commanded target, how far and how fast the blocker travelled, and the
    blocker's lowest bottom clearance and largest z lag below its command while still travelling (> 1 cm from target)."""
    from dyntrain.armenv import TABLE_Z
    tr = dxy > 0.01
    clr = (bp[:, 2] - TABLE_Z - 0.020) * 1000
    lag = (cp[:, 2] - bp[:, 2]) * 1000
    tgt = cp[-1, :2]
    return dict(target_rel_home_m=np.round(tgt - home[:2], 3).tolist(),
                target_reach_from_base_m=round(float(np.linalg.norm(tgt - base[-1])), 3),
                travel_from_start_m=round(float(np.linalg.norm(tgt - bp[0, :2])), 3),
                max_xy_speed_m_s=round(float(np.linalg.norm(bv[:, :2], axis=1).max()), 3),
                min_clearance_travel_mm=round(float(clr[tr].min()), 2) if tr.any() else None,
                max_z_lag_travel_mm=round(float(lag[tr].max()), 2) if tr.any() else None,
                min_vz_travel_m_s=round(float(bv[tr, 2].min()), 3) if tr.any() else None)


def run(a):
    spec, net, norm, man = load_policy(a.run_dir)
    spec.act_delay = (a.lat, a.lat)
    seed = a.seed if a.seed >= 0 else int(man.get("train_seed", 10_000)) - 10_000      # as eval_policy (the card's stream)
    ev = make_env(spec, a.n, EVAL_SEED_BASE + seed, a.threads, "arm")
    m = ev.m0
    fd = mujoco.MjData(m)
    f6, v6 = np.zeros(6), np.zeros(6)
    fk = mujoco.MjData(m)        # kinematics of the COMMANDED joint targets (the servo set-points of the sub-step)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
    tool = np.array([nm == "blocker" for nm in names])
    robot = np.array([("left_arm/" in nm) or nm in ("cup", "blocker") for nm in names])
    ballg = m.geom("ball").id
    worldg = np.array([(not r) and g != ballg for g, r in enumerate(robot)])
    blk_body = m.body("blocker").id
    base_body = int(m.jnt_bodyid[0])
    jac = np.zeros((3, m.nv))
    buf = [[] for _ in range(a.n)]
    traj = [[] for _ in range(a.n)]
    dt = spec.phys_dt
    cmd = {"p": np.zeros((a.n, 3))}
    orig_world = ev._world

    def world_hook(off):
        p = orig_world(off)
        if len(off) == a.n:
            cmd["p"] = p.copy()
        return p
    ev._world = world_hook
    from dyntrain.armenv import TABLE_Z

    def hook(st):
        for i in range(st.shape[0]):
            for k in range(st.shape[1]):
                mujoco.mj_setState(m, fd, st[i, k], ev.sp)
                fd.ctrl[:] = ev._ctrl_last[i, k]
                mujoco.mj_forward(m, fd)
                F, Fb, Fvec, cpt = 0.0, 0.0, np.zeros(3), np.zeros(3)
                for j in range(fd.ncon):
                    c = fd.contact[j]
                    g1, g2 = c.geom
                    if (tool[g1] and worldg[g2]) or (tool[g2] and worldg[g1]):
                        mujoco.mj_contactForce(m, fd, j, f6)
                        F += abs(f6[0])
                        Fvec += (1.0 if tool[g2] else -1.0) * f6[0] * c.frame[:3]
                        cpt = c.pos.copy()
                    elif (tool[g1] and g2 == ballg) or (tool[g2] and g1 == ballg):
                        mujoco.mj_contactForce(m, fd, j, f6)
                        Fb += abs(f6[0])
                mujoco.mj_objectVelocity(m, fd, mujoco.mjtObj.mjOBJ_BODY, blk_body, v6, 0)
                bp = fd.xpos[blk_body].copy()
                tau_m = fd.actuator_force[:6] + fd.qfrc_gravcomp[:6]
                if F > 0:
                    mujoco.mj_jacBodyCom(m, fd, jac, None, blk_body)
                    tau_b = jac[:, :6].T @ Fvec
                else:
                    tau_b = np.zeros(6)
                fk.qpos[:] = fd.qpos
                fk.qpos[:6] = ev._ctrl_last[i, k, :6]
                mujoco.mj_kinematics(m, fk)
                buf[i].append(np.r_[F, Fb, bp, v6[3:6], cmd["p"][i], fd.qpos[ev.bq:ev.bq + 3], fd.qpos[:6], tau_m, tau_b,
                                    fd.xpos[base_body][:2], fd.xmat[blk_body], cpt, fk.xmat[blk_body][8], fk.xpos[blk_body]])
                if k % 4 == 3:
                    traj[i].append(fd.qpos.copy())
    ev.audit_fn = hook
    if a.who == "trained":
        def fn(o):
            with torch.no_grad():
                return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
    else:
        fn = lambda o: expert_r1(ev)
    rows, trajs = [], []
    per_env = [0] * a.n
    m_per = max(1, -(-a.attempts // a.n))
    obs = ev.observe()
    t0 = time.time()
    win = max(1, int(round(0.05 / dt)))
    home = ev.be.home if hasattr(ev, "be") else ev.home
    while min(per_env) < m_per:
        obs, _, done, info = ev.step(fn(obs))
        for jdx, i in enumerate(np.nonzero(done)[0]):
            B = np.array(buf[i]); buf[i] = []
            T = np.array(traj[i]); traj[i] = []
            if per_env[i] >= m_per or len(B) == 0:
                continue
            per_env[i] += 1
            F, Fb = B[:, 0], B[:, 1]
            bp, bv, cp, ball = B[:, 2:5], B[:, 5:8], B[:, 8:11], B[:, 11:14]
            q6, taum, taub, base = B[:, 14:20], B[:, 20:26], B[:, 26:32], B[:, 32:34]
            Rm, cpt = B[:, 34:43].reshape(-1, 3, 3), B[:, 43:46]
            tilt = np.degrees(np.arccos(np.clip(np.abs(Rm[:, 2, 2]), -1, 1)))      # blocker z axis vs vertical
            ctilt = np.degrees(np.arccos(np.clip(np.abs(B[:, 46]), -1, 1)))         # the same for the commanded joints
            cpos = B[:, 47:50]
            k = int(np.argmax(F))
            dxy = np.linalg.norm(bp[:, :2] - cp[:, :2], axis=1)
            near = np.nonzero(dxy <= 0.01)[0]
            t_near = near[0] * dt if len(near) else None
            fb = np.nonzero(Fb > 0)[0]
            t_ball = fb[0] * dt if len(fb) else None
            tp = k * dt
            if F[k] <= 0:
                phase = "none"
            elif t_ball is not None and t_ball - 0.010 <= tp <= t_ball + 0.100:
                phase = "ball"
            elif t_ball is not None and tp > t_ball + 0.100:
                phase = "after"
            elif dxy[k] > 0.01:
                phase = "travel"
            elif t_near is not None and tp <= t_near + 0.150:
                phase = "landing"
            else:
                phase = "hold"
            above = F > FIG
            runs, cur = [], 0
            for x in above:
                cur = cur + 1 if x else 0
                runs.append(cur)
            F50 = np.convolve(F, np.ones(win) / win, mode="valid").max() if len(F) >= win else F.mean()
            rel = bp[k, :2] - home[:2]
            reach = float(np.linalg.norm(bp[k, :2] - base[k]))
            r = dict(credit=float(info["credits"][jdx]), raw_credit=float(info["raw"][jdx]),
                     fail=info["fail"][jdx] if info.get("fail") else "", steps=len(F),
                     peak_N=round(float(F[k]), 1), t_peak_s=round(tp, 4), phase=phase,
                     t_first_within_1cm_s=None if t_near is None else round(t_near, 4),
                     t_first_ball_contact_s=None if t_ball is None else round(t_ball, 4),
                     time_over_69N_s=round(float(above.sum() * dt), 4), longest_over_69N_s=round(max(runs) * dt, 4),
                     n_separate_presses=int(((above[1:]) & (~above[:-1])).sum() + int(above[0])),
                     max_50ms_mean_table_N=round(float(F50), 1), peak_rule_fails=bool(F[k] > FIG),
                     sustained_rule_fails=bool(F50 > FIG),
                     blocker_vz_at_peak_m_s=round(float(bv[k, 2]), 3),
                     blocker_vz_min_before_peak_m_s=round(float(bv[max(0, k - 40):k + 1, 2].min()), 3),
                     blocker_speed_xy_at_peak_m_s=round(float(np.linalg.norm(bv[k, :2])), 3),
                     dxy_to_target_at_peak_m=round(float(dxy[k]), 4),
                     cmd_clearance_at_peak_mm=round(float((cp[k, 2] - TABLE_Z - 0.020) * 1000), 2),
                     blocker_xy_rel_home_m=np.round(rel, 3).tolist(), reach_from_base_m=round(reach, 3),
                     q_deg_at_peak=np.round(np.degrees(q6[k]), 1).tolist(),
                     tau_motor_at_peak=np.round(taum[k], 2).tolist(), tau_balance_at_peak=np.round(taub[k], 2).tolist(),
                     ball_to_blocker_at_peak_m=round(float(np.linalg.norm(ball[k] - bp[k])), 3),
                     frame_peak=int(k // 4), frames=len(T),
                     z_lag_at_peak_mm=round(float((cp[k, 2] - bp[k, 2]) * 1000), 2),
                     tilt_deg_at_peak=round(float(tilt[k]), 2), tilt_deg_max_travel=round(float(tilt[dxy > 0.01].max()), 2) if (dxy > 0.01).any() else None,
                     tilt_deg_rest=round(float(tilt[-1]), 2),
                     cmd_tilt_deg_at_peak=round(float(ctilt[k]), 2),
                     cmd_tilt_deg_max_travel=round(float(ctilt[dxy > 0.01].max()), 2) if (dxy > 0.01).any() else None,
                     cmd_joint_pose_vs_actual_mm_at_peak=round(float(np.linalg.norm(cpos[k] - bp[k]) * 1000), 1),
                     cmd_joint_pose_z_above_actual_mm_at_peak=round(float((cpos[k, 2] - bp[k, 2]) * 1000), 1),
                     contact_point_in_blocker_frame_mm=np.round(Rm[k].T @ (cpt[k] - bp[k]) * 1000, 1).tolist() if F[k] > 0 else None,
                     **attempt_facts(bp, bv, cp, dxy, home, base, dt))
            if F[k] > FIG:       # the pressing attempts' series every 5 ms (to see where the tilt comes from)
                ii = np.arange(0, len(F), 10)
                r["series_5ms"] = dict(F=np.round(F[ii], 1).tolist(), dxy_mm=np.round(dxy[ii] * 1000, 1).tolist(),
                                       tilt=np.round(tilt[ii], 1).tolist(), cmd_tilt=np.round(ctilt[ii], 1).tolist(),
                                       z_mm=np.round((bp[ii, 2] - TABLE_Z - 0.020) * 1000, 1).tolist(),
                                       cmd_z_mm=np.round((cp[ii, 2] - TABLE_Z - 0.020) * 1000, 1).tolist(),
                                       q_deg=np.round(np.degrees(q6[ii]), 1).tolist())
            rows.append(r)
            trajs.append(T)
    P = np.array([r["peak_N"] for r in rows])
    over = P > FIG
    ph = {}
    for r in rows:
        if r["peak_N"] > FIG:
            ph[r["phase"]] = ph.get(r["phase"], 0) + 1
    sel = [r for r in rows if r["peak_N"] > FIG]

    def med(key, rs):
        x = [r[key] for r in rs if r[key] is not None]
        return round(float(np.median(x)), 4) if x else None
    tm = np.array([r["tau_motor_at_peak"] for r in sel]) if sel else np.zeros((0, 6))
    clean = [r for r in rows if r["peak_N"] <= FIG]
    out = dict(run=os.path.basename(os.path.abspath(a.run_dir)), who=a.who, latency_s=a.lat, attempts=len(rows),
               wall_s=round(time.time() - t0), figure_N=FIG,
               mean_credit=round(float(np.mean([r["credit"] for r in rows])), 4),
               fails={k: sum(1 for r in rows if r["fail"] == k) for k in set(r["fail"] for r in rows)},
               touching=int((P > 0).sum()), over_figure=int(over.sum()),
               phase_of_presses=ph,
               peak_rule_fails=int(sum(r["peak_rule_fails"] for r in rows)),
               sustained_50ms_rule_fails=int(sum(r["sustained_rule_fails"] for r in rows)),
               presses=dict(peak_N_median=med("peak_N", sel), t_peak_median_s=med("t_peak_s", sel),
                            time_over_69N_median_s=med("time_over_69N_s", sel),
                            longest_over_69N_median_s=med("longest_over_69N_s", sel),
                            max_50ms_mean_median_N=med("max_50ms_mean_table_N", sel),
                            blocker_vz_at_peak_median=med("blocker_vz_at_peak_m_s", sel),
                            blocker_vz_min_before_peak_median=med("blocker_vz_min_before_peak_m_s", sel),
                            dxy_at_peak_median_m=med("dxy_to_target_at_peak_m", sel),
                            cmd_clearance_at_peak_median_mm=med("cmd_clearance_at_peak_mm", sel),
                            reach_median_m=med("reach_from_base_m", sel),
                            tau_motor_abs_median=np.round(np.median(np.abs(tm), 0), 2).tolist() if len(tm) else None,
                            share_over_a_ceiling=round(float((np.abs(tm) > CEIL).any(1).mean()), 4) if len(tm) else None),
               clean=dict(n=len(clean), reach_median_m=med("reach_from_base_m", [r for r in clean if r["peak_N"] > 0]) ,
                          touching_below_figure=sum(1 for r in clean if r["peak_N"] > 0)),
               reach_all_attempts_by_target=dict(
                   pressing=[r["blocker_xy_rel_home_m"] for r in sel]),
               ceilings_Nm=CEIL.tolist(), env_switches={k: v for k, v in os.environ.items() if k.startswith("DYN_")},
               rows=rows)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"press_{a.who}.json"), "w"), indent=1)
    L = max(len(t) for t in trajs)
    Q = np.full((len(trajs), L, trajs[0].shape[1]), np.nan)
    for j, t in enumerate(trajs):
        Q[j, :len(t)] = t
    np.savez_compressed(os.path.join(a.out, f"press_{a.who}.npz"), qpos_every_2ms=Q,
                        peak_N=P, frame_peak=np.array([r["frame_peak"] for r in rows]),
                        credit=np.array([r["credit"] for r in rows]))
    print("PRESS", json.dumps({k: v for k, v in out.items() if k not in ("rows", "reach_all_attempts_by_target")}), flush=True)


def render(a):
    spec, net, norm, man = load_policy(a.run_dir)
    ev = make_env(spec, 1, 0, 1, "arm")
    m = ev.m0
    kd = mujoco.MjData(m)
    Z = np.load(a.render)
    Q, P, FP, C = Z["qpos_every_2ms"], Z["peak_N"], Z["frame_peak"], Z["credit"]
    press = [j for j in range(len(P)) if P[j] > FIG][:3]
    clean = [j for j in range(len(P)) if P[j] <= FIG and C[j] > 0][:3]
    Rn = mujoco.Renderer(m, 270, 360)
    rows, notes = [], []
    for j in press + clean:
        T = Q[j][~np.isnan(Q[j][:, 0])]
        if j in press:
            ks = [max(0, FP[j] - 25), FP[j], min(len(T) - 1, FP[j] + 25), len(T) - 1]
        else:
            ks = [int(f * (len(T) - 1)) for f in (0.2, 0.4, 0.7, 1.0)]
        row = []
        for k in ks:
            kd.qpos[:] = T[k]
            mujoco.mj_forward(m, kd)
            Rn.update_scene(kd, "close")
            row.append(Rn.render())
        rows.append(np.concatenate(row, 1))
        notes.append(dict(attempt=int(j), pressing=j in press, peak_N=float(P[j]), credit=float(C[j]),
                          columns_s=[round(k * 0.002, 3) for k in ks]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = os.path.basename(a.render).replace(".npz", "")
    plt.imsave(os.path.join(a.out, f"frames_{name}.png"), np.concatenate(rows, 0))
    json.dump(notes, open(os.path.join(a.out, f"frames_{name}.json"), "w"), indent=1)
    print("FRAMES", json.dumps(notes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--who", default="trained")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--attempts", type=int, default=128)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--lat", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--render", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    render(a) if a.render else run(a)


if __name__ == "__main__":
    main()
