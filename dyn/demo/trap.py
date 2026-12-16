"""Rung 1: roll and stop (ladder.md 1A, R1-trap), the lab's arm with its own parallel gripper, closed, as the stop.

Ball: the lab's dense stone sphere, 28 mm, 26 g. Table friction 0.5, rolling resistance coefficient 0.005 (MuJoCo
rolling friction length = 0.005 x r). Launcher ("roller", engine-neutral): released rolling without slip from one of
three sides: front (x0 = 0.90, y0 ~ U[-0.20, 0.20]), left (x0 ~ U[0.30, 0.50], y0 = +0.60), right (y0 = -0.60);
heading to a point drawn in the trap band, +-15 deg jitter; speed by pace tier (slow U[0.2, 0.5], mid U[0.5, 1.0]);
release jitter U[0, 0.3] s.

Controller (sees only the tracker: 120 Hz, 15 ms delay, 2.5 mm, 1 % dropouts): planar least-squares fit with a
weak rolling-deceleration prior -> predicted path -> choose where to meet the ball so it comes to rest near the band
centre -> park the closed gripper, fingertips 4 mm above the table, its flat finger face square to the path, half a
cushion stroke upstream -> as the ball arrives, a minimum-jerk cushion stroke along the path (peak hand speed 0.7x
the ball's) so the ball meets a hand already moving away from it, and both come to rest together.

Judge (world only): ball centre z within 2 mm of table + r (on the table), speed < 0.02 m/s for 1.0 s, centre in the
trap band x in [0.25, 0.50], |y| <= 0.25, within 4 s of release; loss of table contact > 0.2 s = fail.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import scene
from stack import Arm, BallisticFit, Planner, Sensor, SensorSpec

DT = 0.00025   # 4 kHz: every 2 ms ball contact spans 8 steps (sim-fidelity.md)
CTRL_DT = 0.002
LOG_HZ = 240
R = scene.BALLS["trap"][0]
ZT = scene.TABLE_Z
BAND = (0.25, 0.50, 0.25)
FACE = 0.0245            # finger hull face offset from the tool point along the hand x axis (closed gripper)
TIP = 0.0227             # fingertip below the tool point (hand z)
CLEAR = 0.004            # fingertip clearance above the table
D_CUSH = float(__import__("os").environ.get("JH_TD", "0.06"))   # cushion stroke (m)
K_PEAK = float(__import__("os").environ.get("JH_TK", "1.0"))     # cushion peak hand speed as a share of the ball's
PACE = {"slow": (0.2, 0.5), "mid": (0.5, 1.0)}
REST_TARGET = np.array([0.40, 0.0])
MARGIN, EXTRA = 0.03, 0.03   # rest point: 3 cm inside the band edge, then 3 cm further along the path
PARK = np.array([0.30, 0.0, ZT + 0.20])


def launch_params(seed: int, pace="slow"):
    r = np.random.default_rng(20_000 + seed)
    side = ["front", "left", "right"][r.integers(3)]
    if side == "front":
        p0 = np.array([0.90, r.uniform(-0.20, 0.20)])
    elif side == "left":
        p0 = np.array([r.uniform(0.30, 0.50), 0.60])
    else:
        p0 = np.array([r.uniform(0.30, 0.50), -0.60])
    tgt = np.array([r.uniform(BAND[0], BAND[1]), r.uniform(-BAND[2], BAND[2])])
    hd = math.atan2(*(tgt - p0)[::-1]) + math.radians(r.uniform(-15, 15))
    sp = r.uniform(*PACE[pace])
    v = sp * np.array([math.cos(hd), math.sin(hd)])
    return dict(side=side, p0=p0, target=tgt, heading_deg=math.degrees(hd), speed=sp, v0=v, release=r.uniform(0, 0.3),
                pace=pace)


def ik_pose(arm: Arm, q, pos, zax, xax, iters=60, lam=0.02, w=0.3, k_null=0.1):
    """DLS IK on the tool point: position + tool z along zax + tool x along xax (6 constraints) + null-space posture."""
    q = q.copy()
    jp, jr = np.zeros((3, arm.m.nv)), np.zeros((3, arm.m.nv))
    for _ in range(iters):
        p, Rm = arm.fk(q)
        ep = pos - p
        er = np.cross(Rm[:, 2], zax) + np.cross(Rm[:, 0], xax)
        mujoco.mj_jacSite(arm.m, arm.d, jp, jr, arm.site)
        J = np.vstack([jp[:, :6], w * jr[:, :6]])
        e = np.concatenate([ep, w * er])
        Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
        q += Jp @ e + (np.eye(6) - Jp @ J) @ (k_null * (arm.q_nom - q))
        if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
            break
    p, Rm = arm.fk(q)
    return q, float(np.linalg.norm(pos - p))


def _moving(samples, thresh=0.006):
    if not samples:
        return samples
    p_first = samples[0][1]
    for i, (_, p) in enumerate(samples):
        if np.linalg.norm(p[:2] - p_first[:2]) > thresh:
            return samples[max(i - 1, 0):]
    return []


def plan_meet(est, t):
    """Predicted planar path -> (meet time, ball centre at meet, unit direction u, ball speed there, rest point)."""
    tr, p, v, a = est
    p, v, a = p[:2], v[:2], a[:2]
    sp = np.linalg.norm(v)
    if sp < 0.03:
        return None
    u = v / sp
    dec = max(-(a @ u), 0.0)
    # meeting point s along the path (from the current estimate) so the rest point (meet + cushion stroke + contact
    # geometry) lands nearest the band centre
    # the earliest rest point on the path that lies inside the band shrunk by MARGIN; else the point nearest the centre
    s_rest = None
    for sr in np.arange(0.0, 1.5, 0.005):
        q = p + sr * u
        if BAND[0] + MARGIN <= q[0] <= BAND[1] - MARGIN and abs(q[1]) <= BAND[2] - MARGIN:
            s_rest = sr + EXTRA
            break
    if s_rest is None:
        s_rest = (REST_TARGET - p) @ u
    s_meet = s_rest - D_CUSH * 0.6
    if s_meet < 0.02:
        s_meet = 0.02
    # time to cover s_meet with deceleration dec
    disc = sp * sp - 2 * dec * s_meet
    if disc <= 0:
        return None
    t_meet = tr + (sp - math.sqrt(disc)) / max(dec, 1e-6) if dec > 1e-6 else tr + s_meet / sp
    v_meet = math.sqrt(disc)
    return t_meet, p + s_meet * u, u, v_meet


def run(seed: int, spec: SensorSpec = SensorSpec(), log: bool = False, policy: bool = True, pace: str = "slow"):
    m = scene.load("trap", DT)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    L = launch_params(seed, pace)
    kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
    kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
    arm = Arm(m, scene.ARM + "hand_tcp", kp, kv)
    ball_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    ball_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    table_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
    jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")
    qa, va = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
    q_park, _ = ik_pose(arm, np.array([0, 1.0, 1.2, -0.8, 0, 0.0]), PARK, np.array([0, 0, -1.0]), np.array([1.0, 0, 0]),
                        iters=300)
    d.qpos[:6] = q_park
    d.qpos[6:8] = 0.0
    d.ctrl[:6] = q_park
    d.ctrl[6] = 0.0          # gripper closed: the stop is the closed fingers' flat face
    d.qpos[qa:qa + 3] = [L["p0"][0], L["p0"][1], ZT + R]
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "launcher")
    # the roller: a short ramp-less release chute at the table edge, pointing along the release heading
    m.body_pos[lb] = [L["p0"][0] - 0.05 * L["v0"][0] / L["speed"], L["p0"][1] - 0.05 * L["v0"][1] / L["speed"], ZT + 0.06]
    m.body_quat[lb] = _quat_z_to(np.array([L["v0"][0], L["v0"][1], 0.0]) / L["speed"])
    m.body_pos[lb + 1] = [10, 10, -5]     # no stand for the roller: out of view
    mujoco.mj_forward(m, d)
    sensor = Sensor(spec, rng)
    fit = BallisticFit(sigma_m=spec.sigma_m, sigma_a=0.05, window_s=0.6, a_prior=np.zeros(3))
    plan = Planner(q_park.copy())
    nsub = int(round(CTRL_DT / DT))
    t_end = L["release"] + 4.0
    n_steps = int(round(t_end / DT))
    rel = d.qpos[qa:qa + 7].copy()
    released = False
    state, meet, t_last_plan = "wait", None, -1.0
    cush = None
    frames, hist = [], []
    off_table_since = None
    fell = False
    tau_peak = np.zeros(6)
    next_log = 0.0
    zax = np.array([0, 0, -1.0])
    for step in range(n_steps):
        t = step * DT
        if not released:
            if t >= L["release"]:
                released = True
                d.qvel[va:va + 2] = L["v0"]
                d.qvel[va + 3:va + 5] = np.array([-L["v0"][1], L["v0"][0]]) / R   # rolling without slip
            else:
                d.qpos[qa:qa + 7] = rel
                d.qvel[va:va + 6] = 0
        sensor.capture(t, d.xpos[ball_b].copy())
        if step % nsub == 0:
            if policy:
                samples = _moving(sensor.read(t))
                if state in ("wait", "approach") and len(samples) >= 10 and t - t_last_plan >= 1 / 120 - 1e-9:
                    t_last_plan = t
                    est = fit.fit(samples)
                    mt = plan_meet(est, t)
                    if mt is not None:
                        t_meet, pm, u, vm = mt
                        # cushion stroke: minimum-jerk over D_CUSH, peak speed 0.7 vm, the ball meets the hand at its
                        # midpoint: start half a stroke upstream of the meeting contact, T_c/2 before the meeting
                        Tc = 1.875 * D_CUSH / (K_PEAK * max(vm, 0.08))
                        hand0 = pm + (R + FACE - D_CUSH / 2) * u
                        t_start = t_meet - Tc / 2
                        reach_ok = 0.15 <= hand0[0] <= 0.62 and abs(hand0[1]) <= 0.42 and t_start > t + 0.05
                        if reach_ok and (state == "wait" or t < t_start - 0.06):
                            meet_c = dict(t_meet=t_meet, pm=pm, u=u, vm=vm, Tc=Tc, hand0=hand0, t_start=t_start)
                            pos = np.array([hand0[0], hand0[1], ZT + CLEAR + TIP])
                            q1, err = ik_pose(arm, plan.desired(t)[0], pos, zax, np.array([u[0], u[1], 0.0]))
                            if err <= 0.003:
                                meet = meet_c
                                meet["q1"] = q1
                                dq = float(np.max(np.abs(q1 - plan.desired(t)[0])))
                                arrive = max(t_start - 0.05, t + 0.25 + 0.3 * dq)
                                plan.goto(t, q1, arrive)
                                state = "approach"
                if state == "approach" and meet is not None and t >= meet["t_start"]:
                    state, cush = "cushion", dict(t0=t, **meet)
                if state == "cushion":
                    s = min((t - cush["t0"]) / cush["Tc"], 1.0)
                    x = D_CUSH * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
                    xd = D_CUSH * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / cush["Tc"]
                    h = cush["hand0"] + x * cush["u"]
                    pos = np.array([h[0], h[1], ZT + CLEAR + TIP])
                    uu = np.array([cush["u"][0], cush["u"][1], 0.0])
                    qd_, _ = ik_pose(arm, plan.desired(t)[0] if cush.get("q") is None else cush["q"], pos, zax, uu, iters=8)
                    J = np.zeros((3, m.nv))
                    arm.fk(qd_)
                    mujoco.mj_jacSite(m, arm.d, J, None, arm.site)
                    vq = np.linalg.pinv(J[:, :6]) @ (xd * uu)
                    cush["q"] = qd_
                    d.ctrl[:6] = arm.ctrl(qd_, vq, 0 * vq, d.qpos[:6].copy(), d.qvel[:6].copy())
            if state != "cushion":
                qd, vd, ad = plan.desired(t)
                d.ctrl[:6] = arm.ctrl(qd, vd, ad, d.qpos[:6].copy(), d.qvel[:6].copy())
        mujoco.mj_step(m, d)
        tau_peak = np.maximum(tau_peak, np.abs(d.actuator_force[:6]))
        on = False
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {ball_g, table_g}:
                on = True
        if released:
            if not on:
                off_table_since = t if off_table_since is None else off_table_since
                if t - off_table_since > 0.2:
                    fell = True
            else:
                off_table_since = None
        if step % int(round(0.01 / DT)) == 0:
            bp = d.xpos[ball_b]
            sp = float(np.linalg.norm(d.qvel[va:va + 3]))
            ok = (abs(bp[2] - (ZT + R)) <= 0.002 and sp < 0.02 and BAND[0] <= bp[0] <= BAND[1] and abs(bp[1]) <= BAND[2])
            hist.append((t, ok, bp.copy()))
        if log and t + 1e-9 >= next_log:
            frames.append(d.qpos.copy())
            next_log += 1.0 / LOG_HZ
    run_len, best, t_ok = 0.0, 0.0, None
    for tt, ok, _ in hist:
        run_len = run_len + 0.01 if ok else 0.0
        if run_len >= 1.0 - 1e-6 and t_ok is None:
            t_ok = tt
        best = max(best, run_len)
    success = best >= 1.0 - 1e-6 and not fell
    rest = hist[-1][2]
    d_center = float(np.linalg.norm(rest[:2] - np.array([0.40, 0.0])))
    zone = 1.0 if d_center <= 0.05 else (0.5 if d_center <= 0.10 else 0.0)
    out = dict(seed=seed, task="trap", policy=policy, pace=pace, success=bool(success), fell_off=fell,
               launch={k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
                       for k, v in L.items()},
               final_ball_xy=np.round(rest[:2], 4).tolist(), zone_credit=zone if success else 0.0,
               t_meet=None if meet is None else round(meet["t_meet"], 3), tau_peak=np.round(tau_peak, 2).tolist())
    out["final_speed"] = round(float(np.linalg.norm(d.qvel[va:va + 3])), 4)
    out["final_dz_mm"] = round(float((d.xpos[ball_b][2] - ZT - R) * 1000), 2)
    out["held_s"] = round(best, 2)
    out["t_event"] = None if meet is None else meet["t_meet"]
    out["t_end"] = t_end
    out["launcher_pose"] = (m.body_pos[lb].tolist(), m.body_quat[lb].tolist(), m.body_pos[lb + 1].tolist())
    if log:
        out["frames"] = np.array(frames)
    return out


def _quat_z_to(z):
    a = np.cross([0, 0, 1.0], z)
    c = float(np.dot([0, 0, 1.0], z))
    if np.linalg.norm(a) < 1e-9:
        return np.array([1.0, 0, 0, 0])
    a = a / np.linalg.norm(a)
    th = math.acos(max(-1, min(1, c)))
    return np.array([math.cos(th / 2), *(math.sin(th / 2) * a)])


if __name__ == "__main__":
    import sys
    import time
    pol = not (len(sys.argv) > 2 and sys.argv[2] == "off")
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        t0 = time.time()
        r = run(s, policy=pol)
        print(s, r["success"], r["fell_off"], r["launch"]["side"], round(r["launch"]["speed"], 2), r["final_ball_xy"],
              r["t_meet"], r["tau_peak"][:3], r["final_speed"], r["final_dz_mm"], r["held_s"], f"{time.time() - t0:.1f}s")
