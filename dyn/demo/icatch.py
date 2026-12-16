"""Rung 3, within-torque variant: catch a tossed foam ball in the held cup within the recorded motor torque ceilings.

Same world, ball, cup, contacts and judge as catch.py. What changes is the controller (and, as a labelled condition,
the toss):
- the cup waits upright-ish in the arm's strong region (close to the shoulder, elbow bent), and every planned move is
  checked before it is commanded: inverse dynamics along the whole joint quintic (M qdd + bias + damping, gravity
  INCLUDED) must stay under 80 % of the recorded ceilings (28, 28, 28, 10, 10, 10 N m). A catch point whose move would
  exceed them is not chosen. This is planning, not clamping: the sim has no limits (D103), and the batch reports the
  torques the motors actually produced (actuator force + the gravity load the lab model carries as gravcomp).
- the cup arrives 60 ms early and still (no moving-cup catch), then gives way 40 mm down over 0.35 s and turns upright.
- tracker: P-4 nominal, 200 Hz, 20 ms delay, 2 mm noise, 1 % dropouts.
Tosses: `lob` (labelled condition: high arcs, flight 0.95-1.2 s, aimed within +-10 cm of the waiting cup) or
`full` (catch.py's toss range, for the honest comparison).

    python icatch.py N [lob|full]
"""
from __future__ import annotations

import math
import os

import mujoco
import numpy as np

import catch
import scene
from catch import World, judge_inside_cup, _relspeed, _moving, _quat_z_to, _unit, _calibrate, CUP_RIN, K_DRAG
from stack import G, Arm, BallisticFit, Planner, Sensor, SensorSpec, quintic, quintic_eval

DT = catch.DT
CTRL_DT = catch.CTRL_DT
LOG_HZ = catch.LOG_HZ
SCENE = "catch"
CEIL = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])   # recorded motor ceilings (reference data, never enforced)
SHARE = float(os.environ.get("JH_ISHARE", "0.8"))       # planned peak torque as a share of the ceiling
LEAD = 0.06
AX_W = 0.2
TOSS = os.environ.get("JH_TOSS", "lob")
NOMINAL = SensorSpec(rate_hz=200.0, delay_s=0.020, sigma_m=0.002, dropout=0.01)
WAIT_P = np.array([0.30, 0.0, 1.20])      # the waiting cup point (low gravity load: shoulder 8, elbow 4 N m)
R_MAX, Z_MIN = catch.R_MAX, catch.Z_MIN


def launch_params(seed: int, toss: str = None):
    toss = toss or TOSS
    if toss == "full":
        return catch.launch_params(seed)
    r = np.random.default_rng(40_000 + seed)
    zT = scene.TABLE_Z
    p0 = np.array([r.uniform(1.8, 2.4), r.uniform(-0.4, 0.4), zT + r.uniform(0.3, 0.8)])
    aim = WAIT_P + np.array([r.uniform(-0.10, 0.10), r.uniform(-0.10, 0.10), r.uniform(-0.03, 0.05)])
    T = r.uniform(0.95, 1.2)
    v0 = (aim - p0) / T - 0.5 * G * T
    ax = r.normal(size=3)
    ax /= np.linalg.norm(ax)
    w = ax * r.uniform(0, 3.5) * 2 * math.pi
    v0 = _calibrate(p0, v0, w, aim, T)
    return dict(p0=p0, aim=aim, T=T, v0=v0, spin=w, release=r.uniform(0, 0.2))


def _wrap_near(q, q_ref):
    return q_ref + (q - q_ref + math.pi) % (2 * math.pi) - math.pi


class TorqueCheck:
    """Inverse dynamics along a planned joint quintic on a private MjData (gravity included)."""

    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.M = np.zeros((m.nv, m.nv))

    def peak_ratio(self, q0, v0, a0, q1, v1, T, n=12):
        C = quintic(q0, v0, a0, q1, v1, 0 * q1, T)
        worst = 0.0
        for s in np.linspace(0, T, n):
            q, qd, qdd = quintic_eval(C, s)
            self.d.qpos[:6], self.d.qvel[:6] = q, qd
            mujoco.mj_forward(self.m, self.d)
            mujoco.mj_fullM(self.m, self.M, self.d.qM)
            tau = self.M[:6, :6] @ qdd + self.d.qfrc_bias[:6] + self.m.dof_damping[:6] * qd
            worst = max(worst, float(np.max(np.abs(tau) / CEIL)))
        return worst


def ready_pose(arm):
    """Continue from catch.py's ready pose (elbow-up branch) to the waiting point, opening 0.25 toward the launcher."""
    q, _, _ = arm.ik(catch.READY_Q, np.array([0.36, 0.0, 1.12]), _unit([1.0, 0, 1.2]), iters=200)
    for k in range(1, 6):
        f = k / 5
        q, _, _ = arm.ik(q, WAIT_P, _unit([1.0 * (1 - f) + 0.25 * f, 0, 1.2 * (1 - f) + 1.0 * f]), iters=100)
    return q


def choose(arm, tq, est, t, plan, q_ref, fixed_t=None):
    ts = t + np.arange(0.15, 1.3, 0.01) if fixed_t is None else np.array([fixed_t])
    P, V = BallisticFit.predict(est, ts)
    cands = []
    for tc, p, v in zip(ts, P, V):
        if p[2] < scene.TABLE_Z + Z_MIN or p[2] > 1.45 or v[2] > -0.3:
            continue
        r = np.linalg.norm(p - np.array([0, 0, scene.TABLE_Z + 0.11]))
        if not (0.22 < r < R_MAX) or p[0] < 0.12:
            continue
        axis = _unit(AX_W * _unit(-v) + (1 - AX_W) * np.array([0, 0, 1.0]))
        q, ep, ea = arm.ik(q_ref, p, axis, iters=40)
        q = _wrap_near(q, q_ref)
        if ep > 0.004 or ea > 0.12:
            continue
        cands.append((float(np.linalg.norm(q - plan.desired(t)[0])), tc, p, v, q))
    q0, v0, a0 = plan.desired(t)
    for cost, tc, p, v, q in sorted(cands, key=lambda c: c[0])[:6]:
        ta = max(tc - LEAD, t + 0.08)
        if tq.peak_ratio(q0, v0, a0, q, 0 * q, ta - t) <= SHARE:
            return tc, p, v, q, ta
    return None


def run(seed: int, spec: SensorSpec = NOMINAL, log: bool = False, policy: bool = True, toss: str = None):
    W = World("catch")
    m, d = W.m, W.d
    rng = np.random.default_rng(seed)
    L = launch_params(seed, toss)
    kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
    kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
    arm = Arm(m, "cup_center", kp, kv)
    tq = TorqueCheck(m)
    cup_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
    q_ready = ready_pose(arm)
    d.qpos[:6] = q_ready
    d.qpos[6:8] = 0.0
    d.ctrl[:6] = q_ready
    d.ctrl[6] = 0.0
    qa, va = W.ball_qadr, W.ball_vadr
    d.qpos[qa:qa + 3] = L["p0"]
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "launcher")
    m.body_pos[lb] = L["p0"]
    m.body_quat[lb] = _quat_z_to(_unit(L["v0"]))
    m.body_pos[lb + 1] = L["p0"]
    mujoco.mj_forward(m, d)
    sensor = Sensor(spec, rng)
    fit = BallisticFit(sigma_m=spec.sigma_m)
    plan = Planner(q_ready.copy())
    nsub = int(round(CTRL_DT / DT))
    state, catch_t, q_goal, last_plan = "track", None, q_ready.copy(), -1.0
    touched_bad, inside_hist, frames, dbg = False, [], [], []
    tau_peak, tau_motor_peak, plan_ratio = np.zeros(6), np.zeros(6), 0.0
    t_end = L["release"] + L["T"] + 3.0   # 1 s longer than catch.py: the ball may roll round the flat cup base
    n_steps = int(round(t_end / DT))
    rel = d.qpos[qa:qa + 7].copy()
    released, next_log = False, 0.0
    for step in range(n_steps):
        t = step * DT
        if not released:
            if t >= L["release"]:
                released = True
                d.qvel[va:va + 3] = L["v0"]
                d.qvel[va + 3:va + 6] = L["spin"]
            else:
                d.qpos[qa:qa + 7] = rel
                d.qvel[va:va + 6] = 0
        sensor.capture(t, d.xpos[W.ball_body].copy())
        if step % nsub == 0:
            if policy:
                samples = _moving(sensor.read(t))
                if state == "track" and len(samples) >= 8 and t - last_plan >= 1 / spec.rate_hz - 1e-9:
                    est = fit.fit(samples)
                    if est is not None:
                        fit.a_prior = G - K_DRAG * np.linalg.norm(est[2]) * est[2]
                        est = fit.fit(samples)
                        fit.a_prior = G
                        last_plan = t
                        locked = catch_t is not None and catch_t - t < 0.2
                        ch = choose(arm, tq, est, t, plan, q_ready, fixed_t=catch_t if locked else None)
                        if ch is not None:
                            tc, pc, vc, qc, ta = ch
                            catch_t, q_goal = tc, qc
                            dbg.append((round(t, 3), round(tc, 3), np.round(pc, 3)))
                            plan.goto(t, qc, ta)
                if state == "track" and catch_t is not None and t >= catch_t:
                    state = "cushion"
                    pc, _ = arm.fk(q_goal)
                    q_c, _, _ = arm.ik(q_goal, pc - np.array([0, 0, 0.04]), np.array([0, 0, 1.0]), iters=80)
                    plan.goto(t, _wrap_near(q_c, q_goal), t + 0.35)
            qd, vd, ad = plan.desired(t)
            d.ctrl[:6] = arm.ctrl(qd, vd, ad, d.qpos[:6].copy(), d.qvel[:6].copy())
        mujoco.mj_step(m, d)
        tau_peak = np.maximum(tau_peak, np.abs(d.actuator_force[:6]))
        tau_motor_peak = np.maximum(tau_motor_peak, np.abs(d.actuator_force[:6] + d.qfrc_gravcomp[:6]))
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == W.ball_geom and c.geom2 in W.bad_geoms) or (c.geom2 == W.ball_geom and c.geom1 in W.bad_geoms):
                touched_bad = True
        if step % int(round(0.01 / DT)) == 0:
            inside_hist.append((t, judge_inside_cup(m, d, cup_body), _relspeed(m, d, W.ball_body, cup_body)))
        if log and t + 1e-9 >= next_log:
            frames.append(d.qpos.copy())
            next_log += 1.0 / LOG_HZ
    run_len, best_run = 0.0, 0.0
    for tt, ok, vr in inside_hist:
        run_len = run_len + 0.01 if (ok and vr < 0.05) else 0.0
        best_run = max(best_run, run_len)
    success = best_run >= 1.0 - 1e-6 and not touched_bad
    first_in = next((tt for tt, ok, _ in inside_hist if ok), None)
    in_env = bool(np.all(tau_motor_peak <= CEIL))
    out = dict(seed=seed, task="icatch", toss=toss or TOSS, success=success, touched_table_or_floor=touched_bad,
               first_inside_t=first_in,
               launch={k: np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(float(v), 4) for k, v in L.items()},
               speed=round(float(np.linalg.norm(L["v0"])), 3), spin_rad_s=round(float(np.linalg.norm(L["spin"])), 2),
               tau_peak=np.round(tau_peak, 2).tolist(), tau_motor_peak=np.round(tau_motor_peak, 2).tolist(),
               within_ceilings=in_env, catch_t=None if catch_t is None else round(catch_t, 3))
    out["dbg"] = dbg
    out["launcher_pose"] = (m.body_pos[lb].tolist(), m.body_quat[lb].tolist(), m.body_pos[lb + 1].tolist())
    out["t_event"] = first_in if first_in is not None else catch_t
    out["t_end"] = t_end
    if log:
        out["frames"] = np.array(frames)
    return out


if __name__ == "__main__":
    import sys
    import time
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        t0 = time.time()
        r = run(s, toss=sys.argv[2] if len(sys.argv) > 2 else None)
        print(s, r["success"], r["within_ceilings"], r["first_inside_t"], r["catch_t"], r["speed"], r["tau_motor_peak"],
              f"{time.time() - t0:.1f}s")
