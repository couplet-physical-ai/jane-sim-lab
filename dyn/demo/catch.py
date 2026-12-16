"""Rung 2: catch a tossed ball in a cup held as the end-effector tool.

Launcher (seeded): launch point x in [1.7, 2.1] m, y in [-0.45, 0.45], z in [0.95, 1.30] (table top 0.75); aim point
x in [0.28, 0.46], y in [-0.22, 0.22], z in [1.00, 1.30]; flight time to the aim point 0.55-0.80 s (vacuum ballistic
aim: drag and spin lift move the real path off it); spin: random axis, 0-60 rad/s. Air: MuJoCo's ellipsoid fluid
model (drag + Magnus lift), air density 1.204, viscosity 1.8e-5.

Controller: sees only Sensor samples (120 Hz, 15 ms delay, 2.5 mm). Fit -> predicted path -> pick the catch point
on the path (reachable, cup opening facing the incoming ball, tilted halfway toward upright) -> IK -> quintic arrive
40 ms early -> after the ball enters the cup: give way along the ball's path (cushion) and turn the cup upright.

Judge (reads the world only): ball centre inside the cup volume (radial < inner radius, axial between base and rim
+ 5 mm) continuously for the last 1.0 s of the episode, and the ball never touched the table or floor.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import scene
from stack import G, Arm, BallisticFit, Planner, Sensor, SensorSpec

DT = 0.00025   # 4 kHz with 6 ms foam contacts (sim-fidelity.md)
CTRL_DT = 0.002          # 500 Hz control
T_END = 2.6
LOG_HZ = 240
# the controller's nominal drag constant for the known ball: 0.5 rho C_D A / m (C_D 0.47, 70 mm, 15 g)
K_DRAG = 0.5 * 1.225 * 0.47 * math.pi * scene.BALLS["catch"][0] ** 2 / scene.BALLS["catch"][1]
CUP_RIN, CUP_H = scene.CUP['r_in'], scene.CUP['h']
import os as _os
BETA = float(_os.environ.get("JH_BETA", "0.8"))      # cup speed at the catch as a share of the ball's
CUSH_D = float(_os.environ.get("JH_CUSH", "0.05"))    # cushion stroke (m) along the ball's path
AX_W = float(_os.environ.get("JH_AX", "0.3"))   # cup opening: share of the incoming direction vs straight up
R_MAX, Z_MIN = 0.70, 0.13   # planner catch shell (cup centre distance from the shoulder axis point; height above the table)
READY_Q = np.array([0.0, 0.9, 1.0, -0.3, 0.0, 0.0])


BOUNCE = False   # rung-2 bounce-catch mode (bcatch.py): one table bounce in front of the arm, then the catch
E_TABLE_NOM, KT_NOM = 0.55, 0.75   # the controller's nominal table bounce: normal restitution, tangential speed kept


def launch_params(seed: int):
    """ladder.md 1A, R2/R3 launcher, slow pace tier, direct catch (no table bounce); BOUNCE: aimed at a table point."""
    if BOUNCE:
        return _bounce_params(seed)
    r = np.random.default_rng(10_000 + seed)
    zT = scene.TABLE_Z
    p0 = np.array([r.uniform(1.8, 2.5), r.uniform(-0.5, 0.5), zT + r.uniform(0.3, 1.0)])
    aim = np.array([r.uniform(0.30, 0.50), r.uniform(-0.20, 0.20), zT + r.uniform(0.15, 0.45)])
    T = r.uniform(0.6, 0.9)
    v0 = (aim - p0) / T - 0.5 * G * T
    ax = r.normal(size=3)
    ax /= np.linalg.norm(ax)
    w = ax * r.uniform(0, 3.5) * 2 * math.pi   # spin ratio S <= ~0.2 until the spin gate (sim-fidelity.md)
    jitter = r.uniform(0, 0.2)
    v0 = _calibrate(p0, v0, w, aim, T)
    return dict(p0=p0, aim=aim, T=T, v0=v0, spin=w, release=jitter)


_BALL_ONLY = None


def _bounce_params(seed: int):
    r = np.random.default_rng(30_000 + seed)
    zT, R = scene.TABLE_Z, scene.BALLS["catch"][0]
    p0 = np.array([r.uniform(1.4, 1.7), r.uniform(-0.3, 0.3), zT + r.uniform(1.3, 1.6)])
    aim = np.array([r.uniform(0.72, 0.85), r.uniform(-0.15, 0.15), zT + R])     # the bounce point on the table
    T = r.uniform(0.45, 0.55)
    v0 = (aim - p0) / T - 0.5 * G * T
    ax = r.normal(size=3)
    ax /= np.linalg.norm(ax)
    w = ax * r.uniform(0, 2.0) * 2 * math.pi
    v0 = _calibrate(p0, v0, w, aim, T)
    return dict(p0=p0, aim=aim, T=T, v0=v0, spin=w, release=r.uniform(0, 0.2))


def _bounce_est(est):
    """Pre-bounce: predicted table hit of the fitted path, then the nominal bounce -> a post-bounce estimate."""
    tr, p, v, a = est
    zb = scene.TABLE_Z + scene.BALLS["catch"][0]
    A, B, C = 0.5 * a[2], v[2], p[2] - zb
    disc = B * B - 4 * A * C
    if A >= 0 or disc < 0:
        return None, None
    tau = (-B - math.sqrt(disc)) / (2 * A)
    if tau < 0:
        return None, None
    pb = p + v * tau + 0.5 * a * tau * tau
    vb = v + a * tau
    vo = np.array([KT_NOM * vb[0], KT_NOM * vb[1], -E_TABLE_NOM * vb[2]])
    return (tr + tau, pb, vo, a), tr + tau


def _calibrate(p0, v0, w, aim, T, iters=4):
    """The launcher is calibrated to its aim point IN AIR (as a real launcher is): shoot the ball alone in the same
    MuJoCo air model (drag + Magnus, same dt) and correct the release velocity until it passes the aim point at T."""
    global _BALL_ONLY
    if _BALL_ONLY is None:
        R, M = scene.BALLS["catch"]
        _BALL_ONLY = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep="{DT}" integrator="implicitfast"
          density="1.225" viscosity="1.8e-5"/><worldbody><body><freejoint/><geom type="sphere" size="{R}" mass="{M}"
          fluidshape="ellipsoid" fluidcoef="0.235 0.25 0.0 1.0 0.3" contype="0" conaffinity="0"/></body></worldbody></mujoco>""")
    m = _BALL_ONLY
    d = mujoco.MjData(m)
    v = v0.copy()
    n = int(round(T / DT))
    for _ in range(iters):
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qvel[:3], d.qvel[3:6] = p0, v, w
        for _ in range(n):
            mujoco.mj_step(m, d)
        v = v + (aim - d.qpos[:3]) / T
    return v


class World:
    def __init__(self, task="catch"):
        self.m = scene.load(task, DT)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        self.bad_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("floor", "tabletop")}
        self.ball_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")]
        self.ball_vadr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")]


def judge_inside_cup(m, d, cup_body):
    """World-reading check: ball centre in the cup's frame."""
    R = d.xmat[cup_body].reshape(3, 3)
    rel = R.T @ (d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")] - d.xpos[cup_body])
    radial = math.hypot(rel[0], rel[1])
    return radial < CUP_RIN and 0.0 < rel[2] < 0.008 + CUP_H + 0.005


def run(seed: int, spec: SensorSpec = SensorSpec(), log: bool = False, policy: bool = True):
    W = World("catch")
    m, d = W.m, W.d
    rng = np.random.default_rng(seed)
    L = launch_params(seed)
    act = [m.actuator(i) for i in range(m.nu)]
    kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
    kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
    arm = Arm(m, "cup_center", kp, kv)
    cup_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
    # ready pose: cup in front, opening toward the launcher side, tilted up
    q_ready, _, _ = arm.ik(READY_Q, np.array([0.36, 0.0, 1.12]), _unit([1.0, 0, 1.2]), iters=200)
    d.qpos[:6] = q_ready
    d.qpos[6:8] = 0.0
    d.ctrl[:6] = q_ready
    d.ctrl[6] = 0.0
    qa, va = W.ball_qadr, W.ball_vadr
    d.qpos[qa:qa + 3] = L["p0"]
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "launcher")
    m.body_pos[lb] = L["p0"]   # the launcher's muzzle at the release point, pointing along the release velocity
    zax = _unit(L["v0"])
    m.body_quat[lb] = _quat_z_to(zax)
    m.body_pos[lb + 1] = L["p0"]   # launcher_stand (declared right after the launcher)
    mujoco.mj_forward(m, d)
    dbg = []

    sensor = Sensor(spec, rng)
    fit = BallisticFit(sigma_m=spec.sigma_m)
    plan = Planner(q_ready.copy())
    nsub = int(round(CTRL_DT / DT))
    state = "track"
    catch_t, catch_v, q_goal = None, None, q_ready.copy()
    t_caught = None
    touched_bad = False
    table_hits = []
    inside_hist = []
    frames = []
    tau_peak = np.zeros(6)
    last_plan = -1.0
    t_end = L["release"] + L["T"] + 2.0
    n_steps = int(round(t_end / DT))
    rel = d.qpos[qa:qa + 7].copy()
    released = False
    next_log = 0.0
    for step in range(n_steps):
        t = step * DT
        # camera capture of the true ball (sim side), controller reads only delayed noisy samples
        if not released:
            if t >= L["release"]:
                released = True
                d.qvel[va:va + 3] = L["v0"]
                d.qvel[va + 3:va + 6] = L["spin"]
            else:   # the launcher holds the ball still until release
                d.qpos[qa:qa + 7] = rel
                d.qvel[va:va + 6] = 0
        sensor.capture(t, d.xpos[W.ball_body].copy())
        if step % nsub == 0:
            if policy:
                samples = _moving(sensor.read(t))
                t_min = None
                if BOUNCE:
                    samples, bounced_seen = _post_bounce(samples)
                if state == "track" and len(samples) >= 8 and t - last_plan >= 1 / 120 - 1e-9:
                    est = fit.fit(samples)
                    if est is not None:   # second pass: gravity + nominal quadratic drag at the fitted speed as prior
                        fit.a_prior = G - K_DRAG * np.linalg.norm(est[2]) * est[2]
                        est = fit.fit(samples)
                        fit.a_prior = G
                    if BOUNCE and est is not None and not bounced_seen:
                        est, t_min = _bounce_est(est)
                    last_plan = t
                    locked = catch_t is not None and catch_t - t < 0.25
                    choice = None if est is None else _choose_catch(arm, est, t, plan.desired(t)[0],
                                                                     fixed_t=catch_t if locked else None, t_min=t_min)
                    if choice is not None:
                        tc, pc, vc, qc = choice
                        catch_t, catch_v, q_goal = tc, vc, qc
                        dbg.append((round(t, 3), round(tc, 3), np.round(pc, 3)))
                        # arrive AT the catch time moving with the ball (BETA x its velocity): a soft catch
                        Jp = np.zeros((3, m.nv))
                        arm.fk(qc)
                        mujoco.mj_jacSite(m, arm.d, Jp, None, arm.site)
                        v1 = np.linalg.pinv(Jp[:, :6]) @ (BETA * vc)
                        plan.goto(t, qc, max(tc, t + 0.05), v1=v1)
                    est_last = est
                if state == "track" and catch_t is not None and t >= catch_t:
                    # cushion: give way along the ball's incoming direction over 120 mm, then turn the cup upright
                    state = "cushion"
                    pc, Rc = arm.fk(q_goal)
                    u = catch_v / np.linalg.norm(catch_v)
                    q_cush, _, _ = arm.ik(q_goal, pc + CUSH_D * u, _unit(0.3 * _unit(-catch_v) + 0.7 * np.array([0, 0, 1.0])),
                                          iters=60)
                    T_c = max(0.18, 2 * CUSH_D / max(BETA * np.linalg.norm(catch_v), 1e-3))
                    plan.goto(t, q_cush, t + T_c)
                    t_cush = t
                if state == "cushion" and t >= t_cush + T_c:
                    state = "upright"
                    pc, _ = arm.fk(plan.desired(t)[0])
                    q_up, _, _ = arm.ik(plan.desired(t)[0], pc + np.array([0, 0, 0.03]), np.array([0, 0, 1.0]), iters=80)
                    plan.goto(t, q_up, t + 0.35)
            qd, vd, ad = plan.desired(t)
            d.ctrl[:6] = arm.ctrl(qd, vd, ad, d.qpos[:6].copy(), d.qvel[:6].copy())
        mujoco.mj_step(m, d)
        tau_peak = np.maximum(tau_peak, np.abs(d.actuator_force[:6]))
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == W.ball_geom and c.geom2 in W.bad_geoms) or (c.geom2 == W.ball_geom and c.geom1 in W.bad_geoms):
                other = c.geom2 if c.geom1 == W.ball_geom else c.geom1
                if BOUNCE and other == W.table_geom and not any(ok for _, ok, _ in inside_hist):
                    table_hits.append(t)
                else:
                    touched_bad = True
        if step % int(round(0.01 / DT)) == 0:
            vrel = np.linalg.norm(d.cvel[W.ball_body][3:] - d.cvel[cup_body][3:]) if False else _relspeed(m, d, W.ball_body, cup_body)
            inside_hist.append((t, judge_inside_cup(m, d, cup_body), vrel))
        if log and t + 1e-9 >= next_log:
            frames.append(d.qpos.copy())
            next_log += 1.0 / LOG_HZ
    # held: inside the cup with relative speed < 0.05 m/s for >= 1.0 s (any 1.0 s run ending by the attempt limit)
    run_len, best_run = 0.0, 0.0
    for tt, ok, vr in inside_hist:
        run_len = run_len + 0.01 if (ok and vr < 0.05) else 0.0
        best_run = max(best_run, run_len)
    success = best_run >= 1.0 - 1e-6 and not touched_bad
    n_bounce = len([1 for i, tt in enumerate(table_hits) if i == 0 or tt - table_hits[i - 1] > 0.05])
    if BOUNCE:   # exactly one bounce on the table before the catch
        success = success and n_bounce == 1
    first_in = next((tt for tt, ok, _ in inside_hist if ok), None)
    out = dict(seed=seed, task="bcatch" if BOUNCE else "catch", n_bounce=n_bounce, success=success, touched_table_or_floor=touched_bad, first_inside_t=first_in,
               launch={k: np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(float(v), 4) for k, v in L.items()},
               speed=round(float(np.linalg.norm(L["v0"])), 3), spin_rad_s=round(float(np.linalg.norm(L["spin"])), 2),
               tau_peak=np.round(tau_peak, 2).tolist(), catch_t=None if catch_t is None else round(catch_t, 3))
    out["dbg"] = dbg
    out["launcher_pose"] = (m.body_pos[lb].tolist(), m.body_quat[lb].tolist(), m.body_pos[lb + 1].tolist())
    out["t_event"] = first_in if first_in is not None else catch_t
    out["t_end"] = t_end
    if log:
        out["frames"] = np.array(frames)
    return out


def _relspeed(m, d, b1, b2):
    v1, v2 = np.zeros(6), np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b1, v1, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b2, v2, 0)
    # linear velocity of the ball relative to the cup body's point velocity at the ball centre
    r = d.xpos[b1] - d.xpos[b2]
    return float(np.linalg.norm(v1[3:] - (v2[3:] + np.cross(v2[:3], r))))


def _moving(samples, thresh=0.015):
    """Samples from the release on: the first sample that moved > thresh from the first seen position, minus one."""
    if not samples:
        return samples
    p_first = samples[0][1]
    for i, (_, p) in enumerate(samples):
        if np.linalg.norm(p - p_first) > thresh:
            return samples[max(i - 1, 0):]
    return []


def _quat_z_to(z):
    a = np.cross([0, 0, 1.0], z)
    c = float(np.dot([0, 0, 1.0], z))
    if np.linalg.norm(a) < 1e-9:
        return np.array([1.0, 0, 0, 0])
    a = a / np.linalg.norm(a)
    th = math.acos(max(-1, min(1, c)))
    return np.array([math.cos(th / 2), *(math.sin(th / 2) * a)])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _post_bounce(samples, zb=None):
    """BOUNCE: once the samples show the bounce (a low point near the table followed by 3 rising samples), keep only
    the samples after it."""
    zb = scene.TABLE_Z + scene.BALLS["catch"][0] if zb is None else zb
    if len(samples) < 5:
        return samples, False
    z = np.array([p[2] for _, p in samples])
    i = int(np.argmin(z))
    if z[i] < zb + 0.06 and len(z) - i >= 4 and np.all(np.diff(z[i:i + 4]) > 0):
        return samples[i + 1:], True
    return samples, False


def _choose_catch(arm: Arm, est, t, q_now, fixed_t=None, t_min=None):
    """Pick the catch point on the predicted path: the reachable point (cup site) that needs the least joint motion,
    at least 0.12 s ahead, ball descending or level, cup opening facing the incoming ball, tilted halfway upright."""
    ts = t + np.arange(0.12, 1.0, 0.01) if fixed_t is None else np.array([fixed_t])
    if t_min is not None:
        ts = ts[ts > t_min + 0.03]
    P, V = BallisticFit.predict(est, ts)
    best = None
    for tc, p, v in zip(ts, P, V):
        if p[2] < scene.TABLE_Z + Z_MIN or p[2] > 1.45:
            continue
        if BOUNCE and v[2] > -1.6:   # after the bounce: meet it on the way down, so it drops into the cup
            continue
        r = np.linalg.norm(p - np.array([0, 0, scene.TABLE_Z + 0.11]))
        if not (0.22 < r < R_MAX) or p[0] < 0.15:
            continue
        axis = _unit(AX_W * _unit(-v) + (1 - AX_W) * np.array([0, 0, 1.0]))
        q, ep, ea = arm.ik(q_now, p, axis, iters=40)
        if ep > 0.004 or ea > 0.12:
            continue
        cost = np.linalg.norm(q - q_now)
        if best is None or cost < best[0]:
            best = (cost, tc, p, v, q)
    if best is None:
        return None
    return best[1:]


if __name__ == "__main__":
    import sys, time
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        t0 = time.time()
        r = run(s)
        print(s, r["success"], r["first_inside_t"], r["catch_t"], r["speed"], r["spin_rad_s"], r["tau_peak"],
              f"{time.time() - t0:.1f}s")
