"""Plan-distilled students (training-loop.md 7.10): the student predicts the compiled reflex's PLAN, not its per-tick
command, and a planner executes it.

Hard-toss cup catch. Teacher: the compiled `rust:cupcatch@0.3` (non-privileged: the nominal tracker, its own world,
debug on: it writes its current planned catch time into the unused gripper-torque slot, which the host never applies).
Plan label per tick (in command time tau = t + L): the teacher's catch time t_c, and where the ball truly is at t_c and
how fast it moves (p_c, v_c, from the world's trajectory: a hindsight label of the plan's target). Features: sensor
only (teach.Features without q: last 10 delivered samples, a 0.3 s LS fit with known gravity, time, configured L).

Executor (`PlanStudentReflex`): the demo controller's planner as ported to the ABI (reflexes/cupcatch.py at a6c8c0e:
joint quintic re-planner from the current desired state, the catch IK with the cup opening tilted toward the ball,
arrival velocity BETA * v_c, cushion, upright, inverse-dynamics feed-forward), fed by the NETWORK's plan in place of the
estimator + catch-point search, planning in command time (told L, as the compiled reflex is). The compiled planner is
Rust with no plan input, so the executor is its Python twin: named, not the compiled planner. A second row runs the
same executor with an ORACLE plan (the teacher's catch time + the true ball state at it) = the executor's ceiling, so
student vs oracle isolates what the network misses. Nothing is clamped (D103).

  python teach/plan_student.py collect --seeds 5000:5600 --lat_mix 0,0.005,0.01,0.02 --out DIR --procs 3
  python teach/plan_student.py train DIR
  python teach/plan_student.py eval DIR --lats 0,0.01,0.02 --who student,oracle --procs 3
"""
from __future__ import annotations

import argparse, copy, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teach as TE                                # noqa: E402
import mujoco                                     # noqa: E402
from jldyn import abi                             # noqa: E402
from jldyn.abi import C_DQ, C_GRIP_TAU, C_Q, C_TAU, NJ, O_DQ, O_Q, O_T, ST_NEW   # noqa: E402

TASK = "hard"
REF = np.array(TE.HARD_WAIT)
_G = {}


def _get(k, f):
    if k not in _G:
        _G[k] = f()
    return _G[k]


def compiled_debug(lat):
    from jldyn import compiled
    from reflexes import compiled_cfg as CC
    return compiled.load("cupcatch", CC.cupcatch_cfg(1 / TE.PHYS, TE.PROFILES["nominal"].sigma_m, lat,
                                                      wait_p=TE.HARD_WAIT, debug=True))


class Proxy(abi.Reflex):
    """The compiled teacher, logging its planned catch time each tick (debug slot)."""
    def __init__(self, rf):
        super().__init__({})
        self.rf, self.name = rf, "compiled-debug-proxy"
        self.log = []

    def reset(self, s):
        self.rf.reset(s)
        self.log = []

    def tick(self, obs, cmd):
        st = self.rf.tick(obs, cmd)
        self.log.append(float(cmd[C_GRIP_TAU]))
        cmd[C_GRIP_TAU] = 0.0
        return st


def ball_recorder(tk):
    """Wrap the task's post_step to keep the ball's (t, p, v) every physics step."""
    m = None
    traj = []
    orig = tk.post_step

    def post(step, t):
        orig(step, t)
        d = tk.d
        j = tk.m.joint("ball").id
        a, b = tk.m.jnt_qposadr[j], tk.m.jnt_dofadr[j]
        traj.append(np.r_[t + 1.0 / TE.PHYS, d.qpos[a:a + 3], d.qvel[b:b + 3]])
    tk.post_step = post
    return traj


def plan_labels(tc_log, traj, lat, tick_hz=240.0):
    T = np.array(traj)
    ys, ok = [], []
    for k, tc in enumerate(tc_log):
        tau = k / tick_hz + lat
        if tc < 0 or tc > T[-1, 0]:
            ys.append(np.zeros(7)); ok.append(False)
            continue
        i = int(np.clip(np.searchsorted(T[:, 0], tc), 1, len(T) - 1))
        f = (tc - T[i - 1, 0]) / max(T[i, 0] - T[i - 1, 0], 1e-12)
        s = T[i - 1] + f * (T[i] - T[i - 1])
        ys.append(np.r_[tc - tau, s[1:4] - REF, s[4:7]]); ok.append(True)
    return np.array(ys, np.float32), np.array(ok)


def collect_one(a):
    seed, lat = a
    tk = _get(("task",), lambda: TE.make_task(TASK))
    rf = _get(("teacher", lat), lambda: Proxy(compiled_debug(lat)))
    traj = ball_recorder(tk)
    try:
        res, X, _ = TE.run_episode(tk, None, lat, seed, teacher=rf, teacher_mode="tracker", record=True)
    finally:
        del tk.post_step
    Y, ok = plan_labels(rf.log, traj, lat)
    n = min(len(X), len(Y))
    return dict(seed=seed, lat=lat, success=bool(res.get("success")), X=X[:n], Y=Y[:n], ok=ok[:n])


# ------------------------------------------------------------------------------------------------ executor
class PlanStudentReflex(abi.Reflex):
    """Python twin of the cup-catch planner, fed a plan (t_c, p_c, v_c) by `plan_fn(features, obs, t_tau)`."""

    def __init__(self, lat, plan_fn, name, replan_dt=1 / 120, ik_iters=20):
        super().__init__({})
        import catch as C, scene                                   # demo_a6c8c0e (on sys.path via teach)
        from stack import Arm, Planner
        from jldyn.tasks import reflex_tasks as RT
        self.C, self.Planner = C, Planner
        self.name = name
        self.m = scene.load("catch", 1 / TE.PHYS)
        m = self.m
        kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
        kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
        self.arm = Arm(m, "cup_center", kp, kv)
        self.q_ready = RT.wait_pose(m, TE.HARD_WAIT)
        self.lat, self.plan_fn, self.replan_dt, self.ik_iters = lat, plan_fn, replan_dt, ik_iters
        self.F = TE.Features(TASK, lat)
        self._M = np.zeros((m.nv, m.nv))
        self.torque_aware = False
        self.share, self.ceil = 0.8, np.asarray(RT.CEIL, float)
        self.rejected = 0

    def reset(self, s):
        self.F.reset()
        self.buf = []
        self.plan = self.Planner(self.q_ready.copy())
        self.state = "track"
        self.catch_t, self.catch_v, self.q_goal = None, None, self.q_ready.copy()
        self.last_plan = -1.0
        self.t_cush = self.T_c = None
        self.seed = s

    def _peak(self, plan, t0, t1, k=8):
        """max over k samples of |motor torque| / (share x ceiling), motor torque = M qdd + bias + damping qd."""
        a = self.arm
        r = 0.0
        for t in np.linspace(t0, t1, k):
            q, v, acc = plan.desired(t)
            a.d.qpos[:6], a.d.qvel[:6] = q, v
            mujoco.mj_forward(a.m, a.d)
            mujoco.mj_fullM(a.m, self._M, a.d.qM)
            tq = self._M[:6, :6] @ acc + a.d.qfrc_bias[:6] + a.damp * v
            r = max(r, float(np.max(np.abs(tq) / (self.share * self.ceil))))
        return r

    def _tau(self, qdd, qd, q, dq):
        a = self.arm
        a.d.qpos[:6], a.d.qvel[:6] = q, dq
        mujoco.mj_forward(a.m, a.d)
        mujoco.mj_fullM(a.m, self._M, a.d.qM)
        return self._M[:6, :6] @ qdd + a.d.qfrc_bias[:6] - a.d.qfrc_gravcomp[:6] + a.damp * qd

    def tick(self, obs, cmd):
        C, arm, plan = self.C, self.arm, self.plan
        t = float(obs[O_T])
        tau = t + self.lat
        self.F.push(obs)
        for s in abi.samples(obs):
            self.buf.append((float(s[0]), s[2:5].copy()))
        f = self.F(obs)
        if self.state == "track" and len(C._moving(self.buf)) >= 8 and t - self.last_plan >= self.replan_dt - 1e-9:
            self.last_plan = t
            pl = self.plan_fn(f, obs, tau, self)
            if pl is not None:
                tc, pc, vc = pl
                locked = self.catch_t is not None and self.catch_t - tau < 0.25
                if locked:
                    tc = self.catch_t
                if tc > tau + 0.02:
                    axis = C._unit(C.AX_W * C._unit(-vc) + (1 - C.AX_W) * np.array([0, 0, 1.0]))
                    qc, _, _ = arm.ik(self.q_goal, pc, axis, iters=self.ik_iters)
                    self.catch_t, self.catch_v, self.q_goal = tc, vc, qc
                    Jp = np.zeros((3, self.m.nv))
                    arm.fk(qc)
                    mujoco.mj_jacSite(self.m, arm.d, Jp, None, arm.site)
                    v1 = np.linalg.pinv(Jp[:, :6]) @ (C.BETA * vc)
                    if self.torque_aware:
                        # controls-layer check (as the compiled reflex's `checked`): adopt the first candidate whose
                        # inverse-dynamics motor torque stays within share x the recorded ceilings at 8 samples; else
                        # keep the current plan (the robot model is never limited, D103)
                        for f in (1.0, 0.5, 0.0):
                            cand = copy.deepcopy(plan)
                            cand.goto(tau, qc, max(tc, tau + 0.05), v1=f * v1)
                            if self._peak(cand, tau, max(tc, tau + 0.05), k=5) <= 1.0:
                                self.plan = plan = cand
                                break
                        else:
                            self.rejected += 1
                    else:
                        plan.goto(tau, qc, max(tc, tau + 0.05), v1=v1)
        if self.state == "track" and self.catch_t is not None and tau >= self.catch_t:
            self.state = "cushion"
            pc, _ = arm.fk(self.q_goal)
            u = self.catch_v / max(np.linalg.norm(self.catch_v), 1e-6)
            q_cush, _, _ = arm.ik(self.q_goal, pc + C.CUSH_D * u,
                                  C._unit(0.3 * C._unit(-self.catch_v) + 0.7 * np.array([0, 0, 1.0])), iters=60)
            self.T_c = max(0.18, 2 * C.CUSH_D / max(C.BETA * np.linalg.norm(self.catch_v), 1e-3))
            if self.torque_aware:              # stretch the cushion until its plan fits share x the ceilings
                for _ in range(5):
                    cand = copy.deepcopy(plan)
                    cand.goto(tau, q_cush, tau + self.T_c)
                    if self._peak(cand, tau, tau + self.T_c, k=5) <= 1.0:
                        break
                    self.T_c *= 1.5
                self.plan = plan = cand
            else:
                plan.goto(tau, q_cush, tau + self.T_c)
            self.t_cush = tau
        if self.state == "cushion" and tau >= self.t_cush + self.T_c:
            self.state = "upright"
            pc, _ = arm.fk(plan.desired(tau)[0])
            q_up, _, _ = arm.ik(plan.desired(tau)[0], pc + np.array([0, 0, 0.03]), np.array([0, 0, 1.0]), iters=80)
            plan.goto(tau, q_up, tau + 0.35)
        qd, vd, ad = plan.desired(tau)
        cmd[:] = 0.0
        cmd[C_Q:C_Q + NJ] = qd
        cmd[C_DQ:C_DQ + NJ] = vd
        cmd[C_TAU:C_TAU + NJ] = self._tau(ad, vd, obs[O_Q:O_Q + NJ].copy(), obs[O_DQ:O_DQ + NJ].copy())
        return ST_NEW


def student_plan(net):
    def fn(f, obs, tau, rf):
        y = net(f)
        return tau + float(y[0]), REF + y[1:4], y[4:7]
    return fn


def oracle_plan(f, obs, tau, rf):
    """The teacher's catch time (shadow compiled reflex, same observation) + the TRUE ball state at it."""
    tc = rf.oracle_tc[-1] if rf.oracle_tc else -1.0
    if tc < 0:
        return None
    s = rf.oracle_traj_fn(tc)
    if s is None:
        return None
    return tc, s[0:3], s[3:6]


def eval_one(a):
    who, lat, seed, net_path, tick_hz = a
    tk = _get(("task",), lambda: TE.make_task(TASK))
    if who == "student":
        net = _get(("net", net_path), lambda: TE.NumpyMLP.load(net_path))
        rf = _get(("st", lat, net_path), lambda: PlanStudentReflex(lat, student_plan(net), "plan-student@t4"))
        rf.torque_aware = False
        res, _, _ = TE.run_episode(tk, rf, lat, seed, tick_hz=tick_hz)
    elif who == "student_ta":       # the same student, torque-aware executor (share 0.8 of the recorded ceilings)
        net = _get(("net", net_path), lambda: TE.NumpyMLP.load(net_path))
        rf = _get(("sta", lat, net_path), lambda: PlanStudentReflex(lat, student_plan(net), "plan-student-ta@t4"))
        rf.torque_aware = True
        res, _, _ = TE.run_episode(tk, rf, lat, seed, tick_hz=tick_hz)
    elif who == "oracle":
        # pass 1: the compiled teacher acts alone, logging its catch time per tick and the ball trajectory
        tch = _get(("teacher", lat), lambda: Proxy(compiled_debug(lat)))
        traj = ball_recorder(tk)
        try:
            TE.run_episode(tk, None, lat, seed, teacher=tch, teacher_mode="tracker")
        finally:
            del tk.post_step
        T = np.array(traj)
        tcs = list(tch.log)
        rf = _get(("or", lat), lambda: PlanStudentReflex(lat, oracle_plan, "plan-oracle@t4"))
        k = {"i": 0}

        def traj_fn(tc):
            if tc > T[-1, 0]:
                return None
            i = int(np.clip(np.searchsorted(T[:, 0], tc), 1, len(T) - 1))
            return T[i, 1:7]
        rf.oracle_traj_fn = traj_fn

        class Feed(abi.Reflex):
            name = "plan-oracle@t4"

            def reset(s2, sd):
                rf.reset(sd)
                k["i"] = 0

            def tick(s2, obs, cmd):
                i = min(k["i"], len(tcs) - 1)
                rf.oracle_tc = [tcs[i]] if tcs else []
                k["i"] += 1
                return rf.tick(obs, cmd)
        res, _, _ = TE.run_episode(tk, Feed({}), lat, seed, tick_hz=tick_hz)
    elif who == "compiled":
        rf = _get(("teacher", lat), lambda: Proxy(compiled_debug(lat)))
        res, _, _ = TE.run_episode(tk, None, lat, seed, teacher=rf, teacher_mode="tracker", tick_hz=tick_hz)
    else:
        raise ValueError(who)
    return dict(who=who, lat=lat, seed=seed, success=bool(res.get("success")),
                within=bool(res.get("within_ceilings", True)), ticks=res.get("ticks"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("dir")
    ap.add_argument("--seeds", default="5000:5600")
    ap.add_argument("--lat_mix", default="0,0.005,0.01,0.02")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--lats", default="0,0.01,0.02")
    ap.add_argument("--who", default="student,oracle,compiled")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    D = Path(a.dir)
    D.mkdir(parents=True, exist_ok=True)
    if a.cmd == "collect":
        s0, s1 = (int(x) for x in a.seeds.split(":"))
        lats = [float(x) for x in a.lat_mix.split(",")]
        jobs = [(s, lats[s % len(lats)]) for s in range(s0, s1)]
        t0 = time.time()
        with Pool(a.procs, maxtasksperchild=50) as P:
            R = P.map(collect_one, jobs, chunksize=4)
        X = np.concatenate([r["X"] for r in R]); Y = np.concatenate([r["Y"] for r in R])
        ok = np.concatenate([r["ok"] for r in R]); ep = np.concatenate([np.full(len(r["X"]), r["seed"]) for r in R])
        np.savez_compressed(D / "plan_data.npz", X=X, Y=Y, ok=ok, ep=ep)
        json.dump(dict(episodes=len(R), teacher_success=float(np.mean([r["success"] for r in R])),
                       ticks=int(len(X)), labelled=int(ok.sum()), wall_s=round(time.time() - t0, 1)),
                  open(D / "collect.json", "w"), indent=1)
        print("COLLECT", open(D / "collect.json").read(), flush=True)
    elif a.cmd == "train":
        import torch
        torch.set_num_threads(2)
        z = np.load(D / "plan_data.npz")
        X, Y, ok, ep = z["X"], z["Y"], z["ok"], z["ep"]
        keep = ok & (Y[:, 0] > -0.02)          # the plan matters in the track phase only (before the catch time)
        X, Y, ep = X[keep], Y[keep], ep[keep]
        val = (ep % 10) == 0
        xm, xs = X.mean(0), X.std(0) + 1e-3
        ym, ys = Y.mean(0), Y.std(0) + 1e-4
        Xt = torch.tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.tensor((Y - ym) / ys, dtype=torch.float32)
        H = [int(h) for h in a.hidden.split(",")]
        layers, d = [], X.shape[1]
        for h in H:
            layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]; d = h
        layers.append(torch.nn.Linear(d, Y.shape[1]))
        net = torch.nn.Sequential(*layers)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        tr = np.nonzero(~val)[0]; va = torch.tensor(np.nonzero(val)[0])
        for e in range(a.epochs):
            perm = np.random.default_rng(e).permutation(tr)
            for k in range(0, len(perm), 1024):
                idx = torch.tensor(perm[k:k + 1024])
                loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            if e % 10 == 9 or e == a.epochs - 1:
                with torch.no_grad():
                    vl = ((net(Xt[va]) - Yt[va]) ** 2).mean().item()
                print(f"epoch {e + 1} train {loss.item():.4f} val {vl:.4f}", flush=True)
        with torch.no_grad():
            P = net(Xt[va]).numpy() * ys + ym
        err = np.abs(P - Y[val])
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        W = {f"W{i}": l.weight.detach().numpy().T.astype(np.float64) for i, l in enumerate(lin)}
        W.update({f"b{i}": l.bias.detach().numpy().astype(np.float64) for i, l in enumerate(lin)})
        np.savez(D / "plan_student.npz", n=len(lin), xm=xm, xs=xs, ym=ym, ys=ys, **W)
        rep = dict(train_rows=int((~val).sum()), val_rows=int(val.sum()),
                   val_mae_tc_ms=round(float(err[:, 0].mean() * 1000), 1),
                   val_mae_pc_mm=round(float(np.linalg.norm(P[:, 1:4] - Y[val][:, 1:4], axis=1).mean() * 1000), 1),
                   val_mae_vc_ms=round(float(np.linalg.norm(P[:, 4:7] - Y[val][:, 4:7], axis=1).mean()), 3))
        for lo, hi in ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 9)):     # by time to the teacher's catch
            sel = (Y[val][:, 0] >= lo) & (Y[val][:, 0] < hi)
            if sel.any():
                rep[f"pc_mm_tc_{lo}-{hi}s"] = round(float(np.linalg.norm(P[sel, 1:4] - Y[val][sel, 1:4], axis=1).mean() * 1000), 1)
                rep[f"tc_ms_tc_{lo}-{hi}s"] = round(float(np.abs(P[sel, 0] - Y[val][sel, 0]).mean() * 1000), 1)
        json.dump(rep, open(D / "train.json", "w"), indent=1)
        print("TRAIN", json.dumps(rep), flush=True)
    elif a.cmd == "eval":
        lats = [float(x) for x in a.lats.split(",")]
        whos = a.who.split(",")
        net = str(D / "plan_student.npz")
        jobs = [(w, l, s, net, 240.0) for w in whos for l in lats for s in range(a.n)]
        with Pool(a.procs, maxtasksperchild=100) as P:
            R = P.map(eval_one, jobs, chunksize=5)
        out = {}
        for w in whos:
            for l in lats:
                rs = [r for r in R if r["who"] == w and r["lat"] == l]
                out[f"{w}@{int(l * 1000)}ms"] = dict(successes=sum(r["success"] for r in rs), n=len(rs),
                                                    over_ceiling=round(1 - float(np.mean([r["within"] for r in rs])), 3),
                                                    missed=int(sum(r["ticks"]["missed"] for r in rs)),
                                                    tick_p99_us=round(float(np.median([r["ticks"]["p99_us"] for r in rs])), 1))
        json.dump(out, open(D / f"eval_{'_'.join(whos)}.json", "w"), indent=1)
        print("EVAL", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
