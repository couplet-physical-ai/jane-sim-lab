"""The demo's cup-catch controller (dyn/demo/catch.py at a6c8c0e, `run(..., policy=True)`), ported to the reflex ABI
unchanged: same estimator (two-pass ballistic fit with a nominal-drag prior), same catch-point choice, quintic
re-planner, cushion and upright phases, same inverse-dynamics feed-forward. It owns all its state across ticks and
reads only the observation (tracker samples as they arrive, joint state, time). It returns (q, dq, tau_ff); the
host's servo law turns that into the same actuator command the demo wrote.

The robot model the reflex knows (its own kinematics and inertia, the cup tool, the known ball's size and mass) is
loaded from the task card's scene in init: the same model the world uses, never the world's state.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

_DEMO = Path(__file__).resolve().parent.parent / "jldyn" / "demo_a6c8c0e"
if str(_DEMO) not in sys.path:
    sys.path.insert(0, str(_DEMO))
import catch as C            # noqa: E402
import scene                 # noqa: E402
from stack import G, Arm, BallisticFit, Planner   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jldyn.abi import (C_DQ, C_Q, C_TAU, NJ, O_DQ, O_Q, O_T, ST_NEW, Reflex, samples)  # noqa: E402


class CupCatchReflex(Reflex):
    name = "py:cupcatch@a6c8c0e"

    def __init__(self, config: dict):
        super().__init__(config)
        dt = float(config.get("model_dt", 0.00025))
        self.m = scene.load("catch", dt)
        m = self.m
        self.kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
        self.kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
        self.arm = Arm(m, "cup_center", self.kp, self.kv)
        self.sigma_m = float(config.get("tracker_sigma_m", 0.0025))
        self.replan_dt = float(config.get("replan_dt", 1 / 120))
        q, _, _ = self.arm.ik(C.READY_Q, np.array([0.36, 0.0, 1.12]), C._unit([1.0, 0, 1.2]), iters=200)
        self.q_ready = q
        self._M = np.zeros((m.nv, m.nv))

    def reset(self, episode_seed: int) -> None:
        self.buf = []
        self.fit = BallisticFit(sigma_m=self.sigma_m)
        self.plan = Planner(self.q_ready.copy())
        self.state = "track"
        self.catch_t, self.catch_v, self.q_goal = None, None, self.q_ready.copy()
        self.last_plan = -1.0
        self.t_cush = self.T_c = None

    def _tau(self, qdd_des, qd_des, q_now, qd_now):
        """Inverse-dynamics feed-forward (stack.Arm.ctrl's tau, split from its actuator conversion)."""
        a = self.arm
        a.d.qpos[:6], a.d.qvel[:6] = q_now, qd_now
        mujoco.mj_forward(a.m, a.d)
        mujoco.mj_fullM(a.m, self._M, a.d.qM)
        return self._M[:6, :6] @ qdd_des + a.d.qfrc_bias[:6] - a.d.qfrc_gravcomp[:6] + a.damp * qd_des

    def tick(self, obs, cmd) -> int:
        t = float(obs[O_T])
        for s in samples(obs):
            self.buf.append((float(s[0]), s[2:5].copy()))
        arm, plan = self.arm, self.plan
        smp = C._moving(self.buf)
        if self.state == "track" and len(smp) >= 8 and t - self.last_plan >= self.replan_dt - 1e-9:
            fit = self.fit
            est = fit.fit(smp)
            if est is not None:
                fit.a_prior = G - C.K_DRAG * np.linalg.norm(est[2]) * est[2]
                est = fit.fit(smp)
                fit.a_prior = G
            self.last_plan = t
            locked = self.catch_t is not None and self.catch_t - t < 0.25
            choice = C._choose_catch(arm, est, t, plan.desired(t)[0], fixed_t=self.catch_t if locked else None)
            if choice is not None:
                tc, pc, vc, qc = choice
                self.catch_t, self.catch_v, self.q_goal = tc, vc, qc
                Jp = np.zeros((3, self.m.nv))
                arm.fk(qc)
                mujoco.mj_jacSite(self.m, arm.d, Jp, None, arm.site)
                v1 = np.linalg.pinv(Jp[:, :6]) @ (C.BETA * vc)
                plan.goto(t, qc, max(tc, t + 0.05), v1=v1)
        if self.state == "track" and self.catch_t is not None and t >= self.catch_t:
            self.state = "cushion"
            pc, _ = arm.fk(self.q_goal)
            u = self.catch_v / np.linalg.norm(self.catch_v)
            q_cush, _, _ = arm.ik(self.q_goal, pc + C.CUSH_D * u,
                                  C._unit(0.3 * C._unit(-self.catch_v) + 0.7 * np.array([0, 0, 1.0])), iters=60)
            self.T_c = max(0.18, 2 * C.CUSH_D / max(C.BETA * np.linalg.norm(self.catch_v), 1e-3))
            plan.goto(t, q_cush, t + self.T_c)
            self.t_cush = t
        if self.state == "cushion" and t >= self.t_cush + self.T_c:
            self.state = "upright"
            pc, _ = arm.fk(plan.desired(t)[0])
            q_up, _, _ = arm.ik(plan.desired(t)[0], pc + np.array([0, 0, 0.03]), np.array([0, 0, 1.0]), iters=80)
            plan.goto(t, q_up, t + 0.35)
        qd, vd, ad = plan.desired(t)
        tau = self._tau(ad, vd, obs[O_Q:O_Q + NJ].copy(), obs[O_DQ:O_DQ + NJ].copy())
        cmd[C_Q:C_Q + NJ] = qd
        cmd[C_DQ:C_DQ + NJ] = vd
        cmd[C_TAU:C_TAU + NJ] = tau
        return ST_NEW
