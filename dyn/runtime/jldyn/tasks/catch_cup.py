"""R3-cup catch, the world side (launcher, ball, judge), ported unchanged from dyn/demo/catch.py at a6c8c0e (the
plates' batch, 43 of 100 on seeds 0-99). The controller is NOT here: it is a reflex (reflexes/cupcatch.py) that sees
only the runtime's observation (tracker samples, joint state, time).

The judge reads the world only: ball centre inside the cup volume with relative speed < 0.05 m/s for >= 1.0 s, and
the ball never touched the table or floor.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

_DEMO = Path(__file__).resolve().parent.parent / "demo_a6c8c0e"
if str(_DEMO) not in sys.path:
    sys.path.insert(0, str(_DEMO))
import catch as demo_catch   # noqa: E402  (frozen copy of the demo at a6c8c0e)
import scene                 # noqa: E402
from stack import Arm        # noqa: E402

from ..abi import CMD_LEN, C_Q, NJ  # noqa: E402


def ready_pose(m) -> np.ndarray:
    kp = np.array([m.actuator_gainprm[i, 0] for i in range(6)])
    kv = np.array([-m.actuator_biasprm[i, 2] for i in range(6)])
    arm = Arm(m, "cup_center", kp, kv)
    q, _, _ = arm.ik(demo_catch.READY_Q, np.array([0.36, 0.0, 1.12]), demo_catch._unit([1.0, 0, 1.2]), iters=200)
    return q


class CupCatchTask:
    name = "r3cup-catch"

    def __init__(self):
        self.m = None

    def reset(self, seed: int, dt: float):
        demo_catch.DT = dt               # the launcher's in-air calibration runs at the world's own step
        demo_catch._BALL_ONLY = None if getattr(self, "_dt", None) != dt else demo_catch._BALL_ONLY
        self._dt = dt
        m = scene.load("catch", dt)
        d = mujoco.MjData(m)
        self.m, self.d, self.dt = m, d, dt
        L = demo_catch.launch_params(seed)
        self.L, self.seed = L, seed
        self.q_ready = ready_pose(m)
        d.qpos[:6] = self.q_ready
        d.qpos[6:8] = 0.0
        d.ctrl[:6] = self.q_ready
        d.ctrl[6] = 0.0
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.bad = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("floor", "tabletop")}
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")
        self.qa, self.va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.cup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
        qa = self.qa
        d.qpos[qa:qa + 3] = L["p0"]
        d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "launcher")
        m.body_pos[lb] = L["p0"]
        m.body_quat[lb] = demo_catch._quat_z_to(demo_catch._unit(L["v0"]))
        m.body_pos[lb + 1] = L["p0"]
        mujoco.mj_forward(m, d)
        self.rel = d.qpos[qa:qa + 7].copy()
        self.released = False
        self.touched_bad = False
        self.inside = []
        self.tau_peak = np.zeros(6)
        self.t_end = L["release"] + L["T"] + 2.0
        self.n_steps = int(round(self.t_end / dt))
        self.judge_every = int(round(0.01 / dt))
        return m, d

    def start_command(self) -> np.ndarray:
        c = np.zeros(CMD_LEN)
        c[C_Q:C_Q + NJ] = self.q_ready
        return c

    def gripper_state(self):
        return float(self.d.qpos[6]), float(self.d.qvel[6])

    def fill_extra(self, obs):
        pass

    def ball_pos(self):
        return self.d.xpos[self.ball_body].copy()

    def pre_step(self, step, t):
        d, L, qa, va = self.d, self.L, self.qa, self.va
        if not self.released:
            if t >= L["release"]:
                self.released = True
                d.qvel[va:va + 3] = L["v0"]
                d.qvel[va + 3:va + 6] = L["spin"]
            else:
                d.qpos[qa:qa + 7] = self.rel
                d.qvel[va:va + 6] = 0

    def post_step(self, step, t):
        m, d = self.m, self.d
        self.tau_peak = np.maximum(self.tau_peak, np.abs(d.actuator_force[:6]))
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == self.ball_geom and c.geom2 in self.bad) or (c.geom2 == self.ball_geom and c.geom1 in self.bad):
                self.touched_bad = True
        if step % self.judge_every == 0:
            self.inside.append((t, demo_catch.judge_inside_cup(m, d, self.cup),
                                demo_catch._relspeed(m, d, self.ball_body, self.cup)))

    def result(self) -> dict:
        run_len, best = 0.0, 0.0
        for _, ok, vr in self.inside:
            run_len = run_len + 0.01 if (ok and vr < 0.05) else 0.0
            best = max(best, run_len)
        success = best >= 1.0 - 1e-6 and not self.touched_bad
        first_in = next((tt for tt, ok, _ in self.inside if ok), None)
        return dict(seed=self.seed, task=self.name, success=bool(success), touched_table_or_floor=self.touched_bad,
                    first_inside_t=first_in, held_s=round(best, 3), speed=round(float(np.linalg.norm(self.L["v0"])), 3),
                    spin_rad_s=round(float(np.linalg.norm(self.L["spin"])), 2), tau_peak=np.round(self.tau_peak, 2).tolist())
