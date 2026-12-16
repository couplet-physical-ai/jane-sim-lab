"""CPU MuJoCo backend: N envs, one MjModel copy per env (per-env domain randomization), stepped in parallel threads by
mujoco.rollout (open-loop control per physics sub-step), full physics state kept as an [N, nstate] array.
The MJX backend (`mjx_backend.py`) exposes the same four calls on the GPU."""
import copy
import numpy as np
import mujoco
from mujoco import rollout
from ..scene import STAGE_HOME, CONTACTS, solref_direct


class CpuBackend:
    def __init__(self, xml: str, n: int, nthread: int = 4, rung: str = "r1", restitution: float = 0.5):
        self.m0 = mujoco.MjModel.from_xml_string(xml)
        self.n = n
        self.models = [copy.copy(self.m0) for _ in range(n)]
        self.datas = [mujoco.MjData(self.m0) for _ in range(nthread)]
        self.ro = rollout.Rollout(nthread=nthread)
        self.sp = mujoco.mjtState.mjSTATE_FULLPHYSICS
        d = mujoco.MjData(self.m0)
        mujoco.mj_forward(self.m0, d)
        s = np.zeros(mujoco.mj_stateSize(self.m0, self.sp))
        mujoco.mj_getState(self.m0, d, s, self.sp)
        self.state = np.tile(s, (n, 1))
        self.nq, self.nv, self.nu = self.m0.nq, self.m0.nv, self.m0.nu
        self.home = np.array(STAGE_HOME[rung])
        self.ball_b = self.m0.body("ball").id
        self.pair_t = self.m0.pair("ball_table").id
        self.t_c = CONTACTS[rung]["table"][0]
        self.e0 = restitution
        self.nom = {"mass": self.m0.body_mass[self.ball_b], "inertia": self.m0.body_inertia[self.ball_b].copy(),
                    "fric": self.m0.pair_friction[self.pair_t].copy(),
                    "gain": self.m0.actuator_gainprm[:, 0].copy(), "bias": self.m0.actuator_biasprm[:, :3].copy()}

    # ---- domain randomization: write per-env model fields (the MJX backend batches the same fields)
    def apply_dr(self, idx, R):
        for i in idx:
            m = self.models[i]
            m.body_mass[self.ball_b] = self.nom["mass"] * R["mass"][i]
            m.body_inertia[self.ball_b] = self.nom["inertia"] * R["mass"][i]
            m.pair_friction[self.pair_t, 0:2] = self.nom["fric"][0:2] * R["friction"][i]
            m.pair_friction[self.pair_t, 3:5] = self.nom["fric"][3:5] * R["rolling"][i]
            m.pair_solref[self.pair_t] = solref_direct(self.t_c, self.e0 + R["restitution_d"][i])
            m.actuator_gainprm[:, 0] = self.nom["gain"] * R["kp"][i]
            m.actuator_biasprm[:, 1] = self.nom["bias"][:, 1] * R["kp"][i]
            m.actuator_biasprm[:, 2] = self.nom["bias"][:, 2] * R["kv"][i]

    def reset_robot(self, mask):
        q0, v0 = 1, 1 + self.nq
        self.state[mask, q0 + 7:q0 + self.nq] = 0.0
        self.state[mask, v0 + 6:v0 + self.nv] = 0.0

    def set_ball(self, mask, qpos7, qvel6):
        q0, v0 = 1, 1 + self.nq
        self.state[mask, q0:q0 + 7] = qpos7[mask]
        self.state[mask, v0:v0 + 6] = qvel6[mask]

    def step(self, ctrl):
        """ctrl [N, S, nu] stage targets per physics sub-step -> trajectories [N, S, 3] at physics rate."""
        st, _ = self.ro.rollout(self.models, self.datas, self.state, ctrl)
        self.state = st[:, -1].copy()
        q = st[:, :, 1:1 + self.nq]
        v = st[:, :, 1 + self.nq:1 + self.nq + self.nv]
        ns = self.nu
        tp = np.zeros(q.shape[:2] + (3,))
        tv = np.zeros(q.shape[:2] + (3,))
        tp[..., :ns] = q[..., 7:7 + ns]
        tv[..., :ns] = v[..., 6:6 + ns]
        tp = tp + self.home
        return {"bpos": q[..., :3], "bvel": v[..., :3], "tpos": tp, "tvel": tv}
