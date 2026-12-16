"""MJX backend (JAX): the same MJCF and the same four calls as the CPU backend, batched with jax.vmap over envs and
lax.scan over the physics sub-steps of one policy step. Per-env domain randomization = batched model fields (the same
fields the CPU backend writes per MjModel copy). On a GPU this is the trainer's physics; on the devbox CPU it runs only
for the equivalence check (bench_mjx.py).

Next step (not built here): run task.py's functions under the same jit (they are written against `xp`), so physics,
tracker, judge and reward stay on the device and only the policy's batch crosses to the learner.
"""
import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from ..scene import STAGE_HOME, CONTACTS, solref_direct

DR_FIELDS = ("body_mass", "body_inertia", "pair_friction", "pair_solref", "actuator_gainprm", "actuator_biasprm")


class MjxBackend:
    def __init__(self, xml: str, n: int, rung: str = "r1", restitution: float = 0.5, impl=None):
        self.m0 = mujoco.MjModel.from_xml_string(xml)
        self.n = n
        self.mx = mjx.put_model(self.m0, impl=impl) if impl else mjx.put_model(self.m0)
        d0 = mjx.make_data(self.mx)
        self.d = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape) if hasattr(x, "shape") else x, d0)
        self.fields = {k: np.repeat(np.asarray(getattr(self.m0, k))[None], n, 0) for k in DR_FIELDS}
        self.nq, self.nv, self.nu = self.m0.nq, self.m0.nv, self.m0.nu
        self.home = np.array(STAGE_HOME[rung])
        self.ball_b = self.m0.body("ball").id
        self.pair_t = self.m0.pair("ball_table").id
        self.t_c = CONTACTS[rung]["table"][0]
        self.e0 = restitution
        mx = self.mx

        def chunk(fields, d, ctrl):
            m = mx.replace(**fields)

            def body(d, c):
                d = d.replace(ctrl=c)
                d = mjx.step(m, d)
                return d, (d.qpos, d.qvel)
            d, (qs, vs) = jax.lax.scan(body, d, ctrl)
            return d, qs, vs
        self._chunk = jax.jit(jax.vmap(chunk))

    def apply_dr(self, idx, R):
        f, b, g = self.fields, self.ball_b, self.pair_t
        for i in idx:
            f["body_mass"][i, b] = self.m0.body_mass[b] * R["mass"][i]
            f["body_inertia"][i, b] = self.m0.body_inertia[b] * R["mass"][i]
            f["pair_friction"][i, g, 0:2] = self.m0.pair_friction[g, 0:2] * R["friction"][i]
            f["pair_friction"][i, g, 3:5] = self.m0.pair_friction[g, 3:5] * R["rolling"][i]
            f["pair_solref"][i, g] = solref_direct(self.t_c, self.e0 + R["restitution_d"][i])
            f["actuator_gainprm"][i, :, 0] = self.m0.actuator_gainprm[:, 0] * R["kp"][i]
            f["actuator_biasprm"][i, :, 1] = self.m0.actuator_biasprm[:, 1] * R["kp"][i]
            f["actuator_biasprm"][i, :, 2] = self.m0.actuator_biasprm[:, 2] * R["kv"][i]

    def _set(self, mask, qsl, qval, vsl, vval):
        m = jnp.asarray(mask)[:, None]
        qpos = self.d.qpos.at[:, qsl].set(jnp.where(m, jnp.asarray(qval), self.d.qpos[:, qsl]))
        qvel = self.d.qvel.at[:, vsl].set(jnp.where(m, jnp.asarray(vval), self.d.qvel[:, vsl]))
        self.d = self.d.replace(qpos=qpos, qvel=qvel)

    def reset_robot(self, mask):
        ns = self.nq - 7
        self._set(mask, slice(7, self.nq), np.zeros((self.n, ns)), slice(6, self.nv), np.zeros((self.n, ns)))

    def set_ball(self, mask, qpos7, qvel6):
        self._set(mask, slice(0, 7), qpos7, slice(0, 6), qvel6)

    def step(self, ctrl):
        fields = {k: jnp.asarray(v) for k, v in self.fields.items()}
        self.d, qs, vs = self._chunk(fields, self.d, jnp.asarray(ctrl))
        q, v = np.asarray(qs), np.asarray(vs)
        ns = self.nu
        tp = np.zeros(q.shape[:2] + (3,))
        tv = np.zeros(q.shape[:2] + (3,))
        tp[..., :ns] = q[..., 7:7 + ns]
        tv[..., :ns] = v[..., 6:6 + ns]
        return {"bpos": q[..., :3], "bvel": v[..., :3], "tpos": tp + self.home, "tvel": tv}
