"""MJX (JAX) drop-in for mujoco.rollout in the arm envs (armenv.ArmR1Env / armr2env.ArmR2Env): the cross-engine score of
an arm policy. `DYN_ARM_ENGINE=mjx` swaps it in. Same MJCF, same pairs, same task code; the one named difference: the
integrator is Euler (MJX's fluid model runs with Euler only; CPU MuJoCo trains with the demo's implicitfast).

rollout(models, datas, state[N, nstate], ctrl[N, S, nu]) -> (states[N, S, nstate], sensordata[N, S, nsensordata]) as
mujoco.rollout returns them. Only time / qpos / qvel of the full-physics state are carried (the arm model has no
activations or mocap); MJX's sensors (framepos, framelinvel, actuatorfrc) fill the sensor array.
"""
import numpy as np
import mujoco


class MjxArmRollout:
    def __init__(self, m: mujoco.MjModel, n: int):
        import jax
        import jax.numpy as jp
        from mujoco import mjx
        m = m.__copy__() if hasattr(m, "__copy__") else m
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        self.m = m
        self.mx = mjx.put_model(m)
        self.nq, self.nv, self.nu, self.ns = m.nq, m.nv, m.nu, m.nsensordata
        d0 = mjx.make_data(self.mx)
        mx = self.mx

        def one(qpos, qvel, t, ctrl_seq):
            d = d0.replace(qpos=qpos, qvel=qvel, time=t)

            def body(d, c):
                d = mjx.step(mx, d.replace(ctrl=c))
                return d, (d.time, d.qpos, d.qvel, d.sensordata)
            _, out = jax.lax.scan(body, d, ctrl_seq)
            return out
        self._f = jax.jit(jax.vmap(one))
        self.jp = jp

    def rollout(self, models, datas, state, ctrl):
        nq, nv = self.nq, self.nv
        jp = self.jp
        t, q, v, s = self._f(jp.asarray(state[:, 1:1 + nq]), jp.asarray(state[:, 1 + nq:1 + nq + nv]),
                             jp.asarray(state[:, 0]), jp.asarray(ctrl))
        t, q, v, s = (np.asarray(a) for a in (t, q, v, s))
        N, S = ctrl.shape[:2]
        st = np.repeat(state[:, None, :], S, axis=1).copy()
        st[:, :, 0] = t
        st[:, :, 1:1 + nq] = q
        st[:, :, 1 + nq:1 + nq + nv] = v
        return st, s
