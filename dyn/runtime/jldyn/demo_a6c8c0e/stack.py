"""The controller's side: a camera-like noisy, delayed ball sensor; a least-squares ballistic estimator; IK; a quintic
re-planner; and inverse-dynamics feed-forward through the lab's own position actuators. The controller never reads the
true ball state: only `Sensor.read(t)` (samples it would have received by time t).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

G = np.array([0.0, 0.0, -9.81])


@dataclass
class SensorSpec:
    rate_hz: float = 120.0     # camera frame rate
    delay_s: float = 0.015     # capture -> estimate latency
    sigma_m: float = 0.0025    # per-axis Gaussian position noise (1 sigma)
    dropout: float = 0.01      # share of frames with no detection


class Sensor:
    """Samples the TRUE ball position at the camera rate (the sim side calls `capture`), adds noise, and releases each
    sample `delay_s` later. The controller only sees `read(t)`."""

    def __init__(self, spec: SensorSpec, rng: np.random.Generator):
        self.spec, self.rng = spec, rng
        self.next_capture = 0.0
        self.queue: list[tuple[float, np.ndarray]] = []   # (capture time, noisy position)

    def capture(self, t: float, true_pos: np.ndarray):
        if t + 1e-9 >= self.next_capture:
            noise = self.rng.normal(0, self.spec.sigma_m, 3)
            if self.rng.random() >= self.spec.dropout:
                self.queue.append((t, true_pos + noise))
            self.next_capture += 1.0 / self.spec.rate_hz

    def read(self, t: float):
        return [(tc, p) for tc, p in self.queue if tc + self.spec.delay_s <= t + 1e-9]


class BallisticFit:
    """Weighted least squares of p(tau) = p0 + v0 tau + a tau^2 / 2 over the recent window, with a Gaussian prior
    a ~ N(g, sigma_a^2) (gravity known; drag and spin lift are absorbed as a fitted constant extra acceleration)."""

    def __init__(self, sigma_m=0.0025, sigma_a=0.6, window_s=0.5, a_prior=G):
        self.sigma_m, self.sigma_a, self.window_s, self.a_prior = sigma_m, sigma_a, window_s, a_prior

    def fit(self, samples, min_n=6):
        if len(samples) < min_n:
            return None
        t_last = samples[-1][0]
        s = [(t, p) for t, p in samples if t >= t_last - self.window_s]
        if len(s) < min_n:
            s = samples[-min_n:]
        tr = s[-1][0]
        tau = np.array([t - tr for t, _ in s])
        P = np.array([p for _, p in s])
        # per axis: unknowns (p0, v0, a)
        A = np.stack([np.ones_like(tau), tau, 0.5 * tau ** 2], 1) / self.sigma_m
        Ap = np.vstack([A, [0, 0, 1.0 / self.sigma_a]])
        out = np.zeros((3, 3))
        for k in range(3):
            b = np.concatenate([P[:, k] / self.sigma_m, [self.a_prior[k] / self.sigma_a]])
            out[:, k] = np.linalg.lstsq(Ap, b, rcond=None)[0]
        return tr, out[0], out[1], out[2]   # reference time, p, v, a at tr

    @staticmethod
    def predict(est, t):
        tr, p, v, a = est
        tau = np.asarray(t) - tr
        tau = tau[..., None] if np.ndim(tau) else tau
        return p + v * tau + 0.5 * a * tau ** 2, v + a * tau


def quintic(q0, v0, a0, q1, v1, a1, T):
    """Coefficients of a per-joint quintic from (q0,v0,a0) to (q1,v1,a1) over T."""
    T = max(T, 1e-3)
    c0, c1, c2 = q0, v0, a0 / 2
    M = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]])
    rhs = np.stack([q1 - (c0 + c1 * T + c2 * T ** 2), v1 - (c1 + 2 * c2 * T), a1 - 2 * c2])
    c345 = np.linalg.solve(M, rhs)
    return np.vstack([c0, c1, c2, c345])


def quintic_eval(C, s):
    s = np.clip(s, 0, None)
    q = C[0] + C[1] * s + C[2] * s ** 2 + C[3] * s ** 3 + C[4] * s ** 4 + C[5] * s ** 5
    v = C[1] + 2 * C[2] * s + 3 * C[3] * s ** 2 + 4 * C[4] * s ** 3 + 5 * C[5] * s ** 4
    a = 2 * C[2] + 6 * C[3] * s + 12 * C[4] * s ** 2 + 20 * C[5] * s ** 3
    return q, v, a


class Planner:
    """Joint-space quintic re-planner: each new goal (q, qd, arrival time) restarts a quintic from the CURRENT desired
    state so commands stay smooth. Holds the goal after arrival."""

    def __init__(self, q0):
        self.C, self.t0, self.T = quintic(q0, 0 * q0, 0 * q0, q0, 0 * q0, 0 * q0, 1.0), 0.0, 1.0

    def desired(self, t):
        if t - self.t0 >= self.T:
            q, v, a = quintic_eval(self.C, self.T)
            # hold the end state (velocity continues only if the goal asked for it: extrapolate position)
            dt = t - self.t0 - self.T
            return q + v * dt, v, 0 * a
        return quintic_eval(self.C, t - self.t0)

    def goto(self, t, q1, t_arrive, v1=None):
        q, v, a = self.desired(t)
        v1 = np.zeros_like(q1) if v1 is None else v1
        self.C, self.t0, self.T = quintic(q, v, a, q1, v1, 0 * q1, t_arrive - t), t, max(t_arrive - t, 1e-3)


class Arm:
    """IK + feed-forward for the first 6 dofs of the lab arm, on a private MjData (never the world's)."""

    def __init__(self, m, site: str, kp, kv):
        self.m, self.d = m, mujoco.MjData(m)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        self.kp, self.kv = np.asarray(kp), np.asarray(kv)
        self.damp = m.dof_damping[:6].copy()

    def fk(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    q_nom = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])

    def ik(self, q, pos, axis, iters=30, w_axis=0.3, lam=0.02, axis_col=2, k_null=0.1):
        """Damped least squares: site at `pos`, site's local axis `axis_col` along unit `axis` (5 constraints)."""
        q = q.copy()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            z = R[:, axis_col]
            er = np.cross(z, axis)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, :6], w_axis * jr[:, :6]])
            e = np.concatenate([ep, w_axis * er])
            Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
            dq = Jp @ e + (np.eye(6) - Jp @ J) @ (k_null * (self.q_nom - q))
            q += dq
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
        p, R = self.fk(q)
        return q, np.linalg.norm(pos - p), float(np.arccos(np.clip(R[:, axis_col] @ axis, -1, 1)))

    def ctrl(self, q_des, qd_des, qdd_des, q_now, qd_now):
        """Position-actuator command that yields kp(q_des-q) + kv(qd_des-qd) + tau_ff with the lab's actuator
        (force = kp(ctrl - q) - kv qd): ctrl = q_des + (kv qd_des + tau_ff) / kp."""
        self.d.qpos[:6], self.d.qvel[:6] = q_now, qd_now
        mujoco.mj_forward(self.m, self.d)
        M = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_fullM(self.m, M, self.d.qM)
        tau = M[:6, :6] @ qdd_des + self.d.qfrc_bias[:6] - self.d.qfrc_gravcomp[:6] + self.damp * qd_des
        return q_des + (self.kv * qd_des + tau) / self.kp
