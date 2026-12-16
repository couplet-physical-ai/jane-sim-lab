"""The live guard on the contact-derived read-outs (lab_autonomy/wrist_guard.py, jh-l12-wristguard): pure tests (no
Isaac). The estimator recovers a known hand wrench from synthetic arm dynamics (with armature and joint friction), the
validity rules, the pre-registered decision lines, the fire-window counts, a x N fault fires and falls back to the
estimate, and the instrument decisions. The Isaac numbers (rigs, bit-identical physics, forced faults) are measured on
the box (jane-hegemon l12-world/wristguard.md). unittest style.

    PYTHONPATH=robots python -m pytest robots/tests/test_wrist_guard.py -q
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROBOTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROBOTS))

from lab_autonomy import wrist_guard as WG  # noqa: E402

# a 6-joint arm (OpenYAM-like layout): joint origins and axes in the world
O = np.array([[0, 0, 0.05], [0, 0, 0.10], [0.25, 0, 0.10], [0.45, 0, 0.12], [0.50, 0, 0.12], [0.55, 0, 0.12]], float)
A = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
P = np.array([0.62, 0.01, 0.10])
# the right arm's Jacobian at the hand origin in the rig's home pose (jh-l12-wristguard i480a, cond 12.9)
JREAL = np.array([[-0.144, 0.0538, 0.1757, 0.1433, 0.0371, 0.0], [0.2985, 0.026, 0.0849, 0.0693, -0.0768, 0.0],
                  [0.0, -0.3114, 0.2425, -0.0072, 0.0003, 0.0], [0.0, -0.4352, 0.4352, 0.4352, -0.8994, -0.039],
                  [0.0, 0.9004, -0.9004, -0.9004, -0.4347, -0.0225], [1.0, 0.0, 0.0, 0.0, 0.0449, -0.999]])


class Jacobian(unittest.TestCase):
    def test_columns(self):
        J = WG.arm_jacobian(O, A, P)
        self.assertEqual(J.shape, (6, 6))
        np.testing.assert_allclose(J[:3, 0], np.cross(A[0], P - O[0]))
        np.testing.assert_allclose(J[3:, 5], A[5])

    def test_virtual_work(self):
        """J^T W = the joint torques a wrench W at p makes (each joint: a . (M_p + (p - o) x F))."""
        J = WG.arm_jacobian(O, A, P)
        F, M = np.array([1.0, -2.0, 3.0]), np.array([0.1, 0.2, -0.3])
        tau = J.T @ np.r_[F, M]
        want = [a @ (M + np.cross(P - o, F)) for o, a in zip(O, A)]
        np.testing.assert_allclose(tau, want, atol=1e-12)


class Estimate(unittest.TestCase):
    def setUp(self):
        self.J = JREAL
        self.W = np.array([0.5, -1.0, 4.9, 0.05, -0.12, 0.02])   # a held 0.5 kg mass, pushed a little

    def test_recovers_wrench(self):
        # J^T W = h - tau  =>  tau = h - J^T W
        h = np.array([0.3, -5.0, 2.0, 0.1, 0.2, 0.0])
        tau = h - self.J.T @ self.W
        F, M, cond, dF, dM = WG.contact_wrench_estimate(self.J, tau, h)
        np.testing.assert_allclose(np.r_[F, M], self.W, atol=1e-9)
        self.assertLess(cond, 50)
        self.assertEqual((dF, dM), (0.0, 0.0))

    def test_friction_term_and_band(self):
        fric = np.array([[0.3, 0.255, 0.3]] * 3 + [[0.06, 0.051, 0.03]] * 3)
        qd = np.array([0.5, -0.2, 0.0, 0.0, 0.3, 0.0])
        tf, u = WG.friction_torque(qd, fric)
        np.testing.assert_allclose(tf[:2], [-(0.255 + 0.15), 0.255 + 0.06])
        self.assertEqual(tf[2], 0.0)
        self.assertEqual(u[2], 0.3)              # sticking: anywhere in +-Fs
        self.assertEqual(u[0], WG.TOL["u_move"])
        h = np.zeros(6)
        tau = h - tf - self.J.T @ self.W         # the motor delivers what friction does not
        F, M, cond, dF, dM = WG.contact_wrench_estimate(self.J, tau, h, tf, u)
        np.testing.assert_allclose(np.r_[F, M], self.W, atol=1e-9)
        self.assertGreater(dF, 0.0)
        self.assertGreater(dM, 0.0)

    def test_singular_cond(self):
        J = WG.arm_jacobian(O, np.array([[0, 0, 1]] * 6, float), P)
        _, _, cond, _, _ = WG.contact_wrench_estimate(J, np.zeros(6), np.zeros(6))
        self.assertGreater(cond, WG.TOL["cond_max"])


class Validity(unittest.TestCase):
    caps = [28.0] * 3 + [7.0] * 3

    def test_quiet_and_moving(self):
        self.assertEqual(WG.validity(np.ones(6), self.caps, 13.0, np.zeros(6), np.zeros(2), np.zeros(6)), ("quiet", []))
        reg, _ = WG.validity(np.ones(6), self.caps, 13.0, np.zeros(6), np.zeros(2), np.r_[0.2, np.zeros(5)])
        self.assertEqual(reg, "moving")

    def test_unchecked_reasons(self):
        reg, why = WG.validity(np.r_[27.5, np.zeros(5)], self.caps, 13.0, np.zeros(6), np.zeros(2), np.zeros(6))
        self.assertIsNone(reg)
        self.assertEqual(why, ["ceiling"])
        reg, why = WG.validity(np.zeros(6), self.caps, 80.0, np.r_[50.0, np.zeros(5)], np.r_[25.0, 0.0], np.zeros(6))
        self.assertEqual(why, ["cond", "qdd_arm", "qdd_finger"])
        reg, why = WG.validity(np.r_[np.nan, np.zeros(5)], [None] * 6, 13.0, np.zeros(6), np.zeros(2), np.zeros(6))
        self.assertIn("input", why)


class Decide(unittest.TestCase):
    def test_lines(self):
        Fe, Me = np.array([0, 0, 5.0]), np.zeros(3)
        fire, dF, dM, limF, limM = WG.decide(Fe, Me, Fe, Me, "quiet", 3.8, 0.6)
        self.assertFalse(fire)
        self.assertAlmostEqual(limF, 2.0 + 0.5 * 5.0 + 3.8)
        self.assertAlmostEqual(limM, 0.30 + 0.6)

    def test_xn_fault_fires(self):
        """PhysX's x N report (delivered2 ROOT CAUSE 2): Newton's contact wrench = N x the true one."""
        Fe, Me = np.array([0.3, 0.0, 4.9]), np.array([0.02, -0.05, 0.0])
        for n in (4, 8, 13):
            fire, *_ = WG.decide(n * Fe, n * Me, Fe, Me, "quiet", 3.8, 0.6)
            self.assertTrue(fire, n)
        fire, *_ = WG.decide(1.3 * Fe, 1.3 * Me, Fe, Me, "quiet", 3.8, 0.6)
        self.assertFalse(fire)


class CountsTest(unittest.TestCase):
    def test_windows(self):
        c = WG.Counts()
        c.add(0.0, None, ["qdd_arm"])
        c.add(0.1, "quiet", [], False, 0.5, 0.01)
        for k in range(3):
            c.add(0.2 + k * 0.01, "quiet", [], True, 20.0 + k, 0.4, [0, 0, 19.6], [0, 0, 4.9])
        c.add(0.3, "quiet", [], False, 0.5, 0.01)
        c.add(0.4, "moving", [], True, 9.0, 0.1)
        d = c.as_dict()
        self.assertEqual((d["checked"], d["unchecked"], d["fired"], d["fire_windows"]), (6, 1, 4, 2))
        self.assertEqual(d["unchecked_reasons"], {"qdd_arm": 1})
        self.assertEqual(c.fires[0]["n"], 3)
        self.assertEqual(c.fires[0]["dF"], 22.0)
        self.assertEqual(c.fires[0]["newton_fc"], [0, 0, 19.6])

    def test_contact_phase(self):
        """Hegemon 18:50Z: the same counts over contact phases only (the hand subtree touching something)."""
        c = WG.Counts()
        c.add(0.0, None, ["cond"], contact=False)
        c.add(0.1, None, ["qdd_arm", "cond"], contact=True)
        c.add(0.2, "quiet", [], False, 0.5, 0.01, contact=True)
        c.add(0.3, "quiet", [], True, 9.0, 0.1, contact=True)
        c.add(0.4, "moving", [], False, 0.5, 0.01, contact=False)
        d = c.as_dict()
        self.assertEqual((d["checked"], d["unchecked"], d["fired"]), (3, 2, 1))
        self.assertEqual(d["contact"], {"checked": 2, "unchecked": 1, "fired": 1, "unchecked_reasons": {"qdd_arm": 1, "cond": 1}})


class Modes(unittest.TestCase):
    def test_env(self):
        old = {k: os.environ.pop(k, None) for k in (WG.GUARD_ENV, WG.XN_ENV)}
        try:
            self.assertEqual(WG.guard_mode(), "on")
            os.environ[WG.GUARD_ENV] = "shadow"
            self.assertEqual(WG.guard_mode(), "shadow")
            os.environ[WG.GUARD_ENV] = "off"
            self.assertEqual(WG.guard_mode(), "off")
            os.environ[WG.GUARD_ENV] = "bogus"
            self.assertEqual(WG.guard_mode(), "on")
            self.assertEqual(WG.test_xn(), 1.0)
            os.environ[WG.XN_ENV] = "4"
            self.assertEqual(WG.test_xn(), 4.0)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v


class FakeGuard(unittest.TestCase):
    """IsaacGuard.guard end to end on a fake backend: a x 4 Newton contact wrench falls back to the estimate."""

    def _guard(self, W_true, qd=None):
        J = JREAL
        h = np.array([0.3, -5.0, 2.0, 0.1, 0.2, 0.0])
        tau = h - J.T @ W_true
        g = WG.IsaacGuard.__new__(WG.IsaacGuard)
        g.side = "right"
        g.counts = WG.Counts()

        class AT:
            caps = {"right": [28.0] * 3 + [7.0] * 3}

        class Steps:
            def qdd(self, side, h):
                return np.zeros(8)

        class BE:
            dt = 1 / 240
            physics_dt = 1 / 480
            _wrist_steps = Steps()

        g.at, g.be = AT(), BE()
        qd_a = np.zeros(6) if qd is None else qd
        g.inputs = lambda qdd: (J, tau, h, qd_a, np.zeros(6), np.zeros(2), np.zeros(6), np.zeros(6))
        return g

    def test_fallback(self):
        W = np.array([0.0, 0.0, 4.9, 0.0, 0.0, 0.0])
        g = self._guard(W)
        R = np.eye(3)
        K = np.array([0.0, 0.0, 9.05])      # the subtree's own kinematic wrench (its weight, supported)
        KM = np.zeros(3)
        old = os.environ.pop(WG.GUARD_ENV, None)
        try:
            for n, want_fire in ((1.0, False), (4.0, True)):
                parts = {"fc": n * W[:3], "mc": n * W[3:], "KF": K, "KM": KM, "Rh": R, "p": P}
                f_n, t_n = -(R.T @ (K - n * W[:3])), -(R.T @ (KM - n * W[3:]))
                f, t = g.guard(f_n, t_n, parts, 1.0)
                if want_fire:
                    np.testing.assert_allclose(f, -(K - W[:3]), atol=1e-9)   # = the true reading
                else:
                    np.testing.assert_allclose(f, f_n)
            os.environ[WG.GUARD_ENV] = "shadow"
            parts = {"fc": 4 * W[:3], "mc": 4 * W[3:], "KF": K, "KM": KM, "Rh": R, "p": P}
            f_n = -(K - 4 * W[:3])
            f, _ = g.guard(f_n, np.zeros(3), parts, 2.0)
            np.testing.assert_allclose(f, f_n)        # shadow: counted, Newton answered
        finally:
            os.environ.pop(WG.GUARD_ENV, None)
            if old is not None:
                os.environ[WG.GUARD_ENV] = old
        d = g.counts.as_dict()
        self.assertEqual((d["checked"], d["fired"], d["fire_windows"]), (3, 2, 1))

    def test_arm_contact_unchecked(self):
        g = self._guard(np.zeros(6))
        g.be._wrist_arm_keys = {"right": [11, 12]}
        parts = {"fc": np.zeros(3), "mc": np.zeros(3), "KF": np.zeros(3), "KM": np.zeros(3), "Rh": np.eye(3), "p": P}
        g.guard(np.zeros(3), np.zeros(3), parts, 0.0, {12: [np.zeros(3), np.zeros(3), 1]})
        self.assertEqual(g.counts.as_dict()["unchecked_reasons"], {"arm_contact": 1})


class Instruments(unittest.TestCase):
    def test_pan(self):
        self.assertFalse(WG.pan_decide(4.905, 4.905)[0])
        self.assertFalse(WG.pan_decide(5.3, 4.905)[0])
        self.assertTrue(WG.pan_decide(2 * 4.905, 4.905)[0])

    def test_wipe(self):
        self.assertFalse(WG.wipe_decide(5.0, 5.4, "quiet", 1.0)[0])
        self.assertTrue(WG.wipe_decide(20.0, 5.0, "quiet", 3.8)[0])
        self.assertFalse(WG.wipe_decide(10.0, 5.0, "quiet", 3.8)[0])   # N = 2 at 5 N stays under the line


if __name__ == "__main__":
    unittest.main()
