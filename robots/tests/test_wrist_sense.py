"""Wrist F/T read-out (lab_autonomy/wrist_sense.py, world-l12-ftfix): Newton on the hand subtree and the gripper motor
effort. Pure tests (no Isaac): the Newton-Euler wrench on synthetic bodies (rest, a held mass carried by friction, a
squeeze that cancels, a spinning body, a surface push with its moment), the contact-report sums (sign by actor side,
friction anchors, internal pairs cancel) and the motor law. The Isaac numbers (phantom gone, positive control, cost,
bit-identical physics) are measured on the box (jane-hegemon l12-world/ftfix.md). unittest style.

    PYTHONPATH=robots python -m pytest robots/tests/test_wrist_sense.py -q
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROBOTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROBOTS))

from lab_autonomy import wrist_sense as WS  # noqa: E402

G = np.array([0.0, 0.0, -9.81])


class _V:
    def __init__(self, x):
        self.x = list(x)

    def __getitem__(self, i):
        return self.x[i]


class _Pt:
    def __init__(self, J, x):
        self.impulse, self.position = _V(J), _V(x)


class _Hdr:
    def __init__(self, a0, a1, off, n, foff=0, fn=0):
        self.actor0, self.actor1 = a0, a1
        self.contact_data_offset, self.num_contact_data = off, n
        self.friction_anchors_offset, self.num_friction_anchors_data = foff, fn


def _one(m=0.92, com=(0.0, 0.0, 0.03), I=None, acc=None, w=None):
    I = np.diag([1e-3, 2e-3, 1.5e-3]) if I is None else np.asarray(I, float)
    return ([m], [com], [I], [np.zeros(6) if acc is None else acc], [np.zeros(3) if w is None else w])


class Newton(unittest.TestCase):
    def test_rest_reads_weight(self):
        m, c, I, a, w = _one()
        F, M = WS.subtree_wrench(m, c, I, a, w, G, np.zeros(3), np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(-F, 0.92 * G, atol=1e-12)            # load = the gripper's weight, down
        np.testing.assert_allclose(-M, np.cross([0, 0, 0.03], 0.92 * G), atol=1e-12)   # COM on the axis: 0

    def test_offset_com_moment(self):
        m, c, I, a, w = _one(com=(0.05, 0.0, 0.0))
        F, M = WS.subtree_wrench(m, c, I, a, w, G, np.zeros(3), np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(-M, np.cross([0.05, 0, 0], 0.92 * G), atol=1e-12)

    def test_held_mass_through_friction(self):
        # a 0.5 kg part hangs in the pads: the pads' friction carries its weight; on the subtree that is -m_part g
        m, c, I, a, w = _one()
        x1, x2 = np.array([0.0, 0.02, 0.1]), np.array([0.0, -0.02, 0.1])
        squeeze = 40.0
        f1 = np.array([0.0, -squeeze, 0.0]) + 0.5 * G / 2   # normal pushes finger 1 out, friction pulls down
        f2 = np.array([0.0, squeeze, 0.0]) + 0.5 * G / 2
        fc = f1 + f2
        t0 = np.cross(x1, f1) + np.cross(x2, f2)
        F, M = WS.subtree_wrench(m, c, I, a, w, G, np.zeros(3), fc, t0)
        np.testing.assert_allclose(-F, (0.92 + 0.5) * G, atol=1e-12)
        np.testing.assert_allclose(-M, np.cross([0, 0, 0.03], 0.92 * G) + np.cross([0, 0, 0.1], 0.5 * G), atol=1e-12)

    def test_squeeze_cancels(self):
        m, c, I, a, w = _one()
        x1, x2 = np.array([0.01, 0.02, 0.1]), np.array([0.01, -0.02, 0.1])
        f1, f2 = np.array([0.0, -44.0, 0.0]), np.array([0.0, 44.0, 0.0])
        F, M = WS.subtree_wrench(m, c, I, a, w, G, np.zeros(3), f1 + f2, np.cross(x1, f1) + np.cross(x2, f2))
        np.testing.assert_allclose(-F, 0.92 * G, atol=1e-12)
        np.testing.assert_allclose(-M, np.cross([0, 0, 0.03], 0.92 * G), atol=1e-12)

    def test_surface_push_and_moment(self):
        m, c, I, a, w = _one()
        x = np.array([0.02, 0.0, 0.18])
        f = np.array([0.0, 0.0, 15.0])     # the bench pushes the tip up
        p = np.array([0.3, -0.1, 0.9])     # the sensor point anywhere: moments follow it
        F, M = WS.subtree_wrench(m, np.asarray(c) + p, I, a, w, G, p, f, np.cross(x + p, f))
        np.testing.assert_allclose(-F, 0.92 * G + f, atol=1e-12)
        np.testing.assert_allclose(-M, np.cross([0, 0, 0.03], 0.92 * G) + np.cross(x, f), atol=1e-10)

    def test_spinning_body(self):
        # a body spinning about z at 5 rad/s with its COM 0.04 m off the axis: centripetal m w^2 r inward, no gravity
        r = np.array([0.04, 0.0, 0.0])
        wv = np.array([0.0, 0.0, 5.0])
        acc = np.concatenate([-25.0 * r, np.zeros(3)])
        I = np.diag([1e-3, 2e-3, 3e-3])
        F, M = WS.subtree_wrench([0.9], [r], [I], [acc], [wv], np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(F, 0.9 * acc[:3], atol=1e-12)
        np.testing.assert_allclose(M, np.cross(r, 0.9 * acc[:3]) + np.cross(wv, I @ wv), atol=1e-12)

    def test_two_bodies_sum(self):
        m = [0.85, 0.036, 0.036]
        com = [[0.0, 0.0, 0.03], [0.0, 0.02, 0.09], [0.0, -0.02, 0.09]]
        I = [np.eye(3) * 1e-3] * 3
        acc = [np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])] * 3
        w = [np.zeros(3)] * 3
        F, _ = WS.subtree_wrench(m, com, I, acc, w, G, np.zeros(3), np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(F, sum(m) * (np.array([0, 0, 1.0]) - G), atol=1e-12)


class Contacts(unittest.TestCase):
    def test_signs_anchors_internal(self):
        hand, fl, fr, part, other = 11, 12, 13, 99, 98
        owner = {hand: hand, fl: fl, fr: fr}
        h = 1.0 / 480
        pts = [_Pt([0.0, 0.1 * h, 0.0], [0.0, 0.02, 0.1]),          # part (actor0) vs finger fl (actor1)
               _Pt([0.0, 0.0, 2.0 * h], [0.0, 0.0, 0.0]),           # finger fr (actor0) vs the bench (other)
               _Pt([1.0 * h, 0.0, 0.0], [0.0, 0.0, 0.05])]          # fl vs fr: internal
        anc = [_Pt([0.0, 0.0, -0.05 * h], [0.0, 0.02, 0.1])]          # the part's friction anchor on fl
        hdr = [_Hdr(part, fl, 0, 1, 0, 1), _Hdr(fr, other, 1, 1), _Hdr(fl, fr, 2, 1)]
        s = WS.contact_sums(hdr, pts, anc, owner, h)
        # on fl: -(J_n + J_f)/h (fl is actor1) and +1 N x (internal, actor0); on fr: +2 N z and -1 N x
        np.testing.assert_allclose(s[fl][0], [1.0, -0.1, 0.05], atol=1e-9)
        np.testing.assert_allclose(s[fr][0], [-1.0, 0.0, 2.0], atol=1e-9)
        tot = s[fl][0] + s[fr][0]
        np.testing.assert_allclose(tot, [0.0, -0.1, 2.05], atol=1e-9)     # the internal pair cancels in the sum
        np.testing.assert_allclose(s[fl][1] + s[fr][1], np.cross([0, 0.02, 0.1], [0, -0.1, 0.05]), atol=1e-9)
        self.assertNotIn(hand, s)

    def test_anchors_missing_counted(self):
        # omni.physx leaves the anchors vector empty unless the step's first report read is the full one: the header
        # still claims anchors -> counted as a miss, the normal force still summed
        s = WS.contact_sums([_Hdr(1, 2, 0, 1, 0, 2)], [_Pt([0.0, 0.0, 1.0], [0, 0, 0])], [], {2: 2}, 0.5)
        self.assertEqual(s["_miss"], 1)
        np.testing.assert_allclose(s[2][0], [0.0, 0.0, -2.0])

    def test_no_anchors(self):
        s = WS.contact_sums([_Hdr(1, 2, 0, 1)], [_Pt([0.0, 0.0, 1.0], [0, 0, 0])], None, {2: 2}, 0.5)
        np.testing.assert_allclose(s[2][0], [0.0, 0.0, -2.0])


class Motor(unittest.TestCase):
    def test_law(self):
        # the a90f3 hold: tau_ff -85.739 N, kp 326.721 N/m, target 0.027 m at q 0.03276 m: the motor carries both fingers
        f = WS.motor_force(-85.73927, 326.721, 130.6884, 0.027, 0.0, 0.03276, -3e-5)
        self.assertAlmostEqual(f, -85.73927 + 326.721 * (0.027 - 0.03276) + 130.6884 * 3e-5, places=9)
        self.assertAlmostEqual(f, -87.617, places=2)

    def test_cap_only_with_envelope(self):
        self.assertAlmostEqual(WS.motor_force(-700.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cap=571.6), -571.6)
        self.assertAlmostEqual(WS.motor_force(-700.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cap=None), -700.0)
        self.assertAlmostEqual(WS.motor_force(-700.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cap=1e9), -700.0)

    def test_modes(self):
        import os
        old = os.environ.pop(WS.MODE_ENV, None), os.environ.pop(WS.GRIP_ENV, None)
        try:
            self.assertEqual(WS.ft_mode(), "newton")
            self.assertEqual(WS.grip_mode(), "motor")
            os.environ[WS.MODE_ENV], os.environ[WS.GRIP_ENV] = "joint", "joint"
            self.assertEqual(WS.ft_mode(), "joint")
            self.assertEqual(WS.grip_mode(), "joint")
            os.environ[WS.MODE_ENV], os.environ[WS.GRIP_ENV] = "shadow", "shadow"
            self.assertEqual(WS.ft_mode(), "shadow")
            self.assertEqual(WS.grip_mode(), "shadow")
            os.environ[WS.MODE_ENV], os.environ[WS.GRIP_ENV] = "bogus", ""
            self.assertEqual(WS.ft_mode(), "newton")
            self.assertEqual(WS.grip_mode(), "motor")
        finally:
            for k, v in zip((WS.MODE_ENV, WS.GRIP_ENV), old):
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()


class ArmTauTest(unittest.TestCase):
    def test_mode_switch(self):
        old = os.environ.get(WS.ARM_ENV)
        try:
            os.environ.pop(WS.ARM_ENV, None)
            self.assertEqual(WS.arm_mode(), "motor")
            for v, want in (("joint", "joint"), ("SHADOW", "shadow"), ("x", "motor")):
                os.environ[WS.ARM_ENV] = v
                self.assertEqual(WS.arm_mode(), want)
        finally:
            if old is None:
                os.environ.pop(WS.ARM_ENV, None)
            else:
                os.environ[WS.ARM_ENV] = old

    def test_fields_absent_until_computed(self):
        class B:
            pass
        self.assertEqual(WS.arm_tau_fields(B(), "left"), {})
        b = B()
        b._arm_tau = type("A", (), {"last": {"left": {"t": 1.0, "motor": [1.0, 2.0], "joint": [1.5, 2.5]}}})()
        f = WS.arm_tau_fields(b, "left")
        self.assertEqual(f["arm_tau_motor"], [1.0, 2.0])
        self.assertEqual(f["arm_tau_joint"], [1.5, 2.5])
        self.assertEqual(WS.arm_tau_fields(b, "right"), {})

    def test_motor_law_with_ceiling(self):
        # gravity feed-forward 3 N m + kp 100 * 0.02 rad + kd 2 * (0 - 0.5) = 4 N m; a 3.5 N m envelope ceiling binds
        self.assertAlmostEqual(WS.motor_force(3.0, 100.0, 2.0, 0.52, 0.0, 0.50, 0.5), 4.0)
        self.assertAlmostEqual(WS.motor_force(3.0, 100.0, 2.0, 0.52, 0.0, 0.50, 0.5, 3.5), 3.5)
        self.assertAlmostEqual(WS.motor_force(3.0, 100.0, 2.0, 0.52, 0.0, 0.50, 0.5, 1e9), 4.0)   # the server's 1e9: no ceiling
