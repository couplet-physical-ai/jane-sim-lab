"""lab_autonomy.force_moves (controls layer) and the wrist reading's convention, on a CPU stand-in (no server).

    PYTHONPATH=robots/vendor/openyam-bench:robots python -m pytest robots/tests/test_force_moves.py -q

The stand-in: a TCP held by a spring of stiffness K (N/m, the arm's joint PD seen at the TCP) toward its commanded
position, against a rigid bench top at z = 0 (outward normal +z), optionally with a round hole. The wrist reading is
built the way the server builds it: the load on the wrist (gripper weight + the bench's push) in the gripper frame,
with the gripper turned by R, plus Gaussian noise. Only the primitives' logic is tested here; the physics is checked
on the GPU smoke (robots/tools/force_smoke.py).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lab_autonomy import force_moves as FM

G = np.array([0.0, 0.0, -9.81])
M_GRIP = 0.922


class World:
    def __init__(self, K=1500.0, z0=0.03, hole=None, noise=0.05, R=None, wall=True, seed=0):
        self.K, self.hole, self.noise, self.wall = K, hole, noise, wall
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.p_cmd = np.array([0.1, 0.2, z0])
        self.T_cmd = np.eye(4)
        self.T_cmd[:3, 3] = self.p_cmd
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.F = np.zeros(3)
        self.p = self.p_cmd.copy()

    def surface_z(self, x, y):
        if not self.wall:
            return -1e9
        if self.hole is not None:
            hx, hy, r, d = self.hole
            if math.hypot(x - hx, y - hy) < r:
                return -d
        return 0.0

    def step(self):
        self.t += 8 / 240
        p = self.T_cmd[:3, 3].copy()
        zs = self.surface_z(p[0], p[1])
        if p[2] < zs:
            self.F = np.array([0.0, 0.0, self.K * (zs - p[2])])
            p[2] = zs
        else:
            self.F = np.zeros(3)
        self.p = p

    def reading(self):
        load = M_GRIP * G + self.F  # weight (down) + the bench's push on the gripper
        f = self.R.T @ load + self.rng.normal(0, self.noise, 3)
        return {"t": self.t, "force": f.tolist(), "torque": [0.0, 0.0, 0.0], "n": 8, "R_world_hand": self.R.tolist(),
                "force_std": [self.noise] * 3}


class Ex:
    spf, dt = 8, 1 / 240

    def __init__(self, w):
        self.w, self.t = w, 0.0

    def frame(self):
        self.w.step()
        self.t = self.w.t
        return {"state": None, "trips": {}}


class Arm:
    def __init__(self, ex, w):
        self.ex, self.w = ex, w

    def measured(self):
        T = self.w.T_cmd.copy()
        T[:3, 3] = self.w.p
        return T

    def commanded(self):
        return self.w.T_cmd.copy()

    def command(self, T):
        self.w.T_cmd = np.array(T, float)
        return True

    def step(self):
        return self.ex.frame()


class Sensor(FM.WristSensor):
    def __init__(self, w):
        super().__init__(bench=None)
        self.w = w

    def _request(self, arms):
        return {s: self.w.reading() for s in arms}


def rig(**kw):
    w = World(**kw)
    ex = Ex(w)
    return w, ex, Arm(ex, w), Sensor(w)


def test_reading_world_frame_and_tare_survive_a_turned_gripper():
    R = FM._rot([1, 1, 0], 2.1)
    w, ex, arm, s = rig(R=R, noise=0.0)
    rd = s.read("left")
    np.testing.assert_allclose(rd.force_world, M_GRIP * G, atol=1e-9)   # the gripper's weight, world frame
    s.tare(ex, "left")
    w.R = FM._rot([0, 1, 0], -0.7)                                       # the gripper turns: the world tare still holds
    np.testing.assert_allclose(s.contact(ex, "left"), 0.0, atol=1e-9)
    w.F = np.array([0, 0, 4.0])
    w.step = lambda: None
    np.testing.assert_allclose(s.contact(ex, "left"), [0, 0, 4.0], atol=1e-9)


def test_guarded_move_stops_at_the_force():
    w, ex, arm, s = rig(K=1500.0, z0=0.03)
    r = FM.guarded_move(ex, "left", (0, 0, -1), force=3.0, arm=arm, sensor=s)
    assert r.ok and r.info["contact"]
    assert 3.0 <= r.info["force"] < 3.0 + 1500 * 0.01 / 30 + 0.3     # one frame of travel past the threshold at most
    assert r.info["travel"] == pytest.approx(0.03 + 3.0 / 1500, abs=0.0006)
    assert abs(w.p[2]) < 1e-9                                         # the TCP rests on the bench


def test_guarded_move_reports_no_contact():
    w, ex, arm, s = rig(wall=False)
    r = FM.guarded_move(ex, "left", (0, 0, -1), force=3.0, max_travel=0.02, arm=arm, sensor=s)
    assert not r.ok and not r.info["contact"] and "no contact" in r.reason
    assert r.info["travel"] == pytest.approx(0.02)


def test_guarded_move_controls_layer_abort():
    w, ex, arm, s = rig(K=2.0e6, z0=0.001, noise=0.0)
    r = FM.guarded_move(ex, "left", (0, 0, -1), force=200.0, abort_force=60.0, arm=arm, sensor=s)
    assert not r.ok and "over 60 N" in r.reason


@pytest.mark.parametrize("K", [400.0, 1500.0, 6000.0])
def test_force_hold_move_holds_the_force_along_the_stroke(K):
    w, ex, arm, s = rig(K=K, z0=0.02)
    r = FM.force_hold_move(ex, "left", (0, 0, 1), (0.05, 0.0, 0.0), force=5.0, speed=0.02, arm=arm, sensor=s)
    assert r.ok, r.reason
    assert r.info["force_mean"] == pytest.approx(5.0, abs=0.15)
    assert r.info["force_std"] < 0.3
    assert r.info["touch_frac"] == 1.0
    xs = [row[1] for row in r.info["trace"]]
    assert max(xs) - xs[0] == pytest.approx(0.05, abs=1e-3)           # the full stroke on the surface
    assert w.T_cmd[2, 3] > 0.005                                      # lifted off at the end


def test_spiral_search_finds_an_offset_hole():
    hole = (0.1 + 0.0032, 0.2 - 0.0021, 0.0015, 0.005)
    w, ex, arm, s = rig(K=1500.0, z0=0.01, hole=hole)
    r = FM.spiral_search(ex, "left", (0, 0, -1), force=4.0, pitch=0.001, max_radius=0.008, speed=0.004, drop=0.002,
                         arm=arm, sensor=s)
    assert r.ok and r.info["found"], r.reason
    x, y = w.p[:2]
    assert math.hypot(x - hole[0], y - hole[1]) < hole[2]
    assert r.info["sink"] >= 0.002


def test_spiral_search_without_a_hole_ends():
    w, ex, arm, s = rig(K=1500.0, z0=0.01)
    r = FM.spiral_search(ex, "left", (0, 0, -1), force=4.0, pitch=0.001, max_radius=0.003, arm=arm, sensor=s)
    assert not r.ok and not r.info["found"]
    assert r.info["force_mean"] == pytest.approx(4.0, abs=0.3)


def test_spiral_tilt_leans_toward_the_search_direction():
    w, ex, arm, s = rig(K=1500.0, z0=0.01)
    seen = []
    orig = arm.command

    def cmd(T):
        seen.append(np.array(T))
        return orig(T)

    arm.command = cmd
    FM.spiral_search(ex, "left", (0, 0, -1), force=4.0, pitch=0.001, max_radius=0.002, tilt=0.05, arm=arm, sensor=s)
    ang = [math.acos(max(-1.0, min(1.0, T[2, 2]))) for T in seen[-5:]]
    assert all(a == pytest.approx(0.05, abs=1e-6) for a in ang)


def test_force_hold_stops_when_the_surface_gives_way():
    w, ex, arm, s = rig(K=1500.0, z0=0.02)
    orig = w.step

    def soft():  # the surface sinks away after the first touch (a free part sliding off)
        orig()
        if w.F[2] > 0:
            w.F = w.F * 0.0 + np.array([0, 0, min(w.F[2], 1.5)])

    w.step = soft
    r = FM.force_hold_move(ex, "left", (0, 0, 1), (0.02, 0, 0), force=5.0, max_depth=0.01, arm=arm, sensor=s)
    assert not r.ok and "past the first touch" in r.reason


def test_guarded_move_confirmation_ignores_a_one_frame_spike():
    """A one-frame 8 N spike in free air (contact chatter on the GPU world, a sensor spike on a hard cell): the per-frame
    stop (confirm=1, the default) takes it for contact; 3 frames in a row on the low-passed reading do not, and the move
    still stops at the real contact, with the 60 N stop reading the raw frame."""
    def spiky(**kw):
        w, ex, arm, s = rig(K=1500.0, z0=0.03, noise=0.0, **kw)
        orig = w.reading
        n = {"k": 0}

        def reading():
            n["k"] += 1
            r = orig()
            if n["k"] == 20:   # one frame, well before the bench
                r["force"] = (np.asarray(r["force"]) + [0.0, 0.0, 8.0]).tolist()
            return r
        w.reading = reading
        return w, ex, arm, s

    w, ex, arm, s = spiky()
    r1 = FM.guarded_move(ex, "left", (0, 0, -1), force=3.0, arm=arm, sensor=s)
    assert r1.ok and r1.info["travel"] < 0.02                         # stopped on the spike, in free air
    w, ex, arm, s = spiky()
    r3 = FM.guarded_move(ex, "left", (0, 0, -1), force=3.0, confirm=3, alpha=0.5, arm=arm, sensor=s)
    assert r3.ok and r3.info["travel"] == pytest.approx(0.03 + 3.0 / 1500, abs=0.0015)
    assert r3.info["force"] >= 3.0 and "force_raw" in r3.info
