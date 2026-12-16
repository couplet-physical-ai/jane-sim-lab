"""Force-commanded close (executor._GripJob) against a small model of the Anvil gripper law: a light find, the squeeze
ramped only once the fingers stop on the object, one-sided contact (a stop wide of ``expect``) never squeezed."""
from types import SimpleNamespace

import numpy as np
import pytest

from lab_autonomy import executor as E

KP, KD, FPT, THR = 326.7, 130.7, 1 / 0.0174949, 0.003  # finger_joint1 law (openyam_bench.control.gripper)
M = 0.05  # kg, finger mass seen on finger_joint1


def ff(q, target, torque):
    err = q - target
    return 0.0 if err <= 0 else -torque * FPT * min(1.0, err / THR)


class FakeGripper:
    def __init__(self, q0, stop_at):
        self.q, self.v, self.stop_at = q0, 0.0, stop_at
        self.target, self.torque = q0, 0.8
        self.contact_force = []  # force the fingers press on the object, per frame

    def set(self, q, torque=None, wait=False):
        self.target, self.torque = float(q), 0.8 if torque is None else float(torque)

    def step(self, dt, n):
        dt, n = dt / 20, n * 20  # the light fingers' damping is stiff: small substeps (semi-implicit Euler)
        for _ in range(n):
            f = KP * (self.target - self.q) - KD * self.v + ff(self.q, self.target, self.torque)
            self.v += f / M * dt
            self.q += self.v * dt
            if self.q <= self.stop_at:  # the object: the fingers stop on it, it pushes back with what they push
                self.q, self.v = self.stop_at, 0.0
        f = KP * (self.target - self.q) + ff(self.q, self.target, self.torque)
        self.contact_force.append(max(0.0, -f) if self.q <= self.stop_at + 1e-9 else 0.0)


class FakeEx:
    def __init__(self, g):
        self.g, self.spf, self.dt, self.t = g, 8, 1 / 240, 0.0
        self.bench = SimpleNamespace(arms={"left": SimpleNamespace(gripper=g)}, refresh=self.state)

    def state(self):
        return SimpleNamespace(left=SimpleNamespace(gripper=SimpleNamespace(position=self.g.q, effort=0.0, grasped=False)))

    def frame(self):
        self.g.step(self.dt, self.spf)
        self.t += self.spf * self.dt
        return {"state": self.state()}


def run(q0, stop_at, *, expect=None, torque=0.8, speed=0.008, position=-0.003):
    g = FakeGripper(q0, stop_at)
    ex = FakeEx(g)
    job = E._GripJob(ex, "left", position, torque=torque, speed=speed, max_time=2.0, expect=expect)
    while True:
        job.command(ex)
        st = ex.frame()["state"]
        if job.update(ex, st):
            break
    return job, g, ex


def test_both_fingers_on_wedge_find_light_then_full_squeeze():
    job, g, _ = run(0.024, 0.014, expect=0.014)
    assert job.phase == "hold" and abs(job.qc - 0.014) < 1e-4
    first = next(i for i, f in enumerate(g.contact_force) if f > 0)
    # during the find: the contact force stays light (~ FIND_TORQUE feed-forward + kp * lead), never a shove
    find_peak = max(g.contact_force[first:first + 3])
    assert find_peak < E.FIND_TORQUE * FPT + KP * E.LEAD + 1.0, find_peak
    # the hold ends where the old step command did: full squeeze at the commanded target
    assert g.target == -0.003 and g.torque == 0.8
    assert g.contact_force[-1] > 0.8 * FPT  # full feed-forward on the object


def test_one_sided_stop_is_not_squeezed():
    job, g, ex = run(0.024, 0.0167, expect=0.014)
    assert job.phase == "one_sided"
    assert max(g.contact_force) < E.FIND_TORQUE * FPT + KP * E.LEAD + 1.0
    ex.frame()
    assert g.contact_force[-1] < 1.0  # relaxed after the check


def test_old_close_would_shove():
    """The old streamed close at full torque pushes the full feed-forward through the first contact."""
    old = E.FORCE_CLOSE
    E.FORCE_CLOSE = False
    try:
        job, g, _ = run(0.024, 0.0167, expect=0.014, speed=0.03)
    finally:
        E.FORCE_CLOSE = old
    assert job.phase == "plain" and max(g.contact_force) > 0.8 * FPT


def test_open_and_untorqued_close_keep_plain_law():
    job, g, _ = run(0.010, -1.0, torque=None, position=0.024)
    assert job.phase == "plain" and g.q > 0.018  # opening: the plain (unchanged) law
    job, g, _ = run(0.024, -1.0, torque=None, position=-0.003, speed=None)
    assert job.phase == "plain"


def test_free_close_reaches_target():
    job, g, _ = run(0.024, -1.0, expect=None)
    assert job.phase == "hold" and g.q < 0.0
    assert np.isfinite(g.q)


def test_close_past_the_object_is_missed():
    job, g, _ = run(0.024, -1.0, expect=0.014)
    assert job.phase == "missed"


def test_gripper_keeps_the_frame_log():
    """Executor.gripper appends to ex.trace like every other frame (readers slice it by index: parallel moves'
    measured arm-arm clearance); its debug prop rows go to ex.prop_trace, reset per call."""

    class Ex(FakeEx):
        trace_prop = None

        def __init__(self, g):
            super().__init__(g)
            self.trace, self.prop_trace = [{"t": -1.0}], ["stale"]

        def frame(self):
            f = super().frame()
            self.trace.append({"t": self.t})
            return f

    ex = Ex(FakeGripper(0.024, -1.0))
    i0 = len(ex.trace)
    r = E.Executor.gripper(ex, "left", 0.010, max_time=0.5)
    assert r.ok and ex.trace[0] == {"t": -1.0} and len(ex.trace) > i0 and ex.trace[i0:]
    assert ex.prop_trace == []


@pytest.fixture(autouse=True)
def _resqueeze_on(monkeypatch):
    monkeypatch.setattr(E, "RESQUEEZE", True)


def _squeeze(ex, g, position, torque, speed=0.02):
    job = E._GripJob(ex, "left", position, torque=torque, speed=speed, max_time=2.0)
    n0 = len(g.contact_force)
    while True:
        job.command(ex)
        st = ex.frame()["state"]
        if job.update(ex, st):
            break
    job.result(ex)
    return job, g.contact_force[n0:]


def test_resqueeze_of_a_held_part_never_lets_go():
    """era2-pads (jane-hegemon D99 note 8): the kit's pick squeezes at 0.8 N*m, the insertion's force path then
    squeezes again at 1.6. The second squeeze must ramp from the held grip: it used to restart the light find with the
    target at the fingers, and the squeeze fell from ~46 N to ~3 N for ~0.1 s (a pin slid 6-11 mm through compliant pads)."""
    g = FakeGripper(0.024, 0.010)
    ex = FakeEx(g)
    ex.squeezing = {}
    job1, f1 = _squeeze(ex, g, 0.004, 0.8)
    assert job1.phase == "hold" and ex.squeezing["left"]["torque"] == 0.8
    held = f1[-1]
    assert held > 0.8 * FPT
    job2, f2 = _squeeze(ex, g, 0.0, 1.6)
    assert job2.ramp_from == (0.004, 0.8)
    assert min(f2) >= 0.95 * held, (min(f2), held)          # never lighter than the grip it started from
    assert f2[-1] > 1.6 * FPT                                # ends at the new squeeze
    assert g.target == 0.0 and g.torque == 1.6


def test_squeeze_after_an_open_runs_the_find():
    g = FakeGripper(0.024, 0.010)
    ex = FakeEx(g)
    ex.squeezing = {}
    _squeeze(ex, g, 0.004, 0.8)
    job_o = E._GripJob(ex, "left", 0.03, max_time=1.0)   # an open (no torque): the hold is over
    while True:
        job_o.command(ex)
        if job_o.update(ex, ex.frame()["state"]):
            break
    job_o.result(ex)
    assert "left" not in ex.squeezing
    g.stop_at = 0.010
    job, _ = _squeeze(ex, g, 0.004, 0.8)
    assert job.ramp_from is None and job.phase == "hold"


def test_resqueeze_off_keeps_the_find(monkeypatch):
    """Lab main until the pad switch: LAB_RESQUEEZE unset = the old close (a find on every squeeze)."""
    monkeypatch.setattr(E, "RESQUEEZE", False)
    g = FakeGripper(0.024, 0.010)
    ex = FakeEx(g)
    ex.squeezing = {}
    _squeeze(ex, g, 0.004, 0.8)
    job, f2 = _squeeze(ex, g, 0.0, 1.6)
    assert job.ramp_from is None and min(f2) < 0.2 * f2[-1]


def test_world_key_reads_the_stage_root(tmp_path):
    """The opt-in: the stage's root layer customLayerData "exowatt:resqueeze" = "1" (D99 note 17), nothing else."""
    pytest.importorskip("pxr")
    on, off = tmp_path / "on.usda", tmp_path / "off.usda"
    on.write_text('#usda 1.0\n(\n    customLayerData = {\n        string "exowatt:resqueeze" = "1"\n    }\n)\n')
    off.write_text('#usda 1.0\n(\n    customLayerData = {\n        string "other" = "1"\n    }\n)\n')
    assert E.stage_resqueeze(on) and not E.stage_resqueeze(off)
    assert not E.stage_resqueeze(None) and not E.stage_resqueeze(tmp_path / "missing.usda")


def test_executor_flag_turns_it_on(monkeypatch):
    monkeypatch.setattr(E, "RESQUEEZE", False)
    g = FakeGripper(0.024, 0.010)
    ex = FakeEx(g)
    ex.squeezing, ex.resqueeze = {}, True
    _squeeze(ex, g, 0.004, 0.8)
    job, f2 = _squeeze(ex, g, 0.0, 1.6)
    assert job.ramp_from == (0.004, 0.8) and min(f2) > 0.8 * FPT
