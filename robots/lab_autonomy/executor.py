"""Deterministic execution on the openyam_bench SDK: the twin runs PAUSED and this layer advances it.

Every motion (planned trajectory, gripper command, settle) is executed by stepping the simulation exactly one
video frame at a time (``steps_per_frame`` physics ticks = 1/30 s at 240 Hz), reading the robot state after each
frame, feeding the controls-layer capacity :class:`~lab_autonomy.capacity.Monitor`, and handing the frame to an
optional :class:`Capture` (hero + robot camera images for the demo video). Results do not depend on machine
speed. Against the real robot (``anvil://``) the same calls run in wall-clock time instead (``realtime=True``).

Dual-arm: :meth:`Executor.follow_many` streams both arms at once (``{side: Trajectory}``, plus optional gripper
commands on an arm that does not move), one frame loop, a capacity trip on either arm stops both; per-arm results
in ``StepResult.info['arms']``. Arm-arm safety is the caller's (``Transfer.parallel`` checks the synchronized
timeline before it calls this).
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .capacity import Monitor

log = logging.getLogger("lab_autonomy.exec")

__all__ = ["Executor", "StepResult", "Capture"]


@dataclass
class StepResult:
    ok: bool
    reason: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    info: dict = field(default_factory=dict)


class Capture:
    """Collects frames for the demo video at the executor's frame rate. ``grab(executor)`` is called once per frame."""

    def __init__(self, bench, cameras: list[str], *, every: int = 1, sink: Callable[[int, dict], None] | None = None):
        self.bench, self.cameras, self.every, self.sink = bench, cameras, every, sink
        self.n = 0
        self.overlay: dict = {}  # current caption / phase, read by the compositor
        self.active_robot_cam = None

    def grab(self, ex: "Executor") -> None:
        if self.n % self.every == 0:
            want = [c for c in self.cameras if c == "hero" or c == (self.active_robot_cam or "top")]
            frames = {c: self.bench.cameras[c].read(encoding="raw") for c in want}
            if self.sink is not None:
                self.sink(self.n, {"t": ex.t, "frames": frames, "overlay": dict(self.overlay), "robot_cam": self.active_robot_cam})
        self.n += 1



def commanded(st) -> dict:
    """The COMMANDED targets of the state's last server tick, per arm (additive exec-frame fields; jane-hegemon L12 lane
    blow-up check: a kick is judged measured vs commanded): ``<side>_q_cmd`` = the arm controller's position target of
    that tick (openyam-bench ArmState.q_target, what the joint drives were driving to), ``<side>_g_cmd`` = the gripper
    target (GripperState.target, m per finger). A state without them (an older server, the test bench) adds nothing,
    so old frames and old readers are unchanged. Read only: nothing is commanded here."""
    out = {}
    for side in ("left", "right"):
        a = getattr(st, side, None)
        qt = getattr(a, "q_target", None)
        if qt is not None:
            out[f"{side}_q_cmd"] = np.asarray(qt, float).tolist()
        gt = getattr(getattr(a, "gripper", None), "target", None)
        if gt is not None:
            out[f"{side}_g_cmd"] = float(gt)
    return out

class Executor:
    trace_prop: str | None = None
    trace: list = []
    prop_trace: list = []

    def __init__(self, bench, *, steps_per_frame: int = 8, capture: Capture | None = None, realtime: bool = False):
        self.bench = bench
        self.spf = steps_per_frame
        self.capture = capture
        self.realtime = realtime or not bench.simulated
        self.monitors = {s: Monitor() for s in ("left", "right")}
        try:
            self.dt = float(bench.sim.info().get("dt", 1 / 240))
        except Exception:  # noqa: BLE001
            self.dt = 1 / 240
        # per-frame state log (t, q, tau, gripper) of the whole run, for metrics; readers keep an index into it
        # (Transfer.parallel / measured_arm_clearance, balance track notes), so it is only ever appended to
        self.trace: list[dict] = []
        self.prop_trace: list = []  # LAB_DEBUG_GT (trace_prop): the prop per frame of the LAST gripper() call only
        self.squeezing: dict = {}  # side -> {q, target, torque} of the squeeze holding a part now (_GripJob re-squeeze)
        self.resqueeze = False  # the stage's world key RESQUEEZE_KEY (set by the episode runner): the re-squeeze fix on
        self.frame_log: list = []  # LAB_TRACE_FRAMES debugging
        self.props_log: list = []  # LAB_TRACE_PROPS debugging (mm, bench world)
        # opt-in per-frame contact summary (LAB_CONTACT_TRACE=1 in this process; lab_autonomy/contact_trace.py): read
        # once per frame from the server; off (the default) = never asked, frames unchanged
        from . import contact_trace as _CT

        self.contacts_on = _CT.enabled() and not self.realtime
        self.static_boxes = None   # contact trace on: the static colliders' world boxes, read once (first frame)
        if not self.realtime:
            bench.sim.pause()
        self.t = self._sim_time()

    def _sim_time(self) -> float:
        try:
            return float(self.bench.sim.info()["t"])
        except Exception:  # noqa: BLE001
            return time.monotonic()

    # ------------------------------------------------------------------ primitives
    def frame(self) -> dict:
        """Advance one video frame, read state, check capacity, capture."""
        if self.realtime:
            time.sleep(self.spf / 240.0)
        else:
            self.bench.sim.step(self.spf)
        st = self.bench.refresh()
        self.t = float(st.t)
        trips = {}
        for side in ("left", "right"):
            a = getattr(st, side)
            r = self.monitors[side].update(a.tau, a.dq, dt=self.spf * self.dt)
            if r:
                trips[side] = r
        fr = {"t": self.t, "left_q": st.left.q.tolist(), "right_q": st.right.q.tolist(),
              "left_tau": st.left.tau.tolist(), "right_tau": st.right.tau.tolist(),
              "left_g": st.left.gripper.position, "right_g": st.right.gripper.position}
        fr.update(commanded(st))
        if self.contacts_on:
            self._contacts(fr)
        self.trace.append(fr)
        if self.trace_prop and os.environ.get("LAB_TRACE_FRAMES"):  # debugging only: the prop's pose every frame
            pp = self.bench.world[self.trace_prop]
            self.frame_log.append((self.t, st.left.q.copy(), st.right.q.copy(), st.left.gripper.position, st.right.gripper.position,
                                   np.asarray(pp.pose.position, float).copy(), float(np.linalg.norm(pp.linear_velocity))))
        if self.trace_prop and os.environ.get("LAB_TRACE_PROPS"):  # debugging only: other props' positions every frame
            row = [round(self.t, 3)]
            for n in os.environ["LAB_TRACE_PROPS"].split(","):
                try:
                    row += np.round(1e3 * np.asarray(self.bench.world[n].pose.position, float), 1).tolist()
                except Exception:  # noqa: BLE001
                    row += [None, None, None]
            self.props_log.append(row)
        if self.capture is not None:
            self.capture.grab(self)
        return {"state": st, "trips": trips}

    def _contacts(self, fr: dict) -> None:
        """The frame's contact summary (world.contacts: the steps since the previous frame) into ``fr['contacts']`` and
        ``fr['contact_steps']``; a server with the trace off answers {"on": false} and is not asked again."""
        from . import contact_trace as _CT

        try:
            r = _CT.query(self.bench, statics=self.static_boxes is None)
        except Exception as e:  # noqa: BLE001 - an older server without the op: off for this run
            log.warning("contact trace: world.contacts failed (%s): off for this run", e)
            self.contacts_on = False
            return
        if not r.get("on"):
            self.contacts_on = False
            return
        fr["contacts"] = r.get("pairs", [])
        fr["contact_steps"] = int(r.get("steps", 0))
        if r.get("statics") is not None:
            self.static_boxes = r["statics"]
        if r.get("props") is not None:   # every 3rd frame (10 Hz): listed props' positions
            fr["props"] = r["props"]

    def settle(self, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds * 240 / self.spf)))):
            self.frame()

    def follow(self, side: str, traj, *, timeout_pad: float = 2.0, on_frame: Callable[[dict], str | None] | None = None) -> StepResult:
        """Execute a trajectory on one arm; stop early on a capacity trip or when ``on_frame`` returns a reason."""
        arm = self.bench.arms[side]
        t0 = self.t
        m = arm.follow(traj, wait=False)
        mid = None
        deadline = t0 + float(traj.duration) + timeout_pad
        while True:
            f = self.frame()
            a = getattr(f["state"], side)
            mid = mid or a.motion_id
            if side in f["trips"]:
                arm.stop()
                return StepResult(False, f["trips"][side], t0, self.t)
            if on_frame is not None:
                why = on_frame(f)
                if why:
                    arm.stop()
                    return StepResult(False, why, t0, self.t)
            if a.mode != "trajectory" and self.t >= t0 + float(traj.duration) - 1e-6:
                break
            if self.t > deadline:
                arm.stop()
                return StepResult(False, "trajectory timeout", t0, self.t)
        del m
        return StepResult(True, "", t0, self.t)

    def follow_many(self, trajs: dict, on_frame: Callable[[dict], str | None] | None = None, *, grippers: dict | None = None,
                    timeout_pad: float = 2.0) -> StepResult:
        """Execute several arms' trajectories AT ONCE (``{side: Trajectory}``; None entries are skipped), one frame loop.

        ``grippers``: ``{side: {position, torque, speed, max_time, still_time, vel_tol}}`` gripper commands run in the
        same loop (an arm that only opens/closes while the other moves). Every command is issued before the first
        frame, so all start at the same sim time. A capacity trip on ANY arm, or a reason from ``on_frame``, stops
        every moving arm. Returns one StepResult; ``info['arms'][side]`` = ``{ok, reason, t_end, duration}`` (gripper
        entries also carry ``position``/``effort``/``grasped``)."""
        trajs = {s: t for s, t in (trajs or {}).items() if t is not None}
        jobs = {s: _GripJob(self, s, **kw) for s, kw in (grippers or {}).items() if kw is not None}
        t0 = self.t
        per: dict = {s: {"ok": None, "reason": "", "t_end": None, "duration": round(float(tr.duration), 3)} for s, tr in trajs.items()}
        per.update({s: {"ok": None, "reason": "", "t_end": None, "duration": None, "gripper": True} for s in jobs})
        if not per:
            return StepResult(True, "", t0, t0, {"arms": {}})
        for s, tr in trajs.items():
            self.bench.arms[s].follow(tr, wait=False)
        busy = set(per)
        deadline = t0 + max([float(tr.duration) for tr in trajs.values()] + [j.max_time for j in jobs.values()]) + timeout_pad

        def stop_all(why_by_side: dict, default: str) -> StepResult:
            for s in busy:
                if s in trajs:
                    self.bench.arms[s].stop()
            for s in per:
                if per[s]["ok"] is None:
                    per[s].update(ok=False, reason=why_by_side.get(s, default), t_end=round(self.t, 3))
            return StepResult(False, default, t0, self.t, {"arms": per})

        while busy:
            for s, j in jobs.items():
                if s in busy:
                    j.command(self)
            f = self.frame()
            trips = {s: f["trips"][s] for s in per if s in f["trips"]}
            if trips:
                return stop_all(trips, "; ".join(f"{s}: {r}" for s, r in trips.items()))
            if on_frame is not None:
                why = on_frame(f)
                if why:
                    return stop_all({}, why)
            for s in list(busy):
                if s in trajs:
                    a = getattr(f["state"], s)
                    if a.mode != "trajectory" and self.t >= t0 + float(trajs[s].duration) - 1e-6:
                        busy.discard(s)
                        per[s].update(ok=True, t_end=round(self.t, 3))
                elif jobs[s].update(self, f["state"]):
                    busy.discard(s)
                    per[s].update(ok=True, t_end=round(self.t, 3), duration=round(self.t - t0, 3), **jobs[s].result(self))
            if busy and self.t > deadline:
                return stop_all({}, "trajectory timeout (" + ", ".join(sorted(busy)) + ")")
        return StepResult(True, "", t0, self.t, {"arms": per})

    def gripper(self, side: str, position: float, *, torque: float | None = None, max_time: float = 2.0, still_time: float = 0.25,
                vel_tol: float = 0.002, speed: float | None = None, expect: float | None = None,
                expect_tol: float | None = None) -> StepResult:
        """Command the gripper and step until the fingers have stopped (target reached or stopped on an object).

        ``speed`` (m/s per finger): stream the position target toward ``position`` at that rate, one command per
        frame, instead of one step command (the fingers then move no faster than ``speed``).

        A squeeze (a close with an explicit ``torque``) runs the force-commanded close of :class:`_GripJob`: find the
        object lightly, ramp the squeeze only once the fingers have stopped on it (and, with ``expect``, only when they
        stopped where both fingers touch it; else ``info['one_sided']`` and no squeeze)."""
        job = _GripJob(self, side, position, torque=torque, max_time=max_time, still_time=still_time, vel_tol=vel_tol,
                       speed=speed, expect=expect, expect_tol=EXPECT_TOL if expect_tol is None else expect_tol)
        t0 = self.t
        # until 2026-11-14 this reset self.trace (the whole per-frame log) on every call, which shrank / emptied the
        # windows its readers slice by index (a gripper call inside a parallel move hid its measured arm-arm clearance)
        self.prop_trace = []
        while True:
            job.command(self)
            f = self.frame()
            if self.trace_prop:  # debugging only (LAB_DEBUG_GT): the simulator's pose of a prop per frame
                gs = getattr(f["state"], side).gripper
                pp = self.bench.world[self.trace_prop]
                self.prop_trace.append([round(self.t, 3), round(gs.position, 4), *np.round(pp.pose.position, 4).tolist(),
                                   round(float(np.linalg.norm(pp.linear_velocity)), 3)])
            if job.update(self, f["state"]):
                break
        return StepResult(True, "", t0, self.t, job.result(self))


# Force-commanded close (controls layer; overseer + lab-world 2026-11-13). The Anvil gripper law is a soft PD on the
# finger position plus a closing feed-forward torque that ramps down within 3 mm of the target. A squeeze commanded as
# one position step / a target streamed past the object lets the first finger to land shove the object with the full
# feed-forward before the second one touches (P5 door wedge on GPU: 300-780 N on the wedge, a ~9 kN impulse spike,
# furnace launched 204 mm). So every squeeze now:
#   find:  the target streams at ``speed`` but never more than LEAD (= the law's 3 mm error threshold) inside the
#          fingers, at a light FIND_TORQUE: at most ~FIND_TORQUE feed-forward + kp * 3 mm on whatever they touch;
#   contact: the fingers have stopped (moving < 1/4 of the streamed speed for CONTACT_S) on something;
#   check: with ``expect`` (the finger position when BOTH fingers touch, e.g. 0.0140 on the 28 mm door wedge) a stop
#          wider than expect + EXPECT_TOL means one finger is on it alone (an edge): no squeeze, relax, report
#          ``one_sided`` (the caller re-centres the hand); a stop MISS_TOL inside expect = ``missed`` (nothing between
#          the pads), no squeeze either;
#   ramp:  torque FIND_TORQUE -> the commanded torque and target (fingers - LEAD) -> the commanded target over RAMP_S,
#          so the hold ends in exactly the state the old step command reached (same target, same torque).
# Opening and closes without an explicit torque (empty "close fingers" for fingertip pushes) keep the plain law.
# LAB_FORCE_CLOSE=0 restores the old close everywhere (A/B validation only).
FORCE_CLOSE = os.environ.get("LAB_FORCE_CLOSE", "1") != "0"
FIND_TORQUE = 0.2  # N*m on the gripper motor (Anvil default squeeze 0.8)
FIND_SPEED = 0.02  # m/s per finger, when the caller gives none
LEAD = 0.003  # m, = the Anvil law's gripper_error_threshold
CONTACT_S = 0.1  # s of stopped fingers = contact
RAMP_S = 0.4  # s
EXPECT_TOL = 0.0012  # m
MISS_TOL = 0.003  # m: with ``expect``, a stop this far INSIDE it closed on nothing (``missed``, no squeeze either)
# re-squeeze (era2-pads, jane-hegemon D99 note 8): a squeeze on fingers that already hold a part (the last squeeze on
# that side ended stopped on it and the fingers are still within RESQUEEZE_TOL of where it stopped) skips the find
# phase and ramps from the held target and torque to the new ones. The find phase restarted the light FIND_TORQUE
# with the target at the fingers: the squeeze fell from ~46 N to ~3 N for ~0.1 s and, on compliant finger pads, a
# 0.16 kg pin held 38 mm from its top slid 6-11 mm down through the pads (robots/docs/contact.md, "part in the pads").
# On by default in the lineage-10 world (lab branch world-l10, jane-hegemon D99 notes 8, 17, 20): LAB_RESQUEEZE=0 asks
# for the old close (lineage 9's world); a stage root layer carrying RESQUEEZE_KEY = "1" (tasks.kit
# task.json "resqueeze": true) also turns it on where the default is off.
RESQUEEZE = os.environ.get("LAB_RESQUEEZE", "1") == "1"
RESQUEEZE_KEY = "exowatt:resqueeze"
RESQUEEZE_TOL = 0.001  # m


class _GripJob:
    """One gripper command stepped inside :meth:`Executor.follow_many`'s frame loop (and by :meth:`Executor.gripper`):
    optional streamed target at ``speed``, done when the fingers have been still for ``still_time`` or after
    ``max_time``. A squeeze (closing, explicit ``torque``) is force-commanded (module comment above)."""

    def __init__(self, ex: Executor, side: str, position: float, *, torque: float | None = None, max_time: float = 2.0,
                 still_time: float = 0.25, vel_tol: float = 0.002, speed: float | None = None, expect: float | None = None,
                 expect_tol: float = EXPECT_TOL):
        self.side, self.position, self.torque, self.max_time = side, float(position), torque, float(max_time)
        self.still_time, self.vel_tol, self.speed = still_time, vel_tol, speed
        self.expect, self.expect_tol = expect, float(expect_tol)
        self.g = ex.bench.arms[side].gripper
        q0 = float(getattr(ex.bench.refresh(), side).gripper.position)
        self.q0 = q0
        self.force = FORCE_CLOSE and torque is not None and self.position < q0 - 0.0005
        self.ramp_from = None
        held = (getattr(ex, "squeezing", None) or {}).get(side)
        if self.force:
            self.speed = float(speed or FIND_SPEED)
            self.find_tq = min(float(torque), FIND_TORQUE)
            self.phase, self.qc, self.tc, self.hold_sent = "find", None, None, False
            self.creep = 0.0
            # the light find + ramp take longer than a step command: never cut it short
            self.max_time = max(self.max_time, (q0 - self.position) / self.speed + CONTACT_S + RAMP_S + still_time + 0.6)
            if (RESQUEEZE or getattr(ex, "resqueeze", False)) and held is not None and abs(q0 - held["q"]) <= RESQUEEZE_TOL:
                # the fingers already hold the part (the last squeeze on this side ended where they still are): no
                # find phase, whose light find torque would let go of it first; ramp from the held command to the new
                self.phase, self.qc, self.tc = "ramp", q0, ex.t
                self.ramp_from = (float(held["target"]), float(held["torque"]))
        else:
            self.phase = "plain"
            if hasattr(ex, "squeezing"):
                ex.squeezing.pop(side, None)
        self.cmd = q0 if self.speed else self.position
        self.t0 = ex.t
        self.still, self.last, self.first = 0.0, None, True

    # ---------------------------------------------------------------- per frame
    def command(self, ex: Executor) -> None:
        if not self.force:
            if self.speed:
                step = self.speed * ex.spf * ex.dt
                self.cmd = max(self.position, self.cmd - step) if self.position < self.cmd else min(self.position, self.cmd + step)
            if self.speed or self.first:
                self.g.set(self.cmd, torque=self.torque, wait=False)
            self.first = False
            return
        q = self.q0 if self.last is None else self.last
        if self.phase == "find":
            self.cmd = max(self.position, self.cmd - self.speed * ex.spf * ex.dt)
            self.g.set(max(self.cmd, q - LEAD), torque=self.find_tq, wait=False)
        elif self.phase == "ramp":
            a = min(1.0, (ex.t - self.tc) / RAMP_S)
            if self.ramp_from is not None:   # a re-squeeze: from the held target and torque, never through a lighter grip
                t0_, tq0 = self.ramp_from
                tq = tq0 + a * (float(self.torque) - tq0)
                tgt = (1.0 - a) * t0_ + a * self.position
            else:
                tq = self.find_tq + a * (float(self.torque) - self.find_tq)
                tgt = max(self.position, (1.0 - a) * (self.qc - LEAD) + a * self.position)
            self.g.set(tgt, torque=tq, wait=False)
            if a >= 1.0:
                self.phase, self.cmd = "hold", self.position
        elif self.phase == "hold" and not self.hold_sent:
            self.g.set(self.position, torque=self.torque, wait=False)
            self.hold_sent = True
        elif self.phase in ("one_sided", "missed") and not self.hold_sent:
            self.g.set(self.qc, torque=self.find_tq, wait=False)  # at the target: no feed-forward, no PD push
            self.hold_sent = True

    def update(self, ex: Executor, state) -> bool:
        gs = getattr(state, self.side).gripper
        q = float(gs.position)
        dq = None if self.last is None else abs(q - self.last)
        if dq is not None and dq < self.vel_tol * ex.spf / 240.0 * 30:
            self.still += ex.spf / 240.0
        else:
            self.still = 0.0
        self.last = q
        if not self.force:
            if self.still >= self.still_time and ex.t - self.t0 > 0.15 and self.cmd == self.position:
                return True
            return ex.t - self.t0 >= self.max_time
        if self.phase == "find":
            stopped = dq is not None and dq < max(0.25 * self.speed * ex.spf * ex.dt, 5e-5)
            held = self.cmd < q - LEAD + 1e-6 or self.cmd == self.position  # the fingers lag the stream, or it is done
            self.creep = self.creep + ex.spf * ex.dt if (stopped and held) else 0.0
            if self.creep >= CONTACT_S and ex.t - self.t0 > 0.15:
                self.qc, self.tc = q, ex.t
                if self.expect is not None and q > self.expect + self.expect_tol:
                    self.phase = "one_sided"
                    self.command(ex)
                    return True
                if self.expect is not None and q < self.expect - MISS_TOL:  # closed past the object: nothing between the pads
                    self.phase = "missed"
                    self.command(ex)
                    return True
                self.phase = "ramp"
        elif self.phase == "hold" and self.still >= self.still_time:
            return True
        return ex.t - self.t0 >= self.max_time

    def result(self, ex: Executor) -> dict:
        gs = getattr(ex.bench.refresh(), self.side).gripper
        out = {"position": gs.position, "effort": gs.effort, "grasped": gs.grasped}
        if self.force:
            out.update(close_law="force", phase=self.phase, contact_q=None if self.qc is None else round(self.qc, 5),
                       one_sided=self.phase == "one_sided", missed=self.phase == "missed", expect=self.expect,
                       resqueeze=self.ramp_from is not None)
            sq = getattr(ex, "squeezing", None)
            if sq is not None:
                if self.phase == "hold" and float(gs.position) > self.position + 0.0005:   # stopped on a part, squeezing
                    sq[self.side] = {"q": float(gs.position), "target": self.position, "torque": float(self.torque)}
                else:
                    sq.pop(self.side, None)
        return out


def stage_resqueeze(stage_path) -> bool:
    """The world key: True iff the stage's root layer customLayerData carries RESQUEEZE_KEY = "1" (root layer only, no
    composition; any error = False, the old close)."""
    if not stage_path:
        return False
    try:
        from pxr import Sdf  # noqa: PLC0415

        lay = Sdf.Layer.FindOrOpen(str(stage_path))
        return lay is not None and str((lay.customLayerData or {}).get(RESQUEEZE_KEY, "")) == "1"
    except Exception:  # noqa: BLE001
        return False
