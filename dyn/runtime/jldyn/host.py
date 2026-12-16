"""Runtime v0 host loop (runtime.md sections 1-3): steps MuJoCo at the physics rate, captures the tracker every step,
calls the reflex every tick with the typed observation, applies the command through the arm's servo law (held over
the tick and on a missed tick), and measures the wall time of every reflex call.

The servo law (L0, the arm's MIT mode) on the lab arm's MuJoCo position actuators (force = kp (ctrl - q) - kv dq):
    ctrl = q_cmd + (kv dq_cmd + tau_ff) / kp   =>   tau = kp (q_cmd - q) + kv (dq_cmd - dq) + tau_ff   every step.
Nothing is clamped, bounded or rate limited (D103).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import abi
from .abi import (C_DQ, C_GRIP_Q, C_Q, C_TAU, CMD_LEN, NJ, O_DQ, O_GRIP_DQ, O_GRIP_Q, O_LAST_APPLIED, O_PERIOD, O_Q,
                  O_T, O_TAU, O_TICK, ST_NEW)
from .tracker import PROFILES, Tracker, TrackerSpec


@dataclass
class RunConfig:
    physics_hz: float = 4800.0
    tick_hz: float = 240.0
    tracker: TrackerSpec = field(default_factory=lambda: PROFILES["nominal"])
    mode: str = "measure"            # measure | deadline
    budget_frac: float = 0.5         # tick budget B = budget_frac / tick_hz
    drop_p: float = 0.0              # seeded fault injection of missed ticks
    action_latency_s: float = 0.0    # command computed at t applies from t + L (rounded up to physics steps)
    log_cmds: bool = False           # keep every tick's (status, applied, cmd) for replay checks
    log_obs: bool = False

    @property
    def nsub(self) -> int:
        r = self.physics_hz / self.tick_hz
        n = int(round(r))
        if abs(r - n) > 1e-9 or n < 1:
            raise ValueError(f"physics rate {self.physics_hz} Hz is not a whole multiple of the tick {self.tick_hz} Hz")
        return n

    @property
    def budget_s(self) -> float:
        return self.budget_frac / self.tick_hz


class TickStats:
    def __init__(self, cap: int):
        self.ns = np.zeros(cap, np.int64)
        self.n = 0
        self.missed = 0
        self.overruns = 0
        self.errors = 0
        self.holds = 0

    def summary(self, budget_s: float) -> dict:
        x = self.ns[:self.n] / 1e3   # us
        if not len(x):
            return {}
        return dict(ticks=int(self.n), p50_us=round(float(np.percentile(x, 50)), 2),
                    p99_us=round(float(np.percentile(x, 99)), 2), max_us=round(float(x.max()), 1),
                    budget_us=round(budget_s * 1e6, 1), overruns=int(self.overruns), missed=int(self.missed),
                    holds=int(self.holds), errors=int(self.errors))


class Host:
    """One episode = task.reset(seed) ... task.result(). The task (world side) owns the MuJoCo model and the judge."""

    def __init__(self, task, reflex, cfg: RunConfig):
        self.task, self.reflex, self.cfg = task, reflex, cfg

    def run(self, seed: int) -> dict:
        cfg, task, rf = self.cfg, self.task, self.reflex
        nsub = cfg.nsub
        m, d = task.reset(seed, 1.0 / cfg.physics_hz)
        kp = m.actuator_gainprm[:NJ, 0].copy()
        kv = -m.actuator_biasprm[:NJ, 2].copy()
        rng_tr = np.random.default_rng(seed)               # the tracker's own stream (as the demo's Sensor)
        rng_fault = np.random.default_rng(1_000_003 + seed)
        tracker = Tracker(cfg.tracker, rng_tr)
        rf.reset(seed)
        obs, cmd = abi.new_obs(), abi.new_cmd()
        held = task.start_command().astype(float).copy()   # the last applied command
        assert held.shape == (CMD_LEN,)
        lat_steps = int(math.ceil(cfg.action_latency_s * cfg.physics_hz - 1e-9))
        queue: list[tuple[int, np.ndarray]] = []
        n_steps = task.n_steps
        stats = TickStats(n_steps // nsub + 2)
        log = [] if cfg.log_cmds else None
        obs_log = [] if cfg.log_obs else None
        last_applied = 1.0
        budget_ns = cfg.budget_s * 1e9
        tick_dt = 1.0 / cfg.tick_hz

        def apply(c):
            d.ctrl[:NJ] = c[C_Q:C_Q + NJ] + (kv * c[C_DQ:C_DQ + NJ] + c[C_TAU:C_TAU + NJ]) / kp
            if m.nu > NJ:
                d.ctrl[NJ] = c[C_GRIP_Q]

        apply(held)
        k = 0
        for step in range(n_steps):
            t = step * (1.0 / cfg.physics_hz)
            task.pre_step(step, t)
            tracker.capture(t, task.ball_pos())
            if step % nsub == 0:
                obs[O_TICK], obs[O_T], obs[O_PERIOD], obs[O_LAST_APPLIED] = k, t, tick_dt, last_applied
                obs[O_Q:O_Q + NJ] = d.qpos[:NJ]
                obs[O_DQ:O_DQ + NJ] = d.qvel[:NJ]
                obs[O_TAU:O_TAU + NJ] = d.actuator_force[:NJ]
                if m.nu > NJ:
                    obs[O_GRIP_Q], obs[O_GRIP_DQ] = task.gripper_state()
                task.fill_extra(obs)
                tracker.deliver(t, obs)
                if obs_log is not None:
                    obs_log.append(obs.copy())
                t0 = time.perf_counter_ns()
                try:
                    st = rf.tick(obs, cmd)
                except Exception:   # an error in the reflex is a missed tick, never a crash of the world
                    st = -1
                dt_ns = time.perf_counter_ns() - t0
                stats.ns[stats.n] = dt_ns
                stats.n += 1
                ok = st == ST_NEW
                if st < 0:
                    stats.errors += 1
                elif st != ST_NEW:
                    stats.holds += 1
                if ok and not np.all(np.isfinite(cmd)):
                    ok = False
                    stats.errors += 1
                if dt_ns > budget_ns:
                    stats.overruns += 1
                    if cfg.mode == "deadline":
                        ok = False
                if ok and cfg.drop_p > 0 and rng_fault.random() < cfg.drop_p:
                    ok = False
                if not ok:
                    stats.missed += 1
                if ok:
                    if lat_steps:
                        queue.append((step + lat_steps, cmd.copy()))
                    else:
                        held[:] = cmd
                        apply(held)
                if log is not None:   # (tick, status, applied, the reflex's cmd buffer, the command in force)
                    log.append((k, int(st), ok, cmd.copy(), held.copy()))
                last_applied = 1.0 if ok else 0.0
                k += 1
            while queue and queue[0][0] <= step:
                held[:] = queue.pop(0)[1]
                apply(held)
            mujoco.mj_step(m, d)
            task.post_step(step, t)
        res = task.result()
        res["ticks"] = stats.summary(cfg.budget_s)
        res["tick_ns"] = stats.ns[:stats.n]
        res["reflex"] = rf.name
        res["tracker"] = dict(captured=tracker.captured, overflow=tracker.overflow)
        if log is not None:
            res["cmd_log"] = log
        if obs_log is not None:
            res["obs_log"] = obs_log
        return res
