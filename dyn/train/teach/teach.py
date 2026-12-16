"""Compiled reflexes as DAgger teachers, through the runtime ABI v1 (training-loop.md 7.9).

The teacher is a compiled reflex (`rust:trap@0.2`, `rust:cupcatch@0.3`, crate jl-dyn-reflexes, dyn commit 67bb2f3)
in its own world (the demo's R1 world with the closed gripper as the stop; the demo's cup on the arm), driven per tick
by a host loop that is `jldyn.host.Host.run` plus a SHADOW reflex: the actor's command is applied to the arm, the
teacher sees the same tick and its command is the label.

Teacher modes:
- `tracker` (NON-PRIVILEGED): the teacher reads the same tracker samples the student reads (P-4 nominal: 200 Hz,
  20 ms, 2 mm, 1 % dropouts, 0.2 % outliers). The student can in principle match it exactly.
- `privileged`: the teacher reads its own perfect tracker (4,800 Hz, no delay, no noise, no dropouts) of the same
  ball; the student still reads the nominal tracker.

The student (`LearnedCmdReflex`) is an ABI v1 reflex: NumPy MLP (no torch in the tick) on features computed from the
delivered samples it has seen (ring buffer), the measured joint state, the time and its configured action latency.
It writes the whole command (q, dq, tau_ff, gripper), as the teacher does. Nothing is clamped (D103).
"""
from __future__ import annotations

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[2]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build

import math
import os
import sys
from pathlib import Path

import numpy as np

RUNTIME = Path(os.environ.get("JH_RUNTIME", os.path.join(DYN_ROOT, "runtime")))
for p in (RUNTIME, RUNTIME / "jldyn" / "demo_a6c8c0e"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mujoco                                     # noqa: E402
from jldyn import abi                             # noqa: E402
from jldyn.abi import (C_DQ, C_GRIP_Q, C_Q, C_TAU, CMD_LEN, NJ, O_DQ, O_GRIP_DQ, O_GRIP_Q, O_LAST_APPLIED,  # noqa
                       O_PERIOD, O_Q, O_T, O_TAU, O_TICK, ST_NEW)
from jldyn.tracker import PROFILES, Tracker, TrackerSpec   # noqa: E402

PHYS = 4800.0
HARD_WAIT = [0.42, 0.0, 1.15]
PERFECT = TrackerSpec(rate_hz=PHYS, latency_s=0.0, sigma_m=1e-6, dropout=0.0, outlier=0.0)
NOQ = os.environ.get("JH_FEAT_Q", "0") != "1"   # default since 02:0xZ Dec 2: no measured q / dq in the features
OUT_IDX = np.r_[C_Q:C_Q + NJ, C_DQ:C_DQ + NJ, C_TAU:C_TAU + NJ, C_GRIP_Q]   # 19 command entries the student writes


def make_task(task):
    from jldyn.tasks import reflex_tasks as RT
    if task in ("hard", "lob"):
        return RT.CupTask(task, HARD_WAIT if task == "hard" else None)
    if task == "trap":
        return RT.TrapTask("slow")
    if task == "trapmid":
        return RT.TrapTask("mid")
    raise ValueError(task)


def make_compiled(task, latency, sigma_m):
    from jldyn import compiled
    from reflexes import compiled_cfg as CC
    if task in ("hard", "lob"):
        return compiled.load("cupcatch", CC.cupcatch_cfg(1 / PHYS, sigma_m, latency,
                                                          wait_p=HARD_WAIT if task == "hard" else None))
    return compiled.load("trap", CC.trap_cfg(1 / PHYS, sigma_m, latency))


# ------------------------------------------------------------------------------------------------ student features
def ref_point(task):
    from jldyn.tasks import reflex_tasks as RT
    return np.array(HARD_WAIT if task == "hard" else (RT.WAIT_P if task == "lob" else [0.40, 0.0, RT.scene.TABLE_Z]))


class Features:
    """Sensor-only features (what the reflex is allowed to read): last H delivered samples (position rel. to the task's
    reference point, age, valid), a weighted LS fit p + v tau + a tau^2 / 2 over the last W s with a known (gravity or
    zero), sample count, q, dq, time, configured action latency."""

    def __init__(self, task, latency, H=10, W=0.3):
        self.H, self.W, self.lat = H, W, latency
        self.ref = ref_point(task)
        self.g = np.array([0.0, 0.0, -9.81]) if task in ("hard", "lob") else np.zeros(3)
        self.cap = 256
        self.reset()

    def reset(self):
        self.tc = np.full(self.cap, -1e3)
        self.xyz = np.zeros((self.cap, 3))
        self.n = 0

    @property
    def dim(self):
        return self.H * 5 + 7 + 12 + 2

    def push(self, obs):
        s = abi.samples(obs)
        for row in s:
            i = self.n % self.cap
            self.tc[i] = row[0]
            self.xyz[i] = row[2:5]
            self.n += 1

    def __call__(self, obs):
        t = obs[O_T]
        H = self.H
        k = min(self.n, self.cap)
        f = np.zeros(self.dim)
        if k:
            idx = [(self.n - 1 - j) % self.cap for j in range(min(H, k))]
            for j, i in enumerate(idx):
                f[5 * j:5 * j + 3] = self.xyz[i] - self.ref
                f[5 * j + 3] = 10.0 * (t - self.tc[i])
                f[5 * j + 4] = 1.0
            tau = self.tc[:k] - t
            w = (tau > -self.W) & (self.tc[:k] > -1e2)
            m = int(w.sum())
            if m >= 3:
                ta = tau[w]
                Y = self.xyz[:k][w] - self.ref - 0.5 * self.g[None, :] * ta[:, None] ** 2
                A = np.stack([np.ones(m), ta], 1)
                sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
                f[5 * H:5 * H + 3] = sol[0]
                f[5 * H + 3:5 * H + 6] = 0.3 * sol[1]
            f[5 * H + 6] = m / 20.0
        o = 5 * H + 7
        if not NOQ:   # measured joint state as an input: makes a BC student drift (it copies q_meas into q_cmd)
            f[o:o + 6] = obs[O_Q:O_Q + NJ]
            f[o + 6:o + 12] = 0.1 * obs[O_DQ:O_DQ + NJ]
        f[o + 12] = t / 3.0
        f[o + 13] = 50.0 * self.lat
        return f


class NumpyMLP:
    def __init__(self, Ws, bs, xm, xs, ym, ys):
        self.Ws, self.bs, self.xm, self.xs, self.ym, self.ys = Ws, bs, xm, xs, ym, ys

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = int(z["n"])
        return cls([z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)], z["xm"], z["xs"], z["ym"], z["ys"])

    def __call__(self, x):
        h = (x - self.xm) / self.xs
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            h = h @ W + b
            if i < len(self.Ws) - 1:
                h = np.tanh(h)
        return h * self.ys + self.ym


class LearnedCmdReflex(abi.Reflex):
    """The student on ABI v1: writes q, dq, tau_ff and the gripper command every tick (always ST_NEW)."""

    def __init__(self, task, latency, net, start_cmd_fn=None):
        super().__init__({})
        self.name = "learned:dagger-from-compiled@t3"
        self.F = Features(task, latency)
        self.net = net

    def reset(self, episode_seed):
        self.F.reset()

    def tick(self, obs, cmd):
        self.F.push(obs)
        y = self.net(self.F(obs))
        cmd[OUT_IDX] = y
        return ST_NEW


# ------------------------------------------------------------------------------------------------ the shadow host
def run_episode(task, actor, cfg_latency, seed, teacher=None, teacher_mode="tracker", tick_hz=240.0, mode="deadline",
                record=False, latency_feat=None, tracker=PROFILES["nominal"], budget_frac=0.5):
    """jldyn.host.Host.run (deadline mode, action latency, servo law, missed ticks held) with an optional shadow
    teacher. Returns (result dict, X features [n_ticks, F] or None, Y labels [n_ticks, 19] or None)."""
    import time
    nsub = int(round(PHYS / tick_hz))
    m, d = task.reset(seed, 1.0 / PHYS)
    kp = m.actuator_gainprm[:NJ, 0].copy()
    kv = -m.actuator_biasprm[:NJ, 2].copy()
    trk = Tracker(tracker, np.random.default_rng(seed))
    trk2 = Tracker(PERFECT, np.random.default_rng(seed + 7)) if (teacher is not None and teacher_mode == "privileged") else None
    if actor is not None:
        actor.reset(seed)
    if teacher is not None:
        teacher.reset(seed)
    obs, cmd = abi.new_obs(), abi.new_cmd()
    obs2, tcmd = abi.new_obs(), abi.new_cmd()
    held = task.start_command().astype(float).copy()
    tlabel = held.copy()
    tcmd[:] = held
    lat_steps = int(math.ceil(cfg_latency * PHYS - 1e-9))
    queue = []
    budget_ns = budget_frac / tick_hz * 1e9
    feat = Features(_task_key(task), cfg_latency if latency_feat is None else latency_feat) if record else None
    X, Y = [], []
    ns_l, missed = [], 0

    def apply(c):
        d.ctrl[:NJ] = c[C_Q:C_Q + NJ] + (kv * c[C_DQ:C_DQ + NJ] + c[C_TAU:C_TAU + NJ]) / kp
        if m.nu > NJ:
            d.ctrl[NJ] = c[C_GRIP_Q]

    apply(held)
    k = 0
    for step in range(task.n_steps):
        t = step * (1.0 / PHYS)   # exactly as jldyn.host (step / PHYS differs by ~1e-18 and flips hard-toss outcomes)
        task.pre_step(step, t)
        bp = task.ball_pos()
        trk.capture(t, bp)
        if trk2 is not None:
            trk2.capture(t, bp)
        if step % nsub == 0:
            for o in ((obs, obs2) if teacher is not None else (obs,)):
                o[O_TICK], o[O_T], o[O_PERIOD], o[O_LAST_APPLIED] = k, t, 1.0 / tick_hz, 1.0
                o[O_Q:O_Q + NJ] = d.qpos[:NJ]
                o[O_DQ:O_DQ + NJ] = d.qvel[:NJ]
                o[O_TAU:O_TAU + NJ] = d.actuator_force[:NJ]
                if m.nu > NJ:
                    o[O_GRIP_Q], o[O_GRIP_DQ] = task.gripper_state()
                task.fill_extra(o)
            trk.deliver(t, obs)
            if teacher is not None:
                if trk2 is not None:
                    trk2.deliver(t, obs2)
                else:
                    obs2[:] = obs
            if feat is not None:
                feat.push(obs)
                X.append(feat(obs))
            t0 = time.perf_counter_ns()
            if actor is None:            # the teacher acts (its own obs: nominal or perfect tracker)
                try:
                    st = teacher.tick(obs2, tcmd)
                except Exception:
                    st = -1
                cmd[:] = tcmd
            else:
                try:
                    st = actor.tick(obs, cmd)
                except Exception:
                    st = -1
            dt_ns = time.perf_counter_ns() - t0
            ns_l.append(dt_ns)
            ok = (st == ST_NEW) and bool(np.all(np.isfinite(cmd)))
            if mode == "deadline" and dt_ns > budget_ns:
                ok = False
            if teacher is not None:
                if actor is None:
                    ts_ = st
                else:
                    ts_ = teacher.tick(obs2, tcmd)
                if ts_ == ST_NEW and np.all(np.isfinite(tcmd)):
                    tlabel[:] = tcmd
            if record:
                Y.append((tlabel if teacher is not None else (cmd if ok else held)).copy()[OUT_IDX])
            if not ok:
                missed += 1
            else:
                if lat_steps:
                    queue.append((step + lat_steps, cmd.copy()))
                else:
                    held[:] = cmd
                    apply(held)
            k += 1
        while queue and queue[0][0] <= step:
            held[:] = queue.pop(0)[1]
            apply(held)
        mujoco.mj_step(m, d)
        task.post_step(step, t)
    res = task.result()
    x = np.array(ns_l) / 1e3
    res["ticks"] = dict(n=int(len(x)), p50_us=round(float(np.percentile(x, 50)), 1),
                        p99_us=round(float(np.percentile(x, 99)), 1), max_us=round(float(x.max()), 1), missed=missed)
    if record:
        return res, np.array(X, np.float32), np.array(Y, np.float32)
    return res, None, None


def _task_key(task):
    n = task.name
    if n.startswith("r3cup-"):
        return n.split("-")[1]
    return "trap"
