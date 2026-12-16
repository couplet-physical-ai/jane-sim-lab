"""Per-tick reflex hook (jane-hegemon L13 dynamics, decision P-3; spec research/L13/dynamics/runtime.md, ABI v1).

STUB for review, NOT merged: written in the private worktree of jh-l13-dyn-runtime; never in a lab tree in use.

A dynamics cell authors on the stage root (customLayerData) ``exowatt:dyn_reflex`` = {"so": path of the compiled
library's abi3 object, "kind": reflex name, "rate_hz": 240 | 480, "config": {...}, "budget_frac": 0.5,
"ball": prop name, "tracker": {rate_hz, latency_s, sigma_m, dropout, outlier, outlier_r_m, jitter_s, bias_m},
"side": "left" | "right", "action_latency_s": L (default 0), "frame_origin": [x, y, z] (default 0),
"arm_states": true | false (default true)}. Any other stage: ``gate`` returns None and nothing is touched (every record unchanged).

Arm states (jh-l13-dyn-xeng4, overseer's order: cross-engine runs save the ARM's states, not only the ball's): with
``arm_states`` on (the default), every reflex tick (240 Hz) appends, BEFORE the reflex call and from the same reads the
hook already makes, the hook arm's every dof position (arm joints and gripper fingers, the view's dof order) and the
world pose of every link of the articulation (px py pz qx qy qz qw, the physics view's own frame and link order; the
hand and finger links are the stopping body in the stop task). ``states()`` returns the episode's record (numpy arrays
+ dof / link names); ``reset`` starts a new one. Reading only: nothing is written to the simulation.

Per server tick (LabIsaacBackend.tick, serve_lab.py), before the PhysX step(s) it is due on:
  1. read the arm's q, dq, tau (the same tensor reads _apply already makes) and this tick's tracker deliveries;
  2. call the reflex in-process: ``tick(obs, cmd)`` on two preallocated numpy buffers (pyo3 abi3, zero copy);
  3. the command (q, dq, tau_ff) goes to the drive law unchanged: position + velocity targets, tau_ff added to the
     drive's own feed-forward (gravity compensation, as openyam-bench's _apply adds it); a missed tick (status != 0,
     an exception, a non-finite value, a seeded drop) holds the last applied command in full.
After every PhysX step: ``capture`` reads the ball's pose ONLY on the steps a tracker capture is due (<= f_t reads per
second), adds the apparatus noise and queues it for delivery after the latency.

Action latency (jh-l13-dyn-xeng; the dyn runtime host's rule, dyn/runtime/jldyn/host.py): a command computed at the
tick of physics step s is applied from step s + ceil(L x f_physics) on (the commands in flight are queued in order; a
missed tick queues nothing, the command in force stays). Frame origin: the tracker reports positions in the task's
frame, world minus ``frame_origin`` (a translation; the reflex's robot description is in the same frame).

No limits, clamps, bounds or rate limiters (D103): the recorded torque ceilings stay where they are (actuators.py).
Timing: the wall time of every reflex call is kept; ``info()`` gives p50 / p99 / max / overruns / missed for
result.json ``dyn_reflex`` and the physx record. Deterministic mode (default "measure"): every valid command is
applied, overruns are counted, not dropped.
"""
from __future__ import annotations

import importlib.util
import json
import time

import numpy as np

JL_DYN_ABI = 1
NJ, MAX_SAMPLES, SAMPLE_W = 6, 16, 6
O_TICK, O_T, O_PERIOD, O_LAST_APPLIED, O_NSAMP, O_Q, O_DQ, O_TAU, O_GRIP_Q, O_GRIP_DQ, O_FT, O_SAMPLES = (
    1, 2, 3, 4, 5, 6, 12, 18, 24, 25, 26, 40)
OBS_LEN, CMD_LEN = O_SAMPLES + MAX_SAMPLES * SAMPLE_W, 20
KEY = "exowatt:dyn_reflex"


def gate(be):
    """The hook for a stage that authors ``exowatt:dyn_reflex``; None otherwise."""
    spec = dict(be.stage.GetRootLayer().customLayerData).get(KEY)
    if not spec:
        return None
    spec = json.loads(spec) if isinstance(spec, str) else dict(spec)
    return DynReflexHook(be, spec)


class _Tracker:
    """The ball tracker apparatus: identical model and draw order to dyn/runtime/jldyn/tracker.py (a test pins it)."""

    def __init__(self, p: dict, rng):
        self.p, self.rng = p, rng
        self.next_capture, self.pending, self.overflow = 0.0, [], 0
        b = float(p.get("bias_m", 0.0))
        self.bias = rng.uniform(-b, b, 3) if b > 0 else np.zeros(3)

    def due(self, t):
        return t + 1e-9 >= self.next_capture

    def capture(self, t, true_pos):
        p, rng = self.p, self.rng
        noise = rng.normal(0, p["sigma_m"], 3)
        keep = rng.random() >= p["dropout"]
        x = true_pos + noise
        if p.get("outlier", 0) > 0 and rng.random() < p["outlier"]:
            x = x + rng.uniform(-p["outlier_r_m"], p["outlier_r_m"], 3)
        j = float(p.get("jitter_s", 0.0))
        lat = p["latency_s"] + (rng.uniform(-j, j) if j > 0 else 0.0)
        if keep:
            self.pending.append((t + lat, t, x + self.bias))
            if j > 0:
                self.pending.sort(key=lambda s: s[0])
        self.next_capture += 1.0 / p["rate_hz"]

    def deliver(self, t, obs):
        n = 0
        while self.pending and self.pending[0][0] <= t + 1e-9 and n < MAX_SAMPLES:
            ta, tc, x = self.pending.pop(0)
            o = O_SAMPLES + n * SAMPLE_W
            obs[o], obs[o + 1], obs[o + 2:o + 5], obs[o + 5] = tc, ta, x, self.p["sigma_m"]
            n += 1
        if self.pending and self.pending[0][0] <= t + 1e-9:
            self.overflow += 1
        obs[O_NSAMP] = n


class DynReflexHook:
    def __init__(self, be, spec: dict):
        self.be, self.spec = be, spec
        so = spec["so"]
        mspec = importlib.util.spec_from_file_location(spec.get("module", "jldyn_rs"), so)
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)          # in-process, once per server start (the crate is loaded like jl-py)
        if int(mod.abi_version()) != JL_DYN_ABI:
            raise RuntimeError(f"{so}: reflex ABI {mod.abi_version()} != {JL_DYN_ABI}")
        self.reflex = mod.Reflex(spec["kind"], json.dumps(spec.get("config", {})))
        self.side = spec.get("side", "right")
        self.rate = float(spec.get("rate_hz", 240.0))
        self.budget_ns = float(spec.get("budget_frac", 0.5)) / self.rate * 1e9
        self.mode = spec.get("mode", "measure")
        self.drop_p = float(spec.get("drop_p", 0.0))
        self.obs, self.cmd = np.zeros(OBS_LEN), np.zeros(CMD_LEN)
        self.held = None
        self.ns: list[int] = []
        self.hook_ns, self.cap_ns, self.apply_ns = [], [], []
        self.first_error = None
        self.k = 0
        self.missed = self.overruns = self.errors = 0
        self.last_applied = 1.0
        self.latency_s = float(spec.get("action_latency_s", 0.0))
        self.frame_origin = np.asarray(spec.get("frame_origin", [0.0, 0.0, 0.0]), float)
        self.queue: list = []
        self.step_n = 0
        self.lat_steps = None   # set at the first tick from the physics step (ceil(L / h))
        self.arm_states = bool(spec.get("arm_states", True))
        self._st_t, self._st_q, self._st_X = [], [], []

    # ---------------------------------------------------------------- episode
    def reset(self, seed: int, t0: float | None = None) -> None:
        """New episode at server time t0 (default: the backend's clock now): the tracker's first capture is at t0, not
        at 0 (the server clock runs on across episodes; from 0 it would capture on every step until it caught up)."""
        self.reflex.reset(int(seed))
        self.tracker = _Tracker(self.spec["tracker"], np.random.default_rng(int(seed)))
        self.tracker.next_capture = float(getattr(self.be, "_t", 0.0) if t0 is None else t0)
        self.hook_ns, self.cap_ns, self.apply_ns = [], [], []
        self.missed = self.overruns = self.errors = 0     # the timing record is per episode
        self.first_error = None
        self.last_applied = 1.0
        self.fault = np.random.default_rng(1_000_003 + int(seed))
        self.held, self.k, self.ns = None, 0, []
        self.queue, self.step_n = [], 0
        self._st_t, self._st_q, self._st_X = [], [], []
        self.obs[:] = 0.0
        self.obs[0] = JL_DYN_ABI
        self.obs[O_FT:O_FT + 6] = np.nan

    def steps_between_calls(self, steps_per_tick: int, tick_dt: float) -> int:
        """Physics steps between reflex calls: 480 Hz on a 480 Hz stage = every step; 240 Hz = every 2nd."""
        r = 1.0 / (tick_dt / steps_per_tick) / self.rate
        n = int(round(r))
        if n < 1 or abs(r - n) > 1e-6:
            raise RuntimeError(f"reflex rate {self.rate} Hz does not divide the physics rate (a time-base error)")
        return n

    # ---------------------------------------------------------------- per physics step
    def after_step(self, t: float) -> None:
        self.step_n += 1
        if self.tracker.due(t):
            c0 = time.perf_counter_ns()
            be = self.be
            # one rigid-view POSE read (no velocity read: the tracker gives positions only), only on capture steps
            prop = be._props[self.spec["ball"]]
            if hasattr(be, "_prop_view") and hasattr(be, "_world_T_stage"):
                pos = be._prop_view(prop).get_world_poses()[0].numpy().reshape(-1)
                x = (be._world_T_stage @ np.r_[np.asarray(pos, float), 1.0])[:3]
            else:   # a backend without rigid views (tests): its prop state
                x = np.asarray(be._prop_state(prop).pose.position, float)
            self.tracker.capture(t, x - self.frame_origin)
            self.cap_ns.append(time.perf_counter_ns() - c0)

    def tick(self, t: float, period: float) -> None:
        h0 = time.perf_counter_ns()
        be, a, o = self.be, self.be._arms[self.side], self.obs
        q = a.view.get_dof_positions().numpy().reshape(-1)
        dq = a.view.get_dof_velocities().numpy().reshape(-1)
        o[O_TICK], o[O_T], o[O_PERIOD], o[O_LAST_APPLIED] = self.k, t, period, self.last_applied
        o[O_Q:O_Q + NJ] = q[a.arm_idx]
        o[O_DQ:O_DQ + NJ] = dq[a.arm_idx]
        if self.arm_states:
            self._record_state(t, a, q)
        at = getattr(be, "_arm_tau", None)   # wrist_sense.ArmTau: the motor-law torque of the last joint read
        last = (getattr(at, "last", None) or {}).get(self.side) if at is not None else None
        tau = None if last is None else np.asarray(last.get("motor"), float).reshape(-1)
        o[O_TAU:O_TAU + NJ] = tau if tau is not None and len(tau) == NJ else np.nan
        self.tracker.deliver(t, o)
        t0 = time.perf_counter_ns()
        try:
            st = self.reflex.tick(o, self.cmd)
        except Exception as e:  # noqa: BLE001 - a reflex error is a missed tick, never a server crash
            st = -1
            if self.first_error is None:   # kept for the record (info()), never raised
                import traceback

                self.first_error = f"tick {self.k}: {e!r} | " + traceback.format_exc()[-600:]
        dt = time.perf_counter_ns() - t0
        self.ns.append(dt)
        ok = st == 0 and bool(np.all(np.isfinite(self.cmd)))
        if st < 0 or (st == 0 and not ok):
            self.errors += 1
        if dt > self.budget_ns:
            self.overruns += 1
            ok = ok and self.mode != "deadline"
        if ok and self.drop_p > 0 and self.fault.random() < self.drop_p:
            ok = False
        if self.lat_steps is None:
            h = float(getattr(be, "dt", period)) / int(getattr(be, "_steps_per_tick", 1))   # one physics step
            self.lat_steps = int(np.ceil(self.latency_s / h - 1e-9)) if self.latency_s > 0 else 0
        if ok and self.lat_steps:
            self.queue.append((self.step_n + self.lat_steps, self.cmd.copy()))
        elif ok:
            self.held = self.cmd.copy()
        else:
            self.missed += 1
        self.last_applied = 1.0 if ok else 0.0
        self.k += 1
        self.hook_ns.append(time.perf_counter_ns() - h0)   # the whole hook call: GPU state reads + obs + reflex + checks

    def _record_state(self, t, a, q) -> None:
        self._st_t.append(float(t))
        self._st_q.append(np.asarray(q, np.float64).copy())
        pv = getattr(a.view, "_physics_articulation_view", None) or a.view
        try:
            X = pv.get_link_transforms()
            X = (X.numpy() if hasattr(X, "numpy") else np.asarray(X)).reshape(-1, 7)
        except Exception:  # noqa: BLE001 - a backend without link transforms (tests): poses not recorded
            X = np.full((0, 7), np.nan)
        self._st_X.append(np.asarray(X, np.float64).copy())

    def _link_names(self, a) -> list:
        for v in (getattr(a.view, "_physics_articulation_view", None), a.view):
            meta = getattr(v, "shared_metatype", None)
            names = list(getattr(meta, "link_names", []) or []) if meta is not None else []
            if names:
                return [str(n) for n in names]
        for attr in ("link_names", "body_names"):
            try:
                return [str(n) for n in getattr(a.view, attr)]
            except Exception:  # noqa: BLE001
                continue
        return []

    def states(self) -> dict:
        """The episode's arm record: t (n,), q (n, dofs), link_X (n, links, 7: px py pz qx qy qz qw, physics-view frame)."""
        a = self.be._arms[self.side]
        try:
            dofs = [str(n) for n in a.view.dof_names]
        except Exception:  # noqa: BLE001
            dofs = []
        X = np.stack(self._st_X) if self._st_X and self._st_X[0].size else np.zeros((len(self._st_t), 0, 7))
        return dict(t=np.asarray(self._st_t, np.float64), q=np.asarray(self._st_q, np.float64), link_X=X,
                    dof_names=dofs, link_names=self._link_names(a), side=self.side, rate_hz=self.rate)

    def command(self):
        """The command in force (q, dq, tau_ff) or None before the reflex's first applied command (then the routine's
        command stands, as today)."""
        while self.queue and self.queue[0][0] <= self.step_n:
            self.held = self.queue.pop(0)[1]
        if self.held is None:
            return None
        h = self.held
        return h[0:6], h[6:12], h[12:18], h[18], h[19]

    def info(self) -> dict:
        x = np.asarray(self.ns, float) / 1e3
        if not len(x):
            return {"ticks": 0}
        return dict(abi=JL_DYN_ABI, reflex=self.reflex.name(), rate_hz=self.rate, ticks=int(len(x)),
                    p50_us=float(np.percentile(x, 50)), p99_us=float(np.percentile(x, 99)), max_us=float(x.max()),
                    budget_us=self.budget_ns / 1e3, overruns=self.overruns, missed=self.missed, errors=self.errors,
                    tracker_overflow=self.tracker.overflow, mode=self.mode,
                    action_latency_s=self.latency_s, latency_steps=self.lat_steps,
                    first_error=self.first_error, arm_states=len(self._st_t) if self.arm_states else None, hook=_pct(self.hook_ns), capture=_pct(self.cap_ns), apply=_pct(self.apply_ns))


def _pct(ns) -> dict:
    x = np.asarray(ns, float) / 1e3
    if not len(x):
        return {"n": 0}
    return dict(n=int(len(x)), p50_us=float(np.percentile(x, 50)), p99_us=float(np.percentile(x, 99)), max_us=float(x.max()))


def apply_mit(be, hook: DynReflexHook) -> bool:
    """openyam-bench IsaacBackend._apply's position branch for the hook's arm with the reflex's command: position +
    velocity targets, tau_ff added to the drive's own feed-forward (gravity compensation). Returns False when the
    hook has no command yet (the caller runs the stock _apply). Torque ceilings: as recorded (actuators.py), unchanged."""
    c = hook.command()
    if c is None:
        return False
    a0 = time.perf_counter_ns()
    from openyam_bench.control.gripper import gripper_feedforward

    q_c, dq_c, tau_ff, grip_q, grip_tau = c
    a = be._arms[hook.side]
    if a.effort_mode:
        be._restore_gains(a)
    n = a.num_dofs
    q = a.view.get_dof_positions().numpy().reshape(-1)
    pt, vt, effort = q.astype(np.float32).copy(), np.zeros(n, np.float32), np.zeros(n, np.float32)
    pt[a.arm_idx], vt[a.arm_idx] = q_c, dq_c
    effort[a.arm_idx] = tau_ff
    for gi, s in zip(a.grip_idx, a.grip_sign):
        pt[gi] = s * grip_q
    if be.gravity == "ff":
        g = a.view.get_dof_gravity_compensation_forces()
        g = (g.numpy() if hasattr(g, "numpy") else np.asarray(g)).reshape(-1)[-n:]
        effort[a.arm_idx] += g[a.arm_idx].astype(np.float32)
    d = be.description.arms[hook.side].gripper
    share = 1.0 / max(1, len(a.grip_idx))
    for gi, s in zip(a.grip_idx, a.grip_sign):
        effort[gi] = s * gripper_feedforward(s * float(q[gi]), grip_q, grip_tau, d.force_per_torque, d.error_threshold) * share
    a.view.set_dof_position_targets(pt.reshape(1, n))
    a.view.set_dof_velocity_targets(vt.reshape(1, n))
    a.view.set_dof_efforts(effort.reshape(1, n))
    hook.apply_ns.append(time.perf_counter_ns() - a0)
    return True

