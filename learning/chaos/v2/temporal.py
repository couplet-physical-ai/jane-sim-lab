"""chaos v2 family "temporal": control stalls / latency spikes, and mid-task restarts (a robot reboot mid-task).

Both mechanisms live in the EXECUTOR path (lab_autonomy.executor.Executor, which steps every policy's frames), through
the episode hook ``before_policy(ctx, ex, stask)`` (learning/eval/episode.py: after the start settle, before the policy
clock starts), so the same code serves the scripted routine, the vla-policy/1 loop and the Praxis loop.

CONTROL STALL (``stall_short``, ``stall_long``, ``stall_jitter``)
  At drawn sim times (from the policy start), just before an executor frame, the robot's control stack freezes for D s:
  physics keeps stepping with the current command held, nothing new is commanded, no observation is taken; then
  execution resumes where it was.
    - the stall runs inside ``ex.frame`` (wrapped): ``chaos.stall_hold`` (ops_temporal.py: every arm in trajectory mode
      holds its last sampled target and the trajectory clock stops), D s of frames (the referee keeps going: GT trace,
      video, other chaos bodies, episode on_frame hooks), ``chaos.stall_release`` (each trajectory resumes from the same
      point: its t0 shifted by D). Capacity trips seen during the stall are handed to the resumed frame.
    - CONTROL CLOCK: between frames ``ex.t`` = sim time minus the stall time so far (the routine's timeouts, gripper
      ramps and the learned horizon pause during a stall: a real stall, not a jump ahead); ``ex.t_sim`` = the true sim
      time (episode.py's referee reads it: goal hold, policy_end_s). Inside a frame's capture ``ex.t`` is the true time.
    - learned policies (row queues, tick-indexed): the queued rows resume after the stall; a stall inside a chunk leaves
      the next rows computed from the observation taken before it (stale by D); the next observation is taken after.
    - D is a whole number of executor frames (1/30 s): stall_short 9-21 frames (0.30-0.70 s), stall_long 24-45 frames
      (0.80-1.50 s), 2-4 stalls per episode, one per equal slot of [1 s, 0.8 x the teacher's typical episode time];
      stall_jitter: stalls of 2-4 frames (67-133 ms) separated by 0.5-2.0 s, from 1 s to 3 x the teacher time + 30 s.

MID-TASK RESTART (``restart_early``, ``restart_late``)
  Setup (not the policy's time; horizon unchanged): the SCRIPTED TEACHER pre-rolls the task up to a subtask boundary k
  (record_ep.subtask_bounds on the routine's own notes: a note hook raises RestartBoundary the moment the boundary's event
  is noted), the robot "reboots" (both arms hold their measured pose), then both arms return to the task's start pose
  (measured at the episode start): a plain min-jerk joint move at the server's nominal joint-move timing (peak 1.0
  rad/s, 4.0 rad/s^2) when the straight joint path is collision-free in the routine's own lab map (fingers as they
  are); else (an arm in contact, e.g. a fingertip on the balance's door strip) the arm first RETRACES its own pre-roll
  joint path backwards (one rest-to-rest quintic at the routine's contact caps, CAPS.vmax_slow / amax_slow) to the
  latest logged configuration from which the straight path is free, then the plain move (deterministic: no sampling
  planner); recorded per arm (kind, durations, how far back it retraced); grippers back to their start opening; 0.5 s
  settle. Objects stay where they are. Then the policy under test runs the WHOLE task prompt
  to its horizon from that mid-task world (the scripted routine restarts from its beginning). GT = the task's own
  score() of the final state.
    - k is drawn from the seed only: an index into the task's FIXED eligible list (below; never from the run). A pre-roll
      that does not reach k (the teacher fails or errs first) makes the row INVALID ("chaos: preroll did not reach k"),
      and so does a return move that ends > 0.05 rad (any joint) from the start pose ("chaos: return to the start pose
      failed"): setup failures, never the policy's.
    - eligible = subtask boundaries where nothing is held and the task is not complete, by the routines' code:
        P2 / P7  pick_from_t (door pushed open, ball arm at pre-grasp), pan_pick_from_t (reading taken, both arms
                 parked, ball on the pan), close_from_t (ball released in its dish); NOT wait_from_t (the hand is
                 inside the balance's draft chamber: no homing move gets it out)
        P4b      pick_from_t (door lifted and let go)
        P4c      close_from_t (boat pushed home, arm retraced), power_from_t (door lowered shut and let go)
        P5       pull_from_t (door lifted, both hands let go), place_from_t (boat pulled to the lip, pull arm parked)
      INFEASIBLE (not in ``tasks``): P4a, P1, P6 - every boundary before completion has the object in the hand (P4a
      place_from_t: ball lifted; P1 inspect/place: ball in hand; P6 touch/return: probe in hand) and the last one is the
      completed task; a restart before the first grasp leaves the start world unchanged (= nominal).
      restart_early draws from the first half of the list (P2/P7 pick, P4b pick, P4c close, P5 pull), restart_late
      from the second half (P2/P7 pan_pick or close, P4c power, P5 place).
    - ground-truth bookkeeping: the station references the score reads refer to the EPISODE START (before the
      pre-roll): P2/P7 ``bench_start`` (bench_moved_mm), P4b/P4c ``_refs`` (furnace_shift_mm / bench_shift_mm and the
      furnace frame of the GT), P5 ``_frames0`` (station_moved_mm); they are saved at the boundary and restored in
      before_score (the restarted routine / RoutineGT.begin re-take them at the restart). Instrument readings and
      gt_on_pan refer to the RESTART (the routine's _start / RoutineGT.begin reset them; the referee reads again).
      The referee's drift snapshot (episode snap0, drift_mm, station drift) stays at the episode start; WRONG-STATION
      refers to the restart (``sc.ws_snap0``, the world after the return move: episode.py passes it to wrong_station
      as the start snapshot and disturb baseline, trace.json ``snap_restart``); nothing the pre-roll moved goes into
      ``moved_stations`` (a policy that disturbs the same station again is still flagged). The executor trace,
      capacity monitors and the 10 Hz GT trace restart with the policy (the pre-roll's GT samples, chaos ticks and hooks are suppressed:
      the pre-roll is filmed only).
    - chaos_plan records: the boundary, the pre-roll's sim duration and its steps, the return move per arm, the state at
      the boundary and at the restart (ball, container, door joint, machine state, arms), the pre-roll + return drift.

Same seed -> same draw (scenario_rng("v2:<name>:run", seed)); triggers in sim time from the policy start; no limits,
clamps or damping anywhere (a held command is the command the arm already had).
"""
from __future__ import annotations

import copy
import logging
import os

import numpy as np

from . import Scenario, register, req

log = logging.getLogger("learning.chaos.v2.temporal")

FRAME_S = 1.0 / 30.0  # one executor frame (8 physics ticks at 240 Hz)
# the scripted teacher's typical episode sim time per task (learning/eval/tasks.py horizon notes: successful demos):
# the stall window is [1 s, 0.8 x this], the jitter runs to 3 x this + 30 s (covers the learned horizon = 2 x this)
TEACHER_S = {"P4a": 13.5, "P1": 34.5, "P2": 65.5, "P7": 67.9, "P4b": 28.6, "P4c": 30.4, "P5": 68.8, "P6": 55.1}

RESTART_BOUNDS = {
    "P2": ("pick_from_t", "pan_pick_from_t", "close_from_t"),
    "P7": ("pick_from_t", "pan_pick_from_t", "close_from_t"),
    "P4b": ("pick_from_t",),
    "P4c": ("close_from_t", "power_from_t"),
    "P5": ("pull_from_t", "place_from_t"),
}
# the routine notes that can complete a subtask boundary (record_ep.subtask_bounds): bounds are re-evaluated only then
BOUND_EVENTS = {"step", "pan_plan", "release_on_pan", "released_in_dish", "boat_lifted", "boat_set_down", "tc_settled", "released"}
# station references a routine's score() reads that must stay those of the episode start (see the module doc)
STATION_REFS = ("bench_start", "_refs", "_frames0")
NOMINAL_JOINT_SPEED = 1.0  # rad/s peak: openyam-bench's planned joint move (server/net.py _SPEED)
NOMINAL_JOINT_ACCEL = 4.0  # rad/s^2 peak (_ACCEL)
RETURN_TOL_RAD = 0.05  # the return move must end within this of the start pose (max joint error), else the row is invalid


def restart_split(task: str, stage: str) -> tuple:
    """The eligible boundaries of ``stage`` ("early" = the first half, at least one; "late" = the rest)."""
    b = RESTART_BOUNDS[task]
    h = max(1, len(b) // 2)
    return tuple(b[:h]) if stage == "early" else tuple(b[h:])


# ================================================================================================ control stall
class ControlStall(Scenario):
    """params: ``frames`` [lo, hi] (stall length in executor frames), and either ``n`` [lo, hi] stalls in equal slots of
    [``t_start_s``, ``span`` x TEACHER_S[task]] (stall_short / stall_long) or ``gap_s`` [lo, hi] between stalls from
    ``t_start_s`` to ``until_x`` x TEACHER_S[task] + ``until_pad_s`` (stall_jitter)."""

    def draw(self, rng, params):
        p = self.params
        T = TEACHER_S[self.task or "P4a"]
        f_lo, f_hi = (int(x) for x in p["frames"])
        t0 = float(p.get("t_start_s", 1.0))
        stalls = []
        if "gap_s" in p:  # jitter: many short stalls through the whole episode
            until = float(p.get("until_x", 3.0)) * T + float(p.get("until_pad_s", 30.0))
            t = t0
            while True:
                t += float(rng.uniform(*p["gap_s"]))
                if t >= until:
                    break
                nf = int(rng.integers(f_lo, f_hi + 1))
                stalls.append([round(t, 4), nf])
                t += nf * FRAME_S
            window = [t0, round(until, 2)]
        else:
            hi = max(t0 + 2.0, float(p.get("span", 0.8)) * T)
            n = int(rng.integers(int(p["n"][0]), int(p["n"][1]) + 1))
            slot = (hi - t0) / n
            for k in range(n):
                nf = int(rng.integers(f_lo, f_hi + 1))
                a = t0 + k * slot
                b = a + max(0.0, slot - nf * FRAME_S - 0.3)  # the stall ends >= 0.3 s before the next slot
                stalls.append([round(float(rng.uniform(a, b)), 4), nf])
            window = [t0, round(hi, 2)]
        return {"stalls": stalls, "window_s": window, "n_stalls": len(stalls),
                "stall_s_planned": round(sum(s[1] for s in stalls) * FRAME_S, 3), "fired": []}

    def hooks(self, spec):
        return [StallHook(self)]


class StallHook:
    """Wraps ``ex.frame`` from ``before_policy`` to ``after_policy``: a due stall runs just before the frame."""

    name = "chaos_v2_temporal_stall"

    def __init__(self, sc: ControlStall):
        self.sc = sc
        self.ex = self.ctx = None
        self.offset = 0.0  # stall sim time so far (control clock = sim time - offset)
        self.k = 0  # next stall
        self._own_frame = False

    # ---------------------------------------------------------------- episode hooks
    def before_policy(self, ctx, ex, stask):
        try:  # the server must have the freeze ops (ops_temporal): else the scripted trajectories would jump ahead
            req(ctx.bench, "chaos.stall_release")
        except Exception as e:  # noqa: BLE001
            return {"invalid": f"chaos: server has no chaos.stall_* ops (learning/chaos/v2/ops_temporal.py): {e!r}"}
        self.ctx, self.ex = ctx, ex
        self._own_frame = "frame" in ex.__dict__
        self.orig = ex.frame
        ex.t_sim = float(ex.t)
        ex.frame = self.frame
        return None

    def after_policy(self, ctx, ex, stask):
        if self.ex is None:
            return None
        try:  # an exception inside a stall (lost connection): never leave a trajectory frozen
            req(ctx.bench, "chaos.stall_release")
        except Exception:  # noqa: BLE001
            pass
        if self._own_frame:
            ex.frame = self.orig
        else:
            ex.__dict__.pop("frame", None)
        ex.t = float(getattr(ex, "t_sim", ex.t))
        ex.__dict__.pop("t_sim", None)
        self.ex = None
        fired = self.sc.plan.get("fired", [])
        out = {"stalls_fired": len(fired), "stall_s": round(self.offset, 4), "stalls_planned": len(self.sc.plan.get("stalls", []))}
        self.sc.plan.update(stall_s_fired=out["stall_s"], n_fired=len(fired))
        return out

    # ---------------------------------------------------------------- the wrapped frame
    def frame(self):
        ctx, ex = self.ctx, self.ex
        stalls = self.sc.plan.get("stalls") or []
        trips: dict = {}
        if ctx.t0 is not None and self.k < len(stalls) and ex.t_sim - ctx.t0 >= stalls[self.k][0] - 1e-6:
            trips = self._stall(int(stalls[self.k][1]))
            self.k += 1
        out = self.orig()
        ex.t_sim = float(ex.t)  # Executor.frame set the true sim time (the capture saw it)
        ex.t = ex.t_sim - self.offset
        if trips:
            out = dict(out)
            out["trips"] = {**trips, **(out.get("trips") or {})}
        return out

    def _stall(self, n_frames: int) -> dict:
        ctx, ex = self.ctx, self.ex
        t_a = float(ex.t_sim)
        q_a = _arm_q(ctx.bench)
        h = req(ctx.bench, "chaos.stall_hold")
        status = ctx.status
        ctx.status = f"control stall {n_frames * FRAME_S:.2f} s (chaos v2:{self.sc.name})"
        trips: dict = {}
        try:
            for _ in range(n_frames):  # physics + the referee; the policy / routine is frozen (nothing commanded or observed)
                f = self.orig()
                for s_, why in (f.get("trips") or {}).items():
                    trips.setdefault(s_, why)
        finally:
            ex.t_sim = float(ex.t)
            q_b = _arm_q(ctx.bench)
            r = req(ctx.bench, "chaos.stall_release")
            ctx.status = status
        d = ex.t_sim - t_a
        self.offset += d
        rec = {"k": self.k, "t_rel": round(t_a - ctx.t0, 4), "t_sim": round(t_a, 4), "frames": n_frames, "stall_s": round(d, 4),
               "frozen": sorted((h or {}).get("frozen", {})), "resumed": sorted((r or {}).get("resumed", {})),
               # evidence: how far each arm's measured joints moved during the stall (held command: ~0 once settled)
               "arm_moved_rad": {s: round(float(np.max(np.abs(q_b[s] - q_a[s]))), 5) for s in q_a if s in q_b}}
        if (r or {}).get("dropped"):
            rec["dropped"] = r["dropped"]
        if trips:
            rec["trips"] = trips
        self.sc.plan.setdefault("fired", []).append(rec)
        ctx.events.append({"t": round(t_a, 3), "event": "chaos_stall", "t_rel": rec["t_rel"], "stall_s": rec["stall_s"],
                           "frozen": rec["frozen"]})
        return trips


def _arm_q(bench) -> dict:
    try:
        st = bench.refresh()
        return {s: np.asarray(getattr(st, s).q, float) for s in ("left", "right")}
    except Exception:  # noqa: BLE001 - evidence only
        return {}


# ================================================================================================ mid-task restart
class RestartBoundary(BaseException):
    """Raised from the routine's note() at the drawn boundary (BaseException: the routines' ``except Exception`` blocks
    never swallow it; their ``finally`` blocks still restore what they changed)."""

    def __init__(self, key: str, t: float):
        super().__init__(f"restart boundary {key} at t={t}")
        self.key, self.t = key, float(t)


class Restart(Scenario):
    def draw(self, rng, params):
        elig = restart_split(self.task, self.params["stage"])
        i = int(rng.integers(len(elig)))
        return {"stage": self.params["stage"], "eligible": list(elig), "boundary_index": i, "boundary": elig[i]}

    def hooks(self, spec):
        return [RestartHook(self)]

    def before_score(self, task):
        refs = getattr(self, "_refs0", None) or {}
        for k, v in refs.items():
            setattr(task, k, copy.deepcopy(v))
        self.plan["station_refs_restored"] = sorted(refs)


class _SetupCapture:
    """Executor capture during the pre-roll and the return: the video only (status line says it is setup). The GT trace,
    chaos ticks and episode on_frame hooks start with the policy. Shares the routine-facing fields (overlay, cam)."""

    def __init__(self, ctx, inner, status: str):
        self.ctx, self.inner, self.status = ctx, inner, status
        self.caption = None  # set: replaces the routine's caption (after the reboot the routine's last caption is stale)
        self.bench = inner.bench
        self.overlay = inner.overlay
        self.active_robot_cam = getattr(inner, "active_robot_cam", None)
        self.n = 0
        self.hist: dict = {"left": [], "right": []}  # the arms' measured joints every frame (the retrace's path)

    def grab(self, ex) -> None:
        ctx = self.ctx
        if ex.trace:  # Executor.frame appends this frame's state just before the capture
            for s in ("left", "right"):
                self.hist[s].append(list(ex.trace[-1][f"{s}_q"]))
        if ctx.video is not None:
            names = self.bench.cameras.names
            cam = ctx.inset_cam or self.active_robot_cam or "top"
            hero = self.bench.cameras["hero"].read(encoding="raw").rgb
            inset = self.bench.cameras[cam].read(encoding="raw").rgb if cam in names else None
            cap = self.overlay.get("caption", "") if self.caption is None else self.caption
            ctx.video.frame(ex.t, hero, inset, cam, caption=cap, status=self.status)
        self.n += 1


def _lab(stask, p) -> list | None:
    try:
        return np.round((stask.stage_T_world @ np.array([*np.asarray(p, float)[:3], 1.0]))[:3], 4).tolist()
    except Exception:  # noqa: BLE001
        return None


def restart_state(stask, bench) -> dict:
    """The world the policy restarts in (lab frame, m): ball, its container, the door joint, the machine, the arms."""
    out: dict = {}
    try:
        out["ball_lab"] = _lab(stask, bench.world[stask.cfg["densetone"]["prop"]].pose.position)
    except Exception as e:  # noqa: BLE001
        out["ball_lab"] = repr(e)
    try:
        out["dish_lab"] = _lab(stask, bench.world["sample_dish"].pose.position)
    except Exception:  # noqa: BLE001
        pass
    if hasattr(stask, "gt_boat"):
        try:
            g = stask.gt_boat()
            out["boat_floor_lab"] = None if g is None else _lab(stask, g)
        except Exception as e:  # noqa: BLE001
            out["boat_floor_lab"] = repr(e)
    for jn in ("door_lift", f"{getattr(stask, 'DOOR', '')}_slide"):
        if jn.startswith("_"):
            continue
        try:
            out[f"joint:{jn}"] = round(float(stask.joint(jn)), 4)
        except Exception:  # noqa: BLE001
            pass
    if hasattr(stask, "state"):
        try:
            s = stask.state()
            out["machine"] = {k: s.get(k) for k in ("power", "door_open", "setpoint_c", "reading_g", "stable", "doors_closed") if k in s}
        except Exception:  # noqa: BLE001
            pass
    try:
        st = bench.refresh()
        out["arms"] = {s: {"q": np.round(np.asarray(getattr(st, s).q, float), 4).tolist(), "gripper": round(float(getattr(st, s).gripper.position), 4),
                           "grasped": bool(getattr(st, s).gripper.grasped)} for s in ("left", "right")}
    except Exception as e:  # noqa: BLE001
        out["arms"] = repr(e)
    return out


class RestartHook:
    """The pre-roll, the reboot and the return to the start pose, in ``before_policy`` (setup, before the policy clock)."""

    name = "chaos_v2_temporal_restart"

    def __init__(self, sc: Restart):
        self.sc = sc

    def before_policy(self, ctx, ex, stask):
        from lab_autonomy.capacity import Monitor
        from learning.data.record_ep import subtask_bounds

        from learning.eval import episode as E

        sc, plan, bench = self.sc, self.sc.plan, ctx.bench
        key, task = plan["boundary"], sc.task
        st = bench.refresh()
        q_start = {s: np.asarray(getattr(st, s).q, float).copy() for s in ("left", "right")}
        g_start = {s: float(getattr(st, s).gripper.position) for s in ("left", "right")}
        plan["start_pose"] = {s: {"q": np.round(q_start[s], 4).tolist(), "gripper": round(g_start[s], 4)} for s in q_start}
        snap_a = E.snapshot(bench)
        t_a = float(ex.t)
        # the teacher perceives with the lab's cameras: a learned-policy episode rendered only the policy's views so far
        if ctx.spec.get("policy") != "scripted":
            from lab_autonomy.run_transfer import warm_camera

            for c in bench.cameras.names:
                warm_camera(bench, c)
        unscale = _scale_planner(ctx.spec)  # the scripted episode's RRT budget, so every policy's pre-roll is the same
        cap = ex.capture
        ex.capture = _SetupCapture(ctx, cap, f"setup (chaos v2:{sc.name}): the scripted teacher pre-rolls the task to {key}")
        own_note = "note" in stask.__dict__
        orig_note = stask.note
        rz = getattr(sc, "rz_key", None) or task

        def note(what, **kw):
            orig_note(what, **kw)
            if what in BOUND_EVENTS:
                b = subtask_bounds(sorted(getattr(stask, "events", []) or [], key=lambda e: e["t"]), rz)
                if b.get(key) is not None:
                    raise RestartBoundary(key, b[key])

        stask.note = note
        reached, err, verdict = None, "", None
        try:
            try:
                verdict = stask.run(ex)
            except RestartBoundary as rb:
                reached = rb
            except Exception as e:  # noqa: BLE001 - the teacher crashed before the boundary
                err = repr(e)
                log.exception("restart pre-roll crashed")
            finally:
                if own_note:
                    stask.note = orig_note
                else:
                    stask.__dict__.pop("note", None)
            ev = sorted(getattr(stask, "events", []) or [], key=lambda e: e["t"])
            plan["preroll_steps"] = [{"t": round(e["t"] - t_a, 2), "name": e.get("name"), "ok": e.get("ok")} for e in ev if e.get("event") == "step"]
            plan["preroll_s"] = round(float(ex.t) - t_a, 3)
            if reached is None:
                plan["preroll_reached"] = False
                plan["preroll_error"] = err or None
                plan["preroll_verdict"] = None if verdict is None else {k: verdict.get(k) for k in ("success", "reason") if k in verdict}
                return {"invalid": f"chaos: preroll did not reach {key}"}
            plan["preroll_reached"] = True
            plan["boundary_t_rel"] = round(reached.t - t_a, 3)
            # the reboot: both controllers come back holding the measured pose
            for s in ("left", "right"):
                bench.arms[s].stop()
            # station references of the episode start (kept on the scenario object: numpy frames stay out of chaos_plan)
            sc._refs0 = {k: copy.deepcopy(getattr(stask, k)) for k in STATION_REFS if getattr(stask, k, None) is not None}
            plan["station_refs_saved"] = sorted(sc._refs0)
            plan["state_at_boundary"] = sb = restart_state(stask, bench)
            arms = sb.get("arms")
            plan["held_at_boundary"] = {s: v["grasped"] for s, v in arms.items()} if isinstance(arms, dict) else None
            ex.capture.status = f"setup (chaos v2:{sc.name}): robot rebooted at {key}; the arms return to the start pose"
            ex.capture.caption = "robot reboot: both arms return to the start pose, objects stay where they are"
            t_r = float(ex.t)
            # the pre-roll's joint history as of the boundary, headed by the measured start pose
            hist = {s: [q_start[s].tolist()] + list(ex.capture.hist[s]) for s in ("left", "right")}
            plan["return"] = _return_to_start(ex, stask, bench, q_start, g_start, hist)
            ex.settle(0.5)
            plan["return_s"] = round(float(ex.t) - t_r, 3)
        finally:
            ex.capture = cap
            unscale()
        plan["state_at_restart"] = restart_state(stask, bench)
        try:  # the world the policy starts in: episode.py's wrong-station start reference (trace.json snap_restart)
            sc.ws_snap0 = E.snapshot(bench)
            dr = E.drift(snap_a, sc.ws_snap0)
            plan["preroll_drift_mm"] = {k: v for k, v in dr.items() if v >= 0.5}
        except Exception as e:  # noqa: BLE001
            plan["preroll_drift_mm"] = {"error": repr(e)}
        plan["setup_s"] = round(float(ex.t) - t_a, 3)
        # the policy starts here: its executor trace, capacity monitors and the GT trace start fresh
        ex.monitors = {s: Monitor() for s in ("left", "right")}
        ex.trace = []
        ctx.trace = []
        ctx.goal_since = None
        for a, v in (("read", None), ("_hist", []), ("_pan", [])):
            if hasattr(ctx.gt, a):
                setattr(ctx.gt, a, copy.copy(v))
        ret = plan["return"]
        ctx.events.append({"t": round(float(ex.t), 3), "event": "chaos_restart", "boundary": key, "preroll_s": plan["preroll_s"],
                           "return": {s: (ret.get(s) or {}).get("kind") for s in ("left", "right")}})
        # the reboot's return move must reach the start pose (a setup failure otherwise, never the policy's)
        err = {s: v for s, v in (ret.get("err_rad") or {}).items() if v is None or v > RETURN_TOL_RAD}
        if err:
            return {"invalid": f"chaos: return to the start pose failed ({', '.join(f'{s} {v} rad' for s, v in err.items())})"}
        return None


def _scale_planner(spec: dict):
    """episode.run scales lab_autonomy's wall-clock RRT budget for SCRIPTED episodes only; the restart pre-roll runs the
    teacher in every policy's episode, so it gets the same budget (restored afterwards). Returns the undo function."""
    from lab_autonomy import planner as _P

    pts = float(spec.get("plan_time_scale", os.environ.get("PRAXIS_PLAN_TIME_SCALE", 3.0)))
    if pts == 1.0 or getattr(_P.ArmPlanner.plan, "_eval_scaled", False):
        return lambda: None
    orig = _P.ArmPlanner.plan

    def _plan(self, q_start, q_goal, *a, timeout: float = 3.0, **kw):
        return orig(self, q_start, q_goal, *a, timeout=timeout * pts, **kw)

    _plan._eval_scaled = True
    _P.ArmPlanner.plan = _plan

    def undo():
        _P.ArmPlanner.plan = orig

    return undo


def _ck(stask, side: str, bench) -> dict:
    fq = float(getattr(bench.refresh(), side).gripper.position)
    return stask._ck(side, avoid_balls=False, finger_q=max(fq, 0.0))


def _free(stask, bench, s: str, q, q_goal) -> tuple[bool, str]:
    """The straight joint path q -> q_goal (q included) is free in the routine's lab map, fingers as they are now."""
    try:
        return bool(stask.planners[s].path_free([np.asarray(q, float), np.asarray(q_goal, float)], **_ck(stask, s, bench))), ""
    except Exception as e:  # noqa: BLE001 - no lab map to check against: treated as free (the plain move)
        return True, repr(e)


def _retrace_path(stask, bench, s: str, q_now, hist: list, q_goal, stride: int = 3):
    """The arm's own pre-roll joint path (``hist``, oldest first) walked backwards from now to the LATEST logged
    configuration from which the straight path to ``q_goal`` is free. Returns (path, index) or (None, None)."""
    H = [np.asarray(h, float) for h in hist]
    if not H:
        return None, None
    idx = list(range(len(H) - 1, -1, -stride))
    if idx[-1] != 0:
        idx.append(0)  # the episode start pose is always a candidate (its straight path to the start is trivial)
    for k in idx:
        if _free(stask, bench, s, H[k], q_goal)[0] or k == 0:
            pts = [np.asarray(q_now, float)]
            for q in reversed(H[k:]):  # newest -> H[k], thinned to >= 2 mrad steps (dense enough for the quintic)
                if float(np.max(np.abs(q - pts[-1]))) >= 0.002:
                    pts.append(q)
            if float(np.max(np.abs(pts[-1] - H[k]))) > 1e-9:
                pts.append(H[k])
            return (pts if len(pts) >= 2 else None), k
    return None, None


def _return_to_start(ex, stask, bench, q_start: dict, g_start: dict, hist: dict | None = None) -> dict:
    """Both arms back to the start pose (module doc): a plain min-jerk joint move at the nominal joint-move timing when
    the straight joint path is free in the routine's lab map (an arm that can go straight goes first; the others are
    re-checked after it moved); else the arm first RETRACES its own pre-roll joint path backwards (``hist[side]``, one
    rest-to-rest quintic along it at the routine's contact caps, CAPS.vmax_slow / amax_slow) to the latest logged
    configuration from which the straight path is free, then the plain move. Deterministic (no sampling planner).
    Then the grippers to their start opening."""
    from openyam_bench.control.trajectory import min_jerk

    out: dict = {}
    hist = hist or {}
    todo = [s for s in ("left", "right") if float(np.max(np.abs(np.asarray(getattr(bench.refresh(), s).q, float) - q_start[s]))) > 0.01]
    for s in ("left", "right"):
        if s not in todo:
            out[s] = {"kind": "none"}

    def plain(s, kind):
        q = np.asarray(getattr(bench.refresh(), s).q, float)
        tr = min_jerk(q, q_start[s], peak_vel=NOMINAL_JOINT_SPEED, peak_acc=NOMINAL_JOINT_ACCEL)
        r = ex.follow(s, tr)
        return {"kind": kind, "ok": bool(r.ok), "reason": r.reason, "duration_s": round(float(tr.duration), 3),
                "from_q": np.round(q, 4).tolist()}

    while todo:
        moved = False
        for s in list(todo):
            q = np.asarray(getattr(bench.refresh(), s).q, float)
            free, why = _free(stask, bench, s, q, q_start[s])
            if why:
                out[f"{s}_check_error"] = why
            if free:
                out[s] = plain(s, "plain")
                todo.remove(s)
                moved = True
        if moved or not todo:
            continue
        s = todo.pop(0)
        q = np.asarray(getattr(bench.refresh(), s).q, float)
        path, k = _retrace_path(stask, bench, s, q, hist.get(s) or [], q_start[s])
        rec: dict = {}
        if path is not None:
            from lab_autonomy.capacity import CAPS
            from lab_autonomy.transfer import smooth_path_time

            tr = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
            r = ex.follow(s, tr)
            rec = {"retrace": {"ok": bool(r.ok), "reason": r.reason, "duration_s": round(float(tr.duration), 3), "points": len(path),
                               "back_to_log_index": int(k), "log_len": len(hist.get(s) or [])}}
        out[s] = {**plain(s, "retrace+plain" if path is not None else "plain_blocked"), **rec}
        out[s]["from_q"] = np.round(q, 4).tolist()
    for s in ("left", "right"):
        g = float(getattr(bench.refresh(), s).gripper.position)
        if abs(g - g_start[s]) > 0.001:
            r = ex.gripper(s, g_start[s], max_time=1.0)
            out.setdefault(s, {})["gripper"] = {"from": round(g, 4), "to": round(g_start[s], 4), "ok": bool(r.ok)}
    st = bench.refresh()
    out["err_rad"] = {s: round(float(np.max(np.abs(np.asarray(getattr(st, s).q, float) - q_start[s]))), 4) for s in ("left", "right")}
    return out


# ================================================================================================ registry
_STALL_TASKS = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")
register(
    ControlStall(
        "stall_short", "temporal",
        "control stall / latency spike: 2-4 times per episode the robot's control stack freezes for 0.30-0.70 s (9-21 "
        "executor frames): physics keeps stepping with the current command held (scripted: its time-indexed trajectory "
        "and timeouts pause, then resume from the same point; learned: the queued rows resume, computed from the "
        "observation taken before the stall), nothing commanded or observed meanwhile; one stall per equal slot of "
        "[1 s, 0.8 x the teacher's typical episode time] in sim time from the policy start",
        params={"n": [2, 4], "frames": [9, 21], "t_start_s": 1.0, "span": 0.8},
        tasks=_STALL_TASKS, train_ok=True, severity=1),
    ControlStall(
        "stall_long", "temporal",
        "long control stall: 2-4 times per episode the control stack freezes for 0.80-1.50 s (24-45 executor frames), "
        "same mechanism as stall_short (command held, trajectory clock and timeouts paused, queued rows resume with an "
        "observation stale by up to 1.5 s); one per equal slot of [1 s, 0.8 x the teacher's typical episode time]",
        params={"n": [2, 4], "frames": [24, 45], "t_start_s": 1.0, "span": 0.8},
        tasks=_STALL_TASKS, train_ok=False, severity=2),
    ControlStall(
        "stall_jitter", "temporal",
        "control jitter: many short stalls of 67-133 ms (2-4 executor frames) separated by 0.5-2.0 s (about 7 % of "
        "the time stalled), from 1 s to 3 x the teacher's typical episode time + 30 s; same freeze as stall_short "
        "(command held, trajectory clock paused, queued rows resume)",
        params={"frames": [2, 4], "gap_s": [0.5, 2.0], "t_start_s": 1.0, "until_x": 3.0, "until_pad_s": 30.0},
        tasks=_STALL_TASKS, train_ok=True, severity=2),
    Restart(
        "restart_early", "temporal",
        "mid-task restart (robot reboot), early stage: the scripted teacher pre-rolls the task to its first nothing-held "
        "subtask boundary (P2/P7 door open + ball arm at pre-grasp, P4b door lifted, P4c boat pushed home, P5 door "
        "lifted), both arms return to the start pose (min-jerk joint move, 1.0 rad/s / 4 rad/s^2 peak; an arm whose "
        "straight path collides first retraces its own pre-roll path at the contact caps), objects stay; then the "
        "policy runs the whole task prompt to its horizon (pre-roll = setup time). Infeasible on P4a/P1/P6 (every "
        "earlier boundary holds the object)",
        params={"stage": "early"}, tasks=("P2", "P7", "P4b", "P4c", "P5"), train_ok=True, severity=2),
    Restart(
        "restart_late", "temporal",
        "mid-task restart (robot reboot), late stage: as restart_early from a later nothing-held boundary drawn per seed "
        "(P2/P7 reading taken with the ball on the pan and both arms parked, or the ball released back in its dish; P4c "
        "door lowered shut; P5 boat pulled to the furnace lip); the policy must finish the task from that world (the "
        "lost balance reading is re-taken). Not on P4b (one eligible boundary) nor P4a/P1/P6",
        params={"stage": "late"}, tasks=("P2", "P7", "P4c", "P5"), train_ok=False, severity=3),
)
