"""One eval episode against a running lab Isaac server: same stage, same seed, same scenario setup, same chaos hooks
and the same ground-truth monitor for every policy.

    python -m learning.eval.episode --spec spec.json        (the batch driver writes the spec; see batch.py)

spec = {
  "task": "P4a", "policy": "scripted" | "praxis", "seed": 900003, "holdout_index": 3, "params": {...} | null,
  "chaos": null | {"name": "...", "params": {...}}, "target": "ws://127.0.0.1:8790",
  "praxis": {"url": "ws://<ip>:8001/ws", "checkpoint": "r0-base"}, "video": true, "out": "<dir>", "round": 0
}

Writes <out>/result.json (one row of the benchmark), <out>/trace.json (10 Hz ground-truth ball trace, events) and
<out>/episode.mp4 (hero + the policy's own camera, H.264 yuv420p faststart).

Timing: the twin runs PAUSED; every frame = 8 physics ticks (1/30 s at 240 Hz), stepped by the lab Executor for both
policies. Scripted: the station routine (lab_autonomy) runs to its own end and gives its robot verdict. Praxis: one
policy action per 1/fps (15 Hz -> held for 2 frames, as PolicyRunner sync="sim" did on openyam-bench), the model call
blocks with the sim paused (chunked execution, as on Runway's robots); the episode ends ``success_hold_s`` after the
ground-truth goal state is reached and held, or at the task horizon. Success: scripted = robot verdict AND ground
truth; Praxis = ground truth only (it has no internal verdict). Both: ground truth = the station's own GT score
(lab_autonomy, the GPU campaign's function), evaluated after the run.

T2 / T3 tasks (P1 P2 P7, P4b P4c P5 P6; tasks.TaskSpec gt_kind "routine"): the routine is praxis-data's
record_ep.make_task, the start pose sim.reset(seed, home=TASKS reset_home), the post-run settle 1.0 s and the scoring
record_ep's (tasks.judge: + setup_ok, + machine_ok for T3); a learned policy runs to the task horizon (no early stop) and
the referee takes the instrument reading the routine would have taken (tasks.RoutineGT). P4a is unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import sys
import time
import traceback
import types
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from . import tasks as T

log = logging.getLogger("learning.eval.episode")
REPO = T.REPO


def _git_rev() -> str | None:
    try:
        return json.loads((REPO / "REVISION.json").read_text()).get("repo_commit")
    except Exception:  # noqa: BLE001
        import subprocess

        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip() or None
        except Exception:  # noqa: BLE001
            return None


def _physx(target: str) -> dict:
    try:
        port = int(target.rsplit(":", 1)[1].split("/")[0])
        return json.loads(Path(f"/tmp/labrobots_physx_{port}.json").read_text())
    except Exception:  # noqa: BLE001
        return {}


def _simjoints(target: str) -> dict | None:
    """BAKEOFF A20: the arm-joint mode the episode's sim server applied (learning/vla/common/sim_joints.py)."""
    try:
        port = int(target.rsplit(":", 1)[1].split("/")[0])
        return json.loads(Path(f"/tmp/labrobots_simjoints_{port}.json").read_text())
    except Exception:  # noqa: BLE001
        return None


def _health(url: str) -> dict:
    """GET http://host:port/health of the Praxis bridge (checkpoint id, GPU)."""
    try:
        h = url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0] + "/health"  # ws or ws/<id>
        with urllib.request.urlopen(h, timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


class Ctx:
    """Everything the per-frame hook needs."""

    def __init__(self, bench, spec, gt, chaos, video, inset_cam: str | None):
        self.bench, self.spec, self.gt, self.chaos, self.video = bench, spec, gt, chaos, video
        self.inset_cam = inset_cam
        self.trace: list[dict] = []
        self.events: list[dict] = []
        self.t0 = None  # sim time the policy started (chaos event times are relative to it)
        self.goal_since: float | None = None
        self.chaos_fired: set = set()
        self.status = ""
        self.inset_img = None  # Praxis: the policy's latest exterior frame (shown as the video inset)
        self.probe = None  # LagProbe (spec "lag_probe": true)
        self.session = None  # Praxis bridge session-open reply
        self.hooks: list = []  # spec "hooks" (load_hooks): on_start / on_frame / on_action / after_policy
        self.stop_requested = False  # a hook's on_frame returned "stop": the learned-policy loop ends
        self.on_call_hooks: list = []  # vla: called after each server reply, before its first row runs

    def sample_gt(self, t: float) -> None:
        if isinstance(self.gt, T.RoutineGT):  # T2 / T3: positions + the referee's instrument reading (no goal region)
            self.trace.append(self.gt.sample(t, self.spec.get("_station_objects") or ()))
            return
        p = self.gt.ball()
        reg = self.gt.region(p)
        e = {"t": round(t, 3), "p": np.round(p, 4).tolist(), "lab": np.round(self.gt.lab(p), 4).tolist(), "region": reg}
        if hasattr(self.gt, "boat_mm"):
            e["boat_mm"] = round(self.gt.boat_mm(p), 1)
        e["st"] = self.station_positions()
        self.trace.append(e)
        # goal reached and at rest: in the goal region and < 1 mm displacement over the last 0.25 s
        if reg == getattr(self.gt, "goal_region", "boat"):
            old = [s for s in self.trace if t - 0.3 <= s["t"] <= t - 0.2]
            rest = bool(old) and np.linalg.norm(np.asarray(old[-1]["p"]) - p) < 0.001
            if rest and self.goal_since is None:
                self.goal_since = t
            elif not rest and self.goal_since is not None and t - self.goal_since < 0.3:
                self.goal_since = None
        else:
            self.goal_since = None

    def station_positions(self) -> dict:
        """Station objects' positions now (when did a nudge happen): props from the world, machines (the boat is one) as
        the median of their affordance frames' origins (as drift())."""
        names = self.spec.get("_station_objects") or ()
        out, mach = {}, []
        for name in names:
            try:
                out[name] = np.round(np.asarray(self.bench.world[name].pose.position, float), 5).tolist()
            except Exception:  # noqa: BLE001 - not a prop
                mach.append(name)
        if mach:
            try:
                ms = self.bench._l.run(self.bench.aio._t.request("machine.list"))
                for m in ms:
                    if m["id"] in mach and m["affordances"]:
                        P = np.array([np.array(a["T_world"])[:3, 3] for a in m["affordances"].values()])
                        out[m["id"]] = np.round(np.median(P, axis=0), 5).tolist()
            except Exception:  # noqa: BLE001
                pass
        return out

    def chaos_tick(self, t: float) -> None:
        c = self.chaos
        if c is None:
            return
        rel = t - self.t0 if self.t0 is not None else -1.0
        for i, ev in enumerate(getattr(c, "events", None) or []):
            ts, fn = ev[0], ev[1]
            if i not in self.chaos_fired and rel >= ts:
                self.chaos_fired.add(i)
                info = fn(self.bench)
                self.events.append({"t": round(t, 3), "event": "chaos", "index": i, "t_rel": round(rel, 3), "info": info})
        if hasattr(c, "tick"):  # absolute sim time, as praxis-data's recorder calls it
            info = c.tick(self.bench, t)
            if info:
                self.events.append({"t": round(t, 3), "event": "chaos_tick", "info": info})


class LagProbe:
    """Camera-lag measurement (spec ``lag_probe: true``): at every 15 Hz row (every 2nd executor frame, after the hero
    render, i.e. the Praxis action boundary) record the arm state and the Praxis views read EXACTLY as observe() does
    (2 flush renders, then each camera once), then the same views again after 4 more renders, then once more after 4
    more. Frames are stored as 208x130 grey. learning/eval/lagcheck.py estimates the lag per view."""

    CAMS = ("praxis_top", "praxis_wrist_l", "praxis_wrist_r", "top", "wrist_l", "wrist_r")

    def __init__(self, out: Path):
        self.out, self.t, self.q, self.imgs = out, [], [], {k: [] for k in ("eval", "plus4", "plus8")}

    @staticmethod
    def _small(rgb):
        from PIL import Image

        return np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., :3])).convert("L").resize((208, 130), Image.BILINEAR), dtype=np.uint8)

    def row(self, bench, ex) -> None:
        cams = [c for c in self.CAMS if c in bench.cameras.names]
        o = observe(bench, None, cams)
        self.t.append(float(o.get("t", ex.t)))
        self.q.append(np.asarray(o["observation.state"], float))  # state_names order (finger_joint1 first per arm)
        self.imgs["eval"].append(np.stack([self._small(o[f"observation.images.{c}"]) for c in cams]))
        for key in ("plus4", "plus8"):
            for _ in range(3):
                bench.cameras[cams[0]].read(encoding="raw")
            self.imgs[key].append(np.stack([self._small(bench.cameras[c].read(encoding="raw").rgb) for c in cams]))
        self.cams = cams

    def save(self) -> None:
        np.savez_compressed(self.out / "lag_probe.npz", t=np.array(self.t), q=np.array(self.q), cams=np.array(self.cams),
                            **{k: np.array(v) for k, v in self.imgs.items()})


def _t_sim(ex) -> float:
    """True sim time. ``ex.t`` unless a chaos v2 control stall (learning/chaos/v2/temporal.py) runs the executor on a
    control clock that pauses during stalls: then the true time is ``ex.t_sim`` (the referee's clock)."""
    return float(getattr(ex, "t_sim", ex.t))


def seed_kind(spec: dict, seed: int) -> str:
    """The seed's split for captions: training (< 900000), dev (900020-900049 or a dev spec), the frozen suites
    (910000+ chaos v2, 920000+ lab day, 930000+ film), else hold-out."""
    seed = int(seed)
    if seed < 900000:
        return "training"
    if spec.get("dev") or 900020 <= seed <= 900049:
        return "dev"
    for lo, name in ((930000, "film"), (920000, "lab-day"), (910000, "chaos-v2")):
        if seed >= lo:
            return name
    return "hold-out"


def load_hooks(spec: dict) -> list:
    """spec["hooks"] = ["package.module:factory", ...]; factory(spec) -> an object with any of on_start(ctx, bench, stask),
    before_policy(ctx, ex, stask) (after the start settle, before the policy clock starts; chaos v2 temporal: the restart
    pre-roll, the stall clock; a returned {"invalid": reason} skips the policy and invalidates the row), on_frame(ctx, ex,
    t) (every 30 Hz executor frame, every policy; return "stop" to end a learned-policy loop),
    on_action(ctx, obs, action) (learned policies, every action), after_policy(ctx, ex, stask) -> dict (before the settle
    and the score: e.g. a teacher take-over for DAgger). Bench / hold-out runs carry no hooks."""
    import importlib

    out = []
    for ref in spec.get("hooks") or []:
        mod, _, fn = str(ref).partition(":")
        out.append(getattr(importlib.import_module(mod), fn or "make_hook")(spec))
    return out


def make_capture(bench, ctx: Ctx):
    from lab_autonomy.executor import Capture

    class EvalCapture(Capture):
        def grab(self, ex) -> None:
            ctx.chaos_tick(ex.t)
            for h in ctx.hooks:
                if hasattr(h, "on_frame") and h.on_frame(ctx, ex, ex.t) == "stop":
                    ctx.stop_requested = True
            if self.n % 3 == 0:
                ctx.sample_gt(ex.t)
            if ctx.video is not None:
                cam = ctx.inset_cam or self.active_robot_cam or "top"
                hero = self.bench.cameras["hero"].read(encoding="raw").rgb
                if ctx.inset_img is not None:  # Praxis: the exact frame the policy saw last (no extra render)
                    inset = ctx.inset_img
                else:
                    inset = self.bench.cameras[cam].read(encoding="raw").rgb if cam in self.bench.cameras.names else None
                ctx.video.frame(ex.t, hero, inset, cam, caption=self.overlay.get("caption", ""), status=ctx.status)
            if ctx.probe is not None and self.n % 2 == 1:  # lag probe: a 15 Hz row exactly as the Praxis path reads it
                ctx.probe.row(self.bench, ex)
            self.n += 1

    return EvalCapture(bench, [], sink=None)


FINGER_OPEN_LIMIT_M = 0.044  # OpenYAM finger opening fully open (Anvil home); the sim reading sits at 0.044-0.045 there


def finger_overopen(frames: list[dict], tol_m: float = 0.006) -> dict | None:
    """Frames whose measured finger opening exceeds the fully-open limit by > tol (a physically impossible reading: the
    GPU mimic-finger joint blowing up, openyam-bench#1), per arm, and the max opening in mm. None without a trace."""
    if not frames or "left_g" not in frames[0]:
        return None
    out = {}
    for sd in ("left", "right"):
        g = [float(f[f"{sd}_g"]) for f in frames if f.get(f"{sd}_g") is not None]
        out[sd] = sum(1 for v in g if v > FINGER_OPEN_LIMIT_M + tol_m)
        out[f"{sd}_max_mm"] = round(1e3 * max(g), 1) if g else None
    out["frames"] = out["left"] + out["right"]
    out["max_mm"] = max([v for v in (out["left_max_mm"], out["right_max_mm"]) if v is not None], default=None)
    return out


def _rig(bench) -> dict:
    """Arm bases in the bench world (for offline FK of the trace: which link was where when a station object moved)."""
    try:
        return {s: list(bench.description.arms[s].base_pose) for s in ("left", "right")}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def snapshot(bench) -> dict:
    """Positions of every prop and every machine's affordance frames (live PhysX), bench world, m."""
    props = {}
    for p in bench.world.list():
        props[p.name] = np.asarray(p.pose.position, float)
    ms = bench._l.run(bench.aio._t.request("machine.list"))
    mach = {m["id"]: np.array([np.array(a["T_world"])[:3, 3] for a in m["affordances"].values()]) for m in ms if m["affordances"]}
    return {"props": props, "machines": mach}


def drift(a: dict, b: dict, skip: tuple = ()) -> dict:
    """mm moved per object between two snapshots. Machines: the median affordance displacement (a rigid move shifts all
    of them; one joint moving shifts only its own)."""
    out = {}
    for k, v in a["props"].items():
        if k in b["props"] and k not in skip:
            out[k] = round(1e3 * float(np.linalg.norm(b["props"][k] - v)), 2)
    for k, v in a["machines"].items():
        if k in b["machines"] and len(b["machines"][k]) == len(v):
            out[k] = round(1e3 * float(np.median(np.linalg.norm(b["machines"][k] - v, axis=1))), 2)
    return out


def exec_row(f: dict, pk) -> dict:
    """One compact executor frame of trace.json (30 Hz): joints, torques, grippers, the arm joints over the motor peak,
    and, when the frame carries them (lab_autonomy.executor.commanded: a server that publishes its targets), the
    COMMANDED arm position target and gripper target of that tick (<side>_q_cmd, <side>_g_cmd: additive keys, absent on
    old frames, so an old frame's row is unchanged)."""
    row = {"t": round(f["t"], 4), **{f"{sd}_q": np.round(f[f"{sd}_q"], 4).tolist() for sd in ("left", "right")},
           **{f"{sd}_tau": np.round(f[f"{sd}_tau"], 2).tolist() for sd in ("left", "right")},
           "left_g": round(float(f["left_g"]), 4), "right_g": round(float(f["right_g"]), 4),
           "over_peak": {sd: [j + 1 for j, v in enumerate(np.abs(np.asarray(f[f"{sd}_tau"], float)) > pk) if v] for sd in ("left", "right")}}
    for sd in ("left", "right"):
        if f.get(f"{sd}_q_cmd") is not None:
            row[f"{sd}_q_cmd"] = np.round(f[f"{sd}_q_cmd"], 4).tolist()
        if f.get(f"{sd}_g_cmd") is not None:
            row[f"{sd}_g_cmd"] = round(float(f[f"{sd}_g_cmd"]), 4)
    if f.get("contacts") is not None:   # opt-in contact trace (LAB_CONTACT_TRACE=1): the frame's robot-link pairs
        row["contacts"] = f["contacts"]
        row["contact_steps"] = int(f.get("contact_steps", 0))
    if f.get("props") is not None:   # opt-in contact trace, 10 Hz: listed props' bench-world positions
        row["props"] = f["props"]
    return row


def over_peak_frames(trace: list[dict]) -> dict:
    """Frames (1/30 s) in which any joint's measured |torque| exceeded the motor's rated PEAK torque (the lab capacity
    model, lab_autonomy.capacity.ARM_CAPACITY), per arm: one contact metric computed identically for every policy."""
    from lab_autonomy.capacity import ARM_CAPACITY

    peak = np.asarray(ARM_CAPACITY.peak, float)
    out = {}
    for s in ("left", "right"):
        out[s] = int(sum(bool(np.any(np.abs(np.asarray(f[f"{s}_tau"], float)) > peak)) for f in trace))
    return out


BLOWUP_FINGER_M = 1.0  # a finger reading past 1 m (open limit 0.044 m) = the solver diverged (BAKEOFF A3)
PRECURSOR_WINDOW_S = 2.0
PRECURSOR_GAP_S = 0.1


def prior_rows(spec: dict) -> list:
    """Earlier attempts of this episode: batch.run_one keeps a re-run's row as result_infra_<k>.json (same batch) and a
    resumed batch as result_retry_<ts>.json; both count for the A2 / A3 'second time on this episode' rules."""
    d = Path(spec.get("out") or ".")
    return sorted(d.glob("result_retry_*.json")) + sorted(d.glob("result_infra_*.json"))


def sim_blowup(trace: list[dict]) -> dict | None:
    """BAKEOFF A3: the first executor frame (30 Hz) whose robot state is non-finite or whose finger reading is past
    BLOWUP_FINGER_M (the sim diverged), and whether the policy's own motion preceded it: in the PRECURSOR_WINDOW_S
    before, any joint's measured |torque| over the motor's rated peak or |joint speed| over its no-load speed
    (lab_autonomy.capacity.ARM_CAPACITY). No precursor = likely the GPU finger artifact (openyam-bench#1). None if
    the sim never diverged."""
    from lab_autonomy.capacity import ARM_CAPACITY

    first = None
    for i, f in enumerate(trace):
        vals = [*f.get("left_q", []), *f.get("right_q", []), f.get("left_g", 0.0) or 0.0, f.get("right_g", 0.0) or 0.0]
        a = np.asarray(vals, float)
        if not np.all(np.isfinite(a)):
            first, kind = i, "non-finite state"
            break
        if max(abs(float(f.get("left_g") or 0.0)), abs(float(f.get("right_g") or 0.0))) > BLOWUP_FINGER_M:
            first, kind = i, f"finger reading > {BLOWUP_FINGER_M} m"
            break
    if first is None:
        return None
    # the divergence's onset: walk back over the contiguous frames whose finger is already past its open limit
    over = FINGER_OPEN_LIMIT_M + 0.006

    def g_over(f):
        g = [f.get("left_g"), f.get("right_g")]
        return any(x is not None and (not np.isfinite(float(x)) or abs(float(x)) > over) for x in g)

    onset = first
    while onset > 0 and g_over(trace[onset - 1]):
        onset -= 1
    t1 = float(trace[onset]["t"])
    # the precursor window ends PRECURSOR_GAP_S before the onset: the divergence's own first frame can show in the
    # torque one frame before the finger (a lone 28x spike out of a steady hold is the artifact, not the policy)
    win = [f for f in trace[:onset] if t1 - PRECURSOR_WINDOW_S <= float(f["t"]) < t1 - PRECURSOR_GAP_S]
    peak, vmax = np.asarray(ARM_CAPACITY.peak, float), np.asarray(ARM_CAPACITY.no_load_speed, float)
    tau_over, speed_over = [], []
    for s in ("left", "right"):
        for f in win:
            tau = np.abs(np.asarray(f[f"{s}_tau"], float))
            if np.any(tau > peak):
                tau_over.append({"arm": s, "t": round(float(f["t"]), 3), "ratio": round(float(np.max(tau / peak)), 2)})
                break
        for f0, f1 in zip(win, win[1:]):
            dt = float(f1["t"]) - float(f0["t"])
            if dt <= 0:
                continue
            v = np.abs(np.asarray(f1[f"{s}_q"], float) - np.asarray(f0[f"{s}_q"], float)) / dt
            if np.any(v > vmax):
                speed_over.append({"arm": s, "t": round(float(f1["t"]), 3), "ratio": round(float(np.max(v / vmax)), 2)})
                break
    return {"t": round(t1, 3), "frame": onset, "diverged_t": round(float(trace[first]["t"]), 3), "kind": kind,
            "precursor": bool(tau_over or speed_over),
            "torque_over_peak": tau_over, "speed_over_no_load": speed_over, "window_s": [PRECURSOR_WINDOW_S, PRECURSOR_GAP_S]}


def bench_frame_log(ex) -> list[dict]:
    """The bench's own copy of every executor frame's state row (t, q, tau, gripper), for the metrics (BAKEOFF A4).
    ``Executor.trace`` is not a complete log: ``Executor.gripper`` (the scripted routine's gripper command) starts a new
    list on every call (a debugging leftover in the controls layer), so a scripted row's trace held only the frames
    after its last gripper command. This wraps ``ex.frame`` (installed before any hook wraps it, so a hook that runs
    several frames per call is still seen frame by frame) and keeps each frame's row; ``ex.trace`` itself is untouched
    (the routine reads it)."""
    log_: list[dict] = []
    orig = ex.frame

    def frame(*a, **k):
        out = orig(*a, **k)
        tr = ex.trace
        if tr and isinstance(tr[-1], dict) and "left_q" in tr[-1] and (not log_ or tr[-1] is not log_[-1]):
            log_.append(tr[-1])
        return out

    ex.frame = frame
    return log_


def chaos_module(name: str):
    """v1 (frozen, learning.chaos) or v2 ('v2:<name>', the hell suite, learning.chaos.v2): same hook interface."""
    import importlib

    return importlib.import_module("learning.chaos.v2" if str(name).startswith("v2:") else "learning.chaos")


def load_chaos(c: dict | None, task: str | None = None):
    if not c:
        return None
    mod = chaos_module(c["name"])
    sc = mod.SCENARIOS[c["name"].split(":", 1)[1] if c["name"].startswith("v2:") else c["name"]]
    if hasattr(mod, "instantiate"):  # v2: a fresh object per episode, task-aware
        return mod.instantiate(sc, c.get("params"), task=task)
    return sc(**(c.get("params") or {})) if isinstance(sc, type) else sc


def chaos_params(chaos, params: dict | None) -> tuple[dict | None, dict | None]:
    """(overrides, effective params) exactly as praxis-data's runner: ov = scen.server_overrides(params) (also sets the
    scenario's per-episode plan, so it is called again in this process), p_eff = chaos.apply_overrides(params, ov)."""
    if chaos is None or params is None:
        return None, params
    import importlib

    mod = importlib.import_module(getattr(chaos, "_module", None) or "learning.chaos")
    ov = chaos.server_overrides(params) if hasattr(chaos, "server_overrides") else None
    return ov, mod.apply_overrides(params, ov)


def judge_routine(task: T.TaskSpec, stask, policy: str, verdict: dict, gts: dict, setup_info: dict, dr: dict, err: str) -> dict:
    """T2 / T3 scoring: the station shifts the way record_ep gates them (randomize.machine_shifts after the score, for
    tasks with max_machine_shift_mm), then tasks.judge (record_ep's is_episode_successful rules + strict + failure mode)."""
    shifts, sh_info = {}, {}
    if task.max_machine_shift_mm is not None:
        try:
            shifts, sh_info = T.randomizer().machine_shifts(task.rz_key, stask, gts)
        except Exception as e:  # noqa: BLE001 - no shift measured = the gate fails (None), as record_ep
            shifts, sh_info = {"error": None}, {"error": repr(e)}
    J = T.judge(task, policy, verdict=verdict or {}, gt=gts, setup=setup_info or {}, shifts=shifts, drift_mm=dr, err=err,
                cfg=getattr(stask, "cfg", None))
    if sh_info:
        J["machine_shift_info_mm"] = sh_info
    return J


# ---------------------------------------------------------------------------------------------- policies
def make_praxis(bench, task: T.TaskSpec, pcfg: dict, params: dict | None, seed: int):
    """praxis-train's learning.praxis.policy (LabPraxisPolicy: openyam_bench PraxisPolicy + lab defaults, raw frames to
    the bridge, the checkpoint's camera mapping). Cameras: with hold-out params and the primary mapping, praxis-data's
    randomize.praxis_cameras_jittered(bench, params) (the exact views the demos were recorded with: 832x520 rendered,
    fed at 416x260); else learning.praxis.policy.add_cameras(bench, mapping)."""
    from learning.praxis import policy as LP  # praxis-train

    url, mapping = pcfg["url"], pcfg.get("mapping", "primary")
    rz = T.randomizer()
    if params is not None and mapping == "primary" and rz is not None and hasattr(rz, "praxis_cameras_jittered"):
        rz.praxis_cameras_jittered(bench, params)
        cams = "randomize.praxis_cameras_jittered"
    else:
        LP.add_cameras(bench, mapping)
        cams = f"learning.praxis.policy.add_cameras({mapping})"
    pol = LP.make_policy(task.name, bench.description, url=url, mapping=mapping, seed=seed)
    prompt = getattr(pol, "prompt", "") or task.prompt
    return pol, prompt, f"learning.praxis.policy.make_policy mapping={mapping}; cameras {cams}"


def make_vla(bench, task: T.TaskSpec, vcfg: dict, seed: int):
    """Any vla-policy/1 model server (learning/vla/common/protocol.md) through the bench's reference client
    (learning/eval/vla_client.py): the cell's own cameras top / wrist_l / wrist_r at 416x260, lag 0 (eval.read_cams sync),
    rig20 state, absolute eef20 (bench IK) or joints14 actions. A praxis-bridge/1 server gets LabPraxisPolicy unchanged."""
    from .vla_client import make_vla_policy

    pol = make_vla_policy(task.name, bench.description, url=vcfg["url"], checkpoint=vcfg.get("checkpoint"), seed=seed)
    return pol, getattr(pol, "prompt", "") or task.prompt, "learning.eval.vla_client (vla-policy/1); cell cameras top/wrist_l/wrist_r 416x260 lag 0"


def run_vla(bench, ex, ctx: Ctx, pol, task: T.TaskSpec, seed: int, horizon_s: float | None, episode: str) -> dict:
    """The vla-policy/1 loop: one action per 30 Hz executor frame; the cameras are rendered only on the frames the server
    will see (``pol.needs_images()``), else the state alone is read. Chunked execution (the sim is paused while the server
    computes). Same early stop as Praxis (P4a goal held), same horizon."""
    cams = list(pol.camera_names)
    pol.reset(seed=seed, episode=episode)
    ctx.session = getattr(pol, "opened", None)
    want = (ctx.spec.get("vla") or {}).get("checkpoint")
    got = (ctx.session or {}).get("checkpoint_id")
    if want and got and got != want:
        raise RuntimeError(f"bridge session serves {got}, planned {want}")
    if ctx.on_call_hooks:
        pol.on_call = lambda i, rec: [h(i, rec) for h in ctx.on_call_hooks]
    t_end = ex.t + float(horizon_s or task.horizon_s)
    n_act, why, n_img = 0, "horizon", 0
    try:
        why, n_act, n_img = _vla_loop(bench, ex, ctx, pol, task, cams, t_end)
    finally:
        # the summary and chunk log also when the loop raised (SimBlowup, IKRunaway, a lost connection): the served
        # identity (A3's second blow-up is a scored row, which needs it) and the chunks up to the failure
        _vla_collect(ctx, pol)
    return {"end": why, "actions": n_act, "image_rows": n_img, "cameras": cams, "frames_per_action": 1,
            "obs_frames": getattr(bench, "__dict__", {}).get("_eval_read_stats"), **ctx.vla_summary}


def _vla_loop(bench, ex, ctx: Ctx, pol, task: T.TaskSpec, cams: list, t_end: float):
    n_act, why, n_img = 0, "horizon", 0
    while ex.t < t_end:
        if pol.needs_images():
            obs = observe(bench, pol, cams)
            ctx.inset_img = obs.get(f"observation.images.{cams[0]}")
            n_img += 1
        else:
            obs = bench.observe(images=False)
            obs["observation.state"] = np.asarray(obs["observation.state"], dtype=np.float32)
        a = np.asarray(pol.select_action(obs), float).reshape(-1)
        for h in ctx.hooks:
            if hasattr(h, "on_action"):
                h.on_action(ctx, obs, a)
        bench.act(a)
        n_act += 1
        ex.frame()
        if ctx.goal_since is not None and _t_sim(ex) - ctx.goal_since >= task.success_hold_s:
            why = "goal_held"
            break
        if ctx.stop_requested:
            why = "hook_stop"
            break
    return why, n_act, n_img


def _vla_collect(ctx: Ctx, pol) -> None:
    try:
        out = pol.summary()
    except Exception as e:  # noqa: BLE001
        out = {"summary_error": repr(e)}
    ctx.vla_summary = out
    ctx.served = dict(out.get("served") or {})
    # every model call's executed rows as the bench used them (diagnostics only, never scored): eef20 as sent (or the FK
    # of joints14 rows) and the joint targets the bench commanded (after IK / unwrap), per chunk
    ctx.chunk_log = [{"index": c.index, "tick": c.tick, "t": round(c.tick / __import__("learning.vla.common.protocol", fromlist=["EXECUTOR_HZ"]).EXECUTOR_HZ, 3), "space": c.space, "rows": c.rows,
                      "executed": c.executed, "action_hz": c.action_hz, "subtask": c.subtask,
                      "ik_err_mm": None if c.ik_err_mm is None else np.round(np.asarray(c.ik_err_mm, float), 3).tolist(),
                      "eef20": None if c.eef20 is None else np.round(np.asarray(c.eef20, float), 5).tolist(),
                      "joints14": (np.round(np.asarray(c.extra["joints14"], float), 5).tolist() if "joints14" in (c.extra or {}) else None)}
                     for c in getattr(pol, "chunks", []) if hasattr(c, "tick")]
    try:
        pol.close()
    except Exception:  # noqa: BLE001
        pass


class HoldPolicy:
    """Harness check / floor baseline: holds the start pose (no motion). Same loop, cameras and scoring as Praxis."""

    fps = 15.0
    task = "hold the start pose"

    def __init__(self, cams=("top",)):
        self.camera_names = list(cams)
        self.q = None
        self.chunks = []

    def reset(self, **_):
        self.q = None

    def select_action(self, obs):
        if self.q is None:
            self.q = np.asarray(obs["observation.state"], float).copy()
        return self.q

    def close(self):
        pass


def policy_cams(bench, pol) -> list[str]:
    if hasattr(pol, "camera_names"):
        return list(pol.camera_names)
    names = set(bench.cameras.names)
    out = []
    for key, cand in getattr(pol, "cameras", {}).items():
        c = next((n for n in cand if n in names), None)
        if c:
            out.append(c)
    return out


def observe(bench, pol, cams: list[str], discard: int = 2) -> dict:
    """The policy's observation. praxis-train's ``pol.observe(bench)`` wins (it must match training); else state +
    its cameras, each read ``discard`` extra times first: a paused twin's RTX sensors lag 1-2 renders on GPU
    (lab_autonomy.transfer.Transfer.read_fresh), and the scripted routine gets fresh frames too."""
    if hasattr(pol, "observe"):
        return pol.observe(bench)
    obs = bench.observe(images=False)
    obs["observation.state"] = np.asarray(obs["observation.state"], dtype=np.float32)
    if getattr(bench, "_eval_read_cams", None) is not False:
        # learning/eval/serve_eval.py eval.read_cams mode=sync: renders at the current tick until every view's frame
        # time (rpFabricTime) equals the PhysX sim time, i.e. the frame shows THIS instant (praxis-data's root cause:
        # an RTX annotator hands a render's frame over only some renders later). Lag ticks per row land in result.json
        try:
            r = bench._l.run(bench.aio._t.request("eval.read_cams", names=list(cams), mode="sync"))
            bench._eval_read_cams = True
            st = bench.__dict__.setdefault("_eval_read_stats", {"rows": 0, "renders": 0, "lag_ticks": {}})
            st["rows"] += 1
            st["renders"] += int(r.get("renders") or 0)
            for c, v in (r.get("lag_ticks") or {}).items():
                h = st["lag_ticks"].setdefault(c, {})
                h[str(v)] = h.get(str(v), 0) + 1
            for c in cams:
                obs[f"observation.images.{c}"] = np.asarray(r["frames"][c])
            obs["task"] = getattr(pol, "task", "")
            return obs
        except Exception:  # noqa: BLE001 - older server: per-camera reads
            if getattr(bench, "_eval_read_cams", None):
                raise
            bench._eval_read_cams = False
    # every camera read is one full app.update (all render products), and the lag is in renders, not per camera:
    # ``discard`` renders flush it for every camera, then each camera is read once (fresh)
    for k, c in enumerate(cams):
        for _ in range(discard if k == 0 else 0):
            bench.cameras[c].read(encoding="raw")
        obs[f"observation.images.{c}"] = bench.cameras[c].read(encoding="raw").rgb
    obs["task"] = getattr(pol, "task", "")
    return obs


def run_praxis(bench, ex, ctx: Ctx, pol, task: T.TaskSpec, prompt: str, seed: int, horizon_s: float | None = None) -> dict:
    cams = policy_cams(bench, pol)
    fpa = max(1, int(round(30.0 / float(getattr(pol, "fps", 15.0)))))  # frames per action
    opened = []
    cl = getattr(pol, "client", None)
    if cl is not None and hasattr(cl, "open"):  # keep the bridge's session-open reply (which checkpoint served it)
        orig = cl.open

        def _open(*a, **k):
            out = orig(*a, **k)
            opened.append({k_: v for k_, v in (out or {}).items() if isinstance(v, (str, int, float, bool, dict, list, type(None)))})
            return out

        cl.open = _open
    served = ctx.served = {}  # (checkpoint_id, adapters_sha256) -> number of step results that carried it
    if cl is not None and hasattr(cl, "step"):
        orig_step = cl.step

        def _step(*a, **k):
            out = orig_step(*a, **k)
            key = f"{out.get('checkpoint_id')}|{out.get('adapters_sha256')}"
            served[key] = served.get(key, 0) + 1
            return out

        cl.step = _step
    try:
        pol.reset(prompt=prompt, seed=seed)
    except TypeError:
        pol.reset()
    ctx.session = opened[0] if opened else None
    want = (ctx.spec.get("praxis") or {}).get("checkpoint")
    got = (ctx.session or {}).get("checkpoint_id")
    if want and got and got != want:
        raise RuntimeError(f"bridge session serves {got}, planned {want}")
    t_end = ex.t + float(horizon_s or task.horizon_s)
    n_act, why = 0, "horizon"
    while ex.t < t_end:
        obs = observe(bench, pol, cams)
        if cams and f"observation.images.{cams[0]}" in obs:
            ctx.inset_img = obs[f"observation.images.{cams[0]}"]
        a = np.asarray(pol.select_action(obs), float).reshape(-1)
        for h in ctx.hooks:
            if hasattr(h, "on_action"):
                h.on_action(ctx, obs, a)
        bench.act(a)
        n_act += 1
        for _ in range(fpa):
            ex.frame()
        if ctx.goal_since is not None and _t_sim(ex) - ctx.goal_since >= task.success_hold_s:
            why = "goal_held"
            break
        if ctx.stop_requested:
            why = "hook_stop"
            break
    chunks = getattr(pol, "chunks", []) or []
    rtt = [c.rtt_s for c in chunks if getattr(c, "rtt_s", None)]
    ik = [float(np.max(c.ik_err_mm)) for c in chunks if getattr(c, "ik_err_mm", None) is not None and np.size(c.ik_err_mm)]
    try:
        pol.close()
    except Exception:  # noqa: BLE001
        pass
    return {"end": why, "actions": n_act, "calls": len(chunks), "session": ctx.session, "served": dict(ctx.served),
            "obs_frames": getattr(bench, "__dict__", {}).get("_eval_read_stats"), "rtt_mean_s": round(float(np.mean(rtt)), 3) if rtt else None,
            "ik_err_mm_max": round(max(ik), 2) if ik else None, "cameras": cams, "frames_per_action": fpa}


# ---------------------------------------------------------------------------------------------- policy plugins
# Other benches add policies without editing this file (learning/arch): spec "plugin": "<module>" is imported, and the
# module registers POLICIES["<policy prefix>"] = obj with make(bench, task, spec, seed) -> (pol, prompt, row_fields)
# (called where make_praxis is, before sim.reset), run(bench, ex, ctx, pol, task, prompt, seed, horizon_s) -> dict (the
# policy loop, as run_praxis), title(spec) -> str (video) and finish(row, stask) -> row (its own verdict fields).
# No plugin in the spec: nothing changes for scripted / praxis / vla / hold.
POLICIES: dict = {}


def plugin_for(spec: dict):
    if not spec.get("plugin"):
        return None
    import importlib

    importlib.import_module(spec["plugin"])
    return next((v for k, v in POLICIES.items() if spec["policy"].startswith(k)), None)


# ---------------------------------------------------------------------------------------------- main
def run(spec: dict) -> dict:
    import openyam_bench as yam

    from lab_autonomy.executor import Executor

    t_wall = time.monotonic()
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    task = T.get(spec["task"])
    seed = int(spec["seed"])
    cfg = yaml.safe_load(open(REPO / task.config))
    physx = _physx(spec["target"])
    vcfg = spec.get("vla") or {}
    row = {"round": spec.get("round"), "tier": task.tier, "task": task.name,
           "policy": f"vla:{vcfg.get('model', 'x')}" if spec["policy"] == "vla" else spec["policy"],
           "checkpoint": ((spec.get("praxis") or {}).get("checkpoint") if spec["policy"] == "praxis"
                          else vcfg.get("checkpoint") if spec["policy"] == "vla" else "lab_autonomy"),
           "model": vcfg.get("model") if spec["policy"] == "vla" else None,
           **{k: spec[k] for k in ("suite", "family", "labday") if spec.get(k) is not None},
           "condition": (spec.get("chaos") or {}).get("name") or "nominal", "chaos_params": (spec.get("chaos") or {}).get("params"),
           "seed": seed, "holdout_index": spec.get("holdout_index"), "stage": spec.get("stage") or task.stage, "server_env": spec.get("server_env"), "server_script": spec.get("server_script"),
           "params_sha": hashlib.sha256(json.dumps(spec.get("params"), sort_keys=True, default=str).encode()).hexdigest()[:12] if spec.get("params") else None,
           "harness_commit": _git_rev(), "physx_device": physx.get("physx_device"), "physx_hz": physx.get("physx_hz"),
           "physx_scene": physx.get("scene_effective"), "repo_commit": physx.get("repo_commit"), "assets_dirty": physx.get("assets_dirty"),
           "sim_joints": _simjoints(spec["target"])}
    valid, invalid = True, ""
    sc = physx.get("scene_effective") or {}
    if physx.get("physx_device") != "cuda:0" or str(sc.get("physxScene:enableGPUDynamics")) != "True" or str(sc.get("physxScene:broadphaseType")) != "GPU":
        valid, invalid = False, f"server not on the authored GPU scene: {physx.get('physx_device')} {sc}"
    bench = yam.connect(spec["target"], timeout=120)
    boot_info = bench.sim.pause()
    if os.environ.get("LAB_BOOT"):  # jane-hegemon D109 rule 2 (learning/eval/batch.py boot_args): what the lane asked for and
        # what the server did: the physics steps it ran before this pause (0 for a paused boot; a free run otherwise)
        row["lane_boot"] = os.environ["LAB_BOOT"]
        row["boot_steps"] = (boot_info or {}).get("steps") if isinstance(boot_info, dict) else None
    chaos = load_chaos(spec.get("chaos"), task=task.name)
    # scripted planner budget: lab_autonomy's RRT budget is timeout x planner.ITERS_PER_S iterations (deterministic since
    # 2026-11-14; before, a WALL-clock timeout gave a loaded box fewer iterations: praxis-data, a3941f4). x3 as the
    # recorder's plan_time_scale. Sim time is paused while it plans, so scaling the budget changes no physics or timing;
    # a search that finishes within budget is unchanged.
    pts = float(spec.get("plan_time_scale", os.environ.get("PRAXIS_PLAN_TIME_SCALE", 3.0)))
    if spec["policy"] == "scripted" and pts != 1.0:
        from lab_autonomy import planner as _P

        if not getattr(_P.ArmPlanner.plan, "_eval_scaled", False):
            _orig_plan = _P.ArmPlanner.plan

            def _plan(self, q_start, q_goal, *a, timeout: float = 3.0, **kw):
                return _orig_plan(self, q_start, q_goal, *a, timeout=timeout * pts, **kw)

            _plan._eval_scaled = True
            _P.ArmPlanner.plan = _plan
    row["plan_time_scale"] = pts if spec["policy"] == "scripted" else None
    stask = task.scripted_task(bench, cfg, spec.get("stage"), seed=seed)  # built for both policies (setup functions take it; GT config lives on it)
    pol = prompt = None
    if spec["policy"] == "hold":
        pol, prompt = HoldPolicy(), "hold"
        row["checkpoint"] = "hold"
    if spec["policy"] == "praxis":
        pol, prompt, adapter = make_praxis(bench, task, spec["praxis"], spec.get("params"), seed)
        row["praxis_adapter"], row["prompt"] = adapter, prompt
        row["praxis_health"] = getattr(pol, "health", None) or _health(spec["praxis"]["url"])
        h, want = row["praxis_health"] or {}, spec["praxis"].get("checkpoint")
        bank = next((h[k] for k in ("bank", "checkpoints", "adapters", "loaded") if k in h), None)
        bank_ids = set(bank) if isinstance(bank, (list, dict)) else set()
        if isinstance(bank, list) and bank and isinstance(bank[0], dict):
            bank_ids = {b.get("checkpoint_id") or b.get("id") for b in bank}
        if want and want != h.get("checkpoint_id") and want not in bank_ids:
            valid, invalid = False, f"bridge has {h.get('checkpoint_id')} / bank {sorted(map(str, bank_ids))}, spec says {want}"
    if spec["policy"] == "vla":
        pol, prompt, adapter = make_vla(bench, task, vcfg, seed)
        row["vla_adapter"], row["prompt"] = adapter, prompt
        row["vla_health"] = getattr(pol, "health", None) or _health(vcfg["url"])
        row["subtasks"] = getattr(pol, "subtasks", None)
        h, want = row["vla_health"] or {}, vcfg.get("checkpoint")
        ck = h.get("checkpoints") if isinstance(h.get("checkpoints"), dict) else {}
        if want and want not in ck:
            valid, invalid = False, f"server /health has checkpoints {sorted(ck)}, spec says {want}"
    plug = plugin_for(spec)
    if plug is not None:
        pol, prompt, extra = plug.make(bench, task, spec, seed)
        row.update(extra or {})
    from openyam_bench.geometry import Pose

    from lab_autonomy.phase import station_cams
    from lab_autonomy.run_transfer import look_at_optical, warm_camera

    video = None
    if spec.get("video", True):
        W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
        c = station_cams(task.station)["hero"]
        if "hero" not in bench.cameras.names:
            eye, tgt = (W_S @ np.array([*c["eye"], 1.0]))[:3], (W_S @ np.array([*c["target"], 1.0]))[:3]
            hw, hh = spec.get("hero_size") or (1280, 720)  # referee-only camera; 720p render (the GPU is render-bound), 1080p video
            bench.cameras.add("hero", mount="world", pose=look_at_optical(eye, tgt), width=int(hw), height=int(hh), hfov_deg=float(c["hfov_deg"]), fps=30, depth=False)
    if spec.get("lag_probe") and spec["policy"] == "scripted":  # the Praxis views, nominal, as for a Praxis episode
        rzm = T.randomizer()
        if spec.get("params") is not None and rzm is not None and hasattr(rzm, "praxis_cameras_jittered"):
            rzm.praxis_cameras_jittered(bench, spec["params"])
        else:
            from learning.praxis import policy as LP

            LP.add_cameras(bench, "primary")
    # an RTX camera gets its render product (rendered on EVERY app.update) on its first read: a learned-policy episode
    # creates only the policy's views + the referee hero view, so the lab's own cameras (scripted perception) cost nothing
    need = list(bench.cameras.names)
    if pol is not None and spec["policy"] != "scripted":
        need = [c for c in bench.cameras.names if c in set(policy_cams(bench, pol)) | {"hero"}]
        row["rendered_cams"] = need
    for cname in need:
        warm_camera(bench, cname)
    bench.sim.reset(seed, home=bool(task.reset_home))  # randomize.TASKS reset_home, as record_ep (P4a / T3: False; P1: True)
    rz = T.randomizer()
    ov, p_eff = chaos_params(chaos, spec.get("params"))
    row["chaos_overrides"] = ov
    if p_eff is not None and hasattr(task, "apply_params"):  # the task's own runtime setup (learning/arch tasks_ext)
        setup_info = task.apply_params(bench, stask, p_eff) or {}
    elif p_eff is not None:
        if rz is None or not hasattr(rz, "apply"):
            raise RuntimeError("hold-out params given but learning.data.randomize.apply is missing")
        setup_info = rz.apply(bench, stask, p_eff) or {}
    else:
        setup_info = task.default_setup(bench, stask, np.random.default_rng(seed))
    row["setup"] = setup_info
    if chaos is not None and hasattr(chaos, "setup"):  # the same calls as praxis-data's reference runner (record_ep.py)
        scenario_rng = chaos_module(spec["chaos"]["name"]).scenario_rng
        row["chaos_setup"] = chaos.setup(bench, stask, scenario_rng(spec["chaos"]["name"] + ":run", seed), p_eff or {})
    if task.routine:  # T2 / T3: the routine's own score() (chaos.before_score(stask) runs once, before it, as record_ep)
        gt = task.gt_monitor(bench, None, stask, spec["policy"])
    else:
        gt_cfg = copy.deepcopy(cfg)
        if chaos is not None and hasattr(chaos, "before_score"):  # GT geometry the scenario scores with (true ball size)
            try:
                chaos.before_score(types.SimpleNamespace(cfg=gt_cfg, bench=None))
            except Exception:  # noqa: BLE001
                pass
        gt = task.gt_monitor(bench, gt_cfg)
    if spec.get("video", True):
        who = ("Scripted lab autonomy (lab_autonomy, GPU campaign code)" if spec["policy"] == "scripted"
               else f"{vcfg.get('label') or vcfg.get('model')}, checkpoint {row['checkpoint']}" if spec["policy"] == "vla"
               else f"Praxis-1, checkpoint {row['checkpoint']}")
        who = plug.title(spec) if plug is not None else who
        from .video import EpisodeVideo

        video = EpisodeVideo(out / "episode.mp4", title=f"{task.title}: {who}",
                             subtitle=f"{task.tier} · {seed_kind(spec, seed)} seed {seed} · condition: {row['condition']} · GPU PhysX {row['physx_device']} {row['physx_hz']} Hz")
    inset = None if spec["policy"] == "scripted" else (list(getattr(pol, "camera_names", None) or ["praxis_top"])[0])
    row["horizon_s"] = None if spec["policy"] == "scripted" else float(spec.get("horizon_s") or task.horizon_s)
    spec["_station_objects"] = list(task.station_objects)
    ctx = Ctx(bench, spec, gt, chaos, video, inset)
    if spec.get("lag_probe"):
        ctx.probe = LagProbe(out)
    ctx.hooks = load_hooks(spec)
    if chaos is not None and hasattr(chaos, "hooks"):  # chaos v2 scenarios may add hooks (latency spikes, pre-roll)
        ctx.hooks += list(chaos.hooks(spec) or [])
    for h in ctx.hooks:
        if hasattr(h, "on_start"):
            h.on_start(ctx, bench, stask)
    row["hooks"] = [getattr(h, "name", type(h).__name__) for h in ctx.hooks] or None
    cap = make_capture(bench, ctx)
    cap.active_robot_cam = task.scripted_inset
    ex = Executor(bench, capture=cap)
    # jane-hegemon D99 note 17: the re-squeeze fix, only where the stage's root layer asks for it (lineage-10 world key)
    from lab_autonomy.executor import stage_resqueeze  # noqa: PLC0415
    ex.resqueeze = stage_resqueeze(spec.get("stage") or task.stage)
    ex_log = bench_frame_log(ex)  # BAKEOFF A4: the metrics read this, not ex.trace
    stask.ex = ex
    snap0 = snapshot(bench)
    ex.settle(0.5)
    skip = ""  # a hook's setup failed (chaos v2 restart pre-roll): no policy run, the row is invalid
    for h in ctx.hooks:  # chaos v2 temporal: the restart pre-roll (setup, not policy time) / the control-stall clock
        if hasattr(h, "before_policy"):
            try:
                skip = skip or str((h.before_policy(ctx, ex, stask) or {}).get("invalid") or "")
            except Exception as e:  # noqa: BLE001
                log.exception("before_policy hook failed")
                skip = skip or f"harness: before_policy hook raised {e!r}"
    if skip and valid:
        valid, invalid = False, skip
    ctx.t0 = ex.t
    if os.environ.get("LAB_BOOT"):  # D109: the policy's start, in sim seconds and in physics steps since the server booted
        row["t0"] = round(float(ctx.t0), 6)
        row["t0_steps"] = int(round(float(ctx.t0) * float(physx.get("physx_hz") or 240.0)))
    if task.routine:  # learned policies: the routine's motion-free start bookkeeping its score() reads (RoutineGT.begin)
        gt.begin(ex)
    ctx.status = "policy running"
    err, verdict, prax = "", {}, {}
    try:
        if skip:
            log.warning("policy not run: %s", skip)
        elif spec["policy"] == "scripted":
            verdict = stask.run(ex)
        elif plug is not None:
            prax = plug.run(bench, ex, ctx, pol, task, prompt, seed, horizon_s=spec.get("horizon_s"))
        elif spec["policy"] == "vla" and hasattr(pol, "needs_images"):
            prax = run_vla(bench, ex, ctx, pol, task, seed, spec.get("horizon_s"),
                           episode=f"{spec.get('round')}/{task.name}/{row['condition']}/{seed}")
        else:
            prax = run_praxis(bench, ex, ctx, pol, task, prompt, seed, horizon_s=spec.get("horizon_s"))
    except Exception as e:  # noqa: BLE001 - a crash is a failed episode, recorded
        log.exception("episode crashed")
        err = repr(e)
        row["traceback"] = traceback.format_exc()[-4000:]
        if not prax and getattr(ctx, "vla_summary", None) is not None:  # run_vla collected it before re-raising
            prax = {"end": "exception", **ctx.vla_summary}
        elif not prax and getattr(ctx, "served", None):  # run_praxis: the step results it counted before the raise,
            prax = {"end": "exception", "served": dict(ctx.served)}  # so an A3 second blow-up stays a scored row
    t_policy_end = _t_sim(ex)
    hook_out = {}
    for h in ctx.hooks:
        if hasattr(h, "after_policy"):
            try:
                hook_out[getattr(h, "name", type(h).__name__)] = h.after_policy(ctx, ex, stask)
            except Exception as e:  # noqa: BLE001
                hook_out[getattr(h, "name", type(h).__name__)] = {"error": repr(e)}
                err = err or f"hook after_policy: {e!r}"
    if hook_out:
        row["hook_results"] = hook_out
    ctx.status = "policy finished; ground-truth settle"
    try:
        ex.settle(1.0 if task.routine else 0.5)  # T2 / T3: record_ep's 1.0 s settle before the score
    except Exception as e:  # noqa: BLE001
        err = err or repr(e)
    for h in ctx.hooks:  # after the settle, before the score (e.g. lab day: the hand-off state at rest)
        if hasattr(h, "after_settle"):
            nm = getattr(h, "name", type(h).__name__)
            try:
                res = h.after_settle(ctx, ex, stask)
            except Exception as e:  # noqa: BLE001
                res, err = {"error": repr(e)}, err or f"hook after_settle: {e!r}"
            hook_out[nm] = {**(hook_out.get(nm) or {}), **(res or {})}
            row["hook_results"] = hook_out
    vinfo = video.close() if video is not None else {}
    if ctx.probe is not None:
        ctx.probe.save()
    gts = {}
    try:
        if chaos is not None and hasattr(chaos, "before_score"):
            chaos.before_score(stask)
        gts = stask.score()
    except Exception as e:  # noqa: BLE001
        gts = {"error": repr(e)}
        if task.routine and spec["policy"] != "scripted" and valid:
            # a learned policy's episode whose ground truth could not be computed is a referee failure, never a policy
            # failure (e.g. a score() reading routine state the referee did not set up): invalid, re-run after a fix
            valid, invalid = False, f"harness: ground-truth score raised {e!r}"
    snap1 = None
    try:
        snap1 = snapshot(bench)
        dr = drift(snap0, snap1, skip=(cfg.get("densetone", {}).get("prop", ""),))
    except Exception as e:  # noqa: BLE001
        dr = {"error": repr(e)}
    mon = {s: ex.monitors[s].summary() for s in ("left", "right")}
    if task.routine:  # T2 / T3: praxis-data's record_ep rules (tasks.judge)
        J = judge_routine(task, stask, spec["policy"], verdict, gts, setup_info, dr if isinstance(dr, dict) else {}, err)
        success_gt, success_robot, success = J["success_gt"], J["success_robot"], J["success"]
        st_drift, station_ok, fm, prog = J["station_drift_mm"], J["station_ok"], J["failure_mode"], J["progress"]
        ttc = None  # no live goal test for these tasks (the score needs settles): see README "T2 / T3"
        row.update({k: J[k] for k in ("setup_ok", "machine_ok", "max_machine_shift_mm", "machine_shift_mm", "station_shifts_mm",
                                      "station_objects_missing", "machine_shift_info_mm") if k in J})
        row["referee"] = gt.info()
        if spec["policy"] == "scripted":
            try:
                from learning.data.record_ep import subtask_bounds

                row["subtask_bounds"] = subtask_bounds(sorted(getattr(stask, "events", []) or [], key=lambda e: e["t"]), task.rz_key)
                row["policy_t0"] = round(ctx.t0, 4)
            except Exception as e:  # noqa: BLE001
                row["subtask_bounds"] = {"error": repr(e)}
    else:
        st_drift = max([v for k, v in dr.items() if k in task.station_objects and isinstance(v, (int, float))], default=None)
        success_gt = bool(gts.get("success"))
        success_robot = bool(verdict.get("success")) if spec["policy"] == "scripted" else None
        success = success_gt and (success_robot if success_robot is not None else True)
        station_ok = st_drift is None or st_drift <= task.drift_limit_mm
        # time to complete: the start of the final, unbroken stretch of the 10 Hz trace in the goal region (GT success only)
        ttc = None
        if success_gt and ctx.trace:
            k = len(ctx.trace)
            while k > 0 and ctx.trace[k - 1]["region"] == getattr(gt, "goal_region", "boat"):
                k -= 1
            if k < len(ctx.trace):
                ttc = round(ctx.trace[k]["t"] - ctx.t0, 2)
        fm = gt.classify(ctx.trace, success_gt, {"error": err})
        if success and not station_ok:
            fm = "station_disturbed"
        if success_gt and not success:  # scripted: the ball IS in the boat but the routine's own verify said no
            fm = "robot_verify_miss"
        prog = T.progress(ctx.trace, bool(success))
    # the policy's frames (from the policy start; a restart pre-roll and the start settle are setup, not policy time)
    ex_frames = [f for f in ex_log if float(f["t"]) >= float(ctx.t0) - 1e-9] if ctx.t0 is not None else list(ex_log)
    trips = over_peak_frames(ex_frames)
    # infra (re-run by batch.py, never scored): lost connections, the bridge serving another checkpoint, and the sim
    # server's own internal errors (e.g. a camera read returning an empty frame when the GPU is out of memory)
    infra = any(s in err for s in ("ConnectionClosed", "ConnectionRefused", "TimeoutError", "bridge session serves", "RemoteError('[internal]",
                                   "IKRunaway(",  # BAKEOFF A10: bench IK numerics, not the policy
                                   "ProtocolError('step failed"))  # an error reply from the model server (BAKEOFF §3)
    # BAKEOFF A3 (every policy): a sim blow-up gets one re-run; the second on the same episode is scored as a failure
    bl = sim_blowup(ex_frames) if ex_frames else None
    if bl is None and "SimBlowup(" in err:
        bl = {"t": None, "kind": "non-finite state (bench check)", "precursor": None}
    if bl is not None:
        bl["error"] = err[:300]
        prior = [q for q in prior_rows(spec)
                 if "sim_blowup" in (json.loads(q.read_text()).get("invalid_reason") or "")]
        bl["attempt"] = len(prior) + 1
        row["sim_blowup"] = bl
        if not prior:
            infra, err = True, f"sim_blowup at {bl['t']} s ({bl['kind']}; policy precursor {bl['precursor']}): re-run once"
        else:
            infra, valid, invalid = False, True, ""
            success, success_gt, station_ok = False, False, False
            fm = "sim_blowup (second time on this episode)"
    # vla-policy/1: malformed actions (the bench's MalformedActions, or a server's own ok:false "NonFiniteActions" /
    # "MalformedActions" report) are re-run once; the second time on the same episode is a policy exception
    malformed = lambda x: "MalformedActions" in x or "NonFiniteActions" in x  # noqa: E731
    if malformed(err) and bl is None:  # a blow-up is judged by A3 above
        prior = [q for q in prior_rows(spec)
                 if malformed(json.loads(q.read_text()).get("invalid_reason") or "")]
        row["malformed_attempt"] = len(prior) + 1
        if not prior:
            infra = True
        else:
            infra = False
            fm = "policy_exception: malformed actions (second time on this episode)"
            row["policy_exception"] = err
    row.update({
        "valid": valid and not infra, "invalid_reason": (f"infra: {err}" if infra else invalid),
        "success": bool(success), "success_gt": success_gt, "success_robot": success_robot, "success_strict": bool(success and station_ok),
        "failure_mode": fm, "robot_reason": verdict.get("reason"), "robot_attempts": verdict.get("attempts"),
        "time_to_complete_s": ttc, "policy_end_s": round(t_policy_end - ctx.t0, 2), "sim_s": round(ex.t - ctx.t0, 2),
        "wall_s": round(time.monotonic() - t_wall, 1),
        "peak_torque_ratio": {s: max(mon[s]["peak_tau_ratio"]) for s in mon},
        "peak_torque_ratio_max": round(max(max(mon[s]["peak_tau_ratio"]) for s in mon), 3),
        "peak_speed_ratio_max": round(max(max(mon[s]["peak_dq_ratio"]) for s in mon), 3),
        "capacity_trips": trips, "finger_overopen": finger_overopen([{"left_g": f["left_g"], "right_g": f["right_g"]} for f in ex_frames]),
        "station_drift_mm": st_drift, "station_ok": station_ok, "drift_mm": dr,
        "gt": gts, "praxis": (prax or None) if spec["policy"] == "praxis" else None,
        "vla": (prax or None) if spec["policy"] == "vla" else None, "error": err, **vinfo,
        "obs_frames": bench.__dict__.get("_eval_read_stats"),
        "progress": prog,
    })
    if chaos is not None:
        row["chaos_plan"] = getattr(chaos, "plan", None)
    if spec["policy"] in ("praxis", "vla") and row["valid"]:
        # praxis-train's rule (vla-policy/1 the same): planned id in /health checkpoints, and EVERY step result's
        # checkpoint_id == planned and adapters_sha256 / weights_sha256 == /health checkpoints[id].sha256 (None for
        # r0-base). Old single-checkpoint bridges carry neither field: then only the /health check above applies.
        h = row.get("praxis_health") or row.get("vla_health") or {}
        want = (spec.get(spec["policy"]) or {}).get("checkpoint")
        served = (prax or {}).get("served") or {}
        ck = h.get("checkpoints") if isinstance(h.get("checkpoints"), dict) else None
        if want and ck is not None and served:
            sha_want = str((ck.get(want) or {}).get("sha256"))
            bad = {k: v for k, v in served.items() if k.split("|")[0] != want or k.split("|")[1] != sha_want}
            if bad:
                row["valid"], row["invalid_reason"] = False, f"served by {bad}, planned {want} sha {sha_want}"
        elif want and ck is not None and not served:
            row["valid"], row["invalid_reason"] = False, "no step result carried checkpoint_id/adapters_sha256"
    if spec["policy"] == "scripted" and not row["success_robot"] and not row.get("robot_reason"):
        fails = [e for e in getattr(stask, "events", []) or [] if e.get("reason")]
        if fails:  # the routine's own last stated failure (e.g. pick_failed: pre-grasp unreachable)
            row["robot_reason"] = f"{fails[-1].get('event')}: {fails[-1].get('reason')}"
    if plug is not None:
        row = plug.finish(row, stask)
    from . import referee as RF  # BAKEOFF A8: the score every policy gets (GT); the teacher's own verdict is disclosed only

    row.update(RF.fields(row))
    try:  # opt-in (LAB_DEEP_CONTACT_AUDIT=1 here and in the server): the props' deep first contacts, report-only
        from lab_autonomy import deep_contact as DC

        if DC.enabled():
            row["deep_contact_audit"] = DC.query(bench)
    except Exception as e:  # noqa: BLE001 - a report never changes the episode
        row["deep_contact_audit"] = {"on": None, "error": repr(e)[:200]}
    try:  # the live guard on the contact-derived read-outs (lab_autonomy/wrist_guard.py; default on): its counts per arm,
        # teacher side (the policy sees only the reading itself)
        from lab_autonomy import wrist_guard as WG

        if WG.guard_mode() != "off":
            row["wrist_guard"] = WG.query(bench)
    except Exception as e:  # noqa: BLE001 - a report never changes the episode
        row["wrist_guard"] = {"on": None, "error": repr(e)[:200]}
    (out / "result.json").write_text(json.dumps(row, indent=1, default=float))
    try:  # compact executor trace (30 Hz): joints, torques, grippers + which arm joints went over the motor peak torque
        from lab_autonomy.capacity import ARM_CAPACITY

        pk = np.asarray(ARM_CAPACITY.peak, float)
        exr = [exec_row(f, pk) for f in ex_frames]
    except Exception as e:  # noqa: BLE001
        exr = [{"error": repr(e)}]
    def _snap_json(sn):
        try:
            return {"props": {k: np.round(v, 5).tolist() for k, v in sn["props"].items()},
                    "machines": {k: np.round(v, 5).tolist() for k, v in sn["machines"].items()}}
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)}

    # start / end positions of every prop and machine affordance (stations.py wrong-station; lab-day carry-over)
    snap_start, snap_end = _snap_json(snap0), (_snap_json(snap1) if snap1 is not None else None)
    # chaos v2 restart (temporal.py): the policy starts in the world after the pre-roll; wrong-station refers to that
    ws0 = getattr(chaos, "ws_snap0", None)
    tr_extra = {"snap_restart": _snap_json(ws0)} if ws0 is not None else {}
    if getattr(ex, "static_boxes", None) is not None:   # opt-in contact trace: static colliders' world boxes, once
        tr_extra["static_boxes"] = ex.static_boxes
    (out / "trace.json").write_text(json.dumps({"t0": ctx.t0, "trace": ctx.trace, "events": ctx.events + list(getattr(stask, "events", []) or []),
                                                "exec": exr, "rig": _rig(bench), "snap0": snap_start, "snap1": snap_end,
                                                "chunks": getattr(ctx, "chunk_log", None) or [], **tr_extra},
                                               default=float))
    try:  # wrong-station (BAKEOFF.md §4), computed from the trace just written; never changes success
        from .stations import wrong_station

        ws_start, ws_dr = snap_start, dr
        if ws0 is not None and snap1 is not None:
            ws_start, ws_dr = tr_extra["snap_restart"], drift(ws0, snap1, skip=(cfg.get("densetone", {}).get("prop", ""),))
        # stations the chaos v2 scenario itself moves during the policy (none for v1 / nominal: the default ())
        ws_ex = tuple(getattr(chaos, "moved_stations", ()) or ())
        bl_t = (row.get("sim_blowup") or {}).get("t")
        if row.get("sim_blowup"):
            # after a blow-up the state is non-finite / flung: visits from the frames before the onset only, and no
            # disturbance test (the end-of-episode drift measures the explosion, not the policy)
            exr_ws = [f for f in exr if bl_t is None or float(f.get("t", 0.0)) < float(bl_t)]
            row["wrong_station"] = wrong_station(task.name, exr_ws, ws_start, {}, bench.description, ctx.t0, exclude=ws_ex)
            row["wrong_station"]["before_blowup_only"] = True
        else:
            row["wrong_station"] = wrong_station(task.name, exr, ws_start, ws_dr if isinstance(ws_dr, dict) else {}, bench.description,
                                                 ctx.t0, exclude=ws_ex)
        (out / "result.json").write_text(json.dumps(row, indent=1, default=float))
    except Exception as e:  # noqa: BLE001
        row["wrong_station"] = {"error": repr(e)}
        (out / "result.json").write_text(json.dumps(row, indent=1, default=float))
    log.info("EPISODE %s %s seed %s %s: success=%s gt=%s robot=%s mode=%s ttc=%s drift=%s wall=%.0fs", task.name, row["policy"], seed,
             row["condition"], row["success"], success_gt, success_robot, fm, ttc, st_drift, row["wall_s"])
    try:
        bench.close()
    except Exception:  # noqa: BLE001
        pass
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("websockets", "asyncio", "openyam_bench.client", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    spec = json.loads(Path(a.spec).read_text())
    done = Path(spec.get("out") or Path(a.spec).parent) / "result.json"
    if done.exists():  # another batch process (sharing this run dir to add lanes) already scored it: never overwrite
        logging.getLogger(__name__).info("already scored: %s", done)
        return 0
    row = run(spec)
    return 0 if row.get("valid") else 3


if __name__ == "__main__":
    sys.exit(main())
