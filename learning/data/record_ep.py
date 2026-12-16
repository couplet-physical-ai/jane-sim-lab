"""Record ONE demonstration episode (scripted teacher, GPU PhysX) into one episode directory (praxis-data thread).

Runs on the GPU box inside the Isaac env, against a server started by learning/data/worker.py
(learning/data/serve_rec.py on the episode stage written by randomize.server_spec):

    python learning/data/record_ep.py --target ws://127.0.0.1:8781 --task T1 --seed 1000 --level 1 --out ~/praxis-data/eps/T1/x

The episode = exactly the GPU campaign's phase run (robots/lab_autonomy/phase.run_phase: connect, cameras, reset,
scenario setup, Executor, task.run, ground-truth score) with the scenario setup from learning/data/randomize.py
and the PraxisRecorder (learning/data/praxrec.py) capturing rows at 15 Hz of sim time. Outputs in --out:

    rows.parquet  videos/<feature>.mp4  rec.json   (the recorder)
    episode.json  (labels: success_robot, success_gt, is_episode_successful, seed, params, setup, subtask bounds, ...)
    events.json   (every note / caption of the task with sim time, for subtasks and debugging)

Chaos: ``--chaos <v1 name>`` runs one frozen chaos v1 eval scenario (unchanged). ``--chaos-dr <registry>[:fams]``
(learning/data/chaos_dr.py) draws a train_ok scenario per (task, seed) and runs it through the same hook path; the
episode.json then carries ``chaos_dr`` and ``perturbed``.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "robots"))
sys.path.insert(0, str(ROOT))

from learning.data import randomize as R  # noqa: E402
from learning.data import seed_guard as SG  # noqa: E402

log = logging.getLogger("praxis_data.record")

# dataset feature -> server camera
# Station drift (episode.json station_drift_mm / station_drift_max_mm, meta/episodes.jsonl): the recorder (praxrec) reads
# these rigid bodies at every recorded row (15 fps) and keeps each one's largest displacement from its position at the
# first row, in mm (None: no such body in the stage). station_drift_max_mm = the largest over the bodies the task must
# leave in place, i.e. all of them except the ones it carries or pushes (CARRIED).
STATION_TRACK = {"boat": "alumina_boat_crucible", "dish": "sample_dish", "bench_mobile_1": "bench_mobile_1",
                 "bench_mobile_2": "bench_mobile_2", "bench_mobile_3": "bench_mobile_3", "balance": "bench_scale_ne",
                 "furnace": "furnace_carbolite", "mp1": "thermal_analyzer_gray", "tc_reader": "handheld_thermometer_meter"}
CARRIED = {"P4b": ("boat",), "P4c": ("boat",), "P5": ("boat",)}

CAMS = {"observation.images.praxis_top": "praxis_top", "observation.images.praxis_wrist_l": "praxis_wrist_l",
        "observation.images.praxis_wrist_r": "praxis_wrist_r", "observation.images.top": "top",
        "observation.images.wrist_l": "wrist_l", "observation.images.wrist_r": "wrist_r"}


def req(bench, op: str, _timeout: float = 900.0, **args):
    """A plugin op (praxrec.* / machine.*) on the server, bounded on this side."""
    return bench._l.run(bench.aio._t.request(op, _timeout=_timeout, **args))


def _t_of(events: list[dict], event: str, *, name: str | None = None, last: bool = False, after: float | None = None, ok: bool | None = None):
    """Sim time of the first (or last) ``event`` note (with step ``name`` / ``ok`` if given, after ``after``), or None."""
    hits = [e for e in events if e.get("event") == event and (name is None or e.get("name") == name)
            and (ok is None or bool(e.get("ok")) == ok) and (after is None or e["t"] >= after)]
    if not hits:
        return None
    return round(float(hits[-1 if last else 0]["t"]), 4)


def _chain(bounds: dict) -> dict:
    """Boundaries in subtask order; a boundary earlier than the one before it (or after a missing one) is None."""
    out, prev, gone = {}, -1.0, False
    for k, v in bounds.items():
        if gone or v is None or v < prev:
            out[k], gone = None, True
        else:
            out[k], prev = v, v
    return out


def subtask_bounds(events: list[dict], task: str = "T1") -> dict:
    """Sim times where each subtask after the first starts (keys in subtask order, randomize.TASKS[task]
    ["subtask_bounds"]); None when the episode never got there. From the scripted routine's own notes:

    T1 (BoatFill): place = the end of the last 'lift' stroke before the final release, move back = the final release.
    P1 (CartonPick.run): inspect = step 'pick' done (ball lifted out of the carton, the eye camera at the inspection
       spot), place = step 'inspect' done, move back = 'released' (in the dish).
    P2 / P7 (Weigh.run): pick = step 'push the door open + pre-grasp' done (door open), on the pan = 'pan_plan' (the
       carry starts), arms back = 'release_on_pan', off the pan = step 'stable reading' (balance read), to the dish =
       step 'out of the chamber with the ball', close the door = 'released_in_dish', arms back = the door-shut check
       step 'draft door shut (door slide reading)'.
    P4b (furnace_loop.LoadA.run): pick up the boat = step 'open door' done (door lifted and let go), place it in the
       furnace = 'boat_lifted' (the carry starts), move the arm back = the last 'boat_set_down' (released on the hearth;
       fingers out, hand out of the mouth, the boat arm parks, the pole camera's check).
    P4c (furnace_loop.CloseB.run): close the door = step 'push boat home' done (pushed, retraced out, pole-camera
       check), switch on = step 'close door' done, arms back = step 'power on' done (both arms park).
    P5 (furnace_unload.Unload.run): pull the boat to the front = step 'open door (both hands)' done (door lifted, both
       hands let go), place it on the bench = step 'boat pulled out to the lip (...)' done (the right hand pulled it to the
       lip, let go and parked; the pole camera re-measured it), move the arm back = the last 'boat_set_down' (on the
       staging spot; fingers out, the left wrist camera's check, the left arm parks), as P4b.
    P6 (thermal.TCProbe.run): touch the ball = step 'clear of clip' done (the probe drawn out of its clip and clear of
       the reader), put the probe back = 'tc_settled' (the hold on the ball ends), move the arm back = step 'probe
       parked' done (released in the clip, the left wrist camera's check; the left hand parks)."""
    if task == "P5":
        b = {"pull_from_t": _t_of(events, "step", name="open door (both hands)", ok=True)}
        pulled = [e for e in events if e.get("event") == "step" and str(e.get("name", "")).startswith("boat pulled out to the lip") and e.get("ok")]
        b["place_from_t"] = round(float(pulled[0]["t"]), 4) if pulled else None
        b["back_from_t"] = _t_of(events, "boat_set_down", last=True, after=b["place_from_t"])
        return _chain(b)
    if task == "P6":
        b = {"touch_from_t": _t_of(events, "step", name="clear of clip", ok=True)}
        b["return_from_t"] = _t_of(events, "tc_settled", after=b["touch_from_t"])
        b["back_from_t"] = _t_of(events, "step", name="probe parked", ok=True)
        return _chain(b)
    if task == "P4b":
        b = {"pick_from_t": _t_of(events, "step", name="open door", ok=True)}
        b["place_from_t"] = _t_of(events, "boat_lifted", after=b["pick_from_t"])
        b["back_from_t"] = _t_of(events, "boat_set_down", last=True)
        return _chain(b)
    if task == "P4c":
        b = {"close_from_t": _t_of(events, "step", name="push boat home", ok=True)}
        b["power_from_t"] = _t_of(events, "step", name="close door", ok=True)
        b["back_from_t"] = _t_of(events, "step", name="power on", ok=True)
        return _chain(b)
    if task == "P1":
        b = {"inspect_from_t": _t_of(events, "step", name="pick", ok=True)}
        b["place_from_t"] = _t_of(events, "step", name="inspect", ok=True)
        b["back_from_t"] = _t_of(events, "released", last=True)
        return _chain(b)
    if task in ("P2", "P7"):
        b = {"pick_from_t": _t_of(events, "step", name="push the door open + pre-grasp", ok=True)}
        b["pan_from_t"] = _t_of(events, "pan_plan")
        b["wait_from_t"] = _t_of(events, "release_on_pan")
        b["pan_pick_from_t"] = _t_of(events, "step", name="stable reading", ok=True)
        b["dish_from_t"] = _t_of(events, "step", name="out of the chamber with the ball", ok=True)
        b["close_from_t"] = _t_of(events, "released_in_dish")
        b["back_from_t"] = _t_of(events, "step", name="draft door shut (door slide reading)", ok=True)
        return _chain(b)
    rel = [e for e in events if e.get("event") == "released"]
    t_rel = rel[-1]["t"] if rel else None
    lifts = [e for e in events if e.get("event") == "linear" and e.get("label") == "lift" and (t_rel is None or e["t"] < t_rel)]
    b1 = round(lifts[-1]["t"] + float(lifts[-1].get("duration", 0.0)), 4) if lifts else None
    return {"place_from_t": b1, "back_from_t": t_rel}


class _Hook:
    """Executor capture slot: no video, but the per-frame hook the chaos suite uses (tick(bench, t_sim)) and the
    overlay / active camera fields the task writes to."""

    def __init__(self, bench, ticks=(), ctx=None):
        self.bench, self.ticks, self.ctx = bench, list(ticks), ctx
        self.overlay: dict = {}
        self.active_robot_cam = None
        self.n = 0

    def grab(self, ex) -> None:
        ctx = self.ctx
        for fn in self.ticks:
            info = fn(self.bench, ex.t)
            if info and ctx is not None:  # chaos-DR: the scenario's own evidence (sensing armed, hand launched, ...)
                ctx.events.append({"t": round(float(ex.t), 3), "event": "chaos_tick", "info": info})
        if ctx is not None:
            for h in ctx.hooks:
                if hasattr(h, "on_frame"):
                    h.on_frame(ctx, ex, ex.t)
        self.n += 1


class ChaosCtx:
    """The episode-hook context chaos v2 hooks get (learning/eval/episode.py Ctx, the fields a scripted episode has):
    on_start(ctx, bench, stask), before_policy(ctx, ex, stask) (after the start settle; the temporal family's restart
    pre-roll and stall clock), on_frame(ctx, ex, t), after_policy(ctx, ex, stask), after_settle(ctx, ex, stask).
    ``spec["plan_time_scale"]`` is 1: record_ep has already scaled the planner budget (_scale_planner) for the whole
    process, so the restart pre-roll must not scale it again."""

    def __init__(self, bench, spec: dict, chaos):
        self.bench, self.spec, self.chaos = bench, spec, chaos
        self.gt = self.video = self.inset_cam = self.inset_img = self.probe = self.session = self.t0 = self.goal_since = None
        self.trace: list = []
        self.events: list = []
        self.status = ""
        self.hooks: list = list(chaos.hooks(spec) or []) if hasattr(chaos, "hooks") else []
        self.stop_requested = False
        self.on_call_hooks: list = []

    def names(self) -> list:
        return [getattr(h, "name", type(h).__name__) for h in self.hooks]

    def run(self, method: str, *args) -> dict:
        """Every hook's ``method`` (if defined): {hook name: result}; a raising hook -> {"error": repr}."""
        out = {}
        for h in self.hooks:
            if hasattr(h, method):
                nm = getattr(h, "name", type(h).__name__)
                try:
                    out[nm] = getattr(h, method)(self, *args)
                except Exception as e:  # noqa: BLE001
                    log.exception("chaos hook %s.%s failed", nm, method)
                    out[nm] = {"error": repr(e)}
        return out


def rig_json(bench) -> dict:
    """Arm bases, the bench world frame in the stage, every camera (intrinsics, mount, pose in the mount frame), as
    the server describes them for this episode (the Praxis views carry the episode's extrinsic jitter)."""
    d = bench.description
    cams = {}
    for name, cd in d.cameras.items():
        try:
            K = np.asarray(cd.intrinsics, float).tolist() if getattr(cd, "intrinsics", None) is not None else None
        except Exception:  # noqa: BLE001
            K = None
        cams[name] = {"mount": getattr(cd, "mount", None), "pose_in_mount_xyz_qxyzw": list(getattr(cd, "mount_pose", []) or []),
                      "width": getattr(cd, "width", None), "height": getattr(cd, "height", None), "K": K,
                      "recorded_as": [k for k, v in CAMS.items() if v == name], "recorded_size": [416, 260]}
    return {"frame": "bench world (openyam_bench 'world' = bracket origin); poses [x y z qx qy qz qw]",
            "stage_from_world": list(d.stage_from_world),
            "arms": {s: {"base_pose": list(d.arms[s].base_pose), "prefix": d.arms[s].prefix, "joint_names": list(d.arms[s].joint_names),
                         "gripper_joint": d.arms[s].gripper.joint, "home": list(d.arms[s].home)} for s in d.arms},
            "state_names": d.state_names(), "cameras": cams,
            "note": "wrist / hand-mounted camera poses are in the follower_{l,r}_hand frame; praxis_* = openyam_bench.policies.praxis.rig "
                    "calibration (+ the episode's jitter), rendered at 2x and downsampled to 416x260; top / wrist_l / wrist_r = the cell's "
                    "own cameras, centre-cropped to 16:10 and resized to 416x260"}


def make_task(task: str, bench, stage_rel: str, seed: int = 0):
    """The station routine on the EPISODE's stage, built exactly as the phase's main() builds it."""
    T = R.TASKS[task]
    cfg = yaml.safe_load(open(ROOT / T["config"]))
    cfg["stage"] = stage_rel
    if task == "T1":
        from lab_autonomy.furnace_loop import BoatFill

        return BoatFill(bench, cfg, stage_path=ROOT / stage_rel)
    if task == "P1":  # carton.main: CartonPick(bench, cfg, stage_path=REPO / cfg["stage"], seed=a.seed)
        from lab_autonomy.carton import CartonPick

        return CartonPick(bench, cfg, stage_path=ROOT / stage_rel, seed=int(seed))
    if task in ("P2", "P7"):  # balance.main: PHASES[which] class, cls(bench, cfg, stage_path=REPO / a.stage)
        from lab_autonomy import balance as B

        cls = getattr(B, B.PHASES[task][2])
        return cls(bench, cfg, stage_path=ROOT / stage_rel)
    if task in ("P4b", "P4c"):  # furnace_loop.main: cls = {..., 'P4b_A': LoadA, 'P4c': CloseB}[which]; cls(bench, cfg, stage_path=REPO / a.stage)
        from lab_autonomy import furnace_loop as FL

        cls = {"P4b_A": FL.LoadA, "P4c": FL.CloseB}[T["routine"]]
        return cls(bench, cfg, stage_path=ROOT / stage_rel)
    if task == "P5":  # furnace_unload.main: cfg["stage"] = a.stage; Unload(bench, cfg, stage_path=phase.REPO / a.stage)
        from lab_autonomy.furnace_unload import Unload

        return Unload(bench, cfg, stage_path=ROOT / stage_rel)
    if task == "P6":  # thermal.main 'tc': TCProbe(bench, cfg, stage_path=phase.REPO / cfg["stage_tc"])
        from lab_autonomy.thermal import TCProbe

        cfg["stage_tc"] = stage_rel
        return TCProbe(bench, cfg, stage_path=ROOT / cfg["stage_tc"])
    raise NotImplementedError(task)


def _simjoints(target: str) -> dict | None:
    """BAKEOFF A20: the arm-joint mode this episode's sim server applied (learning/vla/common/sim_joints.py writes it)."""
    try:
        port = int(target.rsplit(":", 1)[1].split("/")[0])
        return json.loads(Path(f"/tmp/labrobots_simjoints_{port}.json").read_text())
    except Exception:  # noqa: BLE001
        return None


def plan_time_scale(task: str) -> float:
    """Budget factor for the scripted planners' RRT (lab_autonomy.planner.ArmPlanner.plan ``timeout``).

    Until 2026-11-14 the seeded RRT stopped after ``timeout`` seconds of WALL time, so on a GPU box shared by 6 recording
    workers it got fewer iterations than on an idle one and failed where an idle box succeeded (P1 pre-grasp: "no path
    within 4.0 s (~400 iterations)" on 6 of the first 10 scale episodes; the GPU campaign hit the same on P1 transport
    and gave it a 15 s retry, handoff_gpu-carton.md); this factor (x3) was the workaround. Since then the budget is a
    deterministic iteration count, ``timeout`` x planner.ITERS_PER_S (calibrated on an idle box), so the factor scales
    that count: the same plans on any box and load (DATASETS.md "Planner budget"). Sim time is paused while planning,
    so a bigger budget changes neither physics nor timing. Env PRAXIS_PLAN_TIME_SCALE overrides
    randomize.TASKS[task]["plan_time_scale"] (default 1 = unchanged; T1 keeps 1). Recorded per episode in episode.json."""
    v = os.environ.get("PRAXIS_PLAN_TIME_SCALE")
    return float(v) if v else float(R.TASKS[task].get("plan_time_scale", 1.0))


def _scale_planner(k: float) -> None:
    if k == 1.0:
        return
    from lab_autonomy import planner as P

    orig = P.ArmPlanner.plan

    def plan(self, q_start, q_goal, *args, timeout: float = 3.0, **kw):
        return orig(self, q_start, q_goal, *args, timeout=timeout * k, **kw)

    P.ArmPlanner.plan = plan


def chaos_for(a, params: dict):
    """The episode's chaos: (scenario | None, its scenario_rng, the params randomize.apply must use, chaos_dr.Drawn | None).
    ``--chaos``: the v1 eval scenario, exactly as before. ``--chaos-dr``: chaos_dr's draw for (task, seed), checked
    against the worker's ``chaos_dr.json`` in --out when present. Pure (no sim): the worker stages the same overrides."""
    from learning.data import chaos_dr as CD

    drawn = CD.from_args(a.task, a.seed, a)
    if a.chaos:
        from learning.chaos import SCENARIOS, apply_overrides, scenario_rng

        scen = SCENARIOS[a.chaos]
        return scen, scenario_rng, apply_overrides(params, scen.server_overrides(params)), None  # same overrides the worker staged
    if drawn is None:
        return None, None, params, None
    staged = Path(os.path.expanduser(a.out)) / "chaos_dr.json"
    if staged.is_file():
        w = json.loads(staged.read_text())
        if (w.get("scenario"), w.get("params")) != (drawn.name, json.loads(json.dumps(drawn.params))):
            raise CD.ChaosDRRefused(f"chaos_dr draw {drawn.name!r} differs from the worker's {w.get('scenario')!r} ({staged})")
    scen = drawn.scenario
    return scen, drawn.scenario_rng, drawn.apply_overrides(params, scen.server_overrides(params)), drawn


def main(argv=None) -> int:
    from learning.data import chaos_dr as CD

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--task", default="T1")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--params", default="", help="params JSON file (default: randomize.sample(task, seed, level))")
    ap.add_argument("--stage", required=True, help="episode stage, relative to the repo root (randomize.server_spec)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chaos", default="", help="learning/chaos scenario name (eval only)")
    ap.add_argument("--no-record", action="store_true")
    CD.add_args(ap)
    a = ap.parse_args(argv)
    SG.check(a.seed)  # never record a frozen eval / hold-out / reserved seed
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("websockets", "asyncio", "openyam_bench.client", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    import openyam_bench as yam
    from lab_autonomy.executor import Executor
    from lab_autonomy.phase import _physx
    from lab_autonomy.run_transfer import warm_camera

    pts = plan_time_scale(a.task)
    _scale_planner(pts)

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads(Path(a.params).read_text()) if a.params else R.sample(a.task, a.seed, a.level)
    scen, scen_rng, p_eff, drawn = chaos_for(a, params)  # before connecting: a refused draw costs no sim time
    ticks = []
    t_wall = time.monotonic()
    bench = yam.connect(a.target, timeout=120)
    bench.sim.pause()
    task = make_task(a.task, bench, a.stage, a.seed)
    R.praxis_cameras_jittered(bench, params)
    for c in set(CAMS.values()):
        warm_camera(bench, c)
    (out / "rig.json").write_text(json.dumps(rig_json(bench), indent=1, default=float))
    # run_phase's reset; a task whose setup starts at Anvil's ready pose (P1: carton.setup) resets with home=True (its
    # R.apply does it again, so praxis-eval's runner, which resets with home=False, gets the same start)
    bench.sim.reset(int(a.seed), home=bool(R.TASKS[a.task].get("reset_home", False)))
    setup = R.apply(bench, task, p_eff)
    ctx = None  # chaos-DR only: the episode-hook context (chaos v2 hooks); None keeps nominal / --chaos unchanged
    if scen is not None:
        # chaos-DR: the scenario's rng as the eval harness seeds it (chaos v2 "v2:<name>:run"); --chaos v1: unchanged
        run_rng = drawn.run_rng() if drawn is not None else scen_rng(scen.name + ":run", a.seed)
        setup["chaos"] = scen.setup(bench, task, run_rng, p_eff) or {}
        ticks.append(scen.tick)
        if drawn is not None:
            ctx = ChaosCtx(bench, {"policy": "scripted", "task": a.task, "seed": a.seed, "plan_time_scale": 1.0,
                                   "chaos": {"name": drawn.name}, "out": str(out)}, scen)
            ctx.run("on_start", bench, task)
    hook = _Hook(bench, ticks, ctx)
    ex = Executor(bench, capture=hook)
    task.ex = ex
    # a chaos hook with before_policy (temporal: the restart pre-roll / the stall clock) runs after the start settle, as
    # in the eval harness; the recording then starts at the policy start (the pre-roll and the reboot are setup)
    pre = ctx is not None and any(hasattr(h, "before_policy") for h in ctx.hooks)
    rec0 = None
    if not a.no_record and not pre:
        rec0 = req(bench, "praxrec.begin", _timeout=300, out=str(out), cams=CAMS, fps=15, size=[416, 260], crf=18, track=STATION_TRACK)
    err = ""
    ex.settle(0.5)
    skip, t_pre, hook_out = "", float(ex.t), {}
    if pre:
        res = ctx.run("before_policy", ex, task)
        skip = next((str(r.get("invalid") or r.get("error")) for r in res.values() if isinstance(r, dict) and (r.get("invalid") or r.get("error"))), "")
        if not a.no_record:
            rec0 = req(bench, "praxrec.begin", _timeout=300, out=str(out), cams=CAMS, fps=15, size=[416, 260], crf=18, track=STATION_TRACK)
    if ctx is not None:
        ctx.t0 = float(ex.t)
    try:
        if skip:  # a chaos setup failure (e.g. the restart pre-roll did not reach its boundary): no teacher run
            log.warning("teacher not run: %s", skip)
            verdict, err = {"success": False, "steps": {}}, f"chaos setup: {skip}"
        else:
            verdict = task.run(ex)
    except Exception as e:  # noqa: BLE001
        log.exception("episode crashed")
        verdict, err = {"success": False, "steps": {}}, repr(e)
    if ctx is not None:
        hook_out = ctx.run("after_policy", ex, task)
    ex.settle(1.0)
    if ctx is not None:
        for k, v in ctx.run("after_settle", ex, task).items():
            hook_out[k] = {**(hook_out.get(k) or {}), **(v or {})}
    rec = None
    if rec0 is not None:
        try:
            rec = req(bench, "praxrec.end", _timeout=900, save=True)
        except Exception as e:  # noqa: BLE001
            log.exception("recording end failed")
            err = err or f"record: {e!r}"
    if scen is not None:
        scen.before_score(task)
        setup["chaos"] = {**setup.get("chaos", {}), **scen.plan}
    gt = {}
    try:
        gt = task.score()
    except Exception as e:  # noqa: BLE001
        gt = {"error": repr(e)}
    events = sorted(getattr(task, "events", []), key=lambda e: e["t"])
    # a restart pre-roll noted the routine's events before the policy start: the subtask bounds come from the teacher's
    # run after it (events.json keeps everything)
    bound_events = [e for e in events if e["t"] >= ctx.t0 - 1e-6] if ctx is not None and ctx.t0 > t_pre + 1e-6 else events
    drift = setup.get("setup_drift_mm", {})
    setup_ok = all(v is None or v < 2.0 for k, v in drift.items() if k != task.cfg["densetone"]["prop"])
    s_robot, s_gt = bool(verdict.get("success")), gt.get("success")
    # T3 furnace: a demonstration is only valid if the furnace and its bench stayed put (randomize.TASKS
    # max_machine_shift_mm; the score itself is taken in the furnace's frame, so a shoved furnace can still score)
    mx, machine_ok, mrow = R.TASKS[a.task].get("max_machine_shift_mm"), True, {}
    if mx is not None:
        # P4b / P4c: the GT furnace_shift_mm / bench_shift_mm; P5: the GT station_moved_mm; P6: the MP-1, its bench (if the
        # server lists it as a machine) and the TC reader, measured by the recorder (randomize.machine_shifts)
        shd, sh_info = R.machine_shifts(a.task, task, gt)
        machine_ok = all(v is not None and float(v) <= mx for v in shd.values())
        mrow = {"machine_ok": machine_ok, "max_machine_shift_mm": mx}
        if a.task not in ("P4b", "P4c"):  # (P4b / P4c episode.json unchanged: their shifts are in gt)
            mrow["machine_shift_mm"] = shd
            if sh_info:
                mrow["station_shift_info_mm"] = sh_info
    sd = (rec or {}).get("station_drift_mm")
    sd_max = None if not sd else max([v for k, v in sd.items() if v is not None and k not in CARRIED.get(a.task, ())], default=None)
    row = {"task": a.task, "phase": R.TASKS[a.task]["phase"], "seed": a.seed, "level": a.level, "split": R.split_of(a.seed),
           "prompt": params["prompt"], "chaos": a.chaos or None, **CD.episode_fields(drawn, a.chaos), "stage": a.stage, **_physx(a.target),
           "sim_joints": _simjoints(a.target),
           "success_robot": s_robot, "success_gt": s_gt, "setup_ok": setup_ok, **mrow,
           "is_episode_successful": bool(s_robot and s_gt is True and setup_ok and machine_ok and not err),
           "error": err, "verdict": verdict, "gt": gt, "setup": setup, "params": params,
           "subtasks": R.TASKS[a.task]["subtasks"], "subtask_bounds": subtask_bounds(bound_events, a.task),
           "station_drift_mm": sd, "station_drift_max_mm": sd_max,
           "rec": rec, "rec_t0": None if rec is None else rec.get("t0"), "sim_s": round(ex.t, 2),
           "wall_s": round(time.monotonic() - t_wall, 1), "host": os.uname().nodename, "plan_time_scale": pts}
    from learning.data.goal_turn import goal_turn_fields  # the expert's nearest-turn goal rule + its engagements

    row.update(goal_turn_fields(events, getattr(task, "goal_turn_notes", None)))
    if ctx is not None:  # chaos-DR evidence: hook names / results, the scenario's events, the policy start, a setup failure
        row.update({"chaos_hooks": ctx.names() or None, "chaos_hook_results": CD._jsonable(hook_out) or None,
                    "chaos_events": CD._jsonable(ctx.events), "chaos_fired": CD.fired_of(CD._jsonable(setup["chaos"])),
                    "policy_t0": round(ctx.t0, 4), "preroll_s": round(ctx.t0 - t_pre, 3), "chaos_invalid": skip or None,
                    "moved_stations": list(getattr(scen, "moved_stations", ()) or ())})
        setup["chaos"] = CD._jsonable(setup["chaos"])
    (out / "episode.json").write_text(json.dumps(row, indent=1, default=float))
    (out / "events.json").write_text(json.dumps({"events": events, **({"chaos_events": row["chaos_events"]} if ctx is not None else {})},
                                                indent=1, default=float))
    log.info("EPISODE %s seed %d robot=%s gt=%s setup_ok=%s machine_ok=%s frames=%s sim %.1f s wall %.0f s", a.task, a.seed, s_robot, s_gt, setup_ok,
             machine_ok, None if rec is None else rec.get("frames"), ex.t, row["wall_s"])
    bench.close()
    return 0 if row["is_episode_successful"] else 1


if __name__ == "__main__":
    sys.exit(main())
