"""Eval task registry: what the referee runs per task, identically for every policy.

A task gives:
  - the stage + server env (one fresh Isaac server per episode, GPU PhysX asserted);
  - the scripted station routine (the lab_autonomy task class, its robot verdict) for the ``scripted`` policy;
  - the nominal scenario setup (praxis-data's hold-out params via learning.data.randomize.apply when present, else the
    station module's own seeded setup);
  - a ground-truth monitor (simulator state, scoring only): goal region test sampled at 10 Hz during the run (time to
    complete, failure mode) and the station's end-of-run GT score (the same function the GPU campaign used);
  - station objects for the drift metric (the 3 mm rule) and the Praxis horizon.

Two GT paths:
  - ``gt_kind == "ball_to_box"`` (P4a, the published T1 benchmark): BallToBoxGT, unchanged;
  - ``gt_kind == "routine"`` (T2: P1 P2 P7, T3: P4b P4c P5 P6): the routine's own ``task.score()`` exactly as
    praxis-data's recorder scores a demonstration (learning/data/record_ep.py), with its setup_ok / machine_ok rules
    (``judge``). The routine is built by record_ep.make_task (reused, not copied). For a learned policy the routine never
    runs, so ``RoutineGT.begin`` does the routine's own motion-free start bookkeeping (start frames of the furnace and
    bench, the balance's bench reference, ...) and ``RoutineGT.sample`` takes the instrument reading the routine would
    have taken (P2/P7 balance display, P6 thermocouple reader) from the simulator, so ``task.score()`` scores both
    policies with the same function.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


@dataclass
class TaskSpec:
    name: str  # registry key, e.g. "P4a"
    tier: str
    phase: str  # lab phase name (demo/results/loop/<phase>*)
    title: str  # human title
    config: str  # robots/config/*.yaml
    stage: str  # robots/stages/*.usda
    station: str  # tools/showcase/robot_cams.json key (hero cam)
    server_env: dict = field(default_factory=dict)  # LAB_START_Q etc. (LAB_GPU=1, LAB_FSTOP=2.8 always)
    prompt: str = ""  # fallback Praxis prompt (praxis-train's PROMPTS[task] wins)
    horizon_s: float = 45.0  # Praxis episode cap (sim s); scripted runs until its routine returns
    success_hold_s: float = 2.0  # Praxis episode ends this long after the GT goal state is reached and held
    station_objects: tuple = ()  # machines / props whose drift counts for the 3 mm rule
    drift_limit_mm: float = 3.0
    scripted_inset: str = "top"  # robot camera shown in the scripted video inset (the task switches it itself)
    # -- T2 / T3 (gt_kind "routine"); P4a keeps the defaults ---------------------------------------
    gt_kind: str = "ball_to_box"  # "ball_to_box" (P4a: BallToBoxGT) | "routine" (the routine's own task.score())
    rz_key: str = ""  # praxis-data's learning.data.randomize.TASKS key ("P1", ...; P4a is "T1" there)
    reset_home: bool = False  # sim.reset(seed, home=...) = randomize.TASKS[rz_key]["reset_home"] (record_ep)
    max_machine_shift_mm: float | None = None  # randomize.TASKS max_machine_shift_mm (record_ep machine_ok); None = no gate
    gt_station_keys: tuple = ()  # GT score keys (mm) that are station shifts too (strict rule), e.g. P2 bench_moved_mm
    ball_prop: str | None = None  # the free ball (trace + excluded from drift / setup_ok), None = no single ball (P1)
    episode_timeout_s: int | None = None  # batch wall cap per episode (max with --episode-timeout); None = the flag

    @property
    def routine(self) -> bool:
        return self.gt_kind == "routine"

    # -- scripted routine + its GT ------------------------------------------------------------
    def scripted_task(self, bench, cfg, stage: str | None = None, seed: int = 0):
        """The station routine, built on the EPISODE's stage (praxis-data's per-episode DR stage when given: the
        routine's collision map must be the scene the server runs)."""
        stage = stage or self.stage
        if self.name == "P4a":
            from lab_autonomy.furnace_loop import BoatFill

            cfg["stage"] = stage
            return BoatFill(bench, cfg, stage_path=REPO / stage)
        if self.routine:  # praxis-data's recorder builds it exactly as the phase's main() does: reuse it
            from learning.data import record_ep

            return record_ep.make_task(self.rz_key, bench, str(stage), int(seed))
        raise NotImplementedError(self.name)

    def default_setup(self, bench, task, rng) -> dict:
        """The station module's own seeded scenario setup (used only when no hold-out params are given)."""
        if self.routine:
            raise ValueError(f"{self.name}: T2/T3 episodes need params (plan.py fills randomize.sample() params for --dev-seeds)")
        if self.name == "P4a":
            from openyam_bench.geometry import Pose

            from lab_autonomy.run_transfer import place_prop, random_quat

            cfg, r = task.cfg, task.cfg["densetone"]["diameter"] / 2
            W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
            rz = cfg["randomize"]
            ang, rad = rng.uniform(0, 2 * np.pi), rz["pick_radius"] * np.sqrt(rng.random())
            cx, cy = rz["fixture_center"]
            p0 = (W_S @ np.array([cx + rad * np.cos(ang), cy + rad * np.sin(ang), rz["fixture_floor_z"] + r + 0.001, 1.0]))[:3]
            place_prop(bench, cfg["densetone"]["prop"], [*p0.tolist(), *random_quat(rng)])
            return {"ball_start_lab": [round(cx + rad * np.cos(ang), 4), round(cy + rad * np.sin(ang), 4)], "setup": "furnace_loop.P4a default"}
        raise NotImplementedError(self.name)

    def gt_monitor(self, bench, cfg, stask=None, policy: str = "scripted"):
        if self.name == "P4a":
            return BallToBoxGT(bench, cfg)
        if self.routine:
            return RoutineGT(self, bench, stask, policy)
        raise NotImplementedError(self.name)


class BallToBoxGT:
    """Ground truth for 'densetone from the dish into the boat' (scoring only, never given to any policy).

    region(p) classifies the ball position: boat (inside the boat footprint at floor rest height: the GT success
    geometry of run_transfer.gt_score), boat_rim, dish, bench, air (held / lifted > 6 cm above the bench), floor."""

    def __init__(self, bench, cfg):
        from openyam_bench.geometry import Pose

        self.bench, self.cfg = bench, cfg
        self.prop = cfg["densetone"]["prop"]
        self.r = cfg["densetone"]["diameter"] / 2
        self.S_W = Pose.from_list(bench.description.stage_from_world).matrix  # world -> lab
        gi = cfg["place"]["gt_inside"]
        self.gi = gi
        self.Ta = self._boat_frame()
        self.dish_c = np.asarray(cfg["pick"]["center"], float)
        self.surface_z = float(cfg["pick"]["surface_z"])
        self.start = None

    def _boat_frame(self) -> np.ndarray:
        ms = self.bench._l.run(self.bench.aio._t.request("machine.list"))
        m = next(x for x in ms if x["id"] == self.gi["machine"])
        As = [np.array(a["T_world"]) for k, a in m["affordances"].items() if k.split("/")[-1].startswith(self.gi["aff_prefix"])]
        Ta = As[0].copy()
        Ta[:3, 3] = np.mean([A[:3, 3] for A in As], axis=0)
        return Ta

    def ball(self) -> np.ndarray:
        return np.asarray(self.bench.world[self.prop].pose.position, float)

    def lab(self, p) -> np.ndarray:
        return (self.S_W @ np.array([*p, 1.0]))[:3]

    def in_goal(self, p) -> bool:
        loc = np.linalg.inv(self.Ta) @ np.array([*p, 1.0])
        lim = self.gi["inner_half"] - self.r + 0.002
        dz = float(-loc[2] - self.gi["rest_dz"])
        return bool(abs(loc[0]) < lim and abs(loc[1]) < lim and abs(dz) < 0.003)

    def region(self, p) -> str:
        if self.in_goal(p):
            return "boat"
        q = self.lab(p)
        loc = np.linalg.inv(self.Ta) @ np.array([*p, 1.0])
        if q[2] < self.surface_z - 0.10:
            return "floor"
        if q[2] > self.surface_z + 0.06:
            return "air"
        if abs(loc[0]) < 0.065 and abs(loc[1]) < 0.065:
            return "boat_rim"
        if np.hypot(*(q[:2] - self.dish_c)) < 0.075 and q[2] < self.surface_z + 0.05:
            return "dish"
        return "bench"

    def boat_mm(self, p) -> float:
        """Horizontal distance of the ball from the goal (boat) centre, in the boat frame, mm."""
        loc = np.linalg.inv(self.Ta) @ np.array([*p, 1.0])
        return float(1e3 * np.hypot(loc[0], loc[1]))

    def classify(self, trace: list[dict], success_gt: bool, extra: dict) -> str:
        """Failure mode from the 10 Hz ball trace (lab frame z) + the final region."""
        if extra.get("error"):
            return "exception"
        if success_gt:
            return "success"
        if not trace:
            return "no_trace"
        z0 = trace[0]["lab"][2]
        lifted = max(t["lab"][2] for t in trace) - z0 > 0.02
        moved = max(np.linalg.norm(np.asarray(t["lab"]) - np.asarray(trace[0]["lab"])) for t in trace)
        final = trace[-1]["region"]
        if final == "air":
            return "still_held_at_end"
        if final == "floor":
            return "ball_on_floor"
        if final == "boat_rim":
            return "missed_boat_rim"
        if final == "boat":
            return "in_boat_not_at_rest"
        if not lifted:
            return "no_contact" if moved < 0.003 else "pushed_not_lifted"
        if final == "dish":
            return "dropped_back_in_dish"
        return "dropped_on_bench"


# ---------------------------------------------------------------------------------------------- T2 / T3: routine GT
class RoutineGT:
    """Ground truth for the T2 / T3 tasks: the routine's own ``task.score()`` (as praxis-data's recorder), plus a 10 Hz
    trace for forensics (the ball's position when the task has one free ball; the station objects' positions).

    Scripted episodes: the routine runs and keeps its own bookkeeping; this monitor only READS positions (it never
    writes to the routine: its RRT seeds are ``len(task.events)``, so even a note would change the teacher's plans).

    Learned policies (praxis / hold): the routine never runs, so
      - ``begin(ex)`` (after the 0.5 s settle, before the policy) does the routine's own motion-free start bookkeeping
        that its score reads: P2/P7 ``Weigh._start`` (readings, gt_on_pan, bench_start); P4b/P4c ``_Phase._start`` +
        ``taught_refs()`` (the furnace / bench start frames: furnace_shift_mm / bench_shift_mm); P5 ``_start`` +
        ``station_moved("start")`` (station_moved_mm); P6 the reader's air reading (``TCProbe.run``'s ``air``). P1 needs
        nothing (``_apply_carton`` already took gt_initial / props0).
      - ``sample(t)`` takes the instrument reading the routine would have taken, from the simulator, with the routine's
        own rule, and writes it where the routine's score() reads it:
          P2 / P7 (``Weigh.read_mass``: wait for a stable display, settle 0.3 s, read; gt_on_pan = the ball's lab pose
          then): the first moment the ball has rested on the pan (score()'s on-pan geometry, < 1 mm in 0.3 s) with the
          display powered and stable for >= 0.5 s continuously -> readings['mass_g'] = reading_g, gt_on_pan = ball.
          P6 (``TCProbe`` touch loop: settled = within settle_window_s up < settle_band_c and not falling faster than
          0.7 C/s, reading > air + 5 C): the first such sample -> reading, gt_ball_at_read (object_temp_c),
          gt_contact_at_read (tip_contact).
    No early stop: the score's checks need settles (CartonPick / Unload settle inside score()), so a learned policy
    runs to the task horizon."""

    def __init__(self, spec: "TaskSpec", bench, stask, policy: str):
        self.spec, self.bench, self.stask, self.policy = spec, bench, stask, policy
        self.referee = policy != "scripted"
        self.prop = spec.ball_prop
        self.errors: dict[str, int] = {}
        self.read: dict | None = None  # the referee's instrument reading (learned policies)
        self.start: dict = {}
        self._hist: list = []  # P2/P7: (t, ok) ; P6: (t, reading_c)
        self._pan: list = []  # P2/P7: (t, ball lab) on the pan
        try:
            from openyam_bench.geometry import Pose

            self.S_W = Pose.from_list(bench.description.stage_from_world).matrix
        except Exception:  # noqa: BLE001 - offline fakes
            self.S_W = np.eye(4)

    def _err(self, k: str, e: Exception) -> None:
        self.errors[k] = self.errors.get(k, 0) + 1
        if self.errors[k] == 1:
            self.start.setdefault("errors", {})[k] = repr(e)

    # -- learned policies: the routine's start bookkeeping -------------------------------------------
    def begin(self, ex) -> dict:
        if not self.referee:
            return {}
        st, k = self.stask, self.spec.name
        st.ex = ex
        try:
            if k in ("P2", "P7"):
                if k == "P7":  # Reweigh.run sets it before the routine; its score() reports the (scripted-only) crack check
                    st.crack = None
                st._start(ex)
                s = st.state()
                self.start = {"balance": {x: s.get(x) for x in ("power", "reading_g", "stable", "tare_g", "doors_closed")}}
            elif k in ("P4b", "P4c"):
                st._start(ex)
                st.taught_refs()
                s = st.state()
                self.start = {"furnace": {x: s.get(x) for x in ("power", "setpoint_c", "door_open")}, "door_lift": round(st.joint("door_lift"), 4)}
            elif k == "P5":
                st._start(ex)
                try:
                    st.station_moved("start")
                except Exception:  # noqa: BLE001 - as Unload.run: no station frames on this stage
                    st._frames0 = {}
            elif k == "P6":
                s = st.probe_state()
                self.start = {"air_c": float(s.get("reading_c")), "probe_in_clip": s.get("probe_in_clip")}
        except Exception as e:  # noqa: BLE001 - recorded; the score then fails on what is missing
            self._err("begin", e)
        return self.start

    # -- 10 Hz trace + the referee's instrument reading ---------------------------------------------
    def lab(self, p) -> np.ndarray:
        return (self.S_W @ np.array([*p, 1.0]))[:3]

    def sample(self, t: float, station_objects=()) -> dict:
        e: dict = {"t": round(t, 3)}
        if self.prop:
            try:
                p = np.asarray(self.bench.world[self.prop].pose.position, float)
                e["p"], e["lab"] = np.round(p, 4).tolist(), np.round(self.lab(p), 4).tolist()
            except Exception as ex_:  # noqa: BLE001
                self._err("ball", ex_)
        for name in station_objects:
            try:
                e.setdefault("st", {})[name] = np.round(np.asarray(self.bench.world[name].pose.position, float), 5).tolist()
            except Exception:  # noqa: BLE001
                pass
        if self.referee and self.read is None:
            try:
                if self.spec.name in ("P2", "P7"):
                    self._balance(t, e)
                elif self.spec.name == "P6":
                    self._probe(t, e)
            except Exception as ex_:  # noqa: BLE001
                self._err("reading", ex_)
        return e

    def _balance(self, t: float, e: dict) -> None:
        st = self.stask
        ball = np.asarray(st.lab_pose_ball(), float)
        pB = st.geom.to_B((st.world_T_stage @ np.array([*ball, 1.0]))[:3])
        on_pan = bool(abs(pB[2] - (st.pan_top + st.r)) < 0.004 and np.hypot(pB[0] + 0.028, pB[1]) < 0.06)  # Weigh.score
        self._pan = [x for x in self._pan if x[0] >= t - 0.45] + ([(t, ball)] if on_pan else [])
        old = [x for x in self._pan if t - 0.35 <= x[0] <= t - 0.25]
        rest = on_pan and bool(old) and float(np.linalg.norm(old[0][1] - ball)) < 0.001
        s = st.state() if on_pan else {}
        ok = bool(rest and s.get("power") and s.get("stable"))
        e["pan"] = {"on": on_pan, "rest": rest, "stable": s.get("stable"), "g": s.get("reading_g")}
        if not ok:
            self._hist = []
            return
        self._hist.append(t)
        if t - self._hist[0] >= 0.5 - 1e-6:
            val = float(s.get("reading_g"))
            st.readings["mass_g"] = val
            st.gt_on_pan = np.round(ball, 4).tolist()
            self.read = {"t": round(t, 3), "mass_g": val, "ball_lab": st.gt_on_pan}

    def _probe(self, t: float, e: dict) -> None:
        st = self.stask
        s = st.probe_state()
        rd = float(s.get("reading_c"))
        e["tc"] = {"c": round(rd, 2), "contact": s.get("tip_contact")}
        air = float(self.start.get("air_c", rd))
        win = float(st.pc.get("settle_window_s", 3.0))
        band = float(st.pc.get("settle_band_c", 0.5))
        self._hist = [h for h in self._hist if h[0] >= t - win] + [(t, rd)]
        w = self._hist
        if (len(w) >= 3 and w[-1][0] - w[0][0] >= 0.8 * win and rd > air + 5.0
                and -0.7 * (w[-1][0] - w[0][0]) < w[-1][1] - w[0][1] < band):  # TCProbe.run's settle rule
            st.reading = rd
            st.gt_ball_at_read = s.get("object_temp_c")
            st.gt_contact_at_read = s.get("tip_contact")
            self.read = {"t": round(t, 3), "reading_c": rd, "ball_true_c": st.gt_ball_at_read, "tip_contact": st.gt_contact_at_read}

    def info(self) -> dict:
        return {"referee": self.referee, "start": self.start, "reading": self.read, "errors": self.errors}


def _all_lt(a, b, lim) -> bool | None:
    if a is None or b is None:
        return None
    return bool(np.all(np.abs(np.asarray(a, float)[:2] - np.asarray(b, float)[:2]) < lim))


def gt_checks(task: str, gt: dict, cfg: dict | None = None) -> list[tuple[str, bool | None]]:
    """The routine's GT success formula split into named parts, in the task's subtask order (from each score() in
    robots/lab_autonomy). Used for ``failure_mode`` (gt_fail:<first failing part>) and ``progress``; the success
    itself is always the score's own ``success``. ``cfg`` = the routine's config (P2/P7 gt_tol_g, P4b hearth_z)."""
    cfg = cfg or {}
    g = gt.get
    if task == "P1":  # CartonPick.score: exactly one carton ball at rest in the dish
        n = len(g("balls_in_dish") or {})
        # first subtask: a ball taken out of the carton (score()'s moved_m: carton balls displaced from their start;
        # > 15 cm = out of the tray; a scripted pick lifts one ~0.9 m away)
        left = any(float(v) > 0.15 for v in (g("moved_m") or {}).values())
        return [("ball_left_carton", left), ("ball_in_dish", n >= 1), ("exactly_one_ball_in_dish", n == 1)]
    if task in ("P2", "P7"):  # Weigh.score
        tol = float((cfg.get("balance") or {}).get("gt_tol_g", 0.15))
        err = g("error_g")
        return [("ball_on_pan_at_reading", g("ball_on_pan_at_reading") is True),
                ("reading_within_tol", err is not None and abs(float(err)) <= tol),
                ("ball_in_dish_end", bool(g("ball_in_dish_end"))),
                ("door_shut_end", bool(g("door_shut_end")) or not g("door_shut_required"))]
    if task == "P4b":  # LoadA.score
        b, d = g("boat_lab"), g("ball_lab")
        hz = (cfg.get("furnace") or {}).get("hearth_z")
        lift = g("door_lift")
        return [("door_open", None if lift is None else lift > 0.26),
                ("boat_in_furnace", None if b is None else b[0] < -2.12),
                ("boat_on_hearth", None if b is None or hz is None else abs(b[2] - float(hz) - 0.004) < 0.008),
                ("ball_in_boat", _all_lt(d, b, 0.046))]
    if task == "P4c":  # CloseB.score
        fx, lift = g("boat_front_x"), g("door_lift")
        return [("boat_pushed_home", None if fx is None else fx < -2.12), ("ball_in_boat", _all_lt(g("ball_lab"), g("boat_lab"), 0.046)),
                ("door_shut", None if lift is None else lift <= 0.004), ("power_on", bool(g("power")))]
    if task == "P5":  # Unload.score
        return [("door_up", g("door_up")), ("boat_on_bench", g("boat_on_bench")), ("ball_in_boat", g("ball_in_boat")),
                ("at_rest", g("at_rest")), ("station_ok", g("station_ok"))]
    if task == "P6":  # TCProbe.score
        rd, tb = g("reading_c"), g("ball_true_c_at_reading")
        ball = cfg.get("densetone", {}).get("prop", "densetone")
        return [("reading_of_ball", rd is not None and tb is not None and abs(float(rd) - float(tb)) < 5.0 and ball in (g("tip_contact_at_reading") or "")),
                ("probe_in_clip", bool(g("probe_in_clip")))]
    return []


def judge(spec: "TaskSpec", policy: str, *, verdict: dict, gt: dict, setup: dict, shifts: dict, drift_mm: dict,
          err: str = "", cfg: dict | None = None) -> dict:
    """Success / strict / failure mode of one T2 / T3 episode, praxis-data's record_ep rules (minus the recording):

      setup_ok   = every setup_drift_mm (except the ball) is None or < 2 mm          (record_ep)
      machine_ok = every gated machine shift (randomize.machine_shifts) is not None and <= max_machine_shift_mm, when the
                   task has one (T3: 3 mm); T2 has no gate -> True                   (record_ep)
      scripted success = robot verdict AND GT is True AND setup_ok AND machine_ok AND no exception (is_episode_successful)
      learned  success = GT is True AND setup_ok AND machine_ok                      (no robot verdict)
      station_drift_mm = max over the gated machine shifts, the GT's own station keys (gt_station_keys) and the referee's
                   snapshot drift of spec.station_objects; strict = success AND station_drift_mm <= 3 mm (None = nothing
                   measured -> not counted against it, as P4a; the missing names are in the row)
      failure_mode: success (station_disturbed when strict fails) | exception | setup_bad | gt_fail:<first failing part of
                   the score> (gt_checks; gt_fail:score_error when score() raised, gt_fail when no part names it) |
                   machine_moved | robot_verify_miss (GT, setup and machines fine, the routine's own verdict said no)"""
    ball = spec.ball_prop or (cfg or {}).get("densetone", {}).get("prop")
    sd = (setup or {}).get("setup_drift_mm") or {}
    setup_ok = all(v is None or v < 2.0 for k, v in sd.items() if k != ball)
    mx = spec.max_machine_shift_mm
    machine_ok = True if mx is None else all(v is not None and float(v) <= mx for v in (shifts or {}).values())
    success_gt = gt.get("success") is True
    scripted = policy == "scripted"
    success_robot = bool(verdict.get("success")) if scripted else None
    if scripted:
        success = bool(success_robot and success_gt and setup_ok and machine_ok and not err)
    else:
        success = bool(success_gt and setup_ok and machine_ok)
    st = {f"machine:{k}": v for k, v in (shifts or {}).items()}
    st.update({f"gt:{k}": gt.get(k) for k in spec.gt_station_keys})
    st.update({k: drift_mm.get(k) for k in spec.station_objects if isinstance(drift_mm.get(k), (int, float))})
    vals = [float(v) for v in st.values() if isinstance(v, (int, float))]
    st_drift = round(max(vals), 2) if vals else None
    station_ok = st_drift is None or st_drift <= spec.drift_limit_mm
    checks = gt_checks(spec.name, gt, cfg)
    if success:
        fm = "success"
    elif err:
        fm = "exception"
    elif not setup_ok:
        fm = "setup_bad"
    elif not success_gt:
        if "error" in gt:
            fm = "gt_fail:score_error"
        else:
            bad = next((k for k, v in checks if not v), None)
            fm = f"gt_fail:{bad}" if bad else "gt_fail"
    elif not machine_ok:
        fm = "machine_moved"
    elif scripted and not success_robot:
        fm = "robot_verify_miss"
    else:
        fm = "unknown"
    if success and not station_ok:
        fm = "station_disturbed"
    first_bad = next((i for i, (_, v) in enumerate(checks) if not v), len(checks))
    return {"success": success, "success_gt": success_gt, "success_robot": success_robot, "setup_ok": setup_ok,
            "machine_ok": machine_ok, "max_machine_shift_mm": mx, "machine_shift_mm": shifts, "station_shifts_mm": st,
            "station_drift_mm": st_drift, "station_ok": station_ok, "success_strict": bool(success and station_ok),
            "station_objects_missing": [k for k in spec.station_objects if not isinstance(drift_mm.get(k), (int, float))],
            "failure_mode": fm,
            "progress": {"checks": {k: v for k, v in checks}, "parts_done_in_order": first_bad, "parts": len(checks), "success": success}}


TASKS: dict[str, TaskSpec] = {
    "P4a": TaskSpec(
        name="P4a", tier="T1", phase="P4a_boat_fill", title="P4a dish → alumina boat (densetone transfer)",
        config="robots/config/lab_boat_fill.yaml", stage="robots/stages/lab_boat_fill.usda", station="furnace_staging",
        server_env={},  # P4a starts at Anvil home (no LAB_START_Q), as in the GPU campaign and praxis-data's demos
        prompt="Pick up the white ball from the glass dish, then place the white ball in the alumina boat",
        horizon_s=45.0,
        station_objects=("bench_mobile_3", "alumina_boat_crucible", "sample_dish"),
    ),
}

# ---------------------------------------------------------------------------------------------- T2 / T3
# Stage, config, server env, prompt, start pose (reset_home), station and the machine-shift gate come from praxis-data's
# learning.data.randomize.TASKS (one source of truth with the recorder); the rest is the referee's:
#
# Praxis horizon = 2 x the scripted teacher's typical episode sim time, rounded up to 5 s. Teacher time = recorded rows
# per SUCCESSFUL episode / 15 Hz (rows span praxrec.begin .. end: the 0.5 s settle, the routine, the 1.0 s settle):
#   P4a (reference, unchanged 45 s): 99,627 rows / 491 eps = 202.9 rows = 13.5 s   (DATASETS.md T1 total)
#   P1 : (19,627 + 14,558) / (38 + 28) = 518.0 rows = 34.5 s -> 69.1 -> 70 s       (DATASETS.md t2_p1_r1_part001+002)
#   P2 : (15,855 + 10,678) / (16 + 11) = 982.7 rows = 65.5 s -> 131.0 -> 135 s     (DATASETS.md t2_p2_r1_part001+002)
#   P7 : (13,223 + 12,250) / (13 + 12) = 1018.9 rows = 67.9 s -> 135.9 -> 140 s    (DATASETS.md t2_p7_r1_part001+002)
#   P4b: 6,862 / 16 = 428.9 rows = 28.6 s -> 57.2 -> 60 s                           (DATASETS.md t3_p4b_r1_part001)
#   P4c: 4,108 / 9 = 456.4 rows = 30.4 s -> 60.9 -> 65 s                            (DATASETS.md t3_p4c_r1_part001)
#   P5 : dev s1 + s3 frames (1037 + 1027) / 2 = 1032 rows = 68.8 s -> 137.6 -> 140 s (T3_NOTES.md T3b dev table; no cut yet)
#   P6 : dev s1-s3 frames (815 + 839 + 824) / 3 = 826 rows = 55.1 s -> 110.1 -> 115 s (T3_NOTES.md T3b dev table; no cut yet)
# episode_timeout_s (batch wall cap): praxis-data's recorder --episode-timeout for the task (T3_NOTES.md "For the parent":
# P4b 3600, P4c 5400, P6 5400, P5 6000; T2_NOTES.md: P2/P7 ~30 min, P1 ~13 min wall on a shared box -> 5400 / 3600).
# Station objects for the strict rule: T3 = the gated machine shifts (randomize.machine_shifts: P4b/P4c furnace + bench
# from the GT, P5 GT station_moved_mm, P6 MP-1 + bench_mobile_1 + TC reader); the furnace's own snapshot drift is NOT
# used (its door affordances move by design). T2 has no gate in randomize: the GT's own station keys (P1 the carton body
# carton_moved_mm, P2/P7 the balance's bench bench_moved_mm) + the referee snapshot of the dish / the balance.
_LOCAL = {
    "P1": dict(title="P1 carton → inspect → dish", horizon_s=70.0, station_objects=("sample_dish",),
               gt_station_keys=("carton_moved_mm",), ball_prop=None, scripted_inset="wrist_l", episode_timeout_s=3600),
    "P2": dict(title="P2 weigh the ball on the balance", horizon_s=135.0, station_objects=("bench_scale_ne", "sample_dish"),
               gt_station_keys=("bench_moved_mm",), ball_prop="densetone", episode_timeout_s=5400),
    "P7": dict(title="P7 re-weigh the fired ball", horizon_s=140.0, station_objects=("bench_scale_ne", "sample_dish"),
               gt_station_keys=("bench_moved_mm",), ball_prop="densetone", episode_timeout_s=5400),
    "P4b": dict(title="P4b load the boat into the furnace", horizon_s=60.0, ball_prop="densetone", episode_timeout_s=3600),
    "P4c": dict(title="P4c push home, close the door, power on", horizon_s=65.0, ball_prop="densetone", episode_timeout_s=5400),
    "P5": dict(title="P5 unload the boat from the furnace", horizon_s=140.0, ball_prop="densetone", episode_timeout_s=6000),
    "P6": dict(title="P6 thermocouple on the ball", horizon_s=115.0, ball_prop="densetone", episode_timeout_s=5400),
}


def _routine_spec(key: str, R) -> TaskSpec:
    t = R.TASKS[key]
    return TaskSpec(
        name=key, tier=t["tier"], phase=t["name"], config=t["config"], stage=t["base_stage"], station=t["station"],
        server_env={k: v for k, v in t["env"].items() if k not in ("LAB_GPU", "LAB_FSTOP")}, prompt=t["prompt"],
        gt_kind="routine", rz_key=key, reset_home=bool(t.get("reset_home", False)), max_machine_shift_mm=t.get("max_machine_shift_mm"),
        **_LOCAL[key])


try:
    _R = importlib.import_module("learning.data.randomize")
    for _k in _LOCAL:
        if _k in _R.TASKS:
            TASKS[_k] = _routine_spec(_k, _R)
except ImportError:  # no praxis-data tree: P4a only
    pass


def get(name: str) -> TaskSpec:
    return TASKS[name]


def load_holdout(task: str, path: str | None = None) -> list[dict]:
    """praxis-data's hold-out list (learning/data/holdout/T1_P4a.json etc.). Each entry has at least ``seed`` and
    ``params`` (the full randomization). Eval seeds must be >= 900000 (praxis-data's reserved hold-out range)."""
    import json

    spec = TASKS[task]
    p = Path(path) if path else REPO / f"learning/data/holdout/{spec.tier}_{task}.json"
    d = json.loads(p.read_text())
    eps = d["episodes"] if isinstance(d, dict) else d
    bad = [e["seed"] for e in eps if int(e["seed"]) < 900000]
    if bad:
        raise ValueError(f"hold-out {p} has seeds outside the reserved range (>= 900000): {bad[:5]}")
    if spec.routine:  # T2 / T3: randomize.sample params of THIS task (a wrong file would set up another station)
        wrong = [e["seed"] for e in eps if e.get("task") != spec.rz_key]
        if wrong:
            raise ValueError(f"hold-out {p}: entries not for task {spec.rz_key}: seeds {wrong[:5]}")
    return eps


def randomizer():
    """praxis-data's learning.data.randomize (apply(bench, task, params)) if it exists, else None."""
    try:
        return importlib.import_module("learning.data.randomize")
    except ImportError:
        return None


PROGRESS_STAGES = ("touched", "lifted", "carried", "near_boat", "success")


def progress(trace: list[dict], success: bool) -> dict:
    """Sub-goal progress of a ball transfer from the 10 Hz GT trace, so learning shows before success moves:
    touched = ball moved >= 3 mm; lifted = raised >= 2 cm; carried = ever > 6 cm above the bench (region "air");
    near_boat = ever within 60 mm (horizontal) of the boat centre (traces from 23:50Z on carry boat_mm; else None);
    min_boat_mm = closest approach. Ground truth only, identical for every policy."""
    if not trace:
        return {k: None for k in PROGRESS_STAGES} | {"min_boat_mm": None}
    p0 = np.asarray(trace[0]["lab"], float)
    moved = max(float(np.linalg.norm(np.asarray(t["lab"], float) - p0)) for t in trace)
    rise = max(t["lab"][2] for t in trace) - p0[2]
    bm = [t["boat_mm"] for t in trace if t.get("boat_mm") is not None]
    mb = round(min(bm), 1) if bm else None
    return {"touched": bool(moved >= 0.003), "lifted": bool(rise >= 0.02), "carried": any(t.get("region") == "air" for t in trace),
            "near_boat": (mb <= 60.0) if mb is not None else (True if success else None), "success": bool(success), "min_boat_mm": mb}
