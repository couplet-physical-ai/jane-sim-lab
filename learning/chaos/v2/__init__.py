"""chaos v2, the "hell suite": many harsher, reproducible perturbations across ALL taught tasks (vla-bench owns it).

Same hook interface as chaos v1 (learning/chaos/__init__.py; learning/eval/episode.py runs both), plus what v2 needs:

    sc = instantiate(SCENARIOS[name], params_override, task="P2")   # a fresh, task-bound object per episode
    ov   = sc.server_overrides(params)        # dict | None -> randomize.server_spec(params, gen, ov) (any params key,
                                              #   "distractors", "stage_extra" raw USD inside /World/Lab, "env")
    stage = sc.stage_layer(stage, params, out_dir)   # optional: a stage that sublayers the episode stage and adds prims
                                              #   (the chaos hand, occluders, lamps); relative to the repo root
    ...  fresh server (learning/eval/serve_eval.py: serve_rec + EvalOps + learning.chaos.v2.server_ops plugins),
         cameras, sim.reset, randomize.apply(apply_overrides(params, ov))
    info = sc.setup(bench, task, rng, params) # once, right before the policy starts
    sc.tick(bench, t_sim)                     # every executor frame (1/30 s) while the policy runs, any policy
    hooks = sc.hooks(spec)                    # optional episode hooks (episode.load_hooks interface): on_start,
                                              #   on_frame, on_action, after_policy; ctx.on_call_hooks for vla latency
    sc.before_score(task)                     # before task.score() (ground truth only; e.g. the true ball size)
    sc.moved_stations                         # station objects the SCENARIO itself moved (wrong-station excludes them)

Rules (BRIEF + the operator): every perturbation is something that happens in a real lab; it applies IDENTICALLY to the
scripted teacher, Praxis and every candidate (same seed -> same draw, same trigger times in sim time); NO limits,
clamps, damping or rate limits in the robot or the sim (solver numerics exempt); calibrate ONLY for validity (the
episode runs, the perturbation fires and is visible, ground truth is computable, the task stays physically possible),
never toward or against anyone; then freeze (commit sha in README) before any candidate runs it. ``train_ok`` marks
scenarios vla-data may use for chaos-DR recording on ITS seeds (never 910000-919999); the others stay unseen.

Scenario names are registered without the "v2:" prefix; plans and rows use "v2:<name>" (episode.chaos_module).
Family modules (hand.py, sensing.py, scene.py, temporal.py, compound.py) register themselves via ``register``.
"""
from __future__ import annotations

import copy
import importlib
import math
import zlib
from dataclasses import dataclass, field

import numpy as np

SEED_BASE = 910000
TAUGHT_TASKS = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")
FAMILIES = ("hand", "sensing", "scene", "physics", "temporal", "compound")
# the cameras a policy sees (cell cams: scripted perception + the vla protocol; praxis_*: Praxis); referee / hero /
# establishing video cameras are never perturbed
POLICY_CAMS = ("top", "wrist_l", "wrist_r", "praxis_top", "praxis_wrist_l", "praxis_wrist_r")


def scenario_rng(name: str, seed: int) -> np.random.Generator:
    """Same recipe as v1 (``[seed, crc32(name)]``); ``name`` as the episode passes it ("v2:<name>" or + ":run")."""
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


def req(bench, op: str, **args):
    """A server op (praxrec.* / eval.* / chaos.*) on the episode's server."""
    return bench._l.run(bench.aio._t.request(op, _timeout=120, **args))


@dataclass
class Scenario:
    name: str
    family: str
    description: str
    params: dict = field(default_factory=dict)
    tasks: tuple = TAUGHT_TASKS  # tasks this scenario applies to
    train_ok: bool = False  # vla-data may record chaos-DR on it (its own seeds only)
    severity: int = 2  # 1 mild .. 3 brutal (descriptive; never tuned on results)
    # per-episode state
    task: str | None = None
    t0: float | None = None
    fired: bool = False
    plan: dict = field(default_factory=dict)
    moved_stations: list = field(default_factory=list)
    _module: str = "learning.chaos.v2"

    # ---- hooks (override what you need) -------------------------------------------------------------------------
    def server_overrides(self, params: dict) -> dict | None:
        """Called first for every episode (also starts the per-episode plan). ``params["seed"]`` is the episode seed."""
        self.plan = {}
        return None

    def stage_layer(self, stage: str, params: dict, out_dir: str) -> str | None:
        return None

    def setup(self, bench, task, rng, params: dict) -> dict:
        self.reset()
        self.plan.update(self.draw(rng, params))
        return {"scenario": f"v2:{self.name}", "family": self.family, "task": self.task, **self.plan}

    def draw(self, rng, params: dict) -> dict:
        return {}

    def tick(self, bench, t_sim: float) -> None:
        if self.t0 is None:
            self.t0 = float(t_sim)
        t = float(t_sim) - self.t0
        if not self.fired and "t_fire" in self.plan and t >= self.plan["t_fire"]:
            self.fired = True
            self.fire(bench, t)

    def fire(self, bench, t_rel: float) -> None:
        pass

    def hooks(self, spec: dict) -> list:
        return []

    def before_score(self, task) -> None:
        pass

    def reset(self) -> None:
        self.t0, self.fired = None, False

    def describe(self) -> dict:
        return {"name": f"v2:{self.name}", "family": self.family, "description": self.description, "params": self.params,
                "tasks": list(self.tasks), "train_ok": self.train_ok, "severity": self.severity}


SCENARIOS: dict[str, Scenario] = {}


def register(*scs: Scenario) -> None:
    for sc in scs:
        if sc.name in SCENARIOS:
            raise ValueError(f"duplicate chaos v2 scenario {sc.name}")
        if sc.family not in FAMILIES:
            raise ValueError(f"{sc.name}: unknown family {sc.family}")
        SCENARIOS[sc.name] = sc


def instantiate(sc: Scenario, params: dict | None = None, task: str | None = None) -> Scenario:
    """A fresh per-episode copy, bound to the task (params override the registered ones: harness checks only)."""
    out = copy.deepcopy(sc)
    if params:
        out.params = {**out.params, **params}
    out.task = task
    if task is not None and task not in out.tasks:
        raise ValueError(f"chaos v2 {sc.name} does not apply to {task} (tasks {out.tasks})")
    out.plan, out.moved_stations = {}, []
    out.reset()
    return out


OVERRIDE_KEYS = ("dish", "ball", "cart", "distractors", "boat", "carton", "light", "props_extra")


def apply_overrides(params: dict, overrides: dict | None) -> dict:
    """The params the runtime setup (randomize.apply) must use under a scenario's stage overrides (v1's rule, more keys)."""
    if not overrides:
        return params
    return {**params, **{k: v for k, v in overrides.items() if k in OVERRIDE_KEYS or k in params}}


def rand_dir(rng) -> np.ndarray:
    a = rng.uniform(0, 2 * math.pi)
    return np.array([math.cos(a), math.sin(a), 0.0])


class Compound(Scenario):
    """Several scenarios at once (each keeps its own rng stream and hooks)."""

    def __init__(self, name: str, parts: list[str], description: str, tasks: tuple | None = None, **kw):
        self._parts = list(parts)
        super().__init__(name=name, family="compound", description=description, tasks=tasks or TAUGHT_TASKS, **kw)
        self.subs: list[Scenario] = []

    def _bind(self):
        if not self.subs:
            self.subs = [instantiate(SCENARIOS[p], task=self.task) for p in self._parts]
        return self.subs

    def server_overrides(self, params):
        self.plan = {}
        ov: dict = {}
        for s in self._bind():
            o = s.server_overrides(params) or {}
            for k, v in o.items():
                if k == "distractors":
                    ov.setdefault(k, list(params.get(k, [])))
                    ov[k] += [d for d in v if d not in ov[k]]
                elif k == "stage_extra":
                    ov.setdefault(k, list(params.get(k, [])))
                    ov[k] += list(v)
                elif k == "env":
                    ov.setdefault(k, {}).update(v)
                elif k in ov and isinstance(ov[k], dict) and isinstance(v, dict):
                    ov[k] = {**ov[k], **v}
                else:
                    ov[k] = v
        if ov:
            ov["chaos"] = self.name
        return ov or None

    def stage_layer(self, stage, params, out_dir):
        for s in self._bind():
            stage = s.stage_layer(stage, params, out_dir) or stage
        return stage

    def setup(self, bench, task, rng, params):
        self.reset()
        info = {"scenario": f"v2:{self.name}", "family": "compound", "parts": {}}
        for s in self._bind():
            info["parts"][s.name] = s.setup(bench, task, scenario_rng(f"v2:{self.name}:{s.name}", int(params.get("seed", 0))), params)
        self.plan = info
        return info

    def tick(self, bench, t_sim):
        for s in self._bind():
            s.tick(bench, t_sim)

    def hooks(self, spec):
        return [h for s in self._bind() for h in (s.hooks(spec) or [])]

    def before_score(self, task):
        for s in self._bind():
            s.before_score(task)
        self.moved_stations = sorted({m for s in self.subs for m in s.moved_stations})


FAMILY_MODULES = ("hand", "sensing", "scene", "physics", "temporal", "compound")


def _load_families() -> None:
    for m in FAMILY_MODULES:
        try:
            importlib.import_module(f"{__name__}.{m}")
        except ModuleNotFoundError as e:
            if e.name != f"{__name__}.{m}":
                raise


_load_families()
