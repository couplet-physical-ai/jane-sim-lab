"""Chaos-domain-randomised teacher recording (vla-data, BRIEF Phase 2 lever 1).

The scripted teacher records a demonstration while ONE (or, in compound mode, two) randomly drawn chaos scenarios
happen to it, so trained policies see bad states and the teacher's recoveries. Only teacher successes are kept: the
success label and aggregate.py's _success / _failed split are unchanged.

    name, params = draw("T1", 3017, "learning.chaos.v2")              # pure, deterministic per (task, seed, options)
    dr = build(name, params)                                           # the scenario object(s) + the registry's helpers
    ov = dr.scenario.server_overrides(sample_params)                   # then exactly the existing chaos hook path
    ...

record_ep.py / worker.py: ``--chaos-dr learning.chaos.v2[:family,family]`` (+ ``--chaos-dr-compound P``,
``--chaos-dr-keep keep.json``, ``--chaos-dr-dev``, ``--allow-eval-suite-for-dev``). The episode.json gets
``chaos_dr: {registry, scenario, params, train_ok}`` and ``perturbed: true``; the realised perturbation (fire times,
speeds, ...) is in ``setup.chaos`` exactly as for ``--chaos``.

Registry contract (a module exposing ``SCENARIOS: dict[name, scenario]``; chaos v2 = ``learning.chaos.v2``):
- each scenario has the v1 hooks ``server_overrides(params)``, ``setup(bench, task, rng, params)``,
  ``tick(bench, t_sim)``, ``before_score(task)``, ``reset()`` and a ``plan`` dict (the realised draw);
- ``train_ok: bool``: True = may be used for training data. Anything else (False, missing) is never drawn, and naming
  it in a filter is refused;
- per-task applicability: ``applies_to(task) -> bool``, or ``tasks`` (iterable of task ids; ``None`` / ``"*"`` = every
  task). A scenario declaring neither is NOT applicable (no silent guess);
- optional: ``family`` (default: the scenario name), ``params`` (its documented ranges; recorded), ``compound_ok``
  (default True), ``excludes`` (names / families it must not be combined with);
- module level, optional: ``scenario_rng(name, seed)`` and ``apply_overrides(params, overrides)`` (default: the v1
  ones in learning.chaos), ``EVAL_ONLY = True`` marks a frozen eval suite.

Magnitude and timing are NOT re-drawn here: every scenario randomises them inside its own documented range from its
own ``scenario_rng(name, seed)`` (stage overrides) and ``scenario_rng(name + ':run', seed)`` (setup), with seed = the
RECORDING seed. So a single draw of scenario X on seed s runs exactly what ``--chaos X`` would run on seed s.

Rules (hard): only train_ok scenarios; recording seeds 3000..899999 only; never a hold-out / reserved seed (>= 900000:
nominal hold-outs, chaos v2 910000-919999, lab day 920000-929999, film 930000-939999); the frozen chaos v1 eval suite
(learning.chaos) is never a training registry: only with ``allow_eval_suite_for_dev`` on dev seeds 0..999 (pipeline
testing; those episodes are split "dev" and train_ok false, and aggregate.py refuses both). No limits, clamps or
damping anywhere: perturbations are lab events only (the scenarios' own rule).
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = 1
CHAOS_DR_SEEDS = (3000, 899999)  # production recording seeds (1000..2999: the nominal rounds' seeds)
DEV_SEEDS = (0, 999)  # = randomize.DEV_SEEDS: never trained on
FORBIDDEN_FROM = 900000  # hold-out 900000-900999 + reserved suites 910000-939999 (learning/eval/BAKEOFF.md): never
EVAL_SUITE_MODULES = ("learning.chaos",)  # chaos v1: the FROZEN eval suite (11 T1 scenarios on hold-out seeds)
V1_TASKS = ("T1",)  # chaos v1 is defined on T1 only (its README)


class ChaosDRRefused(ValueError):
    """A draw that the recording rules forbid (held-out scenario, hold-out seed, eval suite, nothing applicable)."""


# ------------------------------------------------------------------------------------------------ registry
def parse_spec(spec: str) -> tuple[str, list[str] | None]:
    """``"learning.chaos.v2:hand,surface"`` -> ("learning.chaos.v2", ["hand", "surface"]); no ``:`` -> all families."""
    mod, _, fams = spec.partition(":")
    mod = mod.strip()
    if not mod:
        raise ChaosDRRefused(f"--chaos-dr {spec!r}: no registry module")
    out = [f.strip() for f in fams.split(",") if f.strip()] if fams else []
    return mod, (out or None)


def load_registry(registry: str | ModuleType) -> ModuleType:
    mod = importlib.import_module(registry) if isinstance(registry, str) else registry
    if not isinstance(getattr(mod, "SCENARIOS", None), dict):
        raise ChaosDRRefused(f"{mod.__name__}: no SCENARIOS dict")
    return mod


def is_eval_suite(mod: ModuleType) -> bool:
    if mod.__name__ in EVAL_SUITE_MODULES or getattr(mod, "EVAL_ONLY", False):
        return True
    try:
        import learning.chaos as v1

        return mod.SCENARIOS is v1.SCENARIOS
    except Exception:  # noqa: BLE001
        return False


def registry_fns(mod: ModuleType):
    """The registry's own scenario_rng / apply_overrides (fallback: chaos v1's, the documented defaults)."""
    rng_fn, ov_fn = getattr(mod, "scenario_rng", None), getattr(mod, "apply_overrides", None)
    if rng_fn is None or ov_fn is None:
        import learning.chaos as v1

        rng_fn, ov_fn = rng_fn or v1.scenario_rng, ov_fn or v1.apply_overrides
    return rng_fn, ov_fn


def registry_sha256(mod: ModuleType) -> str | None:
    """sha256 over the registry's source (every .py of a package, sorted), so a draw names the exact code it ran."""
    f = getattr(mod, "__file__", None)
    if not f:
        return None
    p = Path(f)
    files = sorted(p.parent.rglob("*.py")) if p.name == "__init__.py" else [p]
    h = hashlib.sha256()
    for q in files:
        if "__pycache__" in q.parts:
            continue
        h.update(str(q.relative_to(p.parent)).encode() + b"\0" + q.read_bytes() + b"\0")
    return h.hexdigest()


def family_of(scen) -> str:
    return str(getattr(scen, "family", None) or scen.name)


def applies(scen, task: str, eval_suite: bool = False) -> bool:
    fn = getattr(scen, "applies_to", None)
    if callable(fn):
        return bool(fn(task))
    if hasattr(scen, "tasks"):
        t = scen.tasks
        return t is None or t == "*" or task in tuple(t)
    return eval_suite and task in V1_TASKS


def train_ok(scen) -> bool:
    return getattr(scen, "train_ok", None) is True


def frozen_train_ok(mod: ModuleType) -> set | None:
    """The registry's frozen seen/unseen split (chaos v2: ``train_ok.json`` next to its ``__init__.py``, FINAL since
    2026-11-15), or None when it has none. A scenario is drawn only if its flag AND the frozen list say train_ok."""
    f = getattr(mod, "__file__", None)
    if not f or Path(f).name != "__init__.py":
        return None
    p = Path(f).parent / "train_ok.json"
    if not p.is_file():
        return None
    return set(json.loads(p.read_text()).get("train_ok") or [])


def rng_key(scen) -> str:
    """The name the eval harness seeds this scenario's rng with (learning/eval/episode.py passes the plan name):
    chaos v2 ``describe()['name']`` = ``'v2:<name>'``; chaos v1 and registries without describe(): the bare name."""
    fn = getattr(scen, "describe", None)
    if callable(fn):
        try:
            n = (fn() or {}).get("name")
        except Exception:  # noqa: BLE001
            n = None
        if n:
            return str(n)
    return str(scen.name)


TASK_ALIASES = {"T1": "P4a"}  # recording task id (randomize.TASKS / record_ep) -> the eval / chaos v2 task id


def chaos_task(mod: ModuleType, task: str) -> str:
    """The task id the registry's scenarios use: chaos v2 names the T1 boat fill "P4a" (its TAUGHT_TASKS), recording
    (randomize.TASKS, record_ep, worker --task) names it "T1"."""
    taught = tuple(getattr(mod, "TAUGHT_TASKS", ()) or ())
    alias = TASK_ALIASES.get(task)
    return alias if taught and task not in taught and alias in taught else task


def bind(mod: ModuleType, name: str, task: str):
    """The per-episode scenario object: chaos v2 ``instantiate(SCENARIOS[name], task=task)`` (a fresh, task-bound copy,
    as learning/eval/episode.load_chaos); registries without ``instantiate``: the registered object itself."""
    inst = getattr(mod, "instantiate", None)
    sc = mod.SCENARIOS[name]
    return inst(sc, None, task=chaos_task(mod, task)) if callable(inst) else sc


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ------------------------------------------------------------------------------------------------ rules
def check_seed(seed: int, dev: bool) -> str:
    """The seed's role for chaos-DR recording, or ChaosDRRefused."""
    seed = int(seed)
    if seed >= FORBIDDEN_FROM:
        raise ChaosDRRefused(f"seed {seed}: hold-out / reserved suite seeds (>= {FORBIDDEN_FROM}) are never recorded for training")
    if dev:
        if not DEV_SEEDS[0] <= seed <= DEV_SEEDS[1]:
            raise ChaosDRRefused(f"seed {seed}: dev mode records dev seeds {DEV_SEEDS[0]}..{DEV_SEEDS[1]} only")
        return "dev"
    if not CHAOS_DR_SEEDS[0] <= seed <= CHAOS_DR_SEEDS[1]:
        raise ChaosDRRefused(f"seed {seed}: chaos-DR recording seeds are {CHAOS_DR_SEEDS[0]}..{CHAOS_DR_SEEDS[1]} "
                             f"(dev seeds {DEV_SEEDS[0]}..{DEV_SEEDS[1]} need dev mode)")
    return "train"


def load_keep(path: str | Path | None) -> dict | None:
    """chaos_dr_report.py's keep file -> {task: [scenario, ...]} (the scenarios the teacher survives >= the bar)."""
    if not path:
        return None
    d = json.loads(Path(path).expanduser().read_text())
    return {str(k): list(v) for k, v in (d.get("keep") or {}).items()}


def eligible(task: str, mod: ModuleType, families: list[str] | None = None, keep: dict | None = None,
             eval_dev: bool = False) -> list[str]:
    """Scenario names that may be drawn for ``task`` (sorted). Explicitly named held-out / unknown entries refuse."""
    eval_suite = is_eval_suite(mod)
    if eval_suite and not eval_dev:
        raise ChaosDRRefused(f"{mod.__name__} is the frozen chaos v1 EVAL suite: never a training registry "
                             "(dev pipeline tests only: --allow-eval-suite-for-dev on dev seeds 0..999)")
    S = mod.SCENARIOS
    frozen = None if eval_suite else frozen_train_ok(mod)
    usable = {n for n, s in S.items() if (train_ok(s) and (frozen is None or n in frozen)) or (eval_suite and eval_dev)}
    if families is not None:
        sel = set()
        for f in families:
            hit = {n for n, s in S.items() if n == f or family_of(s) == f}
            if not hit:
                raise ChaosDRRefused(f"{mod.__name__}: no scenario or family {f!r}")
            if not hit & usable:
                raise ChaosDRRefused(f"{mod.__name__}: {f!r} is not train_ok (held out of training): refused")
            sel |= hit & usable
        usable = sel
    ctask = chaos_task(mod, task)
    pool = sorted(n for n in usable if applies(S[n], ctask, eval_suite))
    if keep is not None:
        pool = [n for n in pool if n in set(keep.get(task, []))]
    if not pool:
        raise ChaosDRRefused(f"{mod.__name__}: no train_ok scenario applies to {task}" + (f" within {families}" if families else "")
                             + (" after the keep list" if keep is not None else ""))
    return pool


def _combinable(a, b) -> bool:
    if a.name == b.name or family_of(a) == family_of(b):
        return False
    if getattr(a, "compound_ok", True) is False or getattr(b, "compound_ok", True) is False:
        return False
    ex_a, ex_b = set(getattr(a, "excludes", ()) or ()), set(getattr(b, "excludes", ()) or ())
    return not ({b.name, family_of(b)} & ex_a or {a.name, family_of(a)} & ex_b)


def _pick(rng, pool: list[str], S: dict) -> str:
    """Uniform over families, then uniform within the family (families with many variants are not over-drawn)."""
    fams = sorted({family_of(S[n]) for n in pool})
    f = fams[int(rng.integers(len(fams)))]
    names = [n for n in pool if family_of(S[n]) == f]
    return names[int(rng.integers(len(names)))]


def pick_rng(task: str, seed: int) -> np.random.Generator:
    """The scenario-choice stream; independent of every scenario's own magnitude / timing streams."""
    return np.random.default_rng([int(seed), zlib.crc32(f"chaos_dr:pick:{task}".encode())])


# ------------------------------------------------------------------------------------------------ draw
def draw(task: str, seed: int, registry: str | ModuleType, families: list[str] | None = None, *, compound: float = 0.0,
         keep: dict | None = None, dev: bool = False, allow_eval_suite_for_dev: bool = False) -> tuple[str, dict]:
    """Pick the chaos for (task, seed): ``(scenario_name, params)``; ``params`` reproduces it (see build()).

    compound: probability of a second scenario from another family (0 = off, 1 = always). The first pick is the same
    whatever ``compound`` is. dev: dev seeds 0..999 (pipeline tests); allow_eval_suite_for_dev additionally admits the
    frozen chaos v1 registry (implies dev)."""
    dev = bool(dev or allow_eval_suite_for_dev)
    mod = load_registry(registry)
    eval_suite = is_eval_suite(mod)
    if eval_suite and not allow_eval_suite_for_dev:
        eligible(task, mod, families, keep, eval_dev=False)  # raises: the eval suite is refused first, whatever the seed
    split = check_seed(seed, dev)
    pool = eligible(task, mod, families, keep, eval_dev=allow_eval_suite_for_dev)
    S = mod.SCENARIOS
    rng = pick_rng(task, seed)
    first = _pick(rng, pool, S)
    u = float(rng.random())  # always drawn: the first pick does not depend on the compound setting
    parts, note = [first], None
    if compound > 0 and u < float(compound):
        rest = [n for n in pool if _combinable(S[first], S[n])]
        if rest:
            parts.append(_pick(rng, rest, S))
        else:
            note = f"compound requested but no scenario of another family combines with {first} for {task}: single"
    name = "+".join(parts)
    params = {
        "version": VERSION, "registry": mod.__name__, "registry_sha256": registry_sha256(mod),
        "task": task, "chaos_task": chaos_task(mod, task), "seed": int(seed), "split": split, "dev": dev, "eval_suite": eval_suite,
        "families": families, "keep": keep.get(task) if keep is not None else None,
        "pick": {"rng": ["chaos_dr:pick:" + task, int(seed)], "pool": pool, "compound_p": float(compound), "u": round(u, 6)},
        "mode": "compound" if len(parts) > 1 else "single",
        "scenarios": [{"name": n, "family": family_of(S[n]), "train_ok": train_ok(S[n]),
                       "description": getattr(S[n], "description", None), "ranges": _jsonable(copy.deepcopy(getattr(S[n], "params", None))),
                       "rng_stage": [rng_key(S[n]), int(seed)], "rng_run": [rng_key(S[n]) + ":run", int(seed)]} for n in parts],
        "train_ok": all(train_ok(S[n]) for n in parts) and not eval_suite,
    }
    if note:
        params["note"] = note
    return name, params


class Compound:
    """Two scenarios as one, for the runner's single-scenario hook path. Stage overrides compose in order (the second
    sees the params with the first's overrides); each part draws from its own scenario_rng(part + ':run', seed)."""

    def __init__(self, parts: list, scenario_rng, seed: int):
        self.parts, self._rng, self._seed = list(parts), scenario_rng, int(seed)
        self.name = "+".join(p.name for p in self.parts)
        self.train_ok = all(train_ok(p) for p in self.parts)
        self.family = "+".join(family_of(p) for p in self.parts)
        self.description = " AND ".join(str(getattr(p, "description", p.name)) for p in self.parts)

    def server_overrides(self, params: dict) -> dict | None:
        body, env, p = {}, {}, params
        for s in self.parts:
            ov = s.server_overrides(p) or {}
            env.update(ov.get("env") or {})
            b = {k: v for k, v in ov.items() if k not in ("chaos", "env")}
            body.update(b)
            p = {**p, **b}
        if not body and not env:
            return None
        # "chaos" only tags the episode stage's file name (randomize.server_spec): no "+" in a USD layer path
        return {**body, "chaos": self.name.replace("+", "__"), **({"env": env} if env else {})}

    def stage_layer(self, stage: str, params: dict, out_dir: str) -> str | None:
        """chaos v2: each part's layer wraps the previous one (in order)."""
        out = stage
        for s in self.parts:
            if hasattr(s, "stage_layer"):
                out = s.stage_layer(out, params, out_dir) or out
        return None if out == stage else out

    def setup(self, bench, task, rng, params: dict) -> dict:  # rng unused: each part has its own stream
        info = {s.name: (s.setup(bench, task, self._rng(rng_key(s) + ":run", self._seed), params) or {}) for s in self.parts}
        return {"scenario": self.name, "parts": info}

    def tick(self, bench, t_sim: float):
        out = {}
        for s in self.parts:
            r = s.tick(bench, t_sim)
            if r:
                out[s.name] = r
        return out or None

    def hooks(self, spec: dict) -> list:
        return [h for s in self.parts if hasattr(s, "hooks") for h in (s.hooks(spec) or [])]

    @property
    def moved_stations(self) -> list:
        return sorted({m for s in self.parts for m in (getattr(s, "moved_stations", ()) or ())})

    def before_score(self, task) -> None:
        for s in reversed(self.parts):
            s.before_score(task)

    def reset(self) -> None:
        for s in self.parts:
            if hasattr(s, "reset"):
                s.reset()

    @property
    def plan(self) -> dict:
        return {s.name: dict(getattr(s, "plan", {}) or {}) for s in self.parts}


@dataclass
class Drawn:
    """What the runner needs: the scenario (single or Compound), the registry's rng / overrides helpers, the record."""
    name: str
    params: dict
    scenario: Any
    scenario_rng: Any
    apply_overrides: Any
    record: dict = field(default_factory=dict)

    def run_rng(self):
        """The rng the scenario's setup() draws from: ``scenario_rng(rng_key + ':run', seed)`` exactly as the eval harness
        (a Compound ignores it: each part has its own)."""
        sc = self.scenario
        key = sc.name if isinstance(sc, Compound) else rng_key(sc)
        return self.scenario_rng(key + ":run", int(self.params["seed"]))


def build(name: str, params: dict, registry: str | ModuleType | None = None) -> Drawn:
    """The scenario object for a draw (re-imports the registry named in params; refuses a changed registry source)."""
    mod = load_registry(registry if registry is not None else params["registry"])
    sha = registry_sha256(mod)
    if params.get("registry_sha256") and sha != params["registry_sha256"]:
        raise ChaosDRRefused(f"{mod.__name__}: source changed since the draw ({sha[:12]} != {params['registry_sha256'][:12]})")
    rng_fn, ov_fn = registry_fns(mod)
    names = [s["name"] for s in params["scenarios"]]
    if "+".join(names) != name:
        raise ChaosDRRefused(f"draw {name!r} does not match its params {names}")
    parts = [bind(mod, n, params["task"]) for n in names]
    scen = parts[0] if len(parts) == 1 else Compound(parts, rng_fn, params["seed"])
    return Drawn(name, params, scen, rng_fn, ov_fn, record(name, params))


def record(name: str, params: dict) -> dict:
    """episode.json ``chaos_dr`` (also carried into aggregate.py's meta/episodes.jsonl)."""
    return {"registry": params["registry"], "registry_sha256": params.get("registry_sha256"), "scenario": name, "params": params,
            "train_ok": bool(params.get("train_ok"))}


def fired_of(plan) -> bool | None:
    """Did the perturbation actually happen? From an episode's ``setup.chaos`` (setup info + the scenario's plan, JSON):
    chaos v2 hand ``fired`` (a time / state trigger whose plan found no clear strike is skipped: False), stall ``fired``
    (the stalls that ran), restart ``preroll_reached``, sensing ``armed`` (the camera / light effects run from the
    policy start), scene / physics ``setup`` (pre-sim / setup-time changes). A compound fired when any part did.
    None: no evidence either way (e.g. a registry without these fields)."""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("parts"), dict):  # chaos_dr.Compound: per-part plans under the part names
        fs = [fired_of({**(info or {}), **(plan.get(n) or {})}) for n, info in plan["parts"].items()]
        return None if all(f is None for f in fs) else any(bool(f) for f in fs)
    if "fired" in plan:
        f = plan["fired"]
        return bool(len(f)) if isinstance(f, (list, tuple)) else bool(f)
    if "preroll_reached" in plan:
        return bool(plan["preroll_reached"])
    if "armed" in plan:
        return bool(plan["armed"])
    if "setup" in plan:
        return True
    return None


def episode_fields(drawn: Drawn | None, chaos: str | None = None) -> dict:
    """The per-episode fields record_ep.py adds: chaos_dr (or None) and the ``perturbed`` flag."""
    return {"chaos_dr": drawn.record if drawn is not None else None, "perturbed": bool(chaos or drawn is not None)}


# ------------------------------------------------------------------------------------------------ CLI glue
def add_args(ap) -> None:
    ap.add_argument("--chaos-dr", default="", help="chaos-DR registry module[:family,family] (e.g. learning.chaos.v2): "
                    "draw a train_ok scenario per (task, seed) (learning/data/chaos_dr.py)")
    ap.add_argument("--chaos-dr-compound", type=float, default=0.0, help="probability of a second scenario (0 = off, 1 = always)")
    ap.add_argument("--chaos-dr-keep", default="", help="keep file from chaos_dr_report.py (scenarios the teacher survives)")
    ap.add_argument("--chaos-dr-dev", action="store_true", help="dev pipeline test: dev seeds 0..999 only")
    ap.add_argument("--allow-eval-suite-for-dev", action="store_true",
                    help="admit the frozen chaos v1 registry (dev seeds 0..999 only; never for training data)")


def passthrough(a) -> list[str]:
    """The add_args() options as argv, for the worker -> record_ep call."""
    if not getattr(a, "chaos_dr", ""):
        return []
    out = ["--chaos-dr", a.chaos_dr]
    if a.chaos_dr_compound:
        out += ["--chaos-dr-compound", repr(float(a.chaos_dr_compound))]
    if a.chaos_dr_keep:
        out += ["--chaos-dr-keep", str(Path(a.chaos_dr_keep).expanduser())]
    if a.chaos_dr_dev:
        out.append("--chaos-dr-dev")
    if a.allow_eval_suite_for_dev:
        out.append("--allow-eval-suite-for-dev")
    return out


def from_args(task: str, seed: int, a) -> Drawn | None:
    """Draw + build from parsed add_args() options (None when --chaos-dr is not given)."""
    if not getattr(a, "chaos_dr", ""):
        if getattr(a, "allow_eval_suite_for_dev", False) or getattr(a, "chaos_dr_dev", False):
            raise ChaosDRRefused("--chaos-dr-dev / --allow-eval-suite-for-dev without --chaos-dr")
        return None
    if getattr(a, "chaos", ""):
        raise ChaosDRRefused("--chaos (eval scenario) and --chaos-dr are exclusive")
    mod, fams = parse_spec(a.chaos_dr)
    name, params = draw(task, seed, mod, fams, compound=a.chaos_dr_compound, keep=load_keep(a.chaos_dr_keep),
                        dev=a.chaos_dr_dev, allow_eval_suite_for_dev=a.allow_eval_suite_for_dev)
    return build(name, params)


def main(argv=None) -> int:
    """Preview the draws (no sim): python -m learning.data.chaos_dr --task T1 --seeds 3000-3019 --chaos-dr learning.chaos.v2"""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--task", default="T1")
    ap.add_argument("--seeds", required=True, help="e.g. 3000-3019,3100")
    ap.add_argument("--json", action="store_true", help="one full draw record per line")
    add_args(ap)
    a = ap.parse_args(argv)
    a.chaos = ""
    seeds = []
    for part in a.seeds.split(","):
        lo, _, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    counts: dict[str, int] = {}
    for s in seeds:
        d = from_args(a.task, s, a)
        counts[d.name] = counts.get(d.name, 0) + 1
        print(json.dumps(d.record) if a.json else f"{a.task} {s} {d.name}")
    print(json.dumps({"task": a.task, "n": len(seeds), "counts": dict(sorted(counts.items()))}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
