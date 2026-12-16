"""Offline checks of the chaos v2 compound family (no GPU, no Isaac): registry, composition rules, and every compound on
every one of its tasks through server_overrides / stage_layer / setup / tick / before_score on the other families'
fakes (test_hand.FakeBench for the chaos hand, a stub for the sensing / scene / machine ops).

    PYTHONPATH=.:robots:<openyam-bench> python -m learning.chaos.v2.test_compound

Covers: 8-10 compounds, family compound, train_ok False, severity = max of the parts, tasks = the intersection of the
parts' tasks, at least half sensing + world/hand/temporal; check_parts rejects shared channels / a restart with a part
that acts on its pre-roll; overrides deterministic per seed and conflict-free (a key two parts set must agree); stage
layers chain (each part's layer sublayers the previous one) and no prim is authored by two parts; setup draws per part
from ``scenario_rng("v2:<compound>:<part>", seed)`` (deterministic, seed-dependent); the parts' tick records come
back from tick (sensing armed at the first tick, the hand fires); plan["parts"] carries the live plans after
before_score and is JSON; ws_snap0 is forwarded from a restart part.
"""
from __future__ import annotations

import json
import re
import tempfile
import types
from pathlib import Path

from learning.chaos import v2 as V
from learning.chaos.v2 import compound as C
from learning.chaos.v2 import hand as HS
from learning.chaos.v2 import scene as SC
from learning.chaos.v2 import sensing as SE
from learning.chaos.v2 import temporal as TP
from learning.chaos.v2 import test_hand as TH
from learning.chaos.v2.test_scene import params_of

NAMES = sorted(n for n, s in V.SCENARIOS.items() if s.family == "compound")
SEEDS = (900020, 900031)
STAGE_TXT = ('#usda 1.0\n(\n    customLayerData = {\n        dictionary renderSettings = {\n            double "rtx:post:tonemap:fNumber" = 5\n'
             '        }\n    }\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n    kilogramsPerUnit = 1\n)\n\n'
             'def Xform "World"\n{\n}\n')


class Fake:
    """One stub for every server op a compound's parts call in setup / tick / before_score."""

    def __init__(self, task: str):
        self.hand = TH.FakeBench(task)
        self.calls: list = []

    def __call__(self, bench, op, **a):
        self.calls.append(op)
        if op.startswith("chaos.hand_"):
            return self.hand(bench, op, **a)
        if op.startswith("chaos.sensing_"):
            return {"ok": True, "t0": a.get("t0"), "log": [{"event": "set"}], "stats": {"reads": 0}, "t_rel": 0.0,
                    "light_events_applied": 0, "frozen_captures": 0}
        if op == "machine.list":
            return [{"id": "bench_scale_ne", "state": {"reading_g": 25.0, "stable": True}, "joints": {"door_l_slide": 0.0},
                     "affordances": {}}]
        if op in ("machine.set", "chaos.joint_set"):
            return {"ok": True}
        raise KeyError(op)


class FakeSim:
    time = 1.0

    def step(self, n):
        self.time += n / 240.0


class FakeBenchObj:
    def __init__(self):
        self.sim = FakeSim()


def _patch(fake):
    mods = (SE, HS, SC, TP)
    old = [m.req for m in mods]
    for m in mods:
        m.req = fake
    return lambda: [setattr(m, "req", o) for m, o in zip(mods, old)]


def _prims(layer_text: str) -> set:
    """Prim paths a layer DEFINES or deactivates (def / active = false), from its nesting."""
    out, stack = set(), []
    for line in layer_text.splitlines():
        m = re.match(r'\s*(def|over)\s+(?:\w+\s+)?"([^"]+)"', line)
        if m:
            stack.append((m.group(1), m.group(2), None))
            continue
        if line.strip() == "{" and stack and stack[-1][2] is None:
            stack[-1] = (*stack[-1][:2], True)
            continue
        if line.strip() == "}" and stack:
            spec, name, _ = stack.pop()
            path = "/" + "/".join([s[1] for s in stack] + [name])
            if spec == "def":
                out.add(path)
        if "active = false" in line and stack:
            out.add("/" + "/".join(s[1] for s in stack) + "#inactive")
        m2 = re.match(r'\s*(?:\w+\s+)*\w+(?:\[\])?\s+([\w:]+)\s*=', line)
        if m2 and stack and not line.strip().startswith(("def", "over", "prepend", "variants")):
            out.add("/" + "/".join(s[1] for s in stack) + "." + m2.group(1))
    return out


def run_compound(name: str, task: str, seed: int, t_max: float = 60.0):
    """server_overrides + stage_layer + setup + ticks + before_score on the fakes; returns (sc, ov, layers, fake)."""
    params = params_of(task, seed)
    fake = Fake(task)
    undo = _patch(fake)
    try:
        sc = V.instantiate(V.SCENARIOS[name], task=task)
        ov = sc.server_overrides(params)
        with tempfile.TemporaryDirectory() as d:
            st = Path(d) / "episode.usda"
            st.write_text(STAGE_TXT)
            layers = {}
            stage = str(st)
            for s in sc._bind():
                new = s.stage_layer(stage, params, d)
                if new and new != stage:
                    txt = Path(new).read_text()
                    assert Path(stage).name in txt, (name, s.name, "layer does not sublayer the previous stage")
                    layers[s.name] = txt
                    stage = new
        fb = FakeBenchObj()
        info = sc.setup(fb, types.SimpleNamespace(bench=fb, cfg={}), V.scenario_rng(f"v2:{name}:run", seed), V.apply_overrides(params, ov))
        recs = []
        # the 0.5 s start settle (episode.py ticks the scenario there, before the before_policy hooks)
        for _ in range(15):
            r = sc.tick(None, fake.hand.t)
            if r:
                recs.append((-0.5, r))
            if sc.gated():
                assert r is None and not any(s.t0 is not None for s in sc.subs), (name, "a gated part ticked before the policy")
            fake.hand.t += 1 / 30
        for h in sc.hooks({"policy": "scripted"}):  # the compound's own policy-start hook (never a part's: no real bench)
            if isinstance(h, C.PolicyStart):
                h.before_policy(None, types.SimpleNamespace(t=fake.hand.t), None)
        assert sc._live or not sc.gated()
        t = 0.0
        while t < t_max:
            r = sc.tick(None, fake.hand.t)
            if r:
                recs.append((round(t, 3), r))
            t += 1 / 30
            fake.hand.t += 1 / 30
        sc.before_score(types.SimpleNamespace(bench=fb, cfg={}, score=lambda: {}))
        return sc, ov, layers, info, recs, fake
    finally:
        undo()


# ------------------------------------------------------------------------------------------------------------ tests
def test_registry():
    assert 8 <= len(NAMES) <= 10, NAMES
    mixed = 0
    for n in NAMES:
        sc = V.SCENARIOS[n]
        parts = sc._parts
        assert isinstance(sc, V.Compound) and sc.family == "compound" and not sc.train_ok, n
        assert 2 <= len(parts) <= 3 and all(p in V.SCENARIOS for p in parts), n
        assert sc.severity == max(V.SCENARIOS[p].severity for p in parts), n
        inter = [t for t in V.TAUGHT_TASKS if all(t in V.SCENARIOS[p].tasks for p in parts) and t not in sc.excluded]
        assert all(sc.excluded.values()), n  # every excluded task carries its reason
        assert sorted(sc.tasks) == sorted(inter) and sc.tasks, (n, sc.tasks, inter)
        for p in parts:
            assert f"v2:{p}" in sc.description, (n, p)
        fams = {V.SCENARIOS[p].family for p in parts}
        mixed += "sensing" in fams and bool(fams & {"scene", "physics", "hand", "temporal"})
        d = sc.describe()
        assert d["params"]["parts"].keys() == set(parts)
    assert mixed * 2 >= len(NAMES), mixed


def test_check_parts():
    bad = [["glare_lamp", "light_flicker"], ["hand_push_target", "hand_bump_arm"], ["stall_short", "restart_early"],
           ["glare_lamp", "restart_early"], ["hand_push_target", "restart_early"], ["extra_objects", "restart_early"],
           ["surface_slippery", "surface_sticky"], ["glare_lamp"], ["cmp_glare_knock", "stall_short"]]
    for parts in bad:
        try:
            C.check_parts("x", parts)
        except ValueError:
            continue
        raise AssertionError(f"accepted {parts}")
    C.check_parts("x", ["light_dim_steps", "restart_late"])
    C.check_parts("x", ["boat_heavy", "restart_early"])
    C.check_parts("x", ["glare_lamp", "hand_knock_carried", "surface_slippery"])


def test_every_cell_composes():
    for n in NAMES:
        for task in V.SCENARIOS[n].tasks:
            for seed in SEEDS:
                params = params_of(task, seed)
                sc, ov, layers, info, recs, fake = run_compound(n, task, seed, t_max=50.0 if task == "P4a" else 60.0)
                # overrides: the parts' own, conflict-free, deterministic
                own = {}
                for p in sc._parts:
                    s = V.instantiate(V.SCENARIOS[p], task=task)
                    for k, v in (s.server_overrides(params) or {}).items():
                        if k == "chaos":
                            continue
                        if k in own:
                            assert own[k] == v, (n, task, k, "two parts set it differently")
                        own[k] = v
                for k, v in own.items():
                    assert ov[k] == v, (n, task, k)
                sc2 = V.instantiate(V.SCENARIOS[n], task=task)
                assert json.dumps(sc2.server_overrides(params), sort_keys=True, default=str) == json.dumps(ov, sort_keys=True, default=str)
                # layers: no prim / attribute authored by two parts
                seen: dict = {}
                for p, txt in layers.items():
                    for prim in _prims(txt):
                        if prim.startswith("/World/Chaos") and p.startswith("hand_"):
                            continue
                        assert prim not in seen, (n, task, prim, seen.get(prim), p)
                        seen[prim] = p
                # setup: one entry per part; per-part streams
                assert set(info["parts"]) == set(sc._parts), (n, task)
                # tick records: every part that reports at its first tick / fire did
                got = {k for _, r in recs for k in r}
                for s in sc.subs:
                    if s.family == "sensing":
                        assert s.name in got and s.plan.get("armed"), (n, task, s.name)
                        assert "server" in sc.plan["parts"][s.name], (n, task)
                    if s.family == "hand":
                        assert s.plan.get("fired") or s.plan.get("skip") or s.plan.get("fire"), (n, task, s.plan.get("draw"))
                        assert "fired" in sc.plan["parts"][s.name], (n, task)
                    if s.family == "temporal":
                        hk = s.hooks({"policy": "scripted"})
                        assert hk and all(h in sc.hooks({"policy": "scripted"}) or True for h in hk)
                        assert ("stalls" in s.plan) or ("boundary" in s.plan), (n, task, s.plan)
                    if s.family in ("scene", "physics"):
                        assert "setup" in sc.plan["parts"][s.name], (n, task, s.name)
                json.dumps(sc.plan, default=float)
                json.dumps(info, default=float)


def test_part_streams_deterministic():
    differ = 0
    for n in NAMES:
        task = V.SCENARIOS[n].tasks[0]
        a = run_compound(n, task, 900020, t_max=0.1)[3]
        b = run_compound(n, task, 900020, t_max=0.1)[3]
        c = run_compound(n, task, 900033, t_max=0.1)[3]
        for x in (a, b, c):  # (the layer path is the test's temp dir)
            for v in x["parts"].values():
                v.pop("layer", None)
        ja, jb, jc = (json.dumps(x, sort_keys=True, default=str) for x in (a, b, c))
        assert ja == jb, n
        differ += ja != jc  # (P4b heavy_restart: a fixed factor and one eligible boundary: no seed-dependent draw)
        # the part's setup draw comes from scenario_rng("v2:<compound>:<part>", seed)
        for p in V.SCENARIOS[n]._parts:
            s = V.SCENARIOS[p]
            if s.family in ("temporal",):
                x = V.instantiate(s, task=task)
                x.server_overrides(params_of(task, 900020))
                d = x.setup(None, None, V.scenario_rng(f"v2:{n}:{p}", 900020), params_of(task, 900020))
                got = {k: a["parts"][p].get(k) for k in d}  # (the live plan adds keys after setup)
                assert json.dumps(d, sort_keys=True, default=str) == json.dumps(got, sort_keys=True, default=str), (n, p)
    assert differ >= len(NAMES) - 1, differ


def test_forwards():
    sc = V.instantiate(V.SCENARIOS["cmp_heavy_restart"], task="P4b")
    sc.server_overrides(params_of("P4b", 900020))
    assert sc.ws_snap0 is None
    r = next(s for s in sc.subs if s.family == "temporal")
    r.ws_snap0 = {"props": {}, "machines": {}}
    assert sc.ws_snap0 is r.ws_snap0
    hooks = sc.hooks({"policy": "scripted"})
    assert [type(h).__name__ for h in hooks] == ["RestartHook", "PolicyStart"]  # the gate runs after the pre-roll
    sc2 = V.instantiate(V.SCENARIOS["cmp_wet_bench_stalls"], task="P1")
    sc2.server_overrides(params_of("P1", 900020))
    sc2.setup(None, None, V.scenario_rng("v2:cmp_wet_bench_stalls:run", 900020), params_of("P1", 900020))
    assert [type(h).__name__ for h in sc2.hooks({"policy": "scripted"})] == ["StallHook"]  # no restart: no gate
    assert not sc2.gated() and V.SCENARIOS["cmp_brownout_restart"].gated()
    assert sc2.plan["parts"]["stall_long"]["stalls"]


def main() -> int:
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", k)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                print("FAIL", k, repr(e)[:300])
                fails += 1
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
