"""A stub chaos registry for the chaos-DR tests (no sim): 3 scenarios with the chaos v1/v2 hooks, recording calls.

- fake_bump    family "bump",    train_ok, every task (tasks=None); a timed fire drawn from its run rng
- fake_slip    family "surface", train_ok, T1 and P1 only; stage overrides (ball friction) drawn from its stage rng
- fake_hand    family "hand",    NOT train_ok (held out); every task
"""
from __future__ import annotations

import zlib

import numpy as np

CALLS: list[tuple] = []


def scenario_rng(name: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


def apply_overrides(params: dict, overrides: dict | None) -> dict:
    if not overrides:
        return params
    return {**params, **{k: v for k, v in overrides.items() if k in ("dish", "ball", "cart", "distractors")}}


class FakeScenario:
    def __init__(self, name, family, train_ok, tasks, params, description=""):
        self.name, self.family, self.train_ok, self.tasks, self.params = name, family, train_ok, tasks, params
        self.description = description or name
        self.plan: dict = {}
        self.t0 = None
        self.fired = False

    def server_overrides(self, params):
        CALLS.append((self.name, "server_overrides", params.get("seed")))
        self.plan = {}
        return None

    def setup(self, bench, task, rng, params):
        CALLS.append((self.name, "setup"))
        self.reset()
        if "t_s" in self.params:
            self.plan["t_fire"] = round(float(rng.uniform(*self.params["t_s"])), 4)
        return {"scenario": self.name, **self.plan}

    def tick(self, bench, t_sim):
        CALLS.append((self.name, "tick", t_sim))
        if self.t0 is None:
            self.t0 = t_sim
        if not self.fired and "t_fire" in self.plan and t_sim - self.t0 >= self.plan["t_fire"]:
            self.fired = True
            self.plan["fired_at_s"] = round(t_sim - self.t0, 4)

    def before_score(self, task):
        CALLS.append((self.name, "before_score"))

    def reset(self):
        self.t0, self.fired = None, False


class FakeSlip(FakeScenario):
    def server_overrides(self, params):
        CALLS.append((self.name, "server_overrides", params.get("seed")))
        rng = scenario_rng(self.name, params["seed"])
        mu = round(float(rng.uniform(*self.params["static_mu"])), 4)
        self.plan = {"static_mu": mu}
        return {"chaos": self.name, "ball": dict(params["ball"], static_mu=mu), "env": {"FAKE_SLIP": "1"}}


SCENARIOS = {s.name: s for s in [
    FakeScenario("fake_bump", "bump", True, None, {"t_s": [1.0, 2.5], "speed_mps": [0.2, 0.3]}, "a bump 1.0-2.5 s in"),
    FakeSlip("fake_slip", "surface", True, ("T1", "P1"), {"static_mu": [0.10, 0.20]}, "a slippery ball, static mu 0.10-0.20"),
    FakeScenario("fake_hand", "hand", False, None, {"t_s": [2.0, 4.0]}, "the chaos hand (held out of training)"),
]}
