"""Chaos suite for the Praxis-1 benchmark (praxis-data defines, praxis-eval runs).

Every scenario is a reproducible perturbation that applies IDENTICALLY to any policy (scripted teacher or Praxis):
the same base scene (a hold-out seed's params from learning/data/randomize.py), the same perturbation drawn from
``rng = np.random.default_rng([seed, crc32(name)])``, the same trigger times in sim time. Each scenario is run on
the first 20 T1 hold-out seeds (900000..900019), paired with the nominal hold-out runs of the same seeds.

Hooks a runner calls, in this order (learning/data/record_ep.py is the reference runner):

    ov   = scen.server_overrides(params)                    # dict | None -> randomize.server_spec(params, gen, ov)
    ...  (re)start the server (learning/data/serve_rec.py: the chaos ops live in its PraxisRecorder plugin),
         add cameras, bench.sim.reset(seed, home=False), randomize.apply(bench, task, params)
    info = scen.setup(bench, task, rng, params)             # once, right before the policy starts
    scen.tick(bench, t_sim)                                 # every 1/30 s of sim time while the policy runs
    scen.before_score(task)                                 # before task.score() (ground truth only)
    scen.reset()                                            # between episodes (the runner may reuse the object)

Rules (the operator): realistic perturbations, never tuned to favour either side; NO limits / clamps / added damping in
the robot or the sim. Every perturbation is something that happens in a real lab: a bump, a misplaced sample, clutter,
a light switched, a dirty / flaky camera, a different ball from the other carton, a slippery ball, a cart parked
off its mark, an object put down in the robot's way. Ground truth stays the task's own GT (with the true ball size
for ``different_ball``).
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import numpy as np

HOLDOUT_BASE = 900000
CHAOS_SEEDS = list(range(HOLDOUT_BASE, HOLDOUT_BASE + 20))
# the cameras any policy sees (scripted perception: top / wrist_l / wrist_r; Praxis: the praxis_* views); referee /
# hero / establishing video cameras are never perturbed
POLICY_CAMS = ("top", "wrist_l", "wrist_r", "praxis_top", "praxis_wrist_l", "praxis_wrist_r")
BALL_D19 = {"size": "d19", "diameter": 0.01902, "mass_kg": 0.00816, "rest_dz": 0.0137 * 19.02 / 28.0}


def _req(bench, op: str, **args):
    """A PraxisRecorder op on the server (learning/data/praxrec.py)."""
    return bench._l.run(bench.aio._t.request(op, _timeout=120, **args))


def scenario_rng(name: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


@dataclass
class Scenario:
    name: str
    description: str
    params: dict = field(default_factory=dict)
    seeds: list = field(default_factory=lambda: list(CHAOS_SEEDS))
    t0: float | None = None
    fired: bool = False
    plan: dict = field(default_factory=dict)

    # ---- hooks (override what you need) -------------------------------------------------------------------------
    def server_overrides(self, params: dict) -> dict | None:
        """Called first for every episode (also resets the per-episode plan)."""
        self.plan = {}
        return None

    def setup(self, bench, task, rng, params: dict) -> dict:
        self.reset()
        self.plan.update(self.draw(rng, params))
        return {"scenario": self.name, **self.plan}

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

    def before_score(self, task) -> None:
        pass

    def reset(self) -> None:
        self.t0, self.fired = None, False

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description, "params": self.params, "seeds": [self.seeds[0], self.seeds[-1]]}


def _rand_dir(rng) -> np.ndarray:
    a = rng.uniform(0, 2 * math.pi)
    return np.array([math.cos(a), math.sin(a), 0.0])


class NudgeBall(Scenario):
    def draw(self, rng, params):
        v = float(rng.uniform(*self.params["speed_mps"]))
        d = _rand_dir(rng)
        return {"t_fire": round(float(rng.uniform(*self.params["t_s"])), 3), "linear": (v * d).round(4).tolist()}

    def fire(self, bench, t_rel):
        lin = np.array(self.plan["linear"])
        r = 0.014
        ang = np.cross([0.0, 0.0, 1.0], lin) / r  # rolling, not sliding
        self.plan["result"] = _req(bench, "praxrec.prop_velocity", prop="densetone", linear=lin.tolist(), angular=ang.tolist())
        self.plan["fired_at_s"] = round(t_rel, 3)


class NudgeBoat(Scenario):
    def draw(self, rng, params):
        v = float(rng.uniform(*self.params["speed_mps"]))
        d = _rand_dir(rng)
        return {"t_fire": round(float(rng.uniform(*self.params["t_s"])), 3), "linear": (v * d).round(4).tolist()}

    def fire(self, bench, t_rel):
        self.plan["result"] = _req(bench, "praxrec.prop_velocity", path="/World/Props/alumina_boat_crucible/body", linear=self.plan["linear"])
        self.plan["fired_at_s"] = round(t_rel, 3)


class PoseFar(Scenario):
    """The dish set down 3-4 cm further back (training: +-12 mm) and the ball out towards the dish wall (training:
    within 26 mm of the centre; here 34-44 mm). The only free direction around the dish is lab -x (checked against the
    scanned clutter: thermocouple bundle east, power unit south-west, paper bag north)."""

    def server_overrides(self, params):
        rng = scenario_rng(self.name, params["seed"])
        dx = -float(rng.uniform(*self.params["dish_back_m"]))
        a = float(rng.uniform(0, 2 * math.pi))
        r = float(rng.uniform(*self.params["ball_r_m"]))
        self.plan = {"dish_dx": round(dx, 4), "ball_offset_xy": [round(r * math.cos(a), 5), round(r * math.sin(a), 5)]}
        dish = dict(params["dish"], xy=[round(params["dish"]["xy"][0] + dx, 5), params["dish"]["xy"][1]])
        return {"chaos": self.name, "dish": dish, "ball": dict(params["ball"], offset_xy=self.plan["ball_offset_xy"])}

    def setup(self, bench, task, rng, params):
        self.reset()
        return {"scenario": self.name, **self.plan, "note": "apply() must be called with the overridden params: "
                "params = {**params, **{k: v for k, v in overrides.items() if k in ('dish', 'ball')}}"}


class DistractorsNear(Scenario):
    """Two lab objects put down right next to the sample dish (free bench spots between the dish and the bench's
    back edge): a 4 in stainless crucible and a ceramic foam sample."""

    def server_overrides(self, params):
        rng = scenario_rng(self.name, params["seed"])
        ds = []
        for i, (asset, (x, y)) in enumerate(self.params["objects"]):
            ds.append({"name": f"chaos_distractor_{i}", "asset": asset, "xy": [round(x + rng.uniform(-0.005, 0.005), 4), round(y + rng.uniform(-0.005, 0.005), 4)],
                       "yaw_deg": round(float(rng.uniform(0, 360)), 1)})
        self.plan = {"distractors": ds}
        return {"chaos": self.name, "distractors": list(params.get("distractors", [])) + ds}


class LightChange(Scenario):
    """The lab's single high-bay dims to 30 % and warms to 3000 K mid-episode (someone switches a dimmer / a
    different fixture group). Rendering only."""

    def draw(self, rng, params):
        return {"t_fire": round(float(rng.uniform(*self.params["t_s"])), 3), "scale": self.params["scale"], "cct_k": self.params["cct_k"]}

    def fire(self, bench, t_rel):
        from learning.data.randomize import LIGHT_BASE, LIGHTS

        base = LIGHT_BASE["highbay"]["intensity"] * float(self.base_scale)
        _req(bench, "praxrec.usd_set", path=LIGHTS["highbay"], attr="inputs:intensity", value=base * self.plan["scale"])
        _req(bench, "praxrec.usd_set", path=LIGHTS["highbay"], attr="inputs:colorTemperature", value=float(self.plan["cct_k"]))
        self.plan["fired_at_s"] = round(t_rel, 3)

    def setup(self, bench, task, rng, params):
        self.base_scale = params["light"]["highbay_scale"]
        return super().setup(bench, task, rng, params)


class CameraFx(Scenario):
    """Camera noise or dropout at the SOURCE, on every POLICY camera (the scripted robot's pole / wrist cameras and
    Praxis's views alike; referee video cameras untouched); RGB only, depth untouched (the real cameras are RGB-only)."""

    def setup(self, bench, task, rng, params):
        self.reset()
        fx = {k: self.params[k] for k in ("noise_std", "dropout_p") if k in self.params}
        self.plan = {"fx": fx, "fx_seed": int(rng.integers(0, 2**31 - 1))}
        _req(bench, "praxrec.camera_fx", cams=list(POLICY_CAMS), seed=self.plan["fx_seed"], **fx)
        return {"scenario": self.name, **self.plan}

    def before_score(self, task):  # leave the server clean
        try:
            _req(task.bench, "praxrec.camera_fx", cams=None)
        except Exception:  # noqa: BLE001
            pass


class DifferentBall(Scenario):
    """A 3/4 in Denstone 57 ball (d19: 19.02 mm, 8.16 g; on site) instead of the 1 in ball.
    The robot's taught priors stay those of the 1 in ball; ground truth uses the true size."""

    def server_overrides(self, params):
        return {"chaos": self.name, "ball": dict(params["ball"], size=BALL_D19["size"], mass_kg=None)}

    def setup(self, bench, task, rng, params):
        from openyam_bench.geometry import Pose
        from lab_autonomy.run_transfer import place_prop

        self.reset()
        # randomize.apply placed the ball for a 28 mm diameter: put the 19 mm ball on the dish floor at the same spot
        W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
        cx, cy = params["dish"]["xy"]
        ox, oy = params["ball"]["offset_xy"]
        floor_z = task.cfg["randomize"]["fixture_floor_z"] - 0.865 + params["dish"]["z"]
        p0 = (W_S @ np.array([cx + ox, cy + oy, floor_z + BALL_D19["diameter"] / 2 + 0.001, 1.0]))[:3]
        place_prop(bench, task.cfg["densetone"]["prop"], [*p0.tolist(), *params["ball"]["quat_xyzw"]])
        bench.sim.step(60)
        self.plan = dict(BALL_D19)
        return {"scenario": self.name, **self.plan}

    def before_score(self, task):
        task.cfg["densetone"]["diameter"] = BALL_D19["diameter"]
        gi = task.cfg.get("place", {}).get("gt_inside")
        if gi:
            gi["rest_dz"] = BALL_D19["rest_dz"]


class FrictionLow(Scenario):
    """A slippery ball (glazed / wet / dusty): the ball's material friction static 0.15, dynamic 0.14 (training
    0.31-0.41 static), so every ball contact (fingers, dish, boat) is about halved."""

    def server_overrides(self, params):
        return {"chaos": self.name, "ball": dict(params["ball"], static_mu=self.params["static_mu"], dynamic_mu=self.params["dynamic_mu"])}


class CartOffset(Scenario):
    """The cart parked off its mark: 35-50 mm further from the bench, 25-40 mm sideways, 3-5 deg (training: +-15 mm,
    +-1.5 deg). Away from the bench, so it can never start in collision."""

    def server_overrides(self, params):
        rng = scenario_rng(self.name, params["seed"])
        dx = float(rng.uniform(*self.params["away_m"]))
        dy = float(rng.choice([-1, 1]) * rng.uniform(*self.params["side_m"]))
        dyaw = float(rng.choice([-1, 1]) * rng.uniform(*self.params["yaw_deg"]))
        c = params["cart"]
        self.plan = {"dx": round(dx, 4), "dy": round(dy, 4), "dyaw_deg": round(dyaw, 3)}
        return {"chaos": self.name, "cart": {"xy": [round(c["xy"][0] + dx, 5), round(c["xy"][1] + dy, 5)], "yaw_deg": round(c["yaw_deg"] + dyaw, 4)}}


class ObstacleMidReach(Scenario):
    """An object put down in the robot's way while it reaches: a 4 x 4 x 25 cm static stand appears on the bench
    between the dish and the boat (on the transport line) 1.5-3 s into the episode. It is not in the scripted robot's
    lab map (that is built from the stage before the run)."""

    def draw(self, rng, params):
        x, y = self.params["xy"]
        return {"t_fire": round(float(rng.uniform(*self.params["t_s"])), 3), "xy": [round(x + rng.uniform(-0.003, 0.003), 4), round(y + rng.uniform(-0.003, 0.003), 4)]}

    def fire(self, bench, t_rel):
        from openyam_bench.geometry import Pose

        sx, sy, sz = self.params["size"]
        W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
        p = (W_S @ np.array([*self.plan["xy"], 0.865 + sz / 2 + 0.0005, 1.0]))[:3]
        # static (mass 0): someone holds it there / it is a heavy stand; the robot cannot push it away
        bench.world.spawn("chaos_obstacle", kind="box", size=[sx, sy, sz], pose=[*p.tolist(), 0, 0, 0, 1], mass=0.0, color=[0.32, 0.33, 0.36])
        self.plan["fired_at_s"] = round(t_rel, 3)


SCENARIOS: dict[str, Scenario] = {s.name: s for s in [
    NudgeBall("nudge_ball", "mid-episode bump: the ball is set rolling at 0.20-0.30 m/s in a random direction, 1.0-2.5 s in (before the grasp)",
              {"speed_mps": [0.20, 0.30], "t_s": [1.0, 2.5]}),
    # 0.15-0.25 m/s only slid the boat 3-6 mm (alumina on powder coat, mu ~0.5: v^2 / 2 mu g); 0.35-0.50 m/s = 12-25 mm
    # (less where it stops against the scanned clutter around it)
    NudgeBoat("nudge_boat", "mid-episode bump: the alumina boat is shoved at 0.35-0.50 m/s in a random direction (slides 12-25 mm or into "
              "its neighbours), 4-7 s in (while the ball is carried)", {"speed_mps": [0.35, 0.50], "t_s": [4.0, 7.0]}),
    # ball 40-55 mm left 4-19 mm to the dish wall (ID 146 mm): no finger clearance at all (seed 900000: 'no
    # collision-free grasp'); 34-44 mm still lies well outside training (<= 26 mm) with >= 15 mm to the wall
    PoseFar("pose_far", "object pose well outside the training range: dish 30-40 mm further back (train +-12 mm), ball 34-44 mm off the dish centre (train <= 26 mm)",
            {"dish_back_m": [0.030, 0.040], "ball_r_m": [0.034, 0.044]}),
    DistractorsNear("distractors_near", "two lab objects right next to the dish: 4 in stainless crucible + ceramic foam sample",
                    {"objects": [["ss_crucible_4in", [-2.665, 0.185]], ["foam_sample", [-2.578, 0.098]]]}),
    LightChange("light_change", "the high-bay dims to 30 % and warms to 3000 K, 2-4 s in", {"t_s": [2.0, 4.0], "scale": 0.30, "cct_k": 3000.0}),
    CameraFx("camera_noise", "Gaussian pixel noise sigma 15/255 on every camera, whole episode", {"noise_std": 15.0}),
    CameraFx("camera_dropout", "each camera frame dropped (black) with p = 0.15, whole episode", {"dropout_p": 0.15}),
    DifferentBall("different_ball", "a 3/4 in Denstone 57 ball (19 mm, 8.2 g) instead of the 1 in (28 mm, 26 g)", {}),
    FrictionLow("friction_low", "slippery ball: friction static 0.15 / dynamic 0.14 (train 0.31-0.41)", {"static_mu": 0.15, "dynamic_mu": 0.14}),
    CartOffset("cart_offset", "cart parked off its mark: +35-50 mm away from the bench, 25-40 mm sideways, 3-5 deg",
               {"away_m": [0.035, 0.050], "side_m": [0.025, 0.040], "yaw_deg": [3.0, 5.0]}),
    ObstacleMidReach("obstacle_mid_reach", "a 4x4x25 cm static stand appears between dish and boat, 1.5-3 s in",
                     {"xy": [-2.335, 0.200], "size": [0.04, 0.04, 0.25], "t_s": [1.5, 3.0]}),
]}


def apply_overrides(params: dict, overrides: dict | None) -> dict:
    """The params the runtime setup (randomize.apply) must use under a chaos scenario's stage overrides."""
    if not overrides:
        return params
    return {**params, **{k: v for k, v in overrides.items() if k in ("dish", "ball", "cart", "distractors")}}
