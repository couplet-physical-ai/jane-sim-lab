"""chaos v2 family "physics": slippery / sticky work surfaces, extreme ball friction, ball mass and size, a heavier
boat (vla-bench scene worker). Properties of the WORLD only (materials, the sample, the boat); the robot, its model and
its controller are never touched, and nothing adds limits or damping.

All of it is pre-sim, in the episode stage: ball size / mass through randomize's own params (``server_overrides``:
stage_text writes the variant and physics:mass; randomize.apply sets P2/P7's true mass from params ball.mass_kg), and
materials / the boat body through a ``stage_layer`` (scene.write_layer: a layer over praxis-data's episode stage).
Friction is a PAIR property in PhysX: the pair's coefficient comes from the two materials' combine mode with the
higher priority (average < min < multiply < max; every lab material here is "average"). A slippery surface therefore
gets combine "min" (every contact with it uses its low coefficient: a wet / oily / glazed surface) and a sticky one
"max" (a rubber mat / tacky spill). Draws: ``scenario_rng("v2:<name>", seed)``.
"""
from __future__ import annotations

from . import register
from .scene import BALL_TASKS, TASKS_ALL, BallSwap, SceneScenario, _r, friction_material

B1 = "/World/Lab/Equipment/bench_mobile_1/Looks/phenolic_black"
B2 = "/World/Lab/Equipment/bench_mobile_2/Looks/phenolic_black"
B3 = "/World/Lab/Equipment/bench_mobile_3/Looks/phenolic_black"
TABLE = "/World/Lab/Equipment/table_centre/Looks/plywood"
HEARTH = "/World/Lab/Equipment/furnace_carbolite/Looks/alumina_99"  # bound to c_hearth only
LIP = "/World/Lab/Equipment/furnace_carbolite/Looks/stainless_304"  # bound to the entrance lip c_lip only
MP1 = "/World/Lab/Equipment/thermal_analyzer_gray/Looks/mp1_light"  # the MP-1 housing (the P6 dish sits on its top)
# the surfaces each task's objects rest on / slide over (the bench tops' material is bound to the top collider only)
SURFACES = {"P4a": [B3], "P4b": [B3], "P4c": [B3, HEARTH, LIP], "P5": [B3, HEARTH, LIP], "P1": [TABLE],
            "P2": [B2], "P7": [B2], "P6": [B1, MP1]}
BALL_MATERIALS = {t: ["/World/Props/densetone/Looks/denstone57"] for t in BALL_TASKS}
BALL_MATERIALS["P1"] = ["/World/Props/denstone_carton_open/Looks/denstone57"]  # the carton's own balls
BOAT_BODY = "/World/Props/alumina_boat_crucible/body"
BOAT_MASS = 0.3117504  # alumina_boat_crucible body (asset)
BOAT_INERTIA = (0.00039616585, 0.00039616585, 0.0007392959)


class SurfaceFriction(SceneScenario):
    """The task's work surfaces get friction mu_s drawn in params["mu_s"] (mu_d = 0.9 mu_s), combine mode params["combine"]."""

    def draw_plan(self, rng, params):
        mu = float(rng.uniform(*self.params["mu_s"]))
        return {"mu_s": round(mu, 4), "mu_d": round(0.9 * mu, 4), "combine": self.params["combine"], "materials": SURFACES[self.task]}

    def build_layer(self, tree, layer_dir, params):
        for m in self.plan["materials"]:
            friction_material(tree, m, self.plan["mu_s"], self.plan["mu_d"], self.plan["combine"])


class BallFriction(SceneScenario):
    """The ball's own material: very low (combine min) or very high (combine max) friction, drawn per seed."""

    def draw_plan(self, rng, params):
        mode = "low" if rng.random() < 0.5 else "high"
        mu = float(rng.uniform(*self.params[mode]))
        return {"mode": mode, "mu_s": round(mu, 4), "mu_d": round(0.9 * mu, 4), "combine": "min" if mode == "low" else "max",
                "materials": BALL_MATERIALS[self.task]}

    def build_layer(self, tree, layer_dir, params):
        for m in self.plan["materials"]:
            friction_material(tree, m, self.plan["mu_s"], self.plan["mu_d"], self.plan["combine"])


class BallMass(SceneScenario):
    """Same-looking ball, mass x0.4 (a porous / foamed ceramic) or x2.5 (a zirconia-dense one), drawn per seed. P2/P7
    ground truth follows (randomize.apply sets the true mass from params ball.mass_kg)."""

    def draw_plan(self, rng, params):
        f = float(self.params["factors"][int(rng.integers(len(self.params["factors"])))])
        m0 = float((params.get("ball") or {}).get("mass_kg") or 0.026022507)
        return {"factor": f, "mass_kg": round(m0 * f, 6), "base_mass_kg": m0}

    def overrides(self, params):
        return {"ball": dict(params["ball"], mass_kg=self.plan["mass_kg"])}


class BoatHeavy(SceneScenario):
    """The alumina boat twice as heavy (filled with powder / a thicker boat): its body's mass and inertia x2."""

    def draw_plan(self, rng, params):
        f = float(self.params["factor"])
        return {"factor": f, "mass_kg": round(BOAT_MASS * f, 6), "inertia": [_r(v * f, 9) for v in BOAT_INERTIA]}

    def build_layer(self, tree, layer_dir, params):
        i = self.plan["inertia"]
        tree.attr(BOAT_BODY, f"float physics:mass = {self.plan['mass_kg']}")
        tree.attr(BOAT_BODY, f"float3 physics:diagonalInertia = ({i[0]}, {i[1]}, {i[2]})")


PHYSICS = (
    SurfaceFriction("surface_slippery", "physics",
                    "slippery work surface (wet / oily / glazed): the task's bench or table top (+ the furnace hearth and lip for "
                    "P4c P5, the MP-1 top for P6) at static friction 0.10-0.15 (dynamic 0.9x), combine min (lab tops 0.45 "
                    "averaged with glass / alumina 0.5)",
                    {"mu_s": [0.10, 0.15], "combine": "min"}, tasks=TASKS_ALL, train_ok=True, severity=2),
    SurfaceFriction("surface_sticky", "physics",
                    "sticky work surface (rubber mat / tacky spill): the same surfaces at static friction 1.2-1.5 (dynamic "
                    "0.9x), combine max",
                    {"mu_s": [1.2, 1.5], "combine": "max"}, tasks=TASKS_ALL, train_ok=False, severity=2),
    BallFriction("ball_friction_extreme", "physics",
                 "the ball's surface friction very low (static 0.05-0.08, combine min: glazed / wet) or very high (1.0-1.3, "
                 "combine max: rough / tacky), drawn per seed (training 0.31-0.41 averaged); P1: the carton's balls",
                 {"low": [0.05, 0.08], "high": [1.0, 1.3]}, tasks=TASKS_ALL, train_ok=True, severity=2),
    BallMass("ball_mass", "physics",
             "same-looking ball with mass x0.4 (~10 g, porous) or x2.5 (~65 g, zirconia-dense), drawn per seed (training "
             "24.5-27.5 g); P2/P7 ground truth weighs the true mass",
             {"factors": [0.4, 2.5]}, tasks=BALL_TASKS, train_ok=True, severity=2),
    BallSwap("ball_size_large", "physics",
             "the largest densetone variant: a 1-1/4 in ball (d32: 31.75 mm, 37.9 g) instead of the 1 in (28 mm); the "
             "routine's taught prior stays 28 mm, ground truth uses 31.75 mm (the 3/4 in d19 is scene/wrong_ball)",
             {"size": "d32"}, tasks=BALL_TASKS, train_ok=False, severity=2),
    BoatHeavy("boat_heavy", "physics",
              "the alumina boat twice as heavy (0.62 kg instead of 0.31 kg; inertia x2): filled with powder / a thicker boat",
              {"factor": 2.0}, tasks=("P4b", "P4c", "P5"), train_ok=True, severity=1),
)
register(*PHYSICS)
