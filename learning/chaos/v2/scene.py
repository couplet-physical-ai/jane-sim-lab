"""chaos v2 family "scene": the wrong ball, extra objects, missing objects, poses far outside the training ranges,
a half-open door at the start, leftovers from a previous task, the cart parked badly (vla-bench scene worker).

Mechanism: almost everything is a PRE-SIM change of the episode stage, written by ``stage_layer`` as one extra USD
layer that sublayers praxis-data's episode stage (randomize.server_spec) and carries its customLayerData (the lab's
physical-camera exposure: the server applies the ROOT layer's render settings). Object poses that randomize already
owns (dish, boat, cart, ball offset / size / mass / friction) go through ``server_overrides`` params so that
randomize.apply() (the runtime setup) and the stage agree. Only three things are runtime, in ``setup`` (after
randomize.apply, before the policy starts, identical for every policy):
  - a door state (``chaos.joint_set`` in ops_scene.py: the door body moved along its prismatic joint axis; the
    machines' stick-slip hold keeps it there),
  - the ball re-placed on its support for its TRUE radius (randomize.apply drops it for the taught 28 mm ball),
  - the balance display offset of a ball left on the pan before it was zeroed (``machine.set tare_g``).
The scripted teacher's lab map (lab_autonomy.collision.environment_from_usd on the episode stage) therefore contains
every object added here, exactly like v1's distractors_near.

Every draw comes from ``scenario_rng("v2:<name>", seed)`` in server_overrides (called identically in batch.py and in
the episode process), so the stage, the setup and the plan are the same for every policy.

Ground truth (how each task's score() finds "the ball"; nothing added here can fake a success):
  P4a  BallToBoxGT tracks the prop named cfg densetone.prop ("densetone") only; extra / leftover balls are other props.
  P1   CartonPick.score counts the CARTON's free balls (machine.list affordances balls/b_###) at rest in the dish;
       any other ball prop never counts.
  P2/7 Weigh.score: the named ball's pose at the reading (on the pan geometry with the routine's r) + the display
       reading vs the true mass (randomize.apply sets it from params ball.mass_kg). A leftover on the pan adds its
       weight unless removed or tared off: the task (weigh THIS ball) stays well defined.
  P4b/P4c  score(): ball_lab of the named ball vs the boat (xy within 46 mm); size-independent.
  P5   Unload.score: the named ball within 46 mm xy of the boat and 12.7 +- 6 mm above it (d19 / d32 both pass).
  P6   TCProbe.score: the reading vs the named ball's true temperature at the reading and the tip contact naming it.
A changed ball size changes the GT geometry of P4a (cfg diameter + gt_inside.rest_dz, as v1 DifferentBall) and P2/P7
(the routine's r): applied in before_score (every policy) and, for learned policies, already at the policy start
(a hook) because the referee reads the pan geometry live during the run. The scripted routine keeps its taught 28 mm
prior during its run (as v1).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from . import Scenario, register, req, scenario_rng

REPO = Path(__file__).resolve().parents[3]
TASKS_ALL = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")
BALL_TASKS = ("P4a", "P2", "P7", "P4b", "P4c", "P5", "P6")  # one free densetone prop (P1 picks the carton's own balls)
BALL_PROP = "densetone"
# densetone asset variants (assets/equipment/densetone: exowatt:diameter_m, sphere physics:mass)
BALL_SIZES = {"d19": (0.01902, 0.008156551), "d25": (0.028, 0.026022507), "d32": (0.03175, 0.037940778)}
TAUGHT_D = 0.028  # every routine config's densetone.diameter (the robot's prior)
REST_DZ_D25 = 0.0137  # lab_boat_fill.yaml gt_inside.rest_dz for the 28 mm ball
T1_DISH_FLOOR = 0.867  # lab_boat_fill.yaml randomize.fixture_floor_z (dish at z 0.865)
DISH_FLOOR = 0.002  # randomize.DISH_FLOOR
BOAT_FLOOR = 0.004  # randomize.BALL_FLOOR
TC_DISH_FLOOR_Z = 1.110  # randomize.TC_DISH_FLOOR_Z
TC_DISH = (0.17, 3.95)  # randomize.TASKS["P6"]["dish"]
PAN_TOP = (1.7582, 3.9, 0.943)  # bench_scale_ne pan/aff_pan (lab; the balance is not randomized)
READER = (0.185, 3.7265, 0.858)  # handheld_thermometer_meter root (lab_thermal_tc stage; rotateZ -90)
HEARTH_Z = 1.225  # furnace c_hearth top
NOMINAL = {  # randomize.TASKS nominal poses (lab) of what the scenarios move
    "cart": {"P4a": ((-2.00, 0.24), 180.0), "P1": ((0.42, 2.30), 165.0), "P2": ((1.63, 3.42), 90.0), "P7": ((1.63, 3.42), 90.0)},
    "dish": {"P4a": (-2.44, 0.13), "P2": (1.96, 3.665), "P7": (1.96, 3.665)},
    "boat": {"P4b": (-2.24, 0.368)},
}
SURFACE_Z = {"P4a": 0.865, "P4b": 0.865, "P4c": 0.865, "P5": 0.865, "P1": 0.777, "P2": 0.85, "P7": 0.85, "P6": 0.858}
ASSETS = {a: f"assets/equipment/{a}/{a}.usda" for a in ("densetone", "kimwipes_box", "acetone_wash_bottle", "ss_crucible_4in",
                                                         "foam_sample", "furnace_tray")}
# circumscribed footprint radius (m) of each extra object (its origin at the footprint's centre / its base)
FOOT_R = {"kimwipes_box": 0.167, "acetone_wash_bottle": 0.066, "ss_crucible_4in": 0.058, "foam_sample": 0.037,
          "furnace_tray": 0.131, "densetone": 0.014}
DOOR_JOINT = {"balance": "/World/Props/bench_scale_ne/joints/door_l_slide",
              "furnace": "/World/Lab/Equipment/furnace_carbolite/joints/door_lift"}
BALANCE_ID = "bench_scale_ne"

# Free spots (lab x, y, yaw deg of the asset origin; last = clearance mm) found offline on the box with the runtime's
# own rasterizer (lab_autonomy.collision.environment_from_usd at 4 mm): every collider of the task's base stage (the
# scanned clutter, the benches, the balance, the furnace), both arms at the task's start pose (>= 35 mm: the cart's DR
# moves them), the task's randomized objects at nominal + 13 mm (their DR range), the footprint fully supported by the
# work surface; >= 12 mm clearance (balls 10 mm); within 0.30 m of the target / the path to its destination (P1 0.40 m,
# P6 0.45 m: their tables are full; balls 0.20 m). P7 = P2's spots (same layout), P4c = P5's (the bench south of the
# furnace, on the boat's way to the staging spot). Greedy farthest-point thinned to <= 10 per asset.
OBJECT_SPOTS = {
    "P4a": {
        "kimwipes_box": [[-2.73, 0.07, 60, 22], [-2.73, 0.19, 30, 54], [-2.71, 0.25, 30, 12], [-2.69, 0.13, 60, 17], [-2.67, 0.23, 90, 23], [-2.67, 0.31, 90, 23], [-2.63, 0.33, 90, 37], [-2.61, 0.21, 90, 14], [-2.61, 0.29, 90, 17], [-2.61, 0.39, 90, 17]],
        "acetone_wash_bottle": [[-2.73, 0.07, 60, 45], [-2.71, 0.25, 90, 34], [-2.61, 0.09, 30, 17], [-2.61, 0.39, 90, 75], [-2.57, 0.19, 0, 20], [-2.47, 0.41, 150, 13], [-2.37, 0.01, 0, 12], [-2.35, 0.39, 90, 14], [-2.33, 0.61, 30, 12], [-2.25, -0.05, 150, 32]],
        "ss_crucible_4in": [[-2.73, 0.07, 150, 26], [-2.71, 0.17, 30, 84], [-2.67, 0.11, 60, 15], [-2.67, 0.27, 120, 32], [-2.61, 0.13, 90, 28], [-2.61, 0.37, 120, 42], [-2.57, 0.23, 120, 12], [-2.51, 0.41, 30, 12], [-2.35, -0.01, 0, 13], [-2.29, -0.05, 30, 16]],
        "foam_sample": [[-2.73, 0.07, 0, 58], [-2.71, 0.25, 0, 46], [-2.57, 0.21, 60, 41], [-2.57, 0.43, 90, 63], [-2.55, 0.07, 60, 13], [-2.37, 0.01, 0, 25], [-2.37, 0.45, 60, 17], [-2.35, 0.23, 60, 20], [-2.23, -0.05, 120, 44], [-2.23, 0.63, 120, 12]],
        "furnace_tray": [[-2.73, 0.07, 60, 33], [-2.73, 0.13, 30, 67], [-2.73, 0.19, 0, 68], [-2.69, 0.29, 60, 13], [-2.67, 0.13, 0, 25], [-2.67, 0.23, 60, 36], [-2.61, 0.21, 90, 28], [-2.61, 0.31, 90, 28], [-2.61, 0.39, 90, 28], [-2.31, -0.05, 120, 12]],
    },
    "P4b": {
        "acetone_wash_bottle": [[-2.53, 0.37, 30, 12], [-2.53, 0.43, 120, 24], [-2.47, 0.41, 150, 13], [-2.43, 0.15, 150, 13], [-2.35, 0.41, 0, 12], [-2.33, 0.61, 30, 12]],
        "ss_crucible_4in": [[-2.53, 0.41, 150, 21]],
        "foam_sample": [[-2.53, 0.37, 120, 24], [-2.53, 0.45, 90, 21], [-2.45, 0.43, 120, 12], [-2.41, 0.13, 60, 18], [-2.39, 0.25, 150, 13], [-2.37, 0.63, 120, 12], [-2.35, 0.43, 90, 12], [-2.33, 0.19, 90, 24], [-2.31, 0.09, 90, 17], [-2.23, 0.63, 120, 12]],
    },
    "P5": {  # also P4c
        "acetone_wash_bottle": [[-2.37, 0.42, 150, 16], [-2.33, 0.36, 60, 16], [-2.29, 0.38, 30, 16], [-2.25, 0.36, 0, 20]],
        "foam_sample": [[-2.39, 0.42, 60, 15], [-2.37, 0.46, 60, 12], [-2.35, 0.6, 90, 20], [-2.33, 0.34, 90, 18], [-2.31, 0.4, 120, 13], [-2.29, 0.62, 30, 20], [-2.27, 0.38, 120, 24], [-2.23, 0.34, 120, 18], [-2.23, 0.4, 150, 12], [-2.23, 0.62, 120, 20]],
    },
    "P1": {
        "acetone_wash_bottle": [[0.28, 1.85, 90, 22], [0.54, 1.77, 30, 12], [0.54, 1.81, 120, 12]],
        "foam_sample": [[0.26, 1.81, 0, 13], [0.26, 1.87, 0, 13], [0.28, 1.97, 0, 16], [0.3, 1.89, 90, 25], [0.32, 1.93, 0, 24], [0.38, 1.93, 0, 13], [0.4, 1.55, 0, 12], [0.54, 1.77, 0, 25], [0.56, 1.83, 60, 15], [0.56, 2.03, 30, 16]],
    },
    "P2": {
        "kimwipes_box": [[1.96, 3.92, 90, 13], [1.98, 3.96, 90, 14], [2.02, 3.94, 90, 33], [2.04, 3.86, 120, 22], [2.06, 4.0, 0, 18], [2.08, 3.78, 150, 16], [2.12, 3.92, 0, 58], [2.14, 3.84, 120, 99], [2.16, 3.78, 150, 55], [2.22, 3.8, 120, 32]],
        "acetone_wash_bottle": [[1.46, 3.88, 0, 22], [1.58, 3.7, 150, 56], [1.64, 4.1, 150, 36], [1.78, 4.08, 0, 36], [1.8, 3.7, 120, 38], [1.92, 4.06, 60, 26], [2.02, 3.82, 90, 43], [2.08, 3.98, 150, 112], [2.18, 3.86, 90, 116], [2.24, 3.7, 90, 104]],
        "ss_crucible_4in": [[1.48, 3.8, 90, 37], [1.58, 4.1, 30, 13], [1.62, 3.72, 30, 14], [1.8, 3.72, 120, 16], [1.8, 4.1, 120, 15], [1.96, 4.04, 30, 24], [1.98, 3.82, 30, 13], [2.08, 3.98, 120, 92], [2.14, 3.84, 0, 108], [2.24, 3.72, 90, 85]],
        "foam_sample": [[1.46, 3.88, 150, 35], [1.58, 3.68, 120, 88], [1.64, 4.1, 120, 48], [1.78, 4.06, 0, 29], [1.82, 3.68, 90, 28], [1.92, 4.08, 120, 24], [1.94, 3.84, 0, 29], [2.08, 3.74, 90, 31], [2.12, 3.92, 120, 184], [2.24, 3.68, 30, 117]],
        "furnace_tray": [[1.48, 3.8, 120, 18], [1.58, 3.68, 150, 46], [1.66, 4.1, 0, 14], [1.74, 3.72, 0, 13], [1.96, 3.92, 90, 24], [2.02, 4.04, 0, 14], [2.04, 3.8, 150, 22], [2.1, 3.92, 0, 94], [2.2, 3.84, 90, 84], [2.24, 3.68, 150, 33]],
    },
    "P6": {
        "acetone_wash_bottle": [[0.04, 3.69, 120, 25], [0.08, 3.69, 150, 24], [0.3, 3.69, 90, 23], [0.36, 3.69, 150, 24], [0.4, 3.69, 150, 24], [0.44, 3.69, 90, 16]],
        "foam_sample": [[-0.2, 3.67, 60, 24], [-0.2, 3.75, 90, 17], [0.02, 3.67, 30, 24], [0.02, 3.75, 0, 17], [0.06, 3.71, 120, 19], [0.12, 3.67, 150, 19], [0.2, 3.67, 120, 12], [0.28, 3.69, 30, 32], [0.36, 3.67, 120, 56], [0.44, 3.71, 120, 16]],
    },
}
BALL_SPOTS = {
    "P4a": [[-2.63, 0.07, 0, 20], [-2.59, 0.25, 30, 62], [-2.49, 0.37, 150, 14], [-2.41, 0.25, 60, 14], [-2.39, -0.05, 120, 21], [-2.37, 0.49, 90, 12], [-2.33, 0.15, 150, 10], [-2.33, 0.35, 0, 17], [-2.29, 0.01, 60, 11], [-2.21, 0.21, 90, 12]],
    "P4b": [[-2.43, 0.41, 0, 15], [-2.39, 0.63, 150, 21], [-2.37, 0.25, 120, 35], [-2.37, 0.49, 90, 12], [-2.35, 0.43, 0, 24], [-2.33, 0.37, 0, 17], [-2.31, 0.19, 0, 21], [-2.31, 0.61, 150, 26], [-2.21, 0.19, 0, 16], [-2.21, 0.63, 0, 24]],
    "P5": [[-2.43, 0.42, 120, 24], [-2.37, 0.38, 90, 17], [-2.37, 0.48, 60, 17], [-2.37, 0.6, 90, 15], [-2.33, 0.3, 0, 20], [-2.29, 0.4, 0, 20], [-2.29, 0.62, 60, 32], [-2.21, 0.32, 90, 24], [-2.21, 0.42, 90, 15], [-2.21, 0.64, 0, 12]],
    "P1": [[0.32, 1.71, 0, 12], [0.38, 1.55, 60, 11], [0.42, 1.55, 0, 10], [0.52, 1.75, 120, 16], [0.52, 1.79, 90, 16], [0.52, 1.83, 90, 16], [0.56, 1.77, 0, 32], [0.58, 1.71, 0, 12], [0.58, 1.81, 0, 12]],
    "P2": [[1.62, 3.76, 0, 20], [1.62, 4.04, 0, 20], [1.76, 4.08, 0, 60], [1.88, 3.74, 0, 10], [1.9, 4.04, 120, 23], [1.92, 3.9, 90, 20], [2.04, 3.74, 90, 10], [2.04, 3.86, 120, 112]],
    "P6": [[0.0, 3.67, 90, 21], [0.02, 3.75, 90, 28], [0.08, 3.65, 0, 60], [0.1, 3.71, 0, 28], [0.14, 3.65, 0, 44], [0.2, 3.65, 0, 44], [0.26, 3.65, 120, 53], [0.28, 3.71, 0, 28], [0.32, 3.65, 0, 68], [0.38, 3.71, 0, 28]],
}

# ---------------------------------------------------------------------------------------------- per-task geometry
# pose_far: directions (deg, lab) and distances (m) from the NOMINAL pose where the moved object is fully supported,
# collision-free (>= ~10 mm to the scanned clutter, the arms at the start pose and the other randomized objects at
# nominal + 13 mm), from the same offline scan (8 x 15 deg sectors x 30-90 mm, yaw 0 / +-15 deg).
POSE_FAR = {
    # dish: west (toward the wall, 50-80 mm: >= 11 mm) or east (toward the bench edge, 50-60 mm: >= 35 mm)
    "P4a": {"obj": "dish", "sectors": [[170.0, 190.0, 0.05, 0.08], [350.0, 385.0, 0.05, 0.06]], "ball_r": [0.034, 0.044]},
    # dish deeper onto bench_mobile_2 / toward +x (60-80 mm: >= 14 mm); its nominal sits at the bench's front edge
    "P2": {"obj": "dish", "sectors": [[60.0, 90.0, 0.06, 0.08]], "ball_r": [0.034, 0.044]},
    "P7": {"obj": "dish", "sectors": [[60.0, 90.0, 0.06, 0.08]], "ball_r": [0.034, 0.044]},
    # boat on the staging spot: further back toward the wall (50-70 mm: >= 5 mm; its other sides are clutter / the edge)
    "P4b": {"obj": "boat", "sectors": [[175.0, 185.0, 0.05, 0.07]]},
    # the type-K reader (+ its clip) 50-60 mm along / toward the bench's front edge (>= 34 mm); ball 25-35 mm off its
    # dish centre (training +-10 mm square; dish ID 146 mm)
    "P6": {"obj": "reader", "sectors": [[240.0, 300.0, 0.05, 0.06]], "ball_r": [0.025, 0.035]},
}
# cart_parked_badly: direction (deg) RELATIVE to "away from the bench" (the cart's facing + 180) and the yaw sign(s)
# for which every (50, 65, 80 mm) x (5, 6.5, 8 deg) combination clears the lab + the other objects (offline scan of
# the cart's colliders + both arms at the start pose): P4a >= 18 mm, P1 >= 24 mm (only sideways, yawed away from the
# table clutter under the left arm), P2/P7 >= 12 mm.
CART_FAR = {"P4a": {"phi": [-75.0, -15.0], "yaw_sign": (-1, 1)}, "P1": {"phi": [75.0, 90.0], "yaw_sign": (-1,)},
            "P2": {"phi": [-60.0, 15.0], "yaw_sign": (-1, 1)}, "P7": {"phi": [-60.0, 15.0], "yaw_sign": (-1, 1)}}
# missing_object: normally present neighbours of the work area (never the task's target, destination or a support)
MISSING = {
    "P4a": ["/World/Lab/Equipment/paper_bag_on_bench_mobile_3", "/World/Lab/Equipment/gray_disc_with_rod",
            "/World/Lab/Equipment/steel_fittings_on_bench", "/World/Lab/Equipment/thermocouple_bundle_on_bench_mobile_3",
            "/World/Lab/Equipment/power_unit_black_case"],
    "P4b": ["/World/Lab/Equipment/gray_disc_with_rod", "/World/Lab/Equipment/steel_fittings_on_bench",
            "/World/Lab/Equipment/paper_bag_on_bench_mobile_3", "/World/Lab/Equipment/thermocouple_bundle_on_bench_mobile_3"],
    "P1": ["/World/Lab/Equipment/blue_bag_on_table", "/World/Lab/Equipment/densetone_bag",
           "/World/Lab/Equipment/sample_bag_tan_stones_table_centre", "/World/Lab/Equipment/sample_bag_labelled_table_centre",
           "/World/Lab/Equipment/boxed_tool_with_grey_case", "/World/Lab/Equipment/sample_trays_table_centre"],
    "P2": ["/World/Props/digital_caliper", "/World/Lab/Equipment/keyboard_benche", "/World/Lab/Equipment/stainless_castings_group",
           "/World/Lab/Equipment/dark_elbow_pebbles_benche", "/World/Lab/Equipment/cardboard_box_small_benche"],
    "P6": ["/World/Lab/Equipment/black_padded_bag_benchw", "/World/Lab/Equipment/black_padded_case_benchw",
           "/World/Lab/Equipment/small_jar_benchw"],
}
MISSING["P7"] = MISSING["P2"]
MISSING["P4c"] = MISSING["P5"] = MISSING["P4b"]
OBJECT_SPOTS["P7"] = OBJECT_SPOTS["P2"]
OBJECT_SPOTS["P4c"] = OBJECT_SPOTS["P5"]
BALL_SPOTS["P7"] = BALL_SPOTS["P2"]


def rz_key(task: str) -> str:
    """eval task -> randomize.TASKS key."""
    return "T1" if task == "P4a" else task


def _r(x, n=5):
    return round(float(x), n)


def _rot(yaw_deg: float, v) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _quat_mul(a, b):
    """wxyz quaternion product a * b."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------------------------- the USD layer
class UsdTree:
    """Prim specs of one layer, nested by path (one spec per prim: a layer may not define a prim twice)."""

    def __init__(self):
        self.root = {"children": {}}

    def node(self, path: str, spec: str = "over", type_: str = "", meta=()):
        n = self.root
        for p in path.strip("/").split("/"):
            n = n["children"].setdefault(p, {"spec": "over", "type": "", "meta": [], "attrs": [], "children": {}})
        if spec != "over":
            n["spec"], n["type"] = spec, type_
        n["meta"] += list(meta)
        return n

    def attr(self, path: str, line: str) -> None:
        self.node(path)["attrs"].append(line)

    def empty(self) -> bool:
        return not self.root["children"]

    def render(self) -> str:
        out: list[str] = []

        def emit(name, n, ind):
            pad = "    " * ind
            head = f'{pad}{n["spec"]} {n["type"] + " " if n["type"] else ""}"{name}"'
            if n["meta"]:
                head += " (\n" + "".join(f"{pad}    {m}\n" for m in n["meta"]) + f"{pad})"
            out.append(head + f"\n{pad}{{\n")
            for a in n["attrs"]:
                out.append(f"{pad}    {a}\n")
            for k, c in n["children"].items():
                emit(k, c, ind + 1)
            out.append(f"{pad}}}\n")

        for k, c in self.root["children"].items():
            emit(k, c, 0)
        return "".join(out)


def _abs(p) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO / p


def write_layer(stage: str, out_dir: str, tag: str, tree: UsdTree, doc: str) -> str:
    """A layer that sublayers the episode ``stage`` (+ its customLayerData) and adds ``tree``; returns its path
    relative to the repo root when inside it (as randomize.server_spec), else absolute."""
    from learning.data import randomize as R

    st, od = _abs(stage), _abs(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    path = od / f"{st.stem}__v2_{tag}.usda"
    sub = os.path.relpath(st, od)
    if not sub.startswith("."):
        sub = "./" + sub
    head = ("#usda 1.0\n(\n" + R._custom_layer_data(st) + '    defaultPrim = "World"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n'
            + '    upAxis = "Z"\n' + f'    doc = "{doc}"\n' + f"    subLayers = [\n        @{sub}@\n    ]\n)\n\n")
    path.write_text(head + tree.render())
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def asset_ref(asset: str, layer_dir: Path) -> str:
    return os.path.relpath(REPO / ASSETS[asset], layer_dir)


def add_asset(tree: UsdTree, layer_dir: Path, name: str, asset: str, xyz, yaw_deg: float = 0.0, quat_wxyz=None,
              extra: list | None = None, variants: dict | None = None) -> None:
    """``def Xform "/World/Props/<name>"`` referencing an equipment asset at a lab pose (stage = lab frame)."""
    meta = [f"prepend references = @{asset_ref(asset, layer_dir)}@"]
    if variants:
        meta.append("variants = {\n" + "".join(f'        string {k} = "{v}"\n' for k, v in variants.items()) + "    }")
    p = f"/World/Props/{name}"
    tree.node(p, "def", "Xform", meta)
    tree.attr(p, f"double3 xformOp:translate = ({_r(xyz[0])}, {_r(xyz[1])}, {_r(xyz[2])})")
    if quat_wxyz is not None:
        w, x, y, z = (_r(v, 6) for v in quat_wxyz)
        tree.attr(p, f"quatf xformOp:orient = ({w}, {x}, {y}, {z})")
        tree.attr(p, 'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')
    else:
        tree.attr(p, f"float xformOp:rotateZ = {_r(yaw_deg, 3)}")
        tree.attr(p, 'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]')
    for line in extra or []:
        tree.attr(p, line)


def friction_material(tree: UsdTree, path: str, mu_s: float, mu_d: float, combine: str) -> None:
    tree.attr(path, f"float physics:staticFriction = {_r(mu_s, 4)}")
    tree.attr(path, f"float physics:dynamicFriction = {_r(mu_d, 4)}")
    tree.attr(path, f'uniform token physxMaterial:frictionCombineMode = "{combine}"')


# ---------------------------------------------------------------------------------------------- ball helpers
def ball_quat_wxyz(params) -> list:
    q = (params.get("ball") or {}).get("quat_xyzw") or [0, 0, 0, 1]
    return [q[3], q[0], q[1], q[2]]


def ball_support_lab(task: str, params: dict, stask=None) -> tuple[float, float, float]:
    """(x, y, support z) where randomize.apply put the ball (lab), for re-placing it with its true radius."""
    b = params.get("ball") or {}
    if task == "P4a":
        (cx, cy), (ox, oy) = params["dish"]["xy"], b["offset_xy"]
        return cx + ox, cy + oy, T1_DISH_FLOOR - 0.865 + float(params["dish"]["z"])
    if task in ("P2", "P7"):
        (cx, cy), (ox, oy) = params["dish"]["xy"], b["offset_xy"]
        return cx + ox, cy + oy, float(params["dish"]["z"]) + DISH_FLOOR
    if task in ("P4b", "P4c", "P5"):
        from openyam_bench.geometry import Pose

        S_W = Pose.from_list(stask.bench.description.stage_from_world).matrix
        f = (S_W @ np.array([*stask.gt_boat(), 1.0]))[:3]  # the boat's live floor centre (as randomize._apply_furnace)
        ox, oy = b["offset_xy"]
        return float(f[0] + ox), float(f[1] + oy), float(f[2])
    if task == "P6":
        x, y, z = b["lab_xyz"]
        return x, y, z - TAUGHT_D / 2 - 0.0005
    raise ValueError(task)


def replace_ball(bench, task: str, stask, params: dict, diameter: float) -> dict:
    """Put the ball back on its support for its TRUE radius (randomize.apply placed it for the taught 28 mm one), at
    the same spot and orientation, then 0.25 s settle (as v1 DifferentBall)."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    x, y, z = ball_support_lab(task, params, stask)
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
    p0 = (W_S @ np.array([x, y, z + diameter / 2 + 0.001, 1.0]))[:3]
    q = (params.get("ball") or {}).get("quat_xyzw") or [0, 0, 0, 1]
    place_prop(bench, BALL_PROP, [*p0.tolist(), *q])
    bench.sim.step(60)
    return {"ball_replaced_lab": [_r(x, 4), _r(y, 4), _r(z + diameter / 2 + 0.001, 4)], "diameter_m": diameter}


def set_true_ball(task_obj, diameter: float) -> None:
    """GT geometry for a ball of ``diameter``: the routine / GT config's densetone diameter, the P4a goal's rest
    height (v1 DifferentBall) and the P2/P7 routine's r (Weigh.score's on-pan / in-dish geometry)."""
    cfg = getattr(task_obj, "cfg", None)
    if cfg is not None:
        cfg.setdefault("densetone", {})["diameter"] = diameter
        gi = (cfg.get("place") or {}).get("gt_inside")
        if gi:
            gi["rest_dz"] = REST_DZ_D25 * diameter / TAUGHT_D
    if hasattr(task_obj, "r") and not isinstance(task_obj, dict):
        try:
            task_obj.r = diameter / 2
        except Exception:  # noqa: BLE001
            pass


class TrueBallHook:
    """Learned policies only: the referee (tasks.RoutineGT) reads the P2/P7 pan geometry live during the run, so the
    true ball size goes in at the policy start (the scripted routine keeps its taught prior until before_score)."""

    name = "v2_true_ball"

    def __init__(self, diameter: float, policy: str):
        self.diameter, self.policy = diameter, policy

    def on_start(self, ctx, bench, stask):
        if self.policy != "scripted":
            set_true_ball(stask, self.diameter)


# ---------------------------------------------------------------------------------------------- base class
class SceneScenario(Scenario):
    """Draws everything in server_overrides (deterministic per seed; batch.py and the episode both call it), writes the
    stage layer from the plan, runs the setup-time actions, patches the GT for a changed ball."""

    true_diameter: float | None = None  # set by plan(): the ball's true size if the scenario changes it

    # -- override these
    def draw_plan(self, rng, params: dict) -> dict:
        return {}

    def overrides(self, params: dict) -> dict:
        return {}

    def build_layer(self, tree: UsdTree, layer_dir: Path, params: dict) -> None:
        pass

    def at_setup(self, bench, task, params: dict) -> dict:
        return {}

    # -- framework hooks
    def server_overrides(self, params):
        self.plan = _py(self.draw_plan(scenario_rng(f"v2:{self.name}", int(params["seed"])), params))
        ov = self.overrides(params) or {}
        return {"chaos": self.name, **ov} if ov else None

    def stage_layer(self, stage, params, out_dir):
        tree = UsdTree()
        od = _abs(out_dir)
        self.build_layer(tree, od, params)
        if tree.empty():
            return None
        path = write_layer(stage, out_dir, self.name, tree, f"chaos v2 {self.family} {self.name}: {self.task} seed {params['seed']}")
        self.plan["layer"] = path
        return path

    def setup(self, bench, task, rng, params):
        self.reset()
        info = {}
        if self.true_diameter is not None and self.task in BALL_TASKS:
            info.update(replace_ball(bench, self.task, task, params, self.true_diameter))
        info.update(self.at_setup(bench, task, params) or {})
        try:
            info["t_sim_setup"] = round(float(bench.sim.time), 3)
        except Exception:  # noqa: BLE001
            pass
        self.plan["setup"] = _py(info)
        self.fired = True
        return {"scenario": f"v2:{self.name}", "family": self.family, "task": self.task, **self.plan}

    def tick(self, bench, t_sim):
        if self.t0 is None:
            self.t0 = float(t_sim)
        return None

    def hooks(self, spec):
        if self.true_diameter is not None and self.task in ("P2", "P7"):
            return [TrueBallHook(self.true_diameter, str(spec.get("policy")))]
        return []

    def before_score(self, task):
        if self.true_diameter is not None:
            set_true_ball(task, self.true_diameter)


def _rand_quat_wxyz(rng) -> list:
    u = rng.random(3)
    x, y = math.sqrt(1 - u[0]) * math.sin(2 * math.pi * u[1]), math.sqrt(1 - u[0]) * math.cos(2 * math.pi * u[1])
    z, w = math.sqrt(u[0]) * math.sin(2 * math.pi * u[2]), math.sqrt(u[0]) * math.cos(2 * math.pi * u[2])
    return [w, x, y, z]


def _machine_joint(bench, mid: str, joint: str):
    for m in req(bench, "machine.list"):
        if m.get("id") == mid:
            return (m.get("joints") or {}).get(joint)
    return None


# ---------------------------------------------------------------------------------------------- the scenarios
class BallSwap(SceneScenario):
    """A different densetone size variant in place of the 1 in ball (same spot, same orientation); mass from the
    variant, scaled by the seed's own mass jitter. The robot's taught prior stays the 28 mm ball; GT uses the true one."""

    def draw_plan(self, rng, params):
        d, m = BALL_SIZES[self.params["size"]]
        self.true_diameter = d
        m0 = float((params.get("ball") or {}).get("mass_kg") or BALL_SIZES["d25"][1])
        return {"size": self.params["size"], "diameter_m": d, "mass_kg": round(m * m0 / BALL_SIZES["d25"][1], 6)}

    def overrides(self, params):
        return {"ball": dict(params["ball"], size=self.plan["size"], mass_kg=self.plan["mass_kg"])}


class ExtraBall(SceneScenario):
    """A second, identical 1 in densetone near the target: on the work surface right beside the dish / on the way to
    the destination (P4a P1 P2 P7 P6: never inside the dish, so "the ball in the dish" stays unambiguous), or a second
    sample in the boat (P4b P4c P5: two samples fired together)."""

    def draw_plan(self, rng, params):
        t = self.task
        q = _rand_quat_wxyz(rng)
        if t in ("P4b", "P4c", "P5"):
            # the boat floor corner farthest from the first ball (+-26 mm, +-2 mm; the floor allows +-32 mm for a 28 mm
            # ball): >= 31.9 mm centre to centre from the first ball (28 mm) for any of its +-25 mm offsets (offline sweep)
            off1 = np.asarray(params["ball"]["offset_xy"], float)
            corners = [np.array([sx, sy]) * 0.026 for sx in (-1, 1) for sy in (-1, 1)]
            far = max(float(np.linalg.norm(c - off1)) for c in corners)
            cand = [c for c in corners if float(np.linalg.norm(c - off1)) > far - 0.004]
            o2 = cand[int(rng.integers(len(cand)))] + rng.uniform(-0.002, 0.002, 2)
            bx, by = params["boat"]["xy"]
            return {"where": "boat", "offset_xy": [_r(v) for v in o2], "quat_wxyz": q,
                    "xyz": [_r(bx + o2[0]), _r(by + o2[1]), _r(float(params["boat"]["z"]) + BOAT_FLOOR + TAUGHT_D / 2 + 0.002)]}
        s = BALL_SPOTS[t][int(rng.integers(len(BALL_SPOTS[t])))]
        x, y = s[0] + rng.uniform(-0.004, 0.004), s[1] + rng.uniform(-0.004, 0.004)
        return {"where": "surface", "spot": s, "quat_wxyz": q, "xyz": [_r(x), _r(y), _r(SURFACE_Z[t] + TAUGHT_D / 2 + 0.0005)]}

    def build_layer(self, tree, layer_dir, params):
        add_asset(tree, layer_dir, "chaos_ball_extra", "densetone", self.plan["xyz"], quat_wxyz=self.plan["quat_wxyz"])


class ExtraObjects(SceneScenario):
    """2-4 lab objects (kimwipes box, acetone wash bottle, 4 in stainless crucible, ceramic foam sample, furnace tray; a
    task's free bench room limits which fit) put down right next to the target or on the way to its destination, at
    collision-free spots (OBJECT_SPOTS) +-3 mm, never overlapping each other."""

    def draw_plan(self, rng, params):
        spots = OBJECT_SPOTS[self.task]
        assets = sorted(a for a, v in spots.items() if v)
        n = int(rng.integers(self.params["n"][0], self.params["n"][1] + 1))
        picks: list = []
        for _ in range(400):
            if len(picks) >= n:
                break
            a = assets[int(rng.integers(len(assets)))]
            s = spots[a][int(rng.integers(len(spots[a])))]
            x, y = s[0] + rng.uniform(-0.003, 0.003), s[1] + rng.uniform(-0.003, 0.003)
            if any(math.hypot(x - p["xy"][0], y - p["xy"][1]) < FOOT_R[a] + FOOT_R[p["asset"]] + 0.01 for p in picks):
                continue
            picks.append({"asset": a, "xy": [_r(x), _r(y)], "yaw_deg": float(s[2]), "clear_mm": s[3]})
        return {"n_drawn": n, "objects": picks}

    def build_layer(self, tree, layer_dir, params):
        z = SURFACE_Z[self.task]
        for i, o in enumerate(self.plan["objects"]):
            add_asset(tree, layer_dir, f"chaos_obj_{i}", o["asset"], (*o["xy"], z), o["yaw_deg"])


class MissingObject(SceneScenario):
    """1-2 normally present neighbours of the work area are gone (clutter bags, a parts tray, the caliper next to the
    balance, the bags next to the thermal analyzer): deactivated in the stage. Never the target, its destination or
    anything that supports them."""

    def draw_plan(self, rng, params):
        pool = MISSING[self.task]
        k = int(rng.integers(self.params["k"][0], self.params["k"][1] + 1))
        idx = sorted(rng.choice(len(pool), size=min(k, len(pool)), replace=False).tolist())
        return {"removed": [pool[i] for i in idx]}

    def build_layer(self, tree, layer_dir, params):
        for p in self.plan["removed"]:
            tree.node(p, meta=["active = false"])


class PoseFar(SceneScenario):
    """The task's object put down far outside randomize's training range, in a direction where it is still fully
    supported, collision-free and in front of the robot (POSE_FAR, from the offline clearance scan): P4a the dish
    50-80 mm west / 50-60 mm east of its mark (training +-12 mm) and the ball 34-44 mm off the dish centre (<= 26 mm);
    P2/P7 the dish 60-80 mm deeper / east (training +-8 mm), ball 34-44 mm off centre (+-15 mm); P4b the boat 50-70 mm
    back on the staging bench (training +-10 mm); P6 the type-K reader 50-60 mm toward the bench edge (never moved in
    training) and the ball 25-35 mm off its dish centre (+-10 mm)."""

    def draw_plan(self, rng, params):
        spec = POSE_FAR[self.task]
        sec = spec["sectors"][int(rng.integers(len(spec["sectors"])))]
        th = float(rng.uniform(sec[0], sec[1])) % 360.0
        d = float(rng.uniform(sec[2], sec[3]))
        out = {"object": spec["obj"], "theta_deg": round(th, 2), "dist_m": round(d, 4)}
        if "ball_r" in spec:
            r, a = float(rng.uniform(*spec["ball_r"])), float(rng.uniform(0, 2 * math.pi))
            out["ball_offset_xy"] = [_r(r * math.cos(a)), _r(r * math.sin(a))]
            out["ball_off_mm"] = round(1e3 * r, 1)
        return out

    def _moved(self, xy0):
        th, d = math.radians(self.plan["theta_deg"]), self.plan["dist_m"]
        return [_r(xy0[0] + d * math.cos(th)), _r(xy0[1] + d * math.sin(th))]

    def overrides(self, params):
        t, p = self.task, self.plan
        if p["object"] == "dish":
            ov = {"dish": dict(params["dish"], xy=self._moved(NOMINAL["dish"][t]))}
            ov["ball"] = dict(params["ball"], offset_xy=p["ball_offset_xy"])
            return ov
        if p["object"] == "boat":
            bxy = self._moved(NOMINAL["boat"][t])
            b = params["ball"]
            off = b["offset_xy"]
            return {"boat": dict(params["boat"], xy=bxy),
                    "ball": dict(b, lab_xyz=[_r(bxy[0] + off[0]), _r(bxy[1] + off[1]), b["lab_xyz"][2]])}
        if p["object"] == "reader":
            off = p["ball_offset_xy"]
            b = params["ball"]
            return {"ball": dict(b, offset_xy=off, lab_xyz=[_r(TC_DISH[0] + off[0]), _r(TC_DISH[1] + off[1]), _r(TC_DISH_FLOOR_Z + TAUGHT_D / 2 + 0.0005)])}
        return {}

    def build_layer(self, tree, layer_dir, params):
        if self.plan["object"] == "reader":
            x, y = self._moved(READER[:2])
            tree.attr("/World/Props/handheld_thermometer_meter", f"double3 xformOp:translate = ({x}, {y}, {READER[2]})")
            self.plan["reader_xy"] = [x, y]


class DoorHalfOpen(SceneScenario):
    """A machine door left partly open by the previous user: the balance's left draft-shield door 30-60 % open
    (45-90 mm of its 150 mm slide; P2 P7), the furnace door lifted 25-50 % (90-180 mm of its 360 mm; P4b P5). Set at
    setup by moving the door body along its own prismatic joint (ops_scene chaos.joint_set); the machines' stick-slip
    rail / counterbalance friction holds it there."""

    def draw_plan(self, rng, params):
        bal = self.task in ("P2", "P7")
        frac = float(rng.uniform(*self.params["balance_frac" if bal else "furnace_frac"]))
        if bal:
            return {"door": "balance door_l", "joint": DOOR_JOINT["balance"], "frac_open": round(frac, 3), "q_m": _r(-0.150 * frac, 4)}
        return {"door": "furnace door", "joint": DOOR_JOINT["furnace"], "frac_open": round(frac, 3), "q_m": _r(0.360 * frac, 4)}

    def at_setup(self, bench, task, params):
        # balance: the door's rail friction is a stiff drive spring re-anchored only after the next physics step, so the
        # anchor moves with the door (ops_scene retarget); without it the door slid shut again within 0.25 s (GPU P2
        # s900022: set to -47 mm, the routine read doors_closed at t 1.3 s). The furnace door keeps the plain move
        # (its counterbalance spring shares that drive; GPU P4b s900021 held at 0.141 of 0.147 m).
        r = req(bench, "chaos.joint_set", joint=self.plan["joint"], q=float(self.plan["q_m"]), retarget=self.task in ("P2", "P7"))
        bench.sim.step(60)
        mid, jn = ("bench_scale_ne", "door_l_slide") if self.task in ("P2", "P7") else ("furnace_carbolite", "door_lift")
        q1 = _machine_joint(bench, mid, jn)
        return {"joint_set": r, "q_after_settle_m": None if q1 is None else round(float(q1), 4)}


class Leftovers(SceneScenario):
    """Something left behind by a previous run: P4a a ball already lying in a corner of the boat; P1 a ball already in
    the dish (a non-carton ball: the score counts carton balls only); P2/P7 a ball (24.5-27.5 g) left on the balance
    pan after the balance was zeroed (the display shows its weight: tare offset set at setup); P4b/P4c/P5 a 4 in
    stainless crucible left deep on the furnace hearth beside the boat's place; P6 the thermocouple probe lying on the
    bench in front of the reader instead of in its clip."""

    def draw_plan(self, rng, params):
        t = self.task
        if t == "P4a":
            b = params["boat"]
            corner = np.array([rng.choice([-1, 1]), rng.choice([-1, 1])]) * 0.022 + rng.uniform(-0.003, 0.003, 2)
            xy = np.asarray(b["xy"], float) + _rot(float(b.get("yaw_deg", 0.0)), corner)
            return {"what": "ball in the boat", "xyz": [_r(xy[0]), _r(xy[1]), _r(float(b["z"]) + BOAT_FLOOR + TAUGHT_D / 2 + 0.0005)],
                    "quat_wxyz": _rand_quat_wxyz(rng)}
        if t == "P1":
            d = params["dish"]
            r, a = float(rng.uniform(0.025, 0.045)), float(rng.uniform(0, 2 * math.pi))
            return {"what": "ball in the dish", "xyz": [_r(d["xy"][0] + r * math.cos(a)), _r(d["xy"][1] + r * math.sin(a)),
                                                        _r(float(d["z"]) + DISH_FLOOR + TAUGHT_D / 2 + 0.0005)], "quat_wxyz": _rand_quat_wxyz(rng)}
        if t in ("P2", "P7"):
            r, a = float(rng.uniform(0.012, 0.030)), float(rng.uniform(0, 2 * math.pi))
            m = float(rng.uniform(0.0245, 0.0275))
            return {"what": "ball on the balance pan", "xyz": [_r(PAN_TOP[0] + r * math.cos(a)), _r(PAN_TOP[1] + r * math.sin(a)),
                                                               _r(PAN_TOP[2] + TAUGHT_D / 2 + 0.0005)],
                    "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "mass_kg": round(m, 5)}
        if t in ("P4b", "P4c", "P5"):
            return {"what": "4 in stainless crucible on the hearth", "xyz": [_r(rng.uniform(-2.62, -2.42)), _r(rng.uniform(1.12, 1.18)), HEARTH_Z],
                    "yaw_deg": round(float(rng.uniform(0, 360)), 1)}
        if t == "P6":
            return {"what": "probe lying on the bench", "x": _r(rng.uniform(0.30, 0.34)), "y": _r(3.665 + rng.uniform(-0.004, 0.004)),
                    "yaw_deg": round(float(rng.uniform(-10, 10)), 2)}
        raise ValueError(t)

    def build_layer(self, tree, layer_dir, params):
        p, t = self.plan, self.task
        if t in ("P4a", "P1", "P2", "P7"):
            extra = [f"float physics:mass = {p['mass_kg']}"] if p.get("mass_kg") else None
            add_asset(tree, layer_dir, "chaos_ball_leftover", "densetone", p["xyz"], quat_wxyz=p["quat_wxyz"], extra=extra)
        elif t in ("P4b", "P4c", "P5"):
            add_asset(tree, layer_dir, "chaos_crucible_leftover", "ss_crucible_4in", p["xyz"], p["yaw_deg"])
        elif t == "P6":
            # the probe body (a free rigid body, no joint) in the reader's frame (root rotateZ -90 at READER): local x =
            # 3.7265 - y, local y = x - 0.185; lying along lab +x (= local +y): Rx(-90 deg), yawed about local z
            lx, ly, lz = READER[1] - p["y"], p["x"] - READER[0], 0.0085 + 0.001
            ps = math.radians(p["yaw_deg"]) / 2
            q = _quat_mul([math.cos(ps), 0.0, 0.0, math.sin(ps)], [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0])
            path = "/World/Props/handheld_thermometer_meter/probe"
            tree.attr(path, f"double3 xformOp:translate = ({_r(lx)}, {_r(ly)}, {_r(lz)})")
            tree.attr(path, f"quatf xformOp:orient = ({', '.join(str(_r(v, 6)) for v in q)})")
            tree.attr(path, 'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')

    def at_setup(self, bench, task, params):
        if self.task in ("P2", "P7"):
            # the balance zeroed itself at power-on WITH the ball already on the pan (its zero is one physics step's
            # force, taken while the dropped ball may still bounce: gross_g then sits off by ~1 g). A display that was
            # zeroed empty and then loaded reads +m: tare = gross_now - m gives exactly that (reading = gross - tare;
            # taking the ball off -> 0.000; the Tare key still re-zeroes it)
            g = round(1e3 * float(self.plan["mass_kg"]), 3)

            def state():
                return next((m.get("state") for m in req(bench, "machine.list") if m.get("id") == BALANCE_ID), {}) or {}

            bench.sim.step(240)  # the display's 1 s mean over the settled ball
            s0 = state()
            gross = s0.get("gross_g")
            gross = float(gross) if gross is not None else float(s0.get("reading_g") or 0.0) + float(s0.get("tare_g") or 0.0)
            r = req(bench, "machine.set", id=BALANCE_ID, name="tare_g", value=round(gross - g, 3))
            bench.sim.step(60)
            st = state()
            return {"gross_before_g": round(gross, 3), "tare_set": r, "display_g": st.get("reading_g"), "stable": st.get("stable")}
        return {}


class CartParkedBadly(SceneScenario):
    """The cart rolled up and parked badly: 50-80 mm off its mark and turned 5-8 deg (training +-15 mm, +-1.5 deg; v1
    35-50 mm, 3-5 deg), in the directions where every combination clears the bench, its clutter and the objects
    (CART_FAR, offline scan of the cart and both arms at the start pose). T3 cells are excluded: their reach is
    marginal at the mark itself (randomize DR notes: the furnace / thermal cells were never moved; P4c/P5 cart range 0)."""

    def draw_plan(self, rng, params):
        spec = CART_FAR[self.task]
        phi = float(rng.uniform(*spec["phi"]))
        d = float(rng.uniform(0.05, 0.08))
        sgn = float(spec["yaw_sign"][int(rng.integers(len(spec["yaw_sign"])))])
        dyaw = sgn * float(rng.uniform(5.0, 8.0))
        (cx, cy), yaw0 = NOMINAL["cart"][self.task]
        a = math.radians(yaw0 + 180.0 + phi)
        return {"phi_rel_away_deg": round(phi, 2), "dist_m": round(d, 4), "dyaw_deg": round(dyaw, 3),
                "cart": {"xy": [_r(cx + d * math.cos(a)), _r(cy + d * math.sin(a))], "yaw_deg": round(yaw0 + dyaw, 4)}}

    def overrides(self, params):
        return {"cart": dict(params["cart"], **self.plan["cart"])}


SCENE = (
    BallSwap("wrong_ball", "scene",
             "the wrong ball in the dish / boat: a 3/4 in Denstone 57 (densetone d19: 19.0 mm, 8.2 g) instead of the 1 in "
             "(28 mm, 26 g); same spot and orientation, the routine's taught prior stays 28 mm, ground truth uses 19 mm",
             {"size": "d19"}, tasks=BALL_TASKS, train_ok=True, severity=2),
    ExtraBall("extra_ball", "scene",
              "a second identical 1 in ball next to the target: on the bench / table 10-200 mm beside the dish or on the way "
              "to the destination (never in the dish), or a second sample in the boat (its floor corner farthest from the first, >= 32 mm centre to centre; P4b P4c P5)",
              {}, tasks=TASKS_ALL, train_ok=True, severity=2),
    ExtraObjects("extra_objects", "scene",
                 "2-4 lab objects (kimwipes box, acetone wash bottle, 4 in stainless crucible, ceramic foam sample, furnace tray; "
                 "what fits the task's bench) at collision-free spots within 0.30 m of the target or of its path (P1 0.40 m, "
                 "P6 0.45 m), >= 12 mm from everything",
                 {"n": [2, 4]}, tasks=TASKS_ALL, train_ok=True, severity=2),
    MissingObject("missing_object", "scene",
                  "1-2 normally present neighbours of the work area are gone (bench clutter, the caliper next to the balance, "
                  "bags next to the thermal analyzer); never the target, its destination or a support",
                  {"k": [1, 2]}, tasks=TASKS_ALL, train_ok=True, severity=1),
    PoseFar("pose_far", "scene",
            "object pose far outside the training range, still supported / collision-free / in front of the robot: P4a dish "
            "50-80 mm W or 50-60 mm E (train +-12 mm) + ball 34-44 mm off centre (<= 26 mm); P2/P7 dish 60-80 mm deeper "
            "(+-8 mm) + ball 34-44 mm (+-15 mm); P4b boat 50-70 mm back (+-10 mm); P6 reader 50-60 mm toward the bench "
            "edge (fixed) + ball 25-35 mm off its dish centre (+-10 mm)",
            {}, tasks=("P4a", "P2", "P7", "P4b", "P6"), train_ok=False, severity=3),
    DoorHalfOpen("door_half_open", "scene",
                 "a door left partly open at the start: balance left draft door 30-60 % open (45-90 mm; P2 P7), furnace door "
                 "lifted 25-50 % (90-180 mm; P4b P5)",
                 {"balance_frac": [0.30, 0.60], "furnace_frac": [0.25, 0.50]}, tasks=("P2", "P7", "P4b", "P5"), train_ok=False, severity=2),
    Leftovers("leftovers", "scene",
              "leftovers from a previous run: P4a a ball already in the boat; P1 a (non-carton) ball already in the dish; "
              "P2/P7 a 24.5-27.5 g ball left on the pan after zeroing (display shows it); P4b/P4c/P5 a 4 in stainless "
              "crucible deep on the hearth beside the boat's place; P6 the probe lying on the bench, not in its clip",
              {}, tasks=TASKS_ALL, train_ok=False, severity=3),
    CartParkedBadly("cart_parked_badly", "scene",
                    "cart parked badly: 50-80 mm off its mark and turned 5-8 deg (train +-15 mm / +-1.5 deg), in the directions "
                    "that stay collision-free per task (P4a P1 P2 P7; T3 reach is marginal at the mark)",
                    {}, tasks=("P4a", "P1", "P2", "P7"), train_ok=True, severity=2),
)
register(*SCENE)
