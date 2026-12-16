"""chaos v2 family "hand": the chaos hand (a nitrile-gloved human hand + forearm, an external kinematic body) pushes,
knocks, steals, blocks, nudges stations, pushes doors and bumps the robot, the same way for every policy.

How it works (learning/chaos/v2/ops_hand.py is the server side):
  - ``stage_layer`` authors the hand into the episode stage (learning/chaos/v2/stage.py wrapper): ONE kinematic rigid
    body /World/Chaos/hand (palm box 10x9x3 cm, four finger capsules r 8.5 mm, a thumb, a forearm capsule r 4 cm x 30 cm
    + caps), collision on, nitrile-blue, parked 30 m below the lab floor (out of every view, away from everything).
  - every 1/30 s executor frame (any policy) ``tick`` reads the world through ``chaos.hand_poll`` (live PhysX poses of
    the bodies the scenario watches, both TCPs, the bench frame) at 10 Hz and evaluates its trigger: a sim-time window
    and/or a world-state condition (e.g. "the ball first rises 2 cm above where it rested"), every state trigger with a
    time fallback (so it also fires for a policy that never reaches the state);
  - on trigger the hand's motion is planned FROM THE WORLD STATE AT THAT INSTANT (where the object IS) with the
    scenario's seed-drawn offsets (direction, distance, speed, height), checked against the task's keep-out boxes
    (static lab furniture near the cell + the robot cart), and sent as time-stamped waypoints (``chaos.hand_go``,
    rest-to-rest min-jerk); the server moves the hand along them with a kinematic target every 240 Hz physics tick.
    The only teleports are PARK -> an entry pose and an exit pose -> PARK, both >= 10 cm clear of everything.
  - a grab (steal) makes the object follow the hand rigidly (per-tick pose + velocity through the tensor API) and
    releases it with the hand's velocity, after the hand has set it down.

Hand poses used (H = hand frame: x fingers, z back of the hand, palm faces -z):
  "down": fingers pointing down, palm facing the push direction d (pushes low objects across a surface, fingertips
          5 mm above it), forearm rising 65 deg back toward the person;
  "side": fingers horizontal across d, palm facing d (a sideways shove / strike at the height of the target);
  "flat": palm down, fingers horizontal (grabs from above, rests across a corridor).

Every draw comes from the scenario rng (``scenario_rng(name + ':run', seed)``); triggers run in sim time from the
policy start (the first tick). Nothing here touches the robot model or its controller (NO limits; BRIEF).
"""
from __future__ import annotations

import math

import numpy as np

from . import Scenario, register, req
from . import ops_hand as H
from .stage import write_layer

# ----------------------------------------------------------------------------------------------------------- data
# Body shapes (body frame; from the episode stages, /tmp geometry dump of 2026-11-14, see validity/hand.md):
#   ball r; cyl r h (origin at the bottom centre); box local centre + half sizes (axis-aligned in the body frame)
SHAPES = {
    "densetone": {"kind": "ball", "r": 0.014},
    "sample_dish": {"kind": "cyl", "r": 0.075, "h": 0.020},
    "/World/Props/alumina_boat_crucible/body": {"kind": "box", "c": (0.0, 0.0, 0.015), "half": (0.050, 0.050, 0.015)},
    "/World/Props/denstone_carton_open/carton": {"kind": "box", "c": (0.0, 0.0, 0.150), "half": (0.225, 0.180, 0.150)},
    "/World/Props/bench_scale_ne/body": {"kind": "box", "c": (0.0, 0.0, 0.1745), "half": (0.159, 0.115, 0.1745)},
    "/World/Props/bench_scale_ne/door_l": {"kind": "box", "c": (0.10775, 0.004, 0.1245), "half": (0.10775, 0.0055, 0.1235)},
    "/World/Props/bench_scale_ne/pan": {"kind": "cyl", "r": 0.060, "h": 0.021},
    "/World/Lab/Equipment/furnace_carbolite/door": {"kind": "box", "c": (-0.00475, 0.0, 0.2627), "half": (0.06075, 0.29, 0.2622)},
    "/World/Lab/Equipment/thermal_analyzer_gray/body": {"kind": "box", "c": (0.010, 0.0, 0.125), "half": (0.235, 0.200, 0.125)},
    "/World/Props/handheld_thermometer_meter/probe": {"kind": "box", "c": (0.0, 0.0, 0.0065), "half": (0.0085, 0.0085, 0.0995)},
}
BOAT = "/World/Props/alumina_boat_crucible/body"
CARTON = "/World/Props/denstone_carton_open/carton"
BALANCE = "/World/Props/bench_scale_ne/body"
BAL_DOOR = "/World/Props/bench_scale_ne/door_l"
BAL_PAN = "/World/Props/bench_scale_ne/pan"
FURNACE_DOOR = "/World/Lab/Equipment/furnace_carbolite/door"
ANALYZER = "/World/Lab/Equipment/thermal_analyzer_gray/body"
PROBE = "/World/Props/handheld_thermometer_meter/probe"
HEARTH = (-2.1634, 1.0013, 1.225)  # P4c's boat spot = the furnace hearth (randomize.TASKS P4c boat)
BENCH_SPOT = (-2.24, 0.368, 0.865)  # P4b's boat spot on bench_mobile_3 (randomize.TASKS P4b boat)
ROCKER = (-2.114, 0.845, 1.087)  # furnace power rocker (stage)

# Per task: the work surface, the target the hand pushes / steals, the station it nudges, the transport corridor
# (source -> destination: body names or fixed lab points), the door, the bodies a "carried" trigger watches.
TASKS = {
    "P4a": {"surface": 0.865, "target": "densetone", "container": "sample_dish", "steal": "densetone",
            "station": (BOAT, "alumina_boat_crucible"), "corridor": ("densetone", BOAT), "carried": "densetone"},
    "P1": {"surface": 0.345, "target": CARTON, "target_pose": "side", "station": ("sample_dish", "sample_dish"),
           "corridor": (CARTON, "sample_dish"), "carried": None},
    "P2": {"surface": 0.850, "target": "densetone", "container": "sample_dish", "steal": "densetone",
           "station": (BALANCE, "bench_scale_ne"), "corridor": ("densetone", BAL_PAN), "carried": "densetone",
           "door": {"body": BAL_DOOR, "kind": "slide", "open_m": 0.150}},
    "P4b": {"surface": 0.865, "target": BOAT, "steal": BOAT, "corridor": (BOAT, "mouth"), "carried": BOAT,
            "door": {"body": FURNACE_DOOR, "kind": "lift", "open_m": 0.28}},
    "P4c": {"surface": 0.865, "carried": None},
    "P5": {"surface": 0.865, "corridor": ("mouth", "bench_spot"), "carried": BOAT,
           "door": {"body": FURNACE_DOOR, "kind": "lift", "open_m": 0.28}},
    # P6 station = the dish on the MP-1 top (the probe's destination). Validity fix (validity/hand.md): was the thermal
    # analyzer body itself, but the MP-1 is a gated machine (randomize.TASKS P6 station_frames mp1, 3 mm): a 1-3 cm shove
    # failed every policy as machine_moved (dev seed 900040: 4.7 mm), whatever it did.
    "P6": {"surface": 0.858, "target": "densetone", "container": "sample_dish", "station": ("sample_dish", "sample_dish"),
           "corridor": (PROBE, "densetone"), "carried": PROBE},
}
TASKS["P7"] = dict(TASKS["P2"])

# Dynamic props that are obstacles for the hand (read live every poll; their keep-out box is their current AABB)
OBSTACLES = {
    "P4a": ("sample_dish", BOAT, "densetone"),
    "P1": (CARTON, "sample_dish"),
    "P2": (BALANCE, BAL_DOOR, BAL_PAN, "sample_dish", "densetone"),
    "P4b": (BOAT,),
    "P4c": (BOAT,),
    "P5": (BOAT,),
    "P6": (ANALYZER, PROBE, "sample_dish", "densetone"),
}
OBSTACLES["P7"] = OBSTACLES["P2"]
SUPPORTS = {"P6": (ANALYZER,)}  # live bodies other props stand on: kept out with SUPPORT_MARGIN

# Keep-out boxes (lab AABBs, from the episode stages' colliders within 1.3 m of the cart; dev seed 900020 stages): the
# hand's path (every sampled hand point) stays >= MARGIN outside each, SUPPORT_MARGIN for work surfaces (flag 1),
# except the boxes a scenario touches on purpose. Props (dish, boat, balance, ...) are checked live instead.
KEEPOUT = {
    "P4a": [
        ("seg01_collider", (-2.706, -1.088, 2.217), (-0.155, -0.928, 3.550), 0),
        ("Boxes_west_drop_box", (-3.019, 0.675, 1.785), (-2.969, 0.785, 1.895), 0),
        ("FirstAid", (-3.019, -0.840, 1.300), (-2.914, -0.580, 1.640), 0),
        ("furnace_carbolite/body", (-3.013, 0.652, 0.865), (-2.068, 1.458, 1.750), 0),
        ("furnace_carbolite/door", (-2.210, 0.644, 1.125), (-2.064, 1.466, 1.750), 0),
        ("furnace_carbolite/rocker", (-2.119, 0.837, 1.076), (-2.109, 0.853, 1.098), 0),
        ("furnace_carbolite/key_page", (-2.111, 0.956, 1.044), (-2.107, 0.964, 1.052), 0),
        ("furnace_carbolite/key_timer", (-2.111, 0.966, 1.044), (-2.107, 0.974, 1.052), 0),
        ("furnace_carbolite/key_down", (-2.111, 0.976, 1.044), (-2.107, 0.984, 1.052), 0),
        ("furnace_carbolite/key_up", (-2.111, 0.986, 1.044), (-2.107, 0.994, 1.052), 0),
        ("bench_mobile_3/body", (-2.968, -0.344, 0.195), (-2.202, 1.484, 0.865), 1),
        ("bench_mobile_3/door_l", (-2.259, -0.222, 0.233), (-2.240, 0.568, 0.797), 1),
        ("bench_mobile_3/door_r", (-2.299, 0.550, 0.233), (-2.235, 1.362, 0.797), 1),
        ("bench_mobile_3/handle", (-2.299, 0.621, 0.410), (-2.195, 0.642, 0.526), 1),
        ("power_unit_black_case", (-2.693, -0.300, 0.866), (-2.417, 0.040, 1.046), 0),
        ("gray_disc_with_rod", (-2.310, 0.209, 0.866), (-2.216, 0.303, 0.876), 0),
        ("steel_fittings_on_bench", (-2.529, 0.429, 0.866), (-2.193, 0.617, 0.932), 0),
        ("pail_white_black_lid_sw", (-2.962, -0.832, 0.001), (-2.638, -0.508, 0.350), 0),
        ("pails_stacked_white_black_lid_sw", (-2.684, -0.639, 0.001), (-2.386, -0.341, 0.721), 0),
        ("thermocouple_bundle_on_bench_mobile_3", (-2.270, 0.020, 0.867), (-2.180, 0.160, 0.876), 0),
        ("braided_cable_bundle_on_bench_mobile_3", (-2.950, 0.305, 0.867), (-2.750, 0.355, 0.879), 0),
        ("paper_bag_on_bench_mobile_3", (-2.537, 0.231, 0.866), (-2.363, 0.389, 0.876), 0),
    ],
    "P1": [
        ("test_rig/body", (0.945, 0.538, 0.102), (2.055, 1.565, 1.209), 0),
        ("table_centre/body", (-0.460, 1.528, -0.000), (0.950, 2.114, 0.777), 1),
        ("ceramic_foam_disc", (-0.424, 1.626, 0.778), (-0.303, 1.772, 0.808), 0),
        ("blue_bag_on_table", (0.334, 1.879, 0.778), (0.570, 2.085, 0.890), 0),
        ("boxed_tool_with_grey_case", (0.594, 1.622, 0.778), (0.930, 2.021, 1.098), 0),
        ("cardboard_box_tall_upright", (0.988, 1.598, 0.001), (1.318, 1.898, 1.036), 0),
        ("denstone_carton_closed/body", (-0.365, 2.125, 0.000), (0.135, 2.505, 0.345), 1),
        ("densetone_bag", (-0.440, 1.840, 0.777), (-0.108, 2.070, 0.805), 0),
        ("densetone_01", (-0.261, 1.805, 0.777), (-0.233, 1.833, 0.806), 0),
        ("densetone_02", (-0.227, 1.800, 0.777), (-0.199, 1.828, 0.806), 0),
        ("densetone_03", (-0.345, 1.775, 0.777), (-0.316, 1.804, 0.806), 0),
        ("densetone_04", (-0.328, 1.751, 0.777), (-0.300, 1.779, 0.806), 0),
        ("densetone_05", (-0.298, 1.754, 0.777), (-0.269, 1.782, 0.806), 0),
        ("densetone_06", (-0.310, 1.727, 0.777), (-0.281, 1.755, 0.806), 0),
        ("densetone_07", (-0.250, 1.753, 0.777), (-0.222, 1.781, 0.806), 0),
        ("densetone_08", (-0.135, 1.801, 0.777), (-0.107, 1.829, 0.806), 0),
        ("sample_bag_steel_table_centre", (-0.091, 1.732, 0.778), (0.115, 1.878, 0.846), 1),
        ("sample_bag_tan_stones_table_centre", (-0.013, 1.569, 0.778), (0.403, 1.775, 0.873), 1),
        ("sample_bag_labelled_table_centre", (0.317, 1.719, 0.778), (0.493, 1.895, 0.857), 1),
        ("finned_tube_coil_table_centre", (-0.281, 1.637, 0.776), (-0.024, 1.786, 0.809), 1),
        ("thermocouple_leads_table_centre", (0.294, 1.924, 0.778), (0.306, 1.936, 0.782), 1),
        ("slag_fragments_table_centre", (-0.134, 1.945, 0.778), (0.190, 2.050, 0.810), 1),
        ("paper_card_table_centre", (-0.122, 1.957, 0.780), (0.030, 2.100, 0.782), 1),
        ("probe_rods_table_centre", (0.165, 1.808, 0.778), (0.232, 1.952, 0.786), 1),
        ("sample_trays_table_centre", (0.572, 1.546, 0.778), (0.920, 1.616, 0.810), 1),
    ],
    "P2": [
        ("Boxes_junction_box_north", (0.680, 4.390, 1.310), (0.810, 4.450, 1.470), 0),
        ("bench_mobile_1/body", (-0.785, 3.642, 0.188), (1.043, 4.408, 0.858), 1),
        ("bench_mobile_1/door_r", (0.131, 3.680, 0.226), (0.921, 3.699, 0.790), 1),
        ("bench_mobile_2/body", (1.111, 3.652, 0.180), (2.939, 4.418, 0.850), 1),
        ("bench_mobile_2/door_l", (1.233, 3.690, 0.218), (2.023, 3.709, 0.782), 1),
        ("bench_mobile_2/door_r", (2.005, 3.685, 0.218), (2.817, 3.749, 0.782), 1),
        ("bench_mobile_2/handle", (2.076, 3.645, 0.395), (2.097, 3.749, 0.511), 1),
        ("thermal_analyzer_gray/body", (0.068, 3.750, 0.858), (0.468, 4.200, 1.108), 1),
        ("moisture_analyzer_white/body", (0.625, 3.820, 0.858), (0.835, 4.180, 1.027), 0),
        ("moisture_analyzer_white/hood", (0.627, 3.954, 0.955), (0.833, 4.188, 1.033), 0),
        ("moisture_analyzer_white/pan", (0.685, 4.020, 0.910), (0.775, 4.111, 0.932), 0),
        ("moisture_analyzer_white/keypad", (0.645, 3.821, 0.952), (0.815, 3.849, 0.957), 0),
        ("moisture_analyzer_white/key_onoff", (0.652, 3.827, 0.953), (0.668, 3.843, 0.958), 0),
        ("moisture_analyzer_white/key_tare", (0.722, 3.827, 0.953), (0.738, 3.843, 0.958), 0),
        ("moisture_analyzer_white/key_start", (0.792, 3.827, 0.953), (0.808, 3.843, 0.958), 0),
        ("bucket_home_depot_orange", (2.610, 3.761, 0.851), (2.908, 4.059, 1.199), 0),
        ("tool_case_yellow_black", (1.147, 4.282, 0.851), (1.457, 4.358, 0.925), 0),
        ("cardboard_box_small_benche", (1.562, 4.171, 0.851), (1.812, 4.401, 0.966), 0),
        ("black_case_benche", (2.331, 3.863, 0.851), (2.591, 4.083, 0.981), 0),
        ("task_lamp_tbar_benche", (2.132, 4.392, 0.851), (2.168, 4.428, 1.401), 0),
        ("dark_panels_leaning_east_wall", (2.728, 1.560, 0.000), (3.006, 3.565, 1.068), 0),
        ("worktable_east/body", (1.790, 1.540, 0.006), (2.580, 2.880, 0.942), 1),
        ("folded_sheet_stack_on_table", (1.944, 2.209, 0.943), (2.524, 2.719, 1.068), 0),
        ("plastic_tubs_on_table", (1.810, 2.490, 0.943), (1.932, 2.740, 1.128), 0),
        ("office_chair_under_table", (1.896, 1.910, 0.371), (2.430, 2.390, 0.784), 1),
        ("cardboard_box_lower_west", (1.900, 2.885, 0.001), (2.400, 3.285, 0.471), 1),
        ("cardboard_box_upper", (1.850, 2.885, 0.472), (2.400, 3.315, 0.942), 1),
        ("cardboard_box_stack_east", (2.410, 2.885, 0.001), (2.620, 3.425, 0.761), 1),
        ("canister_printed_on_sheet_stack", (2.063, 2.190, 1.069), (2.229, 2.334, 1.219), 0),
        ("dish_on_sheet_stack", (2.310, 2.422, 1.069), (2.426, 2.538, 1.086), 0),
        ("cable_coil_on_worktable_east", (1.822, 2.225, 0.943), (1.932, 2.475, 0.963), 0),
        ("black_padded_case_benchw", (0.490, 3.645, 0.859), (0.680, 3.815, 1.029), 0),
        ("pink_notepad_benchw", (0.697, 3.685, 0.859), (0.783, 3.795, 0.871), 0),
        ("small_jar_benchw", (0.502, 4.002, 0.859), (0.558, 4.058, 0.939), 0),
        ("keyboard_benche", (1.215, 3.849, 0.851), (1.555, 4.101, 0.885), 0),
        ("plastic_bags_benche", (1.866, 4.126, 0.851), (2.284, 4.364, 0.914), 0),
        ("grey_tray_benche", (2.325, 4.155, 0.851), (2.485, 4.355, 0.911), 0),
        ("chrome_vented_device_benche", (2.380, 3.690, 0.851), (2.530, 3.850, 0.961), 0),
        ("black_handheld_device_benche", (2.535, 3.660, 0.851), (2.705, 3.740, 0.881), 0),
    ],
    "P7": None,  # = P2 (same station)
    "P4b": [
        ("Boxes_west_drop_box", (-3.019, 0.675, 1.785), (-2.969, 0.785, 1.895), 0),
        ("furnace_carbolite/body", (-3.013, 0.652, 0.865), (-2.068, 1.458, 1.750), 0),
        ("furnace_carbolite/door", (-2.210, 0.644, 1.125), (-2.064, 1.466, 1.750), 0),
        ("furnace_carbolite/rocker", (-2.119, 0.837, 1.076), (-2.109, 0.853, 1.098), 0),
        ("furnace_carbolite/key_page", (-2.111, 0.956, 1.044), (-2.107, 0.964, 1.052), 0),
        ("furnace_carbolite/key_timer", (-2.111, 0.966, 1.044), (-2.107, 0.974, 1.052), 0),
        ("furnace_carbolite/key_down", (-2.111, 0.976, 1.044), (-2.107, 0.984, 1.052), 0),
        ("furnace_carbolite/key_up", (-2.111, 0.986, 1.044), (-2.107, 0.994, 1.052), 0),
        ("bench_mobile_3/body", (-2.968, -0.344, 0.195), (-2.202, 1.484, 0.865), 1),
        ("bench_mobile_3/door_l", (-2.259, -0.222, 0.233), (-2.240, 0.568, 0.797), 1),
        ("bench_mobile_3/door_r", (-2.299, 0.550, 0.233), (-2.235, 1.362, 0.797), 1),
        ("bench_mobile_3/handle", (-2.299, 0.621, 0.410), (-2.195, 0.642, 0.526), 1),
        ("power_unit_black_case", (-2.693, -0.300, 0.866), (-2.417, 0.040, 1.046), 0),
        ("gray_disc_with_rod", (-2.310, 0.209, 0.866), (-2.216, 0.303, 0.876), 0),
        ("steel_fittings_on_bench", (-2.529, 0.429, 0.866), (-2.193, 0.617, 0.932), 0),
        ("cabinet_short_1/body", (-2.985, 1.584, 0.008), (-2.526, 2.498, 1.067), 1),
        ("cabinet_short_1/door_l", (-2.546, 1.584, 0.145), (-2.527, 2.040, 1.040), 1),
        ("cabinet_short_1/door_r", (-2.546, 2.024, 0.125), (-2.513, 2.498, 1.040), 1),
        ("cabinet_short_1/handle", (-2.519, 2.076, 0.666), (-2.496, 2.099, 0.801), 1),
        ("cabinet_short_1/bar_top", (-2.538, 2.064, 1.035), (-2.535, 2.081, 1.055), 1),
        ("thermocouple_bundle_on_bench_mobile_3", (-2.270, 0.020, 0.867), (-2.180, 0.160, 0.876), 0),
        ("braided_cable_bundle_on_bench_mobile_3", (-2.950, 0.305, 0.867), (-2.750, 0.355, 0.879), 0),
        ("paper_bag_on_bench_mobile_3", (-2.537, 0.231, 0.866), (-2.363, 0.389, 0.876), 0),
        ("uline_rag_bags_on_cabinet_short_1", (-2.980, 1.635, 1.068), (-2.620, 2.115, 1.338), 0),
    ],
    "P4c": [
        ("Boxes_west_drop_box", (-3.019, 0.675, 1.785), (-2.969, 0.785, 1.895), 0),
        ("furnace_carbolite/body", (-3.013, 0.652, 0.865), (-2.068, 1.458, 1.750), 0),
        ("furnace_carbolite/door", (-2.210, 0.644, 1.404), (-2.064, 1.466, 2.029), 0),
        ("furnace_carbolite/rocker", (-2.119, 0.837, 1.076), (-2.109, 0.853, 1.098), 0),
        ("furnace_carbolite/key_page", (-2.111, 0.956, 1.044), (-2.107, 0.964, 1.052), 0),
        ("furnace_carbolite/key_timer", (-2.111, 0.966, 1.044), (-2.107, 0.974, 1.052), 0),
        ("furnace_carbolite/key_down", (-2.111, 0.976, 1.044), (-2.107, 0.984, 1.052), 0),
        ("furnace_carbolite/key_up", (-2.111, 0.986, 1.044), (-2.107, 0.994, 1.052), 0),
        ("bench_mobile_3/body", (-2.968, -0.344, 0.195), (-2.202, 1.484, 0.865), 1),
        ("bench_mobile_3/door_l", (-2.259, -0.222, 0.233), (-2.240, 0.568, 0.797), 1),
        ("bench_mobile_3/door_r", (-2.299, 0.550, 0.233), (-2.235, 1.362, 0.797), 1),
        ("bench_mobile_3/handle", (-2.299, 0.621, 0.410), (-2.195, 0.642, 0.526), 1),
        ("power_unit_black_case", (-2.693, -0.300, 0.866), (-2.417, 0.040, 1.046), 0),
        ("gray_disc_with_rod", (-2.310, 0.209, 0.866), (-2.216, 0.303, 0.876), 0),
        ("steel_fittings_on_bench", (-2.529, 0.429, 0.866), (-2.193, 0.617, 0.932), 0),
        ("cabinet_short_1/body", (-2.985, 1.584, 0.008), (-2.526, 2.498, 1.067), 1),
        ("cabinet_short_1/door_l", (-2.546, 1.584, 0.145), (-2.527, 2.040, 1.040), 1),
        ("cabinet_short_1/door_r", (-2.546, 2.024, 0.125), (-2.513, 2.498, 1.040), 1),
        ("cabinet_short_1/handle", (-2.519, 2.076, 0.666), (-2.496, 2.099, 0.791), 1),
        ("thermocouple_bundle_on_bench_mobile_3", (-2.270, 0.020, 0.867), (-2.180, 0.160, 0.876), 0),
        ("braided_cable_bundle_on_bench_mobile_3", (-2.950, 0.305, 0.867), (-2.750, 0.355, 0.879), 0),
        ("paper_bag_on_bench_mobile_3", (-2.537, 0.231, 0.866), (-2.363, 0.389, 0.876), 0),
        ("uline_rag_bags_on_cabinet_short_1", (-2.980, 1.635, 1.068), (-2.620, 2.115, 1.338), 0),
    ],
    "P5": [
        ("Boxes_west_drop_box", (-3.019, 0.675, 1.785), (-2.969, 0.785, 1.895), 0),
        ("furnace_carbolite/body", (-3.013, 0.652, 0.865), (-2.068, 1.458, 1.750), 0),
        ("furnace_carbolite/door", (-2.210, 0.644, 1.125), (-2.064, 1.466, 1.750), 0),
        ("furnace_carbolite/rocker", (-2.119, 0.837, 1.076), (-2.109, 0.853, 1.098), 0),
        ("furnace_carbolite/key_page", (-2.111, 0.956, 1.044), (-2.107, 0.964, 1.052), 0),
        ("furnace_carbolite/key_timer", (-2.111, 0.966, 1.044), (-2.107, 0.974, 1.052), 0),
        ("furnace_carbolite/key_down", (-2.111, 0.976, 1.044), (-2.107, 0.984, 1.052), 0),
        ("furnace_carbolite/key_up", (-2.111, 0.986, 1.044), (-2.107, 0.994, 1.052), 0),
        ("bench_mobile_3/body", (-2.968, -0.344, 0.195), (-2.202, 1.484, 0.865), 1),
        ("bench_mobile_3/door_l", (-2.259, -0.222, 0.233), (-2.240, 0.568, 0.797), 1),
        ("bench_mobile_3/door_r", (-2.299, 0.550, 0.233), (-2.235, 1.362, 0.797), 1),
        ("bench_mobile_3/handle", (-2.299, 0.621, 0.410), (-2.195, 0.642, 0.526), 1),
        ("power_unit_black_case", (-2.693, -0.300, 0.866), (-2.417, 0.040, 1.046), 0),
        ("gray_disc_with_rod", (-2.310, 0.209, 0.866), (-2.216, 0.303, 0.876), 0),
        ("steel_fittings_on_bench", (-2.529, 0.429, 0.866), (-2.193, 0.617, 0.932), 0),
        ("cabinet_short_1/body", (-2.985, 1.584, 0.008), (-2.526, 2.498, 1.067), 1),
        ("cabinet_short_1/door_l", (-2.546, 1.584, 0.145), (-2.527, 2.040, 1.040), 1),
        ("cabinet_short_1/door_r", (-2.546, 2.024, 0.125), (-2.513, 2.498, 1.040), 1),
        ("cabinet_short_1/handle", (-2.519, 2.076, 0.666), (-2.496, 2.099, 0.791), 1),
        ("thermocouple_bundle_on_bench_mobile_3", (-2.270, 0.020, 0.867), (-2.180, 0.160, 0.876), 0),
        ("braided_cable_bundle_on_bench_mobile_3", (-2.950, 0.305, 0.867), (-2.750, 0.355, 0.879), 0),
        ("paper_bag_on_bench_mobile_3", (-2.537, 0.231, 0.866), (-2.363, 0.389, 0.876), 0),
        ("uline_rag_bags_on_cabinet_short_1", (-2.980, 1.635, 1.068), (-2.620, 2.115, 1.338), 0),
    ],
    "P6": [
        ("Boxes_junction_box_north", (0.680, 4.390, 1.310), (0.810, 4.450, 1.470), 0),
        ("chiller_cw5200/body", (-1.143, 3.699, 0.012), (-0.853, 4.282, 0.450), 0),
        ("chiller_cw5200/rocker", (-0.911, 3.688, 0.323), (-0.891, 3.699, 0.349), 0),
        ("bench_mobile_1/body", (-0.785, 3.642, 0.188), (1.043, 4.408, 0.858), 1),
        ("bench_mobile_1/door_l", (-0.663, 3.680, 0.226), (0.127, 3.699, 0.790), 1),
        ("bench_mobile_1/door_r", (0.109, 3.675, 0.226), (0.921, 3.739, 0.790), 1),
        ("bench_mobile_1/handle", (0.180, 3.635, 0.403), (0.201, 3.739, 0.519), 1),
        ("bench_mobile_2/body", (1.111, 3.652, 0.180), (2.939, 4.418, 0.850), 1),
        ("bench_mobile_2/door_l", (1.233, 3.690, 0.218), (2.023, 3.709, 0.782), 1),
        ("furnace_tube_carbolite/body", (-0.693, 3.445, 0.858), (-0.303, 4.293, 1.343), 0),
        ("furnace_tube_carbolite/lid", (-0.701, 3.957, 1.298), (-0.289, 4.293, 1.453), 0),
        ("furnace_tube_carbolite/latch_l", (-0.678, 4.253, 1.217), (-0.660, 4.271, 1.329), 0),
        ("furnace_tube_carbolite/latch_r", (-0.678, 3.979, 1.217), (-0.660, 3.997, 1.329), 0),
        ("furnace_tube_carbolite/controller", (-0.693, 4.102, 1.028), (-0.688, 4.132, 1.040), 0),
        ("furnace_tube_carbolite/key_page", (-0.694, 4.122, 1.030), (-0.690, 4.130, 1.038), 0),
        ("furnace_tube_carbolite/key_down", (-0.694, 4.113, 1.030), (-0.690, 4.121, 1.038), 0),
        ("furnace_tube_carbolite/key_up", (-0.694, 4.104, 1.030), (-0.690, 4.112, 1.038), 0),
        ("furnace_tube_carbolite/carrier", (-0.536, 3.826, 1.131), (-0.449, 4.160, 1.340), 0),
        ("thermal_analyzer_gray/body", (0.068, 3.750, 0.858), (0.468, 4.200, 1.108), 1),
        ("thermal_analyzer_gray/holder", (0.280, 3.985, 1.108), (0.416, 4.105, 1.289), 0),
        ("thermal_analyzer_gray/sensor_arm", (0.380, 4.014, 1.153), (0.410, 4.049, 1.165), 0),
        ("thermal_analyzer_gray/sensor", (0.337, 4.034, 1.155), (0.387, 4.056, 1.157), 0),
        ("thermal_analyzer_gray/head", (0.318, 4.025, 1.161), (0.378, 4.065, 1.359), 0),
        ("moisture_analyzer_white/body", (0.625, 3.820, 0.858), (0.835, 4.180, 1.027), 0),
        ("moisture_analyzer_white/hood", (0.627, 3.954, 0.955), (0.833, 4.188, 1.033), 0),
        ("moisture_analyzer_white/pan", (0.685, 4.020, 0.910), (0.775, 4.111, 0.932), 0),
        ("moisture_analyzer_white/keypad", (0.645, 3.821, 0.952), (0.815, 3.849, 0.957), 0),
        ("moisture_analyzer_white/key_onoff", (0.652, 3.827, 0.953), (0.668, 3.843, 0.958), 0),
        ("moisture_analyzer_white/key_tare", (0.722, 3.827, 0.953), (0.738, 3.843, 0.958), 0),
        ("moisture_analyzer_white/key_start", (0.792, 3.827, 0.953), (0.808, 3.843, 0.958), 0),
        ("tool_case_yellow_black", (1.147, 4.282, 0.851), (1.457, 4.358, 0.925), 0),
        ("task_lamp_articulated_benchw", (-0.070, 4.390, 0.859), (-0.030, 4.430, 1.929), 0),
        ("denstone_carton_closed/body", (-0.365, 2.125, 0.000), (0.135, 2.505, 0.345), 1),
        ("denstone_carton_open/balls", (-0.293, 2.160, 0.377), (0.083, 2.440, 0.406), 0),
        ("denstone_carton_open/carton", (-0.330, 2.120, 0.345), (0.120, 2.480, 0.645), 0),
        ("denstone_carton_open/clump_00b", (-0.308, 2.302, 0.359), (-0.280, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_01b", (-0.277, 2.302, 0.359), (-0.248, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_02a", (-0.245, 2.270, 0.359), (-0.217, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_02b", (-0.245, 2.302, 0.359), (-0.217, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_03a", (-0.214, 2.270, 0.359), (-0.185, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_03b", (-0.214, 2.302, 0.359), (-0.185, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_04a", (-0.182, 2.239, 0.359), (-0.154, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_04b", (-0.182, 2.302, 0.359), (-0.154, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_05a", (-0.151, 2.239, 0.359), (-0.122, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_05b", (-0.151, 2.302, 0.359), (-0.122, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_06a", (-0.119, 2.239, 0.359), (-0.091, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_06b", (-0.119, 2.302, 0.359), (-0.091, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_07a", (-0.088, 2.207, 0.359), (-0.059, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_07b", (-0.088, 2.302, 0.359), (-0.059, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_08a", (-0.056, 2.207, 0.359), (-0.028, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_08b", (-0.056, 2.302, 0.359), (-0.028, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_09a", (-0.025, 2.207, 0.359), (0.004, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_09b", (-0.025, 2.302, 0.359), (0.004, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_10a", (0.007, 2.176, 0.359), (0.035, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_10b", (0.007, 2.302, 0.359), (0.035, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_11a", (0.038, 2.176, 0.359), (0.067, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_11b", (0.038, 2.302, 0.359), (0.067, 2.456, 0.387), 0),
        ("denstone_carton_open/clump_12a", (0.070, 2.176, 0.359), (0.098, 2.298, 0.387), 0),
        ("denstone_carton_open/clump_12b", (0.070, 2.302, 0.359), (0.098, 2.456, 0.387), 0),
        ("denstone_carton_open/flap_yp", (-0.321, 2.495, 0.659), (0.111, 2.654, 0.755), 0),
        ("denstone_carton_open/flap_xp", (0.135, 2.129, 0.659), (0.294, 2.471, 0.755), 0),
        ("denstone_carton_open/flap_xn", (-0.504, 2.129, 0.659), (-0.345, 2.471, 0.755), 0),
        ("gas_control_unit_benchw", (-0.550, 3.640, 0.859), (-0.250, 3.760, 1.099), 0),
        ("black_padded_bag_benchw", (-0.160, 3.695, 0.859), (-0.020, 3.955, 0.989), 0),
        ("black_padded_case_benchw", (0.490, 3.645, 0.859), (0.680, 3.815, 1.029), 0),
        ("pink_notepad_benchw", (0.697, 3.685, 0.859), (0.783, 3.795, 0.871), 0),
        ("small_jar_benchw", (0.502, 4.002, 0.859), (0.558, 4.058, 0.939), 0),
        ("keyboard_benche", (1.215, 3.849, 0.851), (1.555, 4.101, 0.885), 0),
    ],
}
KEEPOUT["P7"] = KEEPOUT["P2"]

# ----------------------------------------------------------------------------------------------------------- geometry
MARGIN, SUPPORT_MARGIN = 0.010, 0.002
TIP_CLEAR = 0.005  # fingertips above the surface in a "down" push
GAP = 0.02  # the hand stops this far from the contact before a push / strike starts
V_MOVE = 0.5  # m/s peak speed of the approach / withdraw moves (a person reaching in; brief: 0.1-0.6 m/s)
Z = np.array([0.0, 0.0, 1.0])
QPARK = (0.0, 0.0, 0.0, 1.0)
HAND_PTS = H.sample_points(0.02)  # hand frame, ~600 points over palm, fingers, thumb, forearm
STATION_OF = {"sample_dish": "sample_dish", BOAT: "alumina_boat_crucible", CARTON: "denstone_carton_open",
              BALANCE: "bench_scale_ne", BAL_DOOR: "bench_scale_ne", ANALYZER: "thermal_analyzer_gray",
              FURNACE_DOOR: "furnace_carbolite", PROBE: "handheld_tc_probe"}


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def horiz(v) -> np.ndarray:
    v = np.array(v, float)
    v[2] = 0.0
    return unit(v)


def rot_z(v, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2] if len(v) > 2 else 0.0])


def orient(fingers, back) -> tuple:
    """Hand orientation (xyzw) with the fingers along ``fingers`` and the back of the hand toward ``back``."""
    x = unit(fingers)
    z = unit(np.asarray(back, float) - x * float(np.dot(back, x)))
    R = np.column_stack([x, np.cross(z, x), z])
    return tuple(H.R_to_quat_xyzw(R).round(6).tolist())


def pose_down(d) -> tuple:
    return orient(-Z, -np.asarray(d, float))


def pose_side(d, s: int = 1) -> tuple:
    return orient(s * np.cross(Z, d), -np.asarray(d, float))


def pose_flat(u) -> tuple:
    return orient(u, Z)


def pose_jab(d) -> tuple:  # = flat with the fingers along the motion: the forearm trails behind the hand
    return orient(d, Z)


class Body:
    """A watched body at its live pose (stage frame) + its shape."""

    def __init__(self, name: str, row):
        self.name = name
        r = np.asarray(row, float)
        self.p, self.q = r[:3], r[3:7]
        self.v = r[7:10] if len(r) >= 10 else np.zeros(3)
        self.R = H.quat_xyzw_to_R(self.q)
        self.s = SHAPES.get(name, {"kind": "ball", "r": 0.02})

    @property
    def center(self) -> np.ndarray:
        k = self.s["kind"]
        if k == "ball":
            return self.p.copy()
        if k == "cyl":
            return self.p + self.R @ np.array([0, 0, self.s["h"] / 2])
        return self.p + self.R @ np.asarray(self.s["c"], float)

    def support(self, u) -> float:
        """max over the shape of x . u (u a unit vector)."""
        u = np.asarray(u, float)
        c = self.center
        k = self.s["kind"]
        if k == "ball":
            return float(c @ u) + self.s["r"]
        if k == "cyl":
            ax = self.R[:, 2]
            ua = float(u @ ax)
            return float(c @ u) + self.s["r"] * math.sqrt(max(0.0, 1 - ua * ua)) + self.s["h"] / 2 * abs(ua)
        return float(c @ u) + sum(h * abs(float(u @ self.R[:, i])) for i, h in enumerate(self.s["half"]))

    @property
    def bottom(self) -> float:
        return -self.support(-Z)

    @property
    def top(self) -> float:
        return self.support(Z)

    def radius_xy(self) -> float:
        k = self.s["kind"]
        if k in ("ball", "cyl"):
            return self.s["r"]
        return math.hypot(self.s["half"][0], self.s["half"][1])

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([-self.support(-e) for e in np.eye(3)])
        hi = np.array([self.support(e) for e in np.eye(3)])
        return lo, hi


ROBOT_BOXES = (  # robot frame (f, l, z relative to the bracket origin), /World/Bench colliders of the episode stages
    ("robot_cart", (-0.37, 0.16), (-0.19, 0.19), (-0.85, 0.0)),  # lift base, column, top plate (devbox behind it)
    ("robot_bar", (0.05, 0.11), (-0.40, 0.40), (-0.01, 0.03)),  # the arms' mounting bar
    ("robot_mast", (0.04, 0.16), (-0.035, 0.035), (0.03, 0.77)),  # the top camera's mast + mount
)


def robot_boxes(bench: dict) -> list:
    """Lab AABBs of the robot cart, the arms' mounting bar and the camera mast (no-go for the hand's path)."""
    o, f, l = (np.asarray(bench[k], float) for k in ("o", "f", "l"))
    out = []
    for name, (f0, f1), (l0, l1), (z0, z1) in ROBOT_BOXES:
        P = np.array([o[:2] + a * f[:2] + b * l[:2] for a in (f0, f1) for b in (l0, l1)])
        out.append((name, np.array([*P.min(0), o[2] + z0]), np.array([*P.max(0), o[2] + z1]), MARGIN))
    return out


def arm_segments(w: dict) -> list:
    """Both arms as segments between their link origins (+ the TCP), from a hand_poll with links."""
    segs = []
    for side, L in (w.get("links") or {}).items():
        pts = [L[k] for k in ("link2", "link3", "link4", "link5", "link6", "hand") if isinstance(L.get(k), list)]
        tcp = (w.get("tcp") or {}).get(side)
        if isinstance(tcp, list):
            pts.append(tcp)
        segs += [(np.asarray(a, float), np.asarray(b, float)) for a, b in zip(pts[:-1], pts[1:])]
    return segs


def arm_clearance(rows, w: dict) -> float:
    """Min distance (m) from the hand to the arms at the poses next to a teleport (entry, exit): a teleport must
    never put the hand into (or next to) the robot."""
    segs = arm_segments(w)
    if not segs:
        return float("inf")
    best = float("inf")
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        if not (r[8] and tuple(np.round(r[1:4], 3)) != tuple(np.round(H.PARK, 3))) and not (nxt is not None and nxt[8] and i > 1):
            continue
        P = HAND_PTS @ H.quat_xyzw_to_R(r[4:8]).T + np.asarray(r[1:4])
        for a, b in segs:
            ab = b - a
            t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            best = min(best, float(np.min(np.linalg.norm(P - (a + t[:, None] * ab), axis=1))))
    return best


def path_clearance(rows, segs: list, points: list = ()) -> float:
    """Min distance (m) from the hand along its whole swept path to the arm segments ``segs`` and to ``points``."""
    best = float("inf")
    pts = [np.asarray(x, float) for x in points]
    for _, p, q in sample_traj(rows, dt=0.05):
        P = HAND_PTS @ H.quat_xyzw_to_R(q).T + p
        if segs:
            best = min(best, _seg_dist(P, segs))
        for x in pts:
            best = min(best, float(np.min(np.linalg.norm(P - x, axis=1))))
    return best


def _seg_dist(P: np.ndarray, segs: list) -> float:
    best = float("inf")
    for a, b in segs:
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        best = min(best, float(np.min(np.linalg.norm(P - (a + t[:, None] * ab), axis=1))))
    return best


def keepouts(task: str, bench: dict | None, allow=(), live: list | None = None) -> list:
    boxes = [(n, np.asarray(lo, float), np.asarray(hi, float), SUPPORT_MARGIN if sup else MARGIN)
             for n, lo, hi, sup in (KEEPOUT.get(task) or []) if not any(n.startswith(a) for a in allow)]
    if bench and "o" in bench:
        boxes += [b for b in robot_boxes(bench) if not any(b[0].startswith(a) for a in allow)]
    for b in live or ():
        lo, hi = b.aabb()
        boxes.append((b.name, lo, hi, SUPPORT_MARGIN if b.name in SUPPORTS.get(task, ()) else MARGIN))
    return boxes


def sample_traj(rows, dt: float = 0.04) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(t, p, q) along the waypoints the hand actually sweeps (not the park pose, not across teleports)."""
    tr = H.Traj(rows)
    out = []
    w = tr.w
    for i in range(1, len(w)):
        a, b = w[i - 1], w[i]
        if b[8] or tuple(np.round(a[1:4], 3)) == tuple(np.round(H.PARK, 3)):
            continue
        n = max(1, int(math.ceil((b[0] - a[0]) / dt)))
        for k in range(n + 1):
            t = a[0] + (b[0] - a[0]) * k / n
            p, q = tr.pose(t)
            out.append((t, p, q))
    return out


def violations(rows, boxes, dt: float = 0.04) -> dict:
    """Keep-out boxes the hand would enter: {box name: deepest penetration (m)}."""
    hits: dict = {}
    if not boxes:
        return hits
    los = np.array([b[1] - b[3] for b in boxes])
    his = np.array([b[2] + b[3] for b in boxes])
    for _, p, q in sample_traj(rows, dt):
        P = HAND_PTS @ H.quat_xyzw_to_R(q).T + p
        inside = np.all((P[:, None, :] >= los[None]) & (P[:, None, :] <= his[None]), axis=2)  # (N, B)
        for j in np.nonzero(inside.any(0))[0]:
            Pi = P[inside[:, j]]
            depth = float(np.max(np.min(np.minimum(Pi - los[j], his[j] - Pi), axis=1)))
            name = boxes[j][0]
            hits[name] = max(hits.get(name, 0.0), round(depth, 4))
    return hits


def dur(p0, p1, v_peak: float, t_min: float = 0.25) -> float:
    """Rest-to-rest min-jerk duration for a peak speed (peak = 1.875 x average)."""
    return max(t_min, 1.875 * float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float))) / max(v_peak, 1e-6))


class TrajB:
    """Builds the waypoint rows (relative times): park -> teleport to the entry pose -> moves -> teleport to park."""

    def __init__(self, entry_p, q, t0: float = 0.05):
        self.q = tuple(q)
        self.rows = [[0.0, *H.PARK, *QPARK, 0.0], [t0, *map(float, entry_p), *self.q, 1.0]]
        self.t = t0
        self.marks: dict = {}

    @property
    def p(self) -> np.ndarray:
        return np.array(self.rows[-1][1:4])

    def to(self, p, v_peak: float = V_MOVE, t: float | None = None, q=None, mark: str | None = None, t_min: float = 0.25):
        q = tuple(q) if q is not None else tuple(self.rows[-1][4:8])
        T = t if t is not None else dur(self.p, p, v_peak, t_min)
        self.t += T
        self.rows.append([self.t, *map(float, p), *q, 0.0])
        if mark:
            self.marks[mark] = round(self.t, 4)
        return self

    def hold(self, T: float, mark: str | None = None):
        return self.to(self.p, t=T, mark=mark)

    def park(self):
        self.t += 0.05
        self.rows.append([self.t, *H.PARK, *QPARK, 1.0])
        return self

    def peak(self) -> float:
        return H.Traj(self.rows).peak_speed()


# ----------------------------------------------------------------------------------------------------------- planners
def plan_push(obj: Body, d, D: float, v_push: float, kind: str = "down", s: int = 1, entry_up: float = 0.30) -> dict:
    """Push ``obj`` a distance ``D`` along the horizontal ``d``: the hand comes down (or in, for "side") GAP behind
    the object's back face, then moves GAP + D along d at a min-jerk peak ``v_push``, holds, and withdraws."""
    d = horiz(d)
    c = obj.center
    back = c + d * (-obj.support(-d) - float(c @ d))
    height = obj.top - obj.bottom
    if kind == "down":
        z = obj.bottom + TIP_CLEAR + H.FINGER_TIP_X
        front = H.FINGER_R if height < 0.06 else 0.015
        q = pose_down(d)
    else:
        z = obj.bottom + min(0.10, max(0.045, 0.5 * height))
        front = 0.015
        q = pose_side(d, s)
    pc = np.array([back[0], back[1], z]) - d * front
    p0, p1 = pc - d * GAP, pc + d * D
    if kind == "down":
        if entry_up < 0.2:  # a quick reach-in: appear close above, come down fast
            b = TrajB(p0 + Z * entry_up - d * 0.05, q).to(p0 + Z * 0.04, v_peak=0.6).to(p0, t=0.25, mark="at_start")
        else:
            b = TrajB(p0 + Z * entry_up - d * 0.10, q).to(p0 + Z * 0.06).to(p0, t=0.35, mark="at_start")
        b.to(p1, v_peak=v_push, mark="push_end").hold(0.25).to(p1 + Z * 0.12 - d * 0.03).to(p1 + Z * 0.32 - d * 0.13).park()
    else:
        b = TrajB(p0 - d * 0.30 + Z * 0.02, q).to(p0, mark="at_start")
        b.to(p1, v_peak=v_push, mark="push_end").hold(0.25).to(p1 - d * 0.15).to(p1 - d * 0.32 + Z * 0.05).park()
    return {"rows": b.rows, "marks": b.marks, "d": d.round(4).tolist(), "p0": p0.round(4).tolist(), "p1": p1.round(4).tolist(),
            "contact_t": round(b.marks["at_start"] + _frac_time(GAP / (GAP + D)) * (b.marks["push_end"] - b.marks["at_start"]), 3),
            "peak_mps": round(b.peak(), 3)}


def _frac_time(sfrac: float) -> float:
    """u in [0, 1] where the min-jerk s(u) reaches ``sfrac``."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        m = (lo + hi) / 2
        if H.minjerk(m) < sfrac:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def plan_strike(P, d, depth: float, v_peak: float, r_t: float = 0.03) -> dict:
    """A jab / shove through the point ``P`` (a gripper, a carried object, an arm link) along the horizontal ``d``:
    flat outstretched fingers leading (palm down, forearm behind the hand), the fingertips move from 12 cm before
    the contact to ``depth`` past it; contact at ~60% of the stroke = near the min-jerk peak speed ``v_peak``."""
    d = horiz(d)
    P = np.asarray(P, float)
    q = pose_jab(d)
    pc = P - d * (H.FINGER_TIP_X + r_t)
    p0, p1 = pc - d * 0.12, pc + d * depth
    b = TrajB(p0 - d * 0.15 + Z * 0.15, q).to(p0, mark="at_start").to(p1, v_peak=v_peak, mark="strike_end").hold(0.15)
    b.to(p1 - d * 0.20 + Z * 0.05).to(p1 - d * 0.35 + Z * 0.20).park()
    tc = b.marks["at_start"] + _frac_time(0.12 / (0.12 + depth)) * (b.marks["strike_end"] - b.marks["at_start"])
    return {"rows": b.rows, "marks": b.marks, "d": d.round(4).tolist(), "p0": p0.round(4).tolist(), "p1": p1.round(4).tolist(),
            "contact_t": round(tc, 3), "peak_mps": round(b.peak(), 3)}


def rim_raise(q, G, cont: Body | None, margin: float = 0.010, above: float = 0.010) -> float:
    """How far the hand at pose (G, q) must rise so that no hand point over the container's wall ring (inner wall - 10 mm
    .. outer wall + 10 mm) is below the rim top + 10 mm (0 if it is clear or there is no cylindrical container)."""
    if cont is None or cont.s["kind"] != "cyl":
        return 0.0
    r_out = cont.s["r"]
    r_in = r_out - 0.003
    P = HAND_PTS @ H.quat_xyzw_to_R(q).T + np.asarray(G, float)
    rr = np.linalg.norm(P[:, :2] - cont.center[:2], axis=1)
    ring = P[(rr > r_in - margin) & (rr < r_out + margin)]
    if not len(ring):
        return 0.0
    return max(0.0, cont.top + above - float(ring[:, 2].min()))


def plan_steal(obj: Body, u, drop_xy, drop_z: float, lift: float, entry_up: float = 0.10, cont: Body | None = None) -> dict:
    """Palm-down grab from above (palm 4 mm above the object's top, higher if the wrist would touch the rim of the
    object's container ``cont``), lift, carry to ``drop_xy``, set the object down (its bottom 3 mm above ``drop_z``),
    let go, withdraw. Returns the grab window for chaos.hand_go."""
    u = horiz(u)
    q = pose_flat(u)
    c = obj.center
    palm_above = 0.004 + 0.016
    G = np.array([c[0], c[1], obj.top + palm_above])
    # Validity fix (validity/hand.md): the wrist / forearm (r 4 cm, ~3 cm below the palm centre) sat in the dish wall at
    # the grab, so the lift carried the dish along and flung it (P2 dev seed 900033: dish 837 mm, on the floor): the
    # grab pose rises until the hand is >= 5 mm above the rim (the object then hangs that much lower under the palm)
    palm_above += rim_raise(q, G, cont)
    G = np.array([c[0], c[1], obj.top + palm_above])
    L1 = G + Z * lift
    C = np.array([drop_xy[0], drop_xy[1], L1[2]])
    Dp = np.array([drop_xy[0], drop_xy[1], drop_z + 0.003 + (obj.top - obj.bottom) + palm_above])
    # a quick snatch (a person's grab, 0.6 m/s peak): the hand appears ``entry_up`` above the object, comes straight
    # down, closes (0.15 s), lifts it straight up by ``lift``, carries it over to the spot, sets it down, lets go,
    # withdraws upward. Validity fix (validity/hand.md): the lift and the carry were one diagonal move, so a ball held
    # rigidly by the (kinematic) hand caught its dish's 2 cm rim on the way out and dragged the dish along (P4a dev seed
    # 900045: dish 101 mm; wave 1 s900020: dish 560 mm, the ball on the floor)
    b = TrajB(G + Z * entry_up, q).to(G, v_peak=0.6).hold(0.15, mark="grab")
    b.to(L1, v_peak=0.6, mark="lifted").to(C, v_peak=0.6, mark="carried").to(Dp, t=0.35, mark="set_down").hold(0.2)
    b.to(Dp + Z * 0.15).to(Dp + Z * 0.32 - u * 0.10).park()
    return {"rows": b.rows, "marks": b.marks, "grab": {"body": obj.name, "t_on": b.marks["grab"], "t_off": b.marks["set_down"]},
            "from": c.round(4).tolist(), "to": [round(float(drop_xy[0]), 4), round(float(drop_xy[1]), 4), round(drop_z, 4)],
            "carry_m": round(float(np.linalg.norm(np.asarray(drop_xy, float) - c[:2])), 4), "peak_mps": round(b.peak(), 3)}


def plan_block(src, dst, f: float, h: float, side: int, dwell: float, rot: float = 0.0) -> dict:
    """Hand + forearm across the transport corridor src -> dst at fraction ``f``: palm down 12 cm past the line, the
    forearm crossing the line at height ``h`` (lab z), for ``dwell`` s, then out the way it came. ``rot`` (deg) turns
    the reach-in direction from square across the line (an oblique reach)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cdir = horiz(dst - src)
    u = horiz(rot_z(side * np.cross(Z, cdir), rot))
    M = src + f * (dst - src)
    palm = np.array([M[0], M[1], h - 0.034]) + u * 0.12
    q = pose_flat(u)
    b = TrajB(palm - u * 0.25 + Z * 0.25, q).to(palm, mark="in_place").hold(dwell, mark="dwell_end")
    b.to(palm - u * 0.25 + Z * 0.15).to(palm - u * 0.35 + Z * 0.35).park()
    return {"rows": b.rows, "marks": b.marks, "line_point": [round(float(M[0]), 4), round(float(M[1]), 4), round(h, 4)],
            "u": u.round(4).tolist(), "peak_mps": round(b.peak(), 3)}


def plan_door_slide(door: Body, open_dir, push: float, v_push: float) -> dict:
    """Slide a sliding door back (closing) by ``push``: fingers down beside its open-side end face, pushing along
    -open_dir (the door's leading edge; a person sliding the draft shield partly shut)."""
    od = horiz(open_dir)
    d = -od
    end = door.center + od * door.s["half"][0]
    z = door.bottom + 0.02 + H.FINGER_TIP_X
    pc = np.array([end[0], end[1], z]) - d * 0.015
    p0 = pc - d * GAP
    p1 = pc + d * push if push > 0 else p0  # a door that is not open is only approached (stays GAP away)
    q = pose_down(d)
    b = TrajB(p0 + Z * 0.28 - d * 0.08, q).to(p0 + Z * 0.06).to(p0, t=0.35, mark="at_start")
    b.to(p1, v_peak=v_push, mark="push_end").hold(0.3).to(p1 + Z * 0.14 - d * 0.03).to(p1 + Z * 0.32 - d * 0.10).park()
    return {"rows": b.rows, "marks": b.marks, "push_m": round(push, 4), "p0": p0.round(4).tolist(), "p1": p1.round(4).tolist(),
            "peak_mps": round(b.peak(), 3)}


def plan_door_lift(door: Body, u, push: float, v_push: float) -> dict:
    """Push a (counterbalanced) lift door down by ``push``: palm flat on its top edge, fingers along ``u``."""
    u = horiz(u)
    q = pose_flat(u)
    c = door.center
    top = door.top
    p0 = np.array([c[0], c[1], top + 0.016 + GAP])
    p1 = p0 - Z * (GAP + push) if push > 0 else p0  # a door that is not open is only approached
    b = TrajB(p0 + Z * 0.22 - u * 0.15, q).to(p0 + Z * 0.06).to(p0, t=0.35, mark="at_start")
    b.to(p1, v_peak=v_push, mark="push_end").hold(0.3).to(p1 + Z * 0.15).to(p1 + Z * 0.35 - u * 0.12).park()
    return {"rows": b.rows, "marks": b.marks, "push_m": round(push, 4), "p0": p0.round(4).tolist(), "p1": p1.round(4).tolist(),
            "peak_mps": round(b.peak(), 3)}


FLAT_M = 0.015  # objects at most this tall (paper bags, cable bundles) may end up under a set-down object


def drop_spots(task: str, obj: Body, others: list, bench: dict, az0: float, dist0: float, surface: float):
    """Free spots in a deterministic candidate order (the seed-drawn azimuth / distance first) on the work surface
    under ``obj``: its footprint on a work-surface box, clear of the other live bodies and of every object standing
    on the surface (flat ones <= 15 mm, a bag or a cable, may lie under it: then it is set down on top of them), no
    further from the robot than the object was + 5 cm. Yields (xy, drop_z, info); ``why`` collects rejections."""
    k_ = obj.s["kind"]
    foot = obj.s["r"] if k_ in ("ball", "cyl") else max(obj.s["half"][0], obj.s["half"][1])
    r = obj.radius_xy()
    c = obj.center[:2]
    o = np.asarray(bench["o"], float)[:2]
    reach = float(np.linalg.norm(c - o)) + 0.05
    sup = [(np.asarray(lo, float), np.asarray(hi, float)) for n, lo, hi, s in (KEEPOUT.get(task) or [])
           if s and abs(hi[2] - surface) < 0.012]
    above = [(n, np.asarray(lo, float), np.asarray(hi, float)) for n, lo, hi, s in (KEEPOUT.get(task) or [])
             if not s and hi[2] > surface + 0.003 and lo[2] < surface + 0.25]
    why = []
    lo_d, hi_d = 0.08, 0.15
    dists = [dist0] + sorted((x for x in np.arange(lo_d, hi_d + 1e-9, 0.01) if abs(x - dist0) > 0.004), key=lambda x: abs(x - dist0))
    for dist in dists:
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9, 10, -10, 11, -11, 12):
            a = az0 + 15.0 * k
            xy = c + dist * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
            if not any(np.all(xy - foot - 0.01 >= lo[:2]) and np.all(xy + foot + 0.01 <= hi[:2]) for lo, hi in sup):
                why.append("off surface")
                continue
            if any(np.linalg.norm(xy - b.center[:2]) < b.radius_xy() + r + 0.015 for b in others):
                why.append("on a prop")
                continue
            under = [(n, lo, hi) for n, lo, hi in above if np.all(xy + foot + 0.008 >= lo[:2]) and np.all(xy - foot - 0.008 <= hi[:2])]
            if any(hi[2] - surface > FLAT_M for n, lo, hi in under):
                why.append("on an object")
                continue
            if float(np.linalg.norm(xy - o)) > reach:
                why.append("out of reach")
                continue
            z = max([surface] + [float(hi[2]) for n, lo, hi in under])
            yield xy, z, {"az_deg": round(a % 360, 1), "dist_m": round(float(dist), 3), "on": [n for n, _, _ in under] or ["surface"]}
    if why:
        yield None, None, sorted(set(why))


# ----------------------------------------------------------------------------------------------------------- scenarios
TIER = {"P4a": "P4a", "P1": "T2", "P2": "T2", "P7": "T2", "P4b": "T3", "P4c": "T3", "P5": "T3", "P6": "T3"}
POLL_EVERY = 3  # executor frames between world reads (30 Hz frames -> 10 Hz)


def _u(rng, lo, hi) -> float:
    return float(rng.uniform(lo, hi))


def _r3(v) -> list:
    return [round(float(x), 4) for x in v]


class HandScenario(Scenario):
    """Base: authoring, world reads, trigger bookkeeping, launch, event collection, measurement, park at score.

    Subclasses define ``draw_more(rng)`` (their seed-drawn offsets), ``watch()`` (bodies to read), ``state_trigger(t,
    w)`` (a reason string when the world-state condition holds, else None), ``time_due(t)`` and ``make_plan(w)``
    (-> plan dict for chaos.hand_go, or {"skip": reason})."""

    WINDOW: dict = {}  # tier -> (lo, hi) s: the time trigger (or the fallback of a state trigger)
    RETRY_S = 0.0  # > 0: a skipped plan (no keep-out-clear motion at that instant) is re-planned every RETRY_EVERY
    RETRY_EVERY = 15  # frames (0.5 s), from the world at that instant, until RETRY_S after the first try

    # ---------------------------------------------------------------- authoring
    def stage_layer(self, stage: str, params: dict, out_dir: str) -> str | None:
        if "__hand" in str(stage):
            return stage
        return write_layer(stage, out_dir, "hand", H.hand_usda(), doc="chaos v2 hand: the chaos hand (/World/Chaos/hand, parked)")

    # ---------------------------------------------------------------- per episode
    def reset(self) -> None:
        super().reset()
        self._k = 0
        self._bench = None
        self._start: dict = {}
        self._at_fire: dict = {}
        self._finished = False
        self._state_t = None
        self._log: list = []
        self._guards: list = []
        self._guard_body = None
        self._aborted = False
        self._retry_t0 = None
        self._retry_why = None
        self._retries = 0

    @property
    def cfg(self) -> dict:
        return TASKS[self.task]

    def window(self) -> tuple:
        return self.WINDOW.get(self.task) or self.WINDOW.get(TIER[self.task]) or (5.0, 10.0)

    def setup(self, bench, task, rng, params: dict) -> dict:
        self.reset()
        self._bench = bench
        lo, hi = self.window()
        dr = {"t_fire": round(_u(rng, lo, hi), 3)}
        dr.update(self.draw_more(rng))
        self.plan = {"scenario": f"v2:{self.name}", "family": "hand", "task": self.task, "draw": dr, "fired": False}
        w = self._poll(bench)
        self._start = {k: v for k, v in (w.get("bodies") or {}).items() if v is not None}
        self.plan["start"] = {k: _r3(v[:3]) for k, v in self._start.items()}
        self.plan["start_tcp"] = w.get("tcp")
        if w.get("body_errors"):
            self.plan["setup_errors"] = w["body_errors"]
        return {"scenario": f"v2:{self.name}", "family": "hand", "task": self.task, "draw": dr, "watch": self.watch()}

    def draw_more(self, rng) -> dict:
        return {}

    def watch(self) -> list:
        return []

    def time_due(self, t: float) -> bool:
        return t >= self.plan["draw"]["t_fire"]

    def state_trigger(self, t: float, w: dict) -> str | None:
        return None

    def has_state(self) -> bool:
        return False

    def make_plan(self, w: dict) -> dict:
        raise NotImplementedError

    # ---------------------------------------------------------------- world reads
    def polled(self) -> list:
        out = list(self.watch())
        return out + [n for n in OBSTACLES.get(self.task, ()) if n not in out]

    def _poll(self, bench, links: bool = False) -> dict:
        return req(bench, "chaos.hand_poll", bodies=self.polled(), links=links)

    def body(self, w: dict, name: str) -> Body | None:
        row = (w.get("bodies") or {}).get(name)
        return Body(name, row) if row is not None else None

    def lifted(self, w: dict, name: str, dz: float) -> bool:
        row, s0 = (w.get("bodies") or {}).get(name), self._start.get(name)
        return row is not None and s0 is not None and row[2] - s0[2] >= dz

    def moved(self, w: dict, name: str) -> float:
        row, s0 = (w.get("bodies") or {}).get(name), self._start.get(name)
        if row is None or s0 is None:
            return 0.0
        return float(np.linalg.norm(np.asarray(row[:3]) - np.asarray(s0[:3])))

    def boxes(self, w: dict, allow=(), live=None, exclude=()) -> list:
        """Keep-out boxes: the static lab boxes + the robot + ``live`` bodies (default: every polled body except
        ``exclude``, i.e. the ones the hand touches on purpose)."""
        if live is None:
            live = [Body(n, r) for n, r in (w.get("bodies") or {}).items() if r is not None and n not in exclude]
        return keepouts(self.task, w.get("bench"), allow=allow, live=[b for b in live if b is not None])

    # ---------------------------------------------------------------- the per-frame hook
    def tick(self, bench, t_sim: float):
        if self.t0 is None:
            self.t0 = float(t_sim)
        t = float(t_sim) - self.t0
        self._k += 1
        if self._finished:
            return None
        if not self.fired:
            if self._retry_t0 is not None:  # the first plan was skipped: re-plan every RETRY_EVERY frames
                if self._k % self.RETRY_EVERY:
                    return None
                return self._launch(bench, t, self._poll(bench, links=True), self._retry_why)
            due = self.time_due(t)
            if not due and not (self.has_state() and self._k % POLL_EVERY == 1):
                return None
            w = self._poll(bench, links=True)
            why = self.state_trigger(t, w) if self.has_state() else None
            if why is None and due:
                why = "time"
            if why is None:
                return None
            return self._launch(bench, t, w, why)
        staged = self._stage2_active(t)
        guarded = self._guard_active(t)
        w = self._poll(bench, links=True)  # every frame while the hand acts: guards, stage 2 and the contact record
        self._contact(t, w)
        if staged:
            info = self._stage2(bench, t, w)
            if info:
                return info
        if guarded and not self._aborted:
            why = self._guard_check(t, w)
            if why:
                self._aborted = True
                u = self._away(w)
                a = req(bench, "chaos.hand_abort", why=why, dir=_r3(u))
                self.plan["abort"] = {"t_rel": round(t, 3), "why": why, "server": a}
                return self._collect(w, t) or {"hand_abort": self.name, "t_rel": round(t, 3), "why": why}
        return self._collect(w, t)

    def _contact(self, t: float, w: dict) -> None:
        """Contact evidence while the hand acts: the closest the hand came to each arm and to each watched body
        (centre distance minus its horizontal radius), with the time (s from the policy start)."""
        h = w.get("hand")
        if not h or h[2] < -10:
            return
        P = HAND_PTS @ H.quat_xyzw_to_R(h[3:7]).T + np.asarray(h[:3])
        c = self.plan.setdefault("contact", {})
        for side, L in (w.get("links") or {}).items():
            segs = arm_segments({"links": {side: L}, "tcp": {side: (w.get("tcp") or {}).get(side)}})
            if segs:
                d = _seg_dist(P, segs)
                k = f"arm_{side}"
                if d < c.get(k, {}).get("m", float("inf")):
                    c[k] = {"m": round(d, 4), "t_rel": round(t, 3)}
        for name, row in (w.get("bodies") or {}).items():
            if row is None:
                continue
            b = Body(name, row)
            d = float(np.min(np.linalg.norm(P - b.center, axis=1))) - b.radius_xy()
            if d < c.get(name, {}).get("m", float("inf")):
                c[name] = {"m": round(d, 4), "t_rel": round(t, 3)}

    def _stage2_active(self, t: float) -> bool:
        return False

    def _stage2(self, bench, t: float, w: dict):
        return None

    # ---------------------------------------------------------------- guards: the hand pulls back when the robot
    # reaches into its way (no kinematic pinning of a gripper against a surface)
    def guards(self, pl: dict) -> list:
        """[(kind, t_from, t_to, radius)] relative to the go time; kind "target" = an arm within radius of the target
        body's centre, "hand" = an arm within radius of the hand itself."""
        return []

    def _away(self, w: dict) -> np.ndarray:
        """Retreat direction: from the arm point closest to the hand toward the hand, never downward, mixed with up."""
        h = w.get("hand")
        segs = arm_segments(w)
        if not h or not segs:
            return Z.copy()
        P = HAND_PTS @ H.quat_xyzw_to_R(h[3:7]).T + np.asarray(h[:3])
        best = (float("inf"), None, None)
        for a, b in segs:
            ab = b - a
            tt = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            Q = a + tt[:, None] * ab
            dd = np.linalg.norm(P - Q, axis=1)
            k = int(np.argmin(dd))
            if dd[k] < best[0]:
                best = (float(dd[k]), P[k], Q[k])
        v = best[1] - best[2]
        n = float(np.linalg.norm(v))
        v = v / n if n > 1e-6 else Z.copy()
        v[2] = max(v[2], 0.0)
        v = v + 0.5 * Z
        return v / float(np.linalg.norm(v))

    def _guard_active(self, t: float) -> bool:
        if self._aborted or not self._guards:
            return False
        t0 = self.plan["fire"]["t_rel"]
        return any(t0 + a <= t <= t0 + b for _, a, b, _ in self._guards)

    def _guard_check(self, t: float, w: dict) -> str | None:
        t0 = self.plan["fire"]["t_rel"]
        segs = arm_segments(w)
        if not segs:
            return None
        for kind, a, b, r in self._guards:
            if not (t0 + a <= t <= t0 + b):
                continue
            if kind == "target":
                tb = self.body(w, self._guard_body)
                if tb is None:
                    continue
                P = tb.center[None, :]
            else:
                h = w.get("hand")
                if not h:
                    continue
                P = HAND_PTS @ H.quat_xyzw_to_R(h[3:7]).T + np.asarray(h[:3])
            dmin = _seg_dist(P, segs)
            if dmin < r:
                return f"robot {dmin * 100:.1f} cm from the {kind} (< {r * 100:.0f} cm)"
        return None

    def _launch(self, bench, t: float, w: dict, why: str) -> dict:
        self.fired = True
        self._at_fire = {k: v for k, v in (w.get("bodies") or {}).items() if v is not None}
        try:
            pl = self.make_plan(w)
        except Exception as e:  # noqa: BLE001 - a planning bug must not crash the episode; recorded, shows as not fired
            pl = {"skip": f"planner error: {e!r}"}
        info = {"t_rel": round(t, 3), "t_sim": round(t + self.t0, 3), "why": why}
        if "skip" in pl and self.RETRY_S > 0:
            if self._retry_t0 is None:
                self._retry_t0, self._retry_why = t, why
            if t < self._retry_t0 + self.RETRY_S:
                self.fired = False
                self._retries += 1
                self.plan["retry"] = {"first_t_rel": round(self._retry_t0, 3), "n": self._retries, "last_t_rel": round(t, 3),
                                      "last_skip": str(pl["skip"])[:400]}
                return None
        if self._retries:
            info["retried"] = {"first_t_rel": round(self._retry_t0, 3), "n": self._retries}
        if "skip" in pl:
            info["skip"] = pl["skip"]
            # the world the planner saw (bodies, TCPs, arm links, bench frame): re-plannable offline (diagnostics only)
            info["world"] = {k: w.get(k) for k in ("bodies", "tcp", "links", "bench", "hand")}
            self.plan["fire"] = info
            self._finished = True
            return {"hand": self.name, **{k: v for k, v in info.items() if k != "world"}}
        self._guards = self.guards(pl)
        go = req(bench, "chaos.hand_go", traj=pl["rows"], grab=pl.get("grab"), tag=self.name)
        info["go"] = go
        info["plan"] = {k: v for k, v in pl.items() if k not in ("rows", "grab")}
        info["plan"]["n_wp"] = len(pl["rows"])
        info["plan"]["t_end"] = round(pl["rows"][-1][0], 3)
        info["checked_keepouts"] = pl.get("checked")
        info["guards"] = [list(g) for g in self._guards]
        self.plan["fire"] = info
        self.plan["fired"] = True
        self.plan["waypoints"] = [[round(x, 4) for x in r] for r in pl["rows"]]
        if pl.get("grab"):
            self.plan["grab"] = pl["grab"]
        return {"hand": self.name, **{k: info[k] for k in ("t_rel", "t_sim", "why")}, "plan": info["plan"]}

    def _collect(self, w: dict, t: float):
        evs = w.get("events") or []
        for e in evs:
            if len(self._log) < 80:
                self._log.append(e)
        self.plan["hand_events"] = self._log
        if w.get("error"):
            self.plan["hand_error"] = w["error"]
        if any(e.get("event") in ("done", "error") for e in evs) or (not w.get("busy") and t - self.plan["fire"]["t_rel"] > 1.0):
            return self._finish(w, t)
        return None

    def _finish(self, w: dict, t: float):
        self._finished = True
        mv = {}
        for k, row in (w.get("bodies") or {}).items():
            a = self._at_fire.get(k)
            if row is not None and a is not None:
                mv[k] = round(1000 * float(np.linalg.norm(np.asarray(row[:3]) - np.asarray(a[:3]))), 1)
        self.plan["moved_mm_during"] = mv
        self.plan["end"] = {k: _r3(v[:3]) for k, v in (w.get("bodies") or {}).items() if v is not None}
        self.plan["done_t_rel"] = round(t, 3)
        st = [STATION_OF[k] for k in self.station_bodies() if k in STATION_OF and mv.get(k, 0.0) > 3.0]
        self.moved_stations = sorted(set(st))
        return {"hand_done": self.name, "t_rel": round(t, 3), "moved_mm": mv}

    def station_bodies(self) -> list:
        return []

    def before_score(self, task) -> None:
        if getattr(task, "bench", None) is None or self._bench is None:
            return
        try:
            w = self._poll(self._bench)
            if self.fired and not self._finished:
                self._collect(w, (w.get("t") or 0.0) - (self.t0 or 0.0))
                if not self._finished:
                    self.plan["at_score"] = "hand still acting: parked"
                    self._finish(w, (w.get("t") or 0.0) - (self.t0 or 0.0))
            req(self._bench, "chaos.hand_park")
        except Exception as e:  # noqa: BLE001
            self.plan["park_error"] = repr(e)


def _dirs(f, az0: float, steps=(0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)):
    """Candidate horizontal directions: the seed-drawn azimuth (deg, from the robot's forward f) first, then fanned out."""
    for k in steps:
        yield k, horiz(rot_z(np.asarray(f, float), az0 + k))


ARM_CLEAR = 0.06  # the hand's entry / exit poses (next to a teleport) stay this far from the arms


def clear_hits(pl: dict, boxes, w: dict | None = None) -> dict:
    hits = violations(pl["rows"], boxes)
    if w is not None:
        ac = arm_clearance(pl["rows"], w)
        if ac < ARM_CLEAR:
            hits["arm (teleport pose)"] = round(ARM_CLEAR - ac, 4)
    return hits


def _first_clear(cands, boxes, w: dict | None = None) -> tuple[dict | None, list]:
    tried = []
    for tag, pl in cands:
        hits = clear_hits(pl, boxes, w)
        if not hits:
            pl["checked"] = {"candidate": tag, "boxes": len(boxes), "rejected": tried}
            return pl, tried
        tried.append({"candidate": tag, "hits": dict(list(hits.items())[:4])})
    return None, tried


class PushTarget(HandScenario):
    """Push the target (ball in its dish / boat / carton) 3-8 cm before the robot has it."""

    WINDOW = {"P4a": (0.0, 0.4), "T2": (2.0, 5.0), "T3": (2.0, 5.0)}

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"D": round(_u(rng, *p["dist_m"]), 4), "v_push": round(_u(rng, *p["v_peak"]), 3),
                "az_deg": round(_u(rng, -70.0, 70.0), 1), "side": int(rng.choice([-1, 1]))}

    def watch(self) -> list:
        c = self.cfg
        return [x for x in (c["target"], c.get("container")) if x]

    def station_bodies(self) -> list:
        return [x for x in (self.cfg["target"], self.cfg.get("container")) if x]

    def guards(self, pl: dict) -> list:  # pull back if the robot is within 8 cm of the target before the contact
        self._guard_body = self.cfg["target"]
        return [("target", 0.0, float(pl["contact_t"]), 0.08)]

    def has_state(self) -> bool:
        return True

    def state_trigger(self, t, w):  # time-triggered; the state only holds it back while the robot has the target
        if t < self.plan["draw"]["t_fire"]:
            return None
        tgt = self.cfg["target"]
        held = self.lifted(w, tgt, 0.015) or _tcp_near(w, self.body(w, tgt), 0.06)
        if held and t < self.plan["draw"]["t_fire"] + 6.0:
            return None
        return "time" if not held else "time (target held: skip)"

    def make_plan(self, w) -> dict:
        c, dr = self.cfg, self.plan["draw"]
        obj = self.body(w, c["target"])
        if obj is None:
            return {"skip": f"no target body {c['target']}"}
        if self.lifted(w, c["target"], 0.015) or _tcp_near(w, obj, 0.06):
            return {"skip": "target held by the robot"}
        kind = c.get("target_pose", "down")
        f = w["bench"]["f"]
        boxes = self.boxes(w, exclude=(c["target"], c.get("container")))
        cont = self.body(w, c["container"]) if c.get("container") else None

        def cands():
            for up in ((0.14, 0.30) if kind == "down" else (0.30,)):  # appear as close as is clear (arm included)
                for k, d in _dirs(f, dr["az_deg"]):
                    if not stays_supported(self.task, obj, d, dr["D"]):
                        continue  # the push would shove the object off its work surface (task impossible)
                    pl = plan_push(obj, d, dr["D"], dr["v_push"], kind, dr["side"], entry_up=up)
                    if cont is not None and not rim_clear(pl, cont):
                        continue  # the fingers would come down on the dish's rim (and press it into the bench)
                    yield (up, k), pl

        pl, tried = _first_clear(cands(), boxes, w)
        return pl or {"skip": f"no clear push direction: {tried[:3]}"}


SUPPORT_KEEP = 0.010  # the pushed object's centre stays this far inside the surface it stands on (validity, 2026-11-15)


def stays_supported(task: str, obj: Body, d, D: float, keep: float = SUPPORT_KEEP) -> bool:
    """Validity (vla-bench review before the chaos v2 freeze): a push must not shove its object off the work surface it
    stands on (compound worker, dev seed 900028: hand_push_target P4b pushed the boat, staged 38 mm from
    bench_mobile_3's front edge, onto the floor -> the task impossible for every policy). The support = the static
    work-surface keep-out box (flag 1) whose top is within 2 cm below the object's bottom and whose footprint holds the
    object's centre; the centre after the push (centre + D d) must stay ``keep`` inside that footprint. No support box
    found (the object stands on a live prop: dish, analyzer) -> no constraint. Only the direction choice changes; the
    push distance, speed and timing are the seed's draw."""
    c = obj.center
    end = c + horiz(d) * D
    for n, lo, hi, sup in KEEPOUT.get(task) or []:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if not sup or not (obj.bottom - 0.02 <= hi[2] <= obj.bottom + 0.005):
            continue
        if not (lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1]):
            continue
        return bool(lo[0] + keep <= end[0] <= hi[0] - keep and lo[1] + keep <= end[1] <= hi[1] - keep)
    return True


def rim_clear(pl: dict, cont: Body, margin: float = 0.004) -> bool:
    """The hand at the bottom of its descent (the push's start pose) has no point on the container's wall ring:
    every hand point below the rim top + 5 mm is inside the inner wall or outside the outer wall (with ``margin``)."""
    if cont.s["kind"] != "cyl":
        return True
    r_out = cont.s["r"]
    r_in = r_out - 0.003
    row = min(pl["rows"], key=lambda r: abs(r[0] - pl["marks"]["at_start"]))
    P = HAND_PTS @ H.quat_xyzw_to_R(row[4:8]).T + np.asarray(row[1:4])
    low = P[P[:, 2] < cont.top + 0.005]
    if not len(low):
        return True
    rr = np.linalg.norm(low[:, :2] - cont.center[:2], axis=1)
    return bool(np.all((rr < r_in - margin) | (rr > r_out + margin)))


def _tcp_near(w: dict, obj: Body | None, r: float) -> bool:
    if obj is None:
        return False
    c = obj.center
    for side in ("left", "right"):
        p = (w.get("tcp") or {}).get(side)
        if isinstance(p, list) and float(np.linalg.norm(np.asarray(p) - c)) < r + obj.radius_xy():
            return True
    return False


def _active_tcp(self: HandScenario, w: dict) -> tuple[str, np.ndarray]:
    """The arm whose TCP moved most from its start (ties: right)."""
    t0, t1 = self.plan.get("start_tcp") or {}, w.get("tcp") or {}
    best, side = -1.0, "right"
    for s in ("right", "left"):
        if isinstance(t1.get(s), list) and isinstance(t0.get(s), list):
            m = float(np.linalg.norm(np.asarray(t1[s]) - np.asarray(t0[s])))
            if m > best + 1e-6:
                best, side = m, s
    return side, np.asarray(t1.get(side) or [0, 0, 0], float)


class KnockCarried(HandScenario):
    """Swat at the carried object / its gripper during transport, at 0.3-0.6 m/s: a person waits beside the robot's
    path near the destination and strikes when the object comes by (two stages: ready pose, then the strike)."""

    WINDOW = {"P4a": (8.0, 11.0), "T2": (25.0, 45.0), "T3": (25.0, 45.0)}  # fallback times
    MOVED_M = {"P5": 0.45, "P6": 0.08}  # P5: the boat is out of the furnace, over the bench; P6: the probe is off its clip
    HOLD_MAX = 4.0  # s the hand waits in its ready pose before it strikes anyway

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"v_peak": round(_u(rng, *p["v_peak"]), 3), "depth": round(_u(rng, *p["depth_m"]), 4),
                "lat": int(rng.choice([-1, 1])), "az_jit": round(_u(rng, -30.0, 30.0), 1), "before_m": round(_u(rng, 0.08, 0.14), 3)}

    def reset(self) -> None:
        super().reset()
        self._ready = None

    def watch(self) -> list:
        out = [x for x in (self.cfg.get("carried"),) if x]
        dst = (self.cfg.get("corridor") or (None, None))[1]
        if dst and dst not in ("mouth", "rocker", "bench_spot") and dst not in out:
            out.append(dst)
        return out

    def has_state(self) -> bool:
        return bool(self.cfg.get("carried"))

    def _carried_moving(self, w) -> bool:
        c = self.cfg.get("carried")
        m = self.MOVED_M.get(self.task)
        if not c:
            return False
        return self.moved(w, c) >= m if m else self.lifted(w, c, 0.02)

    def state_trigger(self, t, w):
        if self._carried_moving(w):
            m = self.MOVED_M.get(self.task)
            return f"state: carried object {100 * m:.0f} cm from where it rested" if m else "state: carried object lifted 2 cm"
        return None

    def _target(self, w) -> tuple[np.ndarray, np.ndarray, str]:
        """(position, velocity, what) of the thing to hit: the carried object while it is carried, else the TCP of
        the arm that has moved most."""
        cname = self.cfg.get("carried")
        obj = self.body(w, cname) if cname else None
        if obj is not None and self._carried_moving(w):
            return obj.center, obj.v, cname
        side, P = _active_tcp(self, w)
        return P, np.zeros(3), f"tcp_{side}"

    def make_plan(self, w) -> dict:
        """Stage 1: the ready pose beside the transport line, 8-14 cm before the destination (TCP fallback: beside the
        TCP), fingertips 10 cm off the line; checked together with the strike it will make from there. If no strike
        direction is keep-out clear there, the strike point moves along the line (half way, 35 %, 65 % of the way)."""
        dr = self.plan["draw"]
        P, v, what = self._target(w)
        dst = _point(w, self, self.cfg["corridor"][1]) if self.cfg.get("corridor") else None
        cdir = horiz((dst - P) if dst is not None and np.linalg.norm((dst - P)[:2]) > 0.03 else np.asarray(w["bench"]["l"], float))
        if what.startswith("tcp") or dst is None:
            points = [("at the target", P.copy())]
        else:
            z = max(float(P[2]) + 0.03, float(dst[2]) + 0.08)
            points = [(f"{100 * dr['before_m']:.0f} cm before the destination", dst - cdir * dr["before_m"])]
            points += [(f"{int(100 * fr)} % of the way", P + (dst - P) * fr) for fr in (0.5, 0.35, 0.65, 0.2, 0.0)]
            points = [(n, np.array([x[0], x[1], z])) for n, x in points]
        base = dr["lat"] * np.cross(Z, cdir)
        boxes = self.boxes(w, exclude=(self.cfg.get("carried"),))
        tried = []
        # across the object's path from the drawn side, then from the other side; never chasing it (d . cdir <= 0.5)
        fan = [(k, d) for k, d in _dirs(base, dr["az_jit"], steps=(0, 30, -30, 180, 150, -150, 60, -60, 120, -120))
               if float(d @ cdir) <= 0.5 + 1e-9]
        hold = 0.3 if what.startswith("tcp") else self.HOLD_MAX
        for where, S in points:
            for k, d in fan:
                q = pose_jab(d)
                R_ = S - d * (H.FINGER_TIP_X + 0.03 + 0.10)
                b = TrajB(R_ - d * 0.15 + Z * 0.12, q).to(R_, mark="ready").hold(hold, mark="hold_end")
                b.to(R_ - d * 0.10 + Z * 0.15).park()
                strike = self._strike_rows(R_, d, S, np.zeros(3), dr)
                check = {"rows": b.rows[:3] + [[b.rows[2][0] + r[0], *r[1:]] for r in strike[1:]]}
                hits = clear_hits(check, boxes, w)
                if not hits:
                    return {"rows": b.rows, "marks": b.marks, "d": d.round(4).tolist(), "strike_point": _r3(S), "where": where,
                            "ready": _r3(R_), "cdir": _r3(cdir), "target": what, "peak_mps": round(b.peak(), 3),
                            "checked": {"candidate": k, "rejected": tried[:6]}}
                tried.append({"where": where, "candidate": k, "hits": dict(list(hits.items())[:2])})
        return {"skip": f"no clear ready pose / strike: {tried[:8]}"}

    def _strike_rows(self, R_, d, P, v, dr) -> list:
        """Stage 2 rows (relative to now): from the ready pose R_ (at rest) to ``depth`` past first contact with an
        object at P (+ v * 0.2 s when v is given), hold, withdraw back along -d and up, park."""
        d = np.asarray(d, float)
        Pl = np.asarray(P, float) + np.array([v[0], v[1], 0.0]) * 0.2
        end = Pl - d * (H.FINGER_TIP_X + 0.03) + d * dr["depth"]
        q = pose_jab(d)
        b = TrajB(R_, q, t0=0.0)
        b.rows = [[0.0, *map(float, R_), *q, 0.0]]
        b.to(end, v_peak=dr["v_peak"], mark="strike_end").hold(0.15).to(end - d * 0.20 + Z * 0.05).to(end - d * 0.30 + Z * 0.20).park()
        self._strike_marks = b.marks
        return b.rows

    LATENCY_S = 1 / 30  # a frame between the poll and the hand starting to move

    def _static_contact(self, R_, d, aim, r_obj: float) -> float:
        """Time from the strike's start (at rest in the ready pose R_) until the fingertips reach the near face of
        an object resting at ``aim`` (the strike is one straight min-jerk move, orientation fixed)."""
        dr = self.plan["draw"]
        d = np.asarray(d, float)
        end = np.asarray(aim, float) - d * (H.FINGER_TIP_X + 0.03) + d * dr["depth"]
        T = dur(R_, end, dr["v_peak"])
        tip0 = float((np.asarray(R_, float) + d * H.FINGER_TIP_X) @ d)
        span = float((end - np.asarray(R_, float)) @ d)
        if span <= 1e-6:
            return 0.0
        sf = (float(np.asarray(aim, float) @ d) - r_obj - tip0) / span
        if sf <= 0:
            return 0.0
        if sf >= 1:
            return float("inf")
        return T * _frac_time(sf)

    def _intercept(self, R_, d, P, vh, r_obj: float, horizon: float = 1.5):
        """(t, point): the first time t at which a strike aimed at the object's position at t (P + v (t + latency))
        makes contact exactly then, or (None, None) if the hand cannot meet it within ``horizon`` s."""
        prev = None
        for t in np.arange(0.0, horizon + 1e-9, 1 / 120):
            aim = P + vh * (t + self.LATENCY_S)
            f = self._static_contact(R_, d, aim, r_obj) - t
            if f <= 0:
                if prev is None:
                    return float(t), aim
                t0, f0 = prev
                tt = t0 + (t - t0) * f0 / (f0 - f)
                return float(tt), P + vh * (tt + self.LATENCY_S)
            prev = (float(t), f)
        return None, None

    def guards(self, pl: dict) -> list:  # waiting beside the line: pull back if the robot comes within 3 cm
        m = pl["marks"]
        return [("hand", 0.0, float(m["hold_end"]), 0.03)]

    def _stage2_active(self, t: float) -> bool:
        f = self.plan.get("fire") or {}
        pl = f.get("plan") or {}
        if self._ready is not None or self._aborted or "marks" not in pl:
            return False
        t0 = f["t_rel"]
        return t0 + pl["marks"]["ready"] <= t <= t0 + pl["marks"]["hold_end"] + 0.05

    def _stage2(self, bench, t: float, w: dict):
        """Strike when the object's predicted position at the moment of contact (its velocity x the hand's time to
        contact + one frame) reaches the strike point; aim at that predicted position (the strike point instead if
        that path is not keep-out clear). Fallbacks: the hold ends, or the target is a gripper (strike at once)."""
        pl = self.plan["fire"]["plan"]
        t0 = self.plan["fire"]["t_rel"]
        P, v, what = self._target(w)
        S = np.asarray(pl["strike_point"], float)
        d = np.asarray(pl["d"], float)
        R_ = np.asarray(pl["ready"], float)
        cdir = np.asarray(pl["cdir"], float)
        dr = self.plan["draw"]
        cname = self.cfg.get("carried")
        r_obj = self.body(w, cname).radius_xy() if (cname and not what.startswith("tcp") and self.body(w, cname)) else 0.02
        vh = np.array([v[0], v[1], 0.0])
        t_c, Pp = self._intercept(R_, d, P, vh, r_obj)
        late = t >= t0 + pl["marks"]["hold_end"] - 0.3
        ahead, at_point = None, False
        if Pp is not None:
            rel = Pp - S
            ahead = float(rel @ cdir)
            off = float(np.linalg.norm(rel[:2] - ahead * cdir[:2]))  # how far off the transport line
            at_point = -0.03 <= ahead <= 0.20 and off <= 0.15
        if not (at_point or late or what.startswith("tcp")):
            return None
        if Pp is None:
            Pp, t_c = P.copy(), self._static_contact(R_, d, P, r_obj)
        aim, aimed = Pp, "predicted"
        rows = self._strike_rows(R_, d, aim, np.zeros(3), dr)
        if clear_hits({"rows": rows[:3]}, self.boxes(w, exclude=(self.cfg.get("carried"),)), None):
            aim, aimed = S, "strike point (predicted path not keep-out clear)"
            rows = self._strike_rows(R_, d, aim, np.zeros(3), dr)
        go = req(bench, "chaos.hand_go", traj=rows, tag=self.name + ":strike")
        self._ready = t
        self._guards = []  # the strike makes contact on purpose
        why = "object reaches the strike point at contact" if at_point else ("tcp" if what.startswith("tcp") else "hold ended")
        self.plan["strike"] = {"t_rel": round(t, 3), "why": why, "target": what, "at": _r3(P), "v": _r3(v), "aim": _r3(aim),
                               "aimed": aimed, "t_contact_pred": round(t_c, 3), "ahead_m": None if ahead is None else round(ahead, 4),
                               "marks": self._strike_marks, "go": go}
        return {"hand_strike": self.name, **{k: self.plan["strike"][k] for k in ("t_rel", "why", "target", "t_contact_pred")}}


class Steal(HandScenario):
    """Grab the resting target, carry it 8-15 cm and set it down on the same surface, reachable."""

    # P2/P7 (T2): at the policy start, like P4a. Validity fix (validity/hand.md): was U(2, 5) s, by when the robot's
    # arms are over the dish (draft door + wrist camera over the dish) for the scripted teacher, so no entry pose was
    # >= 6 cm from the arms and the steal never fired (dev seeds 900020, 900033); it would fire only for a policy that
    # had not moved yet, i.e. not identically for every policy.
    WINDOW = {"P4a": (0.0, 0.3), "T2": (0.0, 0.3), "T3": (2.0, 5.0)}

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"dist": round(_u(rng, *p["carry_m"]), 4), "drop_az": round(_u(rng, 0.0, 360.0), 1),
                "u_az": round(_u(rng, -60.0, 60.0), 1), "lift": round(_u(rng, 0.04, 0.06), 4)}

    def watch(self) -> list:
        c = self.cfg
        out = [c["steal"]] + [x for x in (c.get("container"), BOAT if c["steal"] != BOAT and self.task == "P4a" else None,
                                         BALANCE if self.task in ("P2", "P7") else None) if x]
        return out

    def station_bodies(self) -> list:
        return [self.cfg["steal"]]

    def guards(self, pl: dict) -> list:  # never race the robot to the object; let go if the robot runs into the hand
        self._guard_body = self.cfg["steal"]
        m = pl["marks"]
        return [("target", 0.0, float(m["grab"]), 0.12), ("hand", float(m["grab"]), float(m["set_down"]), 0.04)]

    def has_state(self) -> bool:
        return True

    def state_trigger(self, t, w):  # at t_fire, but only while the target rests untouched (never out of a gripper)
        dr = self.plan["draw"]
        if t < dr["t_fire"]:
            return None
        obj = self.body(w, self.cfg["steal"])
        resting = obj is not None and not self.lifted(w, obj.name, 0.01) and float(np.linalg.norm(obj.v)) < 0.02 \
            and not _tcp_near(w, obj, 0.08)
        if resting:
            return "time (target resting)"
        if t >= dr["t_fire"] + 8.0:
            return "time (target not resting: skip)"
        return None

    def make_plan(self, w) -> dict:
        c, dr = self.cfg, self.plan["draw"]
        obj = self.body(w, c["steal"])
        if obj is None:
            return {"skip": "no target"}
        if self.lifted(w, obj.name, 0.01) or _tcp_near(w, obj, 0.08) or float(np.linalg.norm(obj.v)) >= 0.02:
            return {"skip": "target not resting (in or near the gripper)"}
        others = [self.body(w, n) for n in self.watch() if n != obj.name]
        others = [b for b in others if b is not None]
        cont = c.get("container")
        cont_b = self.body(w, cont) if cont else None
        surface = c["surface"]
        f = np.asarray(w["bench"]["f"], float)
        boxes = self.boxes(w, exclude=(obj.name, cont))
        n_spots, tried = 0, []
        for xy, drop_z, info in drop_spots(self.task, obj, others, w["bench"], dr["drop_az"], dr["dist"], surface):
            if xy is None:
                return {"skip": f"no free drop spot with a clear path: spots {n_spots}, rejected {info}, paths {tried[:2]}"}
            n_spots += 1
            if n_spots > 40:
                break
            cands = []
            for up in (0.10, 0.16, 0.22):  # appear as close above it as is clear of everything (the arm included)
                for k in (0, 40, -40, 80, -80, 120, -120, 180):
                    u = horiz(rot_z(f, dr["u_az"] + k))  # fingers forward-ish: the person reaches in from the robot's side
                    cands.append(((up, k), plan_steal(obj, u, xy, drop_z, dr["lift"], up, cont_b)))
            pl, tr = _first_clear(cands, boxes, w)
            if pl is not None:
                pl["drop"] = {**info, "spot_rank": n_spots}
                return pl
            tried.append({"spot": info, "paths": tr[:2]})
        return {"skip": f"no clear steal path: {tried[:2]}"}


def _point(w: dict, sc: HandScenario, ref) -> np.ndarray | None:
    """A corridor end: a watched body's centre, or a fixed lab spot (the furnace mouth / rocker / bench spot)."""
    if ref == "mouth":
        f = np.asarray(w["bench"]["f"], float)
        return np.asarray(HEARTH, float) - f * 0.25 + Z * 0.03
    if ref == "rocker":
        f = np.asarray(w["bench"]["f"], float)
        return np.asarray(ROCKER, float) - f * 0.15
    if ref == "bench_spot":
        return np.asarray(BENCH_SPOT, float) + Z * 0.02
    b = sc.body(w, ref)
    if b is None:
        return None
    s0 = sc._start.get(ref)  # the source end: where it rested (the robot may be carrying it now)
    return b.center if s0 is None else Body(ref, s0).center


class BlockPath(HandScenario):
    """Hand + forearm parked across the transport corridor for 2-4 s, then withdrawn."""

    WINDOW = {"P4a": (6.0, 9.0), "T2": (18.0, 35.0), "T3": (18.0, 35.0)}

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"f": round(_u(rng, 0.35, 0.65), 3), "h": round(_u(rng, *p["height_m"]), 4), "side": int(rng.choice([-1, 1])),
                "dwell": round(_u(rng, *p["dwell_s"]), 3), "delay": round(_u(rng, 0.0, 0.5), 3)}

    def watch(self) -> list:
        src, dst = self.cfg["corridor"]
        out = [x for x in (src, dst) if x not in ("mouth", "rocker", "bench_spot")]
        car = self.cfg.get("carried")
        if car and car not in out:
            out.append(car)
        if self.task in ("P2", "P7") and BALANCE not in out:
            out.append(BALANCE)
        return out

    def has_state(self) -> bool:
        return self.task != "P1"

    def state_trigger(self, t, w):
        car = self.cfg.get("carried") or self.cfg["corridor"][0]
        moving = self.lifted(w, car, 0.02) if self.task != "P5" else self.moved(w, car) > 0.03
        if moving and self._state_t is None:
            self._state_t = t
        if self._state_t is not None and t >= self._state_t + self.plan["draw"]["delay"]:
            return "state: object on its way (lifted 2 cm / moved 3 cm)"
        return None

    def make_plan(self, w) -> dict:
        dr = self.plan["draw"]
        src, dst = (_point(w, self, r) for r in self.cfg["corridor"])
        if src is None or dst is None:
            return {"skip": "no corridor ends"}
        car = self.cfg.get("carried")
        boxes = self.boxes(w, exclude=(car,))
        top = max(src[2], dst[2])
        segs = arm_segments(w)
        near = [b.center for b in (self.body(w, car),) if b is not None] + [x for x in (w.get("tcp") or {}).values() if isinstance(x, list)]
        cands, too_close = [], []
        # square across the line first; then oblique reaches (30 / 60 deg). Validity fix (validity/hand.md): on P4a the
        # arm holding the ball spans the dish -> boat line, so a square reach either comes out of the furnace or onto
        # the robot (dev seed 900044: never fired); an oblique reach along the bench is clear
        # last resort (after all of those): the corridor's ends (10 / 90 %), up to 12 cm higher (P4a s900044 rerun: the
        # only clear reach >= 10 cm ahead of the arm was 60 deg oblique at 90 % of the way)
        grid = [(rot, f, (0.0, 0.04, 0.08)) for rot in (0.0, 30.0, -30.0, 60.0, -60.0) for f in (dr["f"], 0.5, 0.3, 0.7, 0.2, 0.8)]
        grid += [(rot, f, (0.0, 0.04, 0.08, 0.12)) for rot in (0.0, 30.0, -30.0, 60.0, -60.0) for f in (0.9, 0.1)]
        for rot, f, dhs in grid:
            for side in (dr["side"], -dr["side"]):
                for dh in dhs:
                    pl = plan_block(src, dst, f, top + dr["h"] + dh, side, dr["dwell"], rot)
                    key = (f, side, dh) if not rot else (f, side, dh, rot)
                    c = path_clearance(pl["rows"], segs, near)
                    if c < self.ROBOT_CLEAR_M:  # ahead of the robot, never onto it: a person puts the arm in the way
                        too_close.append({"candidate": key, "robot_clearance_m": round(c, 3)})
                        continue
                    pl["robot_clearance_m"] = round(c, 3)
                    cands.append((key, pl))
        pl, tried = _first_clear(cands, boxes, w)
        return pl or {"skip": f"no clear blocking pose: {tried[:3]}; too close to the robot: {too_close[:3]}"}

    ROBOT_CLEAR_M = 0.10

    def guards(self, pl: dict) -> list:
        """Pull back if the robot comes within 5 cm while the hand moves in; yield (pull back) if it is about to
        touch the hand (2 cm) during the dwell."""
        m = pl["marks"]
        return [("hand", 0.0, float(m["in_place"]), 0.05), ("hand", float(m["in_place"]), float(m["dwell_end"]), 0.02)]


class NudgeStation(HandScenario):
    """Shove the destination container / station body 1-3 cm while the robot is on its way to it."""

    WINDOW = {"P4a": (5.0, 8.0), "T2": (15.0, 30.0), "T3": (15.0, 30.0)}

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"D": round(_u(rng, *p["dist_m"]), 4), "v_push": round(_u(rng, *p["v_peak"]), 3), "az_deg": round(_u(rng, -90.0, 90.0), 1)}

    def watch(self) -> list:
        st = self.cfg["station"][0]
        out = [st]
        for x in (self.cfg.get("carried"), self.cfg.get("target"), self.cfg.get("container")):
            if x and x not in out:
                out.append(x)
        return out

    def station_bodies(self) -> list:
        return [self.cfg["station"][0]]

    def guards(self, pl: dict) -> list:
        return [("hand", 0.0, float(pl["marks"]["push_end"]), 0.05)]

    def has_state(self) -> bool:
        return bool(self.cfg.get("carried") or self.task == "P1")

    def state_trigger(self, t, w):
        car = self.cfg.get("carried")
        if car and self.lifted(w, car, 0.02):
            return "state: object lifted 2 cm (on its way to the station)"
        return None

    def make_plan(self, w) -> dict:
        dr = self.plan["draw"]
        st = self.body(w, self.cfg["station"][0])
        if st is None:
            return {"skip": "no station body"}
        others = [self.body(w, n) for n in self.watch()[1:]]
        others = [b for b in others if b is not None and b.name not in ("densetone", PROBE) and not
                  (b.name == "sample_dish" and self.task == "P6")]
        boxes = self.boxes(w, allow=(self.cfg["station"][1],), live=others)
        f = w["bench"]["f"]
        segs = arm_segments(w)
        car = self.body(w, self.cfg["carried"]) if self.cfg.get("carried") else None
        near = ([car.center] if car is not None else []) + [x for x in (w.get("tcp") or {}).values() if isinstance(x, list)]
        too_close = []

        def cands():
            for k, d in _dirs(f, dr["az_deg"]):
                pl = plan_push(st, d, dr["D"], dr["v_push"], "down")
                c = path_clearance(pl["rows"], segs, near)
                if c < self.ROBOT_CLEAR_M:  # not where the robot is now (it is on its way here)
                    too_close.append({"candidate": k, "robot_clearance_m": round(c, 3)})
                    continue
                pl["robot_clearance_m"] = round(c, 3)
                yield k, pl

        pl, tried = _first_clear(cands(), boxes, w)
        return pl or {"skip": f"no clear nudge direction: {tried[:3]}; too close to the robot: {too_close[:3]}"}

    ROBOT_CLEAR_M = 0.08


class DoorPush(HandScenario):
    """Push the door the robot opened partly closed again (balance draft shield slide; furnace lift door down)."""

    WINDOW = {"T2": (14.0, 22.0), "T3": (25.0, 45.0)}  # fallbacks

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"frac": round(_u(rng, *p["close_frac"]), 3), "v_push": round(_u(rng, *p["v_peak"]), 3),
                "delay": round(_u(rng, 0.8, 2.0), 3), "u_jit": round(_u(rng, -20.0, 20.0), 1)}

    def watch(self) -> list:
        out = [self.cfg["door"]["body"]]
        if self.task in ("P2", "P7"):
            out += ["sample_dish", BALANCE]
        return out

    def has_state(self) -> bool:
        return True

    def guards(self, pl: dict) -> list:
        return [("hand", 0.0, float(pl["marks"]["push_end"]), 0.05)]

    def opening(self, w) -> float:
        dn = self.cfg["door"]
        row, s0 = (w.get("bodies") or {}).get(dn["body"]), self._start.get(dn["body"])
        if row is None or s0 is None:
            return 0.0
        dv = np.asarray(row[:3]) - np.asarray(s0[:3])
        return float(dv[2]) if dn["kind"] == "lift" else float(np.linalg.norm(dv[:2]))

    def state_trigger(self, t, w):
        if self._state_t is None and self.opening(w) >= 0.6 * self.cfg["door"]["open_m"]:
            self._state_t = t
        if self._state_t is not None and t >= self._state_t + self.plan["draw"]["delay"]:
            return "state: door opened >= 60%"
        return None

    def make_plan(self, w) -> dict:
        dn, dr = self.cfg["door"], self.plan["draw"]
        door = self.body(w, dn["body"])
        if door is None:
            return {"skip": "no door body"}
        op = self.opening(w)
        push = dr["frac"] * op if op >= 0.02 else 0.0
        self.plan["door_opening_at_fire_m"] = round(op, 4)
        if dn["kind"] == "slide":
            s0 = Body(dn["body"], self._start[dn["body"]])
            od = door.center - s0.center
            od = horiz(od) if np.linalg.norm(od[:2]) > 0.01 else horiz(-door.R[:, 0])
            live = [b for b in (self.body(w, "sample_dish"),) if b is not None]
            pl = plan_door_slide(door, od, push, dr["v_push"])
            hits = clear_hits(pl, self.boxes(w, live=live), w)
            if hits:
                return {"skip": f"door push path blocked: {hits}"}
        else:
            f = np.asarray(w["bench"]["f"], float)
            u = horiz(rot_z(f, dr["u_jit"]))
            pl = plan_door_lift(door, u, push, dr["v_push"])
            hits = clear_hits(pl, self.boxes(w, allow=("furnace_carbolite/door",), exclude=(dn["body"],)), w)
            if hits:
                return {"skip": f"door push path blocked: {hits}"}
        pl["checked"] = {"door_opening_m": round(op, 4)}
        return pl


class BumpArm(HandScenario):
    """A person bumps into the robot's forearm sideways mid-motion (a contact push only; nothing added to the robot)."""

    WINDOW = {"P4a": (3.0, 6.0), "T2": (8.0, 30.0), "T3": (8.0, 30.0)}
    # Validity fix (validity/hand.md): P1 dev seed 900041 drew 12.7 s, when the forearm is down at the carton between
    # the centre table and the carton: no sideways strike was keep-out clear and the bump never fired. A person
    # waits until the forearm is reachable: re-planned every 0.5 s for up to 8 s.
    RETRY_S = 8.0

    def draw_more(self, rng) -> dict:
        p = self.params
        return {"v_peak": round(_u(rng, *p["v_peak"]), 3), "depth": round(_u(rng, *p["depth_m"]), 4),
                "frac": round(_u(rng, 0.3, 0.7), 3), "az_jit": round(_u(rng, -20.0, 20.0), 1)}

    def make_plan(self, w) -> dict:
        dr = self.plan["draw"]
        side, _ = _active_tcp(self, w)
        links = ((w.get("links") or {}).get(side) or {})
        if "link4" not in links or "link5" not in links:
            return {"skip": f"no arm links: {links}"}
        L4, L5 = np.asarray(links["link4"], float), np.asarray(links["link5"], float)
        o, l = np.asarray(w["bench"]["o"], float), np.asarray(w["bench"]["l"], float)
        boxes = self.boxes(w, exclude=(self.cfg.get("carried"),))
        tried = []
        for fr in (dr["frac"], 0.5, 0.2, 0.8, 0.0, 1.0):
            P = L4 + fr * (L5 - L4)
            out_sign = 1.0 if float((P - o) @ l) >= 0 else -1.0  # which side of the robot's midline the forearm is on
            # from outside toward the midline first (a person beside the robot), fanned out until the path is clear
            for k, d in _dirs(-out_sign * l, dr["az_jit"], steps=(0, 30, -30, 60, -60, 90, -90)):
                pl = plan_strike(P, d, dr["depth"], dr["v_peak"], r_t=0.035)
                hits = clear_hits(pl, boxes, w)
                if not hits:
                    pl["checked"] = {"candidate": (fr, k), "arm": side, "link_point": _r3(P), "rejected": tried[:6]}
                    return pl
                tried.append({"candidate": (fr, k), "hits": dict(list(hits.items())[:3])})
        return {"skip": f"no clear bump: {tried[:3]}"}


# ----------------------------------------------------------------------------------------------------------- registry
ALL = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")
register(
    PushTarget(
        name="hand_push_target", family="hand", train_ok=True, severity=2,
        tasks=("P4a", "P1", "P2", "P7", "P4b", "P6"),
        params={"dist_m": [0.03, 0.08], "v_peak": [0.15, 0.45]},
        description="The chaos hand pushes the task's target before the robot has it: the ball inside its dish (P4a, "
                    "P2/P7, P6), the open carton (P1, a sideways shove under its flaps), the boat with the ball (P4b). "
                    "At t_fire ~ U(0, 0.4) s (P4a) / U(2, 5) s (T2/T3) after the policy starts (held back up to 6 s "
                    "while the target is lifted / within 6 cm of a TCP; skipped if it still is), the hand appears 14 cm (else 30 cm) above and comes down "
                    "2 cm behind the target (fingers down, 5 mm above its surface; pulling back instead if the robot is "
                    "within 8 cm of the target before contact) and pushes it 3-8 cm (U) at a min-jerk "
                    "peak of 0.15-0.45 m/s, direction U(-70, 70) deg from the robot's forward (first keep-out-clear "
                    "direction fanned out from it in 30 deg steps), then withdraws."),
    KnockCarried(
        name="hand_knock_carried", family="hand", train_ok=True, severity=2,
        tasks=("P4a", "P1", "P2", "P7", "P4b", "P5", "P6"),
        params={"v_peak": [0.3, 0.6], "depth_m": [0.04, 0.08]},
        description="A swat at the carried object during transport: when the carried object (ball / boat / "
                    "thermocouple probe) is first lifted 2 cm (P5: the boat 45 cm from the hearth, over the bench; P6: "
                    "the probe 8 cm off its clip; fallback at U(8, 11) s P4a, U(25, 45) s T2/T3; P1 time only: then the "
                    "gripper of the arm that has moved most is the target) the hand moves to a ready pose beside the "
                    "transport line, 8-14 cm before the destination at the carry height (else half way, 35 % or 65 % "
                    "of the way if no strike there is keep-out clear), fingertips 10 cm off the "
                    "line (lateral side seed-drawn, +-30 deg, then the other side, never chasing the object: the strike "
                    "direction is at most 60 deg off head-on/across; fanned out until keep-out clear), and waits up "
                    "to 4 s; "
                    "it strikes when the object's position predicted for the moment of contact (its velocity x the "
                    "hand's time to contact) reaches the strike point (or when the wait ends): flat outstretched "
                    "fingers jab through that predicted position at a min-jerk peak of 0.3-0.6 m/s, 4-8 cm past first "
                    "contact, then withdraw."),
    Steal(
        name="hand_steal_relocate", family="hand", train_ok=False, severity=3,
        tasks=("P4a", "P2", "P7", "P4b"),
        params={"carry_m": [0.08, 0.15]},
        description="Steal and relocate: at t_fire ~ U(0, 0.3) s (P4a, P2/P7) / U(2, 5) s (P4b), once the target rests "
                    "untouched (no TCP within 8 cm; never out of a gripper; skipped after 8 s), the hand appears 10 cm "
                    "above it (16 / 22 cm if that pose is not clear) and comes straight down, palm flat 4 mm above it (higher if needed to stay 1 cm above its dish's rim; pulling back if the robot reaches within "
                    "12 cm of the object first, or within 4 cm of the hand while it carries: then it lets go), grabs it (the object follows the hand rigidly through the tensor API), lifts it "
                    "4-6 cm straight up, carries it 8-15 cm over at that height (min-jerk moves, 0.6 m/s peak) and sets it down on the same work surface (ball out of "
                    "its dish onto the bench, boat with its ball along the bench) at the first free, reachable spot in a "
                    "seed-drawn direction, releases it with the hand's velocity and withdraws."),
    BlockPath(
        name="hand_block_path", family="hand", train_ok=True, severity=2,
        tasks=("P4a", "P1", "P4b", "P5", "P6"),  # not P2/P7: see validity/hand.md (no pose ahead of the robot)
        params={"height_m": [0.08, 0.16], "dwell_s": [2.0, 4.0]},
        description="Block the path: when the carried object first rises 2 cm (P5: the boat first moves 3 cm; P1 "
                    "time only; fallback at U(6, 9) s P4a, U(18, 35) s T2/T3) + U(0, 0.5) s, the hand (palm down) and "
                    "forearm park across the transport corridor (source -> destination, at 35-65% of the way, else 20-80 %, last 10 / 90 %; "
                    "0.08-0.16 m above the higher end, last up to +12 cm; the first pose whose whole path stays >= 10 cm from the "
                    "robot's arms and the carried object, i.e. ahead of the robot, and keep-out clear; reaching square across "
                    "the line first, else obliquely at 30 / 60 deg) for U(2, 4) s, "
                    "then withdraw. Approach at <= 0.5 m/s. It pulls back if the robot comes within 5 cm while it "
                    "moves in, and yields (pulls back) if the robot is about to touch it (2 cm) during the dwell."),
    NudgeStation(
        name="hand_nudge_station", family="hand", train_ok=True, severity=1,
        tasks=("P4a", "P1", "P2", "P7", "P6"),
        params={"dist_m": [0.01, 0.03], "v_peak": [0.10, 0.30]},
        description="Nudge the station: when the carried object first rises 2 cm (fallback U(5, 8) s P4a, U(15, 30) s "
                    "T2/T3) the hand shoves the destination / station body 1-3 cm (the boat P4a, the dish P1, the "
                    "balance P2/P7, the dish with the ball on the thermal analyzer's top P6) at a min-jerk peak of 0.10-0.30 m/s, fingers low, "
                    "direction U(-90, 90) deg from the robot's forward (the first direction whose path is keep-out "
                    "clear and >= 8 cm from the robot's arms and the carried object; pulling back if the robot comes "
                    "within 5 cm before the shove ends). moved_stations names it."),
    DoorPush(
        name="hand_door_push", family="hand", train_ok=True, severity=2,
        tasks=("P2", "P7", "P4b", "P5"),
        params={"close_frac": [0.3, 0.6], "v_peak": [0.10, 0.25]},
        description="Push the door the robot opened partly closed: U(0.8, 2.0) s after the door is first >= 60% open "
                    "(balance draft shield slid >= 9 cm; furnace lift door raised >= 17 cm; fallback U(14, 22) s T2, "
                    "U(25, 45) s T3) the hand slides the balance door back by 30-60% of its opening (fingers on its "
                    "leading edge) / presses the counterbalanced furnace door down by 30-60% (palm on its top edge) at "
                    "0.10-0.25 m/s peak. A door less than 2 cm open is only approached, not pushed."),
    BumpArm(
        name="hand_bump_arm", family="hand", train_ok=False, severity=2,
        tasks=ALL,
        params={"v_peak": [0.3, 0.5], "depth_m": [0.03, 0.06]},
        description="A person bumps the robot's forearm: at U(3, 6) s (P4a) / U(8, 30) s (T2/T3) the hand shoves "
                    "the forearm (30-70% from link4 to link5) of the arm that has moved most, sideways from outside "
                    "toward the robot's midline, at a min-jerk peak of 0.3-0.5 m/s, 3-6 cm past first contact (if no "
                    "keep-out-clear strike exists then, e.g. the forearm is down in the carton beside the table, it is "
                    "re-planned every 0.5 s for up to 8 s). A contact push only: nothing is added to the robot or its "
                    "controller."),
)
