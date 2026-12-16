"""Domain randomization for the Praxis-1 demonstration datasets (praxis-data thread) - ONE code path for the
recorder (learning/data/record_ep.py) and for praxis-eval's hold-out runs.

    params = sample("T1", seed)                       # pure + deterministic: same seed -> same params
    spec   = server_spec(params, out_dir)             # writes the episode stage; {"stage": rel path, "env": {...}}
    # (re)start the server with spec["stage"] and spec["env"], connect, add cameras, bench.sim.reset(seed, home=False)
    info   = apply(bench, task, params)               # runtime setup: ball on the dish floor (+ GT start poses)

Seeds (agreed with praxis-train / praxis-eval, see README.md):
    0..999            dev / gate runs, NEVER trained on
    1000..899999      TRAINING
    900000..900999    HOLD-OUT (T1 nominal = 900000..900049; never in any training set)

Realistic ranges only (the operator's rule: NO physics limits or added damping anywhere). Everything here is what a
technician / the room would plausibly vary between runs; measured tolerances cited inline:
- cart pose: the cell is rolled up by hand to the bench's staging area: +-15 mm, +-1.5 deg;
- sample dish: put down by hand at its spot, +-12 mm (round: yaw free);
- alumina boat: +-10 mm along the bench, +-4 mm across, +-3 deg (the scanned clutter around it, a disc at
  y <= 0.303 and steel fittings at y >= 0.429, leaves ~5-15 mm: a person placing it misses by about that much);
- ball: anywhere on the dish floor within 26 mm of its centre, any orientation (as before, run_transfer);
  mass 24.5-27.5 g (the room's 1 in balls: 26.0 g; scan diameter 27-29 mm = 23.3-28.9 g at the measured
  density); ball friction: static 0.31-0.41 (third-party lab ball-ball 0.361 +- 0.057), dynamic = 0.92 x static
  (the asset's ratio); only the ball's own material is varied, so the pair values move with it;
- light: the lab's single LED high-bay (scan: ~22,500 lm class, CCT unknown, 5000 K authored): intensity x0.6-1.4,
  CCT 4000-6500 K; the showcase fill dome x0.5-1.5;
- Praxis-calibrated cameras (the views Praxis sees): small extrinsic jitter, top +-2 cm / +-2 deg (sigma 1 cm /
  1 deg), wrists +-3 mm / +-1 deg (a re-mounted bracket camera / wrist-mount tolerance); TRAINING seeds only, the
  hold-out uses the nominal views. The cell's own cameras
  (pole/top, wrists) are NOT jittered: the scripted robot's perception calibrates with them;
- distractors (level >= 2): 0-2 lab props on free bench spots near the dish (not between the arms and the task).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

TRAIN_SEEDS = (1000, 899999)
HOLDOUT_SEEDS = (900000, 900999)
DEV_SEEDS = (0, 999)
# The bake-off's other evaluation blocks (learning/eval/BAKEOFF.md: chaos v2 910000-919999, lab day 920000-929999, film /
# spare 930000-939999) are evaluation episodes like the hold-out: nominal Praxis views (no camera jitter) and the
# hold-out placement ranges (not the recording-only ranges, e.g. P4b boat dx_record). Until 2026-11-15 07:40Z
# split_of() called them "dev", so they got the training augmentation (BAKEOFF A18). Never recorded (seed_guard.py).
EVAL_SEEDS = (900000, 939999)

TASKS = {
    "T1": {
        "phase": "P4a", "name": "P4a_boat_fill", "module": "lab_autonomy.furnace_loop", "station": "furnace_staging",
        "base_stage": "robots/stages/lab_boat_fill.usda", "config": "robots/config/lab_boat_fill.yaml",
        "prompt": "Pick up the white ball from the dish, then place the ball in the alumina boat",
        "subtasks": ["Pick up the white ball from the dish", "Place the ball in the alumina boat", "Move the arm back"],
        "cart": {"xy": [-2.00, 0.24], "yaw_deg": 180.0},
        "dish": {"xy": [-2.44, 0.13], "z": 0.865},
        "boat": {"xy": [-2.24, 0.368], "z": 0.865, "yaw_deg": 0.0},
        "env": {"LAB_GPU": "1", "LAB_FSTOP": "2.8"},  # Anvil home start (no LAB_START_Q), as in the GPU campaign
        "start": "anvil_home",
        # episode stage overs (stage_text): params key -> prim under /World/Props, and the ball's prim
        "props": [["dish", "sample_dish"], ["boat", "alumina_boat_crucible"]], "ball_prop": "densetone",
        "subtask_bounds": ["place_from_t", "back_from_t"],
    },
    # ------------------------------------------------------------------------------------------ tier T2
    # Nominal poses = the GPU campaign's stages (robots/stages/<stage>.json "scenario"; robots/tools/scenarios/*.py).
    # Start poses as the campaign served them (robots/docs/gpu-campaign.md s5, handoffs/handoff_gpu-carton.md /
    # handoff_gpu-balance.md): P1 at Anvil home (no LAB_START_Q; carton.setup resets with home=True), P2 / P7 with the
    # arms tucked (LAB_START_Q=0,0.3,1.0,0.3,0,0, also authored in the balance stages' arm joint state).
    "P1": {
        "tier": "T2", "phase": "P1", "name": "P1_carton", "module": "lab_autonomy.carton", "station": "carton",
        "base_stage": "robots/stages/lab_carton.usda", "config": "robots/config/lab_carton.yaml",
        "prompt": "Pick up a white ball from the carton, turn it in front of the other wrist camera, then place the ball in the dish",
        # CartonPick.run: look + pick (lift out of the carton) | inspect (held in front of the right wrist camera, turned
        # with the wrist roll) | carry + release in the dish | retreat + the hand's camera checks the dish, the eye arm parks
        "subtasks": ["Pick up a white ball from the carton", "Turn the ball in front of the other wrist camera",
                     "Place the ball in the dish", "Move the arms back"],
        "subtask_bounds": ["inspect_from_t", "place_from_t", "back_from_t"],
        "cart": {"xy": [0.42, 2.30], "yaw_deg": 165.0},  # scenarios/carton.py CELL (lift max)
        "carton": {"xy": [-0.105, 2.300], "z": 0.345, "yaw_deg": 0.0},  # scenarios/carton.py CARTON (on the closed carton)
        "dish": {"xy": [0.490, 1.638], "z": 0.777},  # scenarios/carton.py DISH (table_centre's one free spot)
        "env": {"LAB_GPU": "1", "LAB_FSTOP": "2.8"},
        "start": "anvil_home", "reset_home": True,
        "props": [["carton", "denstone_carton_open"], ["dish", "sample_dish"]], "ball_prop": None,  # the carton's own balls
        "plan_time_scale": 3.0,  # record_ep.plan_time_scale: the RRT's budget x3 (iterations since 2026-11-14; was wall-clock)
    },
    "P2": {
        "tier": "T2", "phase": "P2", "name": "P2_weigh", "module": "lab_autonomy.balance", "station": "balance",
        "base_stage": "robots/stages/lab_balance_weigh.usda", "config": "robots/config/lab_balance.yaml",
        "prompt": "Open the balance door, place the white ball from the dish on the balance pan, then put it back in the dish and close the door",
        "subtasks": None,  # = BALANCE_SUBTASKS (below)
        "cart": {"xy": [1.62, 3.42], "yaw_deg": 90.0},  # scenarios/balance.py CELL (lift max)
        "dish": {"xy": [1.96, 3.665], "z": 0.850},  # scenarios/balance.py DISH (bench_mobile_2 top)
        "env": {"LAB_GPU": "1", "LAB_FSTOP": "2.8", "LAB_START_Q": "0,0.3,1.0,0.3,0,0"},
        "start": "tucked", "reset_home": False,
        "props": [["dish", "sample_dish"]], "ball_prop": "densetone",
        "plan_time_scale": 3.0,  # as P1 (P7 copies P2)
    },
}
# P2 / P7 (lab_autonomy.balance Weigh / Reweigh .run, same routine; P7 adds the wrist-camera surface check while it
# looks at the ball): the left arm slides the draft door open while the right arm reaches for the ball | the right arm
# picks the ball from the dish | carries it in through the open side door and sets it on the pan | both arms park
# while the balance settles (the reading) | the right arm takes the ball off the pan | sets it back in its dish | slides
# the draft door shut (close_arm: right) | both arms park
BALANCE_SUBTASKS = ["Open the door of the balance", "Pick up the white ball from the dish", "Place the ball on the balance pan",
                    "Move the arms back", "Pick up the ball from the balance pan", "Place the ball in the dish",
                    "Close the door of the balance", "Move the arms back"]
BALANCE_BOUNDS = ["pick_from_t", "pan_from_t", "wait_from_t", "pan_pick_from_t", "dish_from_t", "close_from_t", "back_from_t"]
TASKS["P2"].update(subtasks=list(BALANCE_SUBTASKS), subtask_bounds=list(BALANCE_BOUNDS))
TASKS["P7"] = {**TASKS["P2"], "phase": "P7", "name": "P7_reweigh", "base_stage": "robots/stages/lab_balance_reweigh.usda",
                "subtasks": list(BALANCE_SUBTASKS), "subtask_bounds": list(BALANCE_BOUNDS), "env": dict(TASKS["P2"]["env"])}

# ------------------------------------------------------------------------------------------ tier T3 (furnace)
# lab_autonomy.furnace_loop, built as its main() builds them (record_ep.make_task). Stages, start pose and env as the GPU
# campaign served them (robots/docs/handoffs/handoff_gpu-furnace.md / handoff_furnace-2.md: LAB_GPU=1 LAB_FSTOP=2.8
# LAB_START_Q=0,0.3,1.0,0.3,0,0, the arms tucked: at Anvil's home the grippers would be inside the furnace's front; the
# same q is authored in the stages' arm joint state; a fresh server per episode, as worker.py always does).
# P4b = furnace_loop 'P4b_A' (LoadA, cart A): the right (door) arm pinches the door's lift wedge and lifts the door
#   while the left (boat) arm goes to its look pose | the left arm finds the boat (wrist camera), pinches its wall and
#   lifts it (the door arm parks meanwhile) | carries it into the mouth and sets it down | fingers out, hand out of the
#   mouth, the boat arm parks; the pole camera checks the boat in the mouth.
# P4c = furnace_loop 'P4c' (CloseB, cart B) from P4b's end state: robots/stages/lab_furnace_c.usda IS that state (the
#   campaign's hand-over: scenario furnace_c = the P4b_A GPU clip's GT end: boat (-2.1634, 1.0013) on the hearth, door
#   lift 0.2787 held by its stick-slip friction; handoff_furnace-2.md 'Hand-over'), so the episode stage only moves the
#   boat / ball within P4b's own end-state spread (DR below). The left arm pushes the boat home along the hearth
#   (push_to_x -2.24) and retraces out | the right arm pinches the wedge and lowers the door shut | an arm presses the
#   rocker's 'I' half (power on) | both arms park. furnace_loop's after() (heat_watch: the 301 program watched
#   time-compressed, arms idle) is NOT recorded: no robot motion, and the score (door shut + power on) does not need it.
TASKS["P4b"] = {
    "tier": "T3", "phase": "P4b", "name": "P4b_furnace_load", "module": "lab_autonomy.furnace_loop", "routine": "P4b_A", "station": "furnace",
    "base_stage": "robots/stages/lab_furnace_a.usda", "config": "robots/config/lab_furnace.yaml",
    "prompt": "Open the furnace door, then place the alumina boat in the furnace",
    "subtasks": ["Open the furnace door", "Pick up the alumina boat", "Place the alumina boat in the furnace", "Move the arm back"],
    "subtask_bounds": ["pick_from_t", "place_from_t", "back_from_t"],
    "cart": {"xy": [-1.86, 1.05], "yaw_deg": 180.0},  # stages/lab_furnace_a.json cell (cart A)
    "boat": {"xy": [-2.24, 0.368], "z": 0.865, "yaw_deg": 0.0},  # the staging spot (lab_furnace.yaml boat.staging_center = T1's)
    "env": {"LAB_GPU": "1", "LAB_FSTOP": "2.8", "LAB_START_Q": "0,0.3,1.0,0.3,0,0"},
    "start": "tucked", "reset_home": False,
    "props": [["boat", "alumina_boat_crucible"]], "ball_prop": "densetone", "ball_in": "boat",
    "plan_time_scale": 3.0,
    # record_ep: is_episode_successful also needs the furnace and its bench within 3 mm of their start at the end (GT
    # furnace_shift_mm / bench_shift_mm; gpu-campaign.md s1's P5 rule; the campaign's P4b_A / P4c runs ended at <= 1.2 mm)
    "max_machine_shift_mm": 3.0,
}
TASKS["P4c"] = {
    **TASKS["P4b"], "phase": "P4c", "name": "P4c_furnace_close", "routine": "P4c",
    "base_stage": "robots/stages/lab_furnace_c.usda",
    "prompt": "Push the alumina boat into the furnace, close the furnace door, then switch the furnace on",
    "subtasks": ["Push the alumina boat into the furnace", "Close the furnace door", "Switch the furnace on", "Move the arms back"],
    "subtask_bounds": ["close_from_t", "power_from_t", "back_from_t"],
    "cart": {"xy": [-1.78, 1.00], "yaw_deg": 180.0},  # stages/lab_furnace_c.json cell (cart B)
    "boat": {"xy": [-2.1634, 1.0013], "z": 1.225, "yaw_deg": 0.0},  # on the hearth: the P4b_A GPU clip's end (furnace_c)
    "env": dict(TASKS["P4b"]["env"]), "props": [["boat", "alumina_boat_crucible"]],
}
BALL_FLOOR = 0.004  # alumina boat floor: its top 4 mm above the boat's base (lab_furnace.yaml boat.wall; GT boat_lab z = hearth + 4 mm)

# P5 = lab_autonomy.furnace_unload 'P5' (Unload, cart B), built as its main() builds it, on the stage the campaign's VALID GPU
#   runs used: robots/stages/lab_furnace_unload_gpu.usda (scenario unload_gpu, robots/tools/scenarios/unload.py: P4c's end
#   after the cool-down: cart B where P4c left it, the door shut, the boat home on the hearth at (-2.24, 0.99) yaw 0, the
#   densetone on its floor; handoff_unload-2.md 'Commands', the clip + s6 + s4b). Env as served there (LAB_GPU=1
#   LAB_FSTOP=2.8 LAB_START_Q=0,0.3,1.0,0.3,0,0). Unload.run: both arms pinch the door's two lift wedges and lift the door
#   in one stroke, let go | the pole camera finds the boat; the right arm pinches its -y side wall and slides it out to the
#   lip, lets go and parks (the left arm parked meanwhile) | the left arm pinches the boat at the lip, lifts it, carries it
#   level to the bench staging spot (-2.24, 0.368) and sets it down, fingers out | the left wrist camera checks the boat
#   and the ball on the bench; both arms park (the right is already home). The door stays open (the routine's own end).
TASKS["P5"] = {
    **TASKS["P4b"], "phase": "P5", "name": "P5_furnace_unload", "module": "lab_autonomy.furnace_unload", "routine": "P5",
    "base_stage": "robots/stages/lab_furnace_unload_gpu.usda",
    "prompt": "Open the furnace door, take the alumina boat out of the furnace, then place it on the bench",
    "subtasks": ["Open the furnace door", "Pull the alumina boat to the front of the furnace", "Place the alumina boat on the bench",
                 "Move the arm back"],
    "subtask_bounds": ["pull_from_t", "place_from_t", "back_from_t"],
    "cart": {"xy": [-1.78, 1.00], "yaw_deg": 180.0},  # stages/lab_furnace_unload_gpu.json cell (cart B, where P4c left it)
    "boat": {"xy": [-2.24, 0.99], "z": 1.225, "yaw_deg": 0.0},  # scenarios/unload.py BOAT_HOME (the campaign's valid starts)
    "env": dict(TASKS["P4b"]["env"]), "props": [["boat", "alumina_boat_crucible"]],
    # GT score station_moved_mm {furnace, bench} (Unload.score: hearth centre + bench_mobile_3 top vs the run's start);
    # record_ep.machine_shifts reads them for the 3 mm rule (the routine's own score also requires <= 3 mm)
    "machine_shift_gt": "station_moved_mm", "machine_shift_keys": ["furnace", "bench"],
}
# P6 = lab_autonomy.thermal 'tc' (TCProbe), built as thermal.main builds it (cfg['stage_tc'] = the stage), on the campaign's
#   stage robots/stages/lab_thermal_tc.usda (scenario thermal_tc: cart (0.348, 3.46) yaw 90 at bench_mobile_1, lift max, arms
#   tucked; the dish on the MP-1 top at (0.17, 3.95); the type-K reader on the bench at (0.185, 3.7265) with the pen probe
#   in its clip). Env as served (handoff_gpu-thermal.md: LAB_GPU=1 LAB_START_Q=0,0.3,1.0,0.3,0,0 LAB_FSTOP=2.8).
#   TCProbe.run: the left wrist camera finds the ball in the dish; the left hand pinches the probe handle, draws the probe
#   out of its clip and clear of it | carries it over the ball (the right wrist camera turns to watch), comes down on the
#   ball's top until the reading rises and holds it there until the reading settles | lifts off, carries the probe back
#   over its clip (the right wrist camera measures it in the hand), lowers it into the bore, lets go, looks at the clip
#   (the right hand parks meanwhile) | the left hand parks. The scenario setup (tc_setup) puts the ball in the dish
#   (+-10 mm, identity orientation) and writes its thermal state (out of the furnace at exit_temp_c exit_age_s +-10 s ago).
# The thermal GT (TCProbe.score) reports no station shift: the recorder measures it (machine_shifts: the MP-1's live
#   housing frame and bench_mobile_1's top, both listed by the server as machines; a gated machine a server does not list
#   at the start is left out and named) and the reader's clip frame (handheld_tc_probe aff_clip: a free body on the bench,
#   nudged 0.1-1.8 mm by the probe draw in the campaign's runs, 6.9 mm in dev s2). All three are gated at 3 mm like every
#   other station (overseer, 2026-11-14: a shoved reader is station drift, and demos must not teach it).
TASKS["P6"] = {
    "tier": "T3", "phase": "P6", "name": "P6_thermocouple", "module": "lab_autonomy.thermal", "routine": "tc", "station": "thermal_analyzer",
    "base_stage": "robots/stages/lab_thermal_tc.usda", "config": "robots/config/lab_thermal.yaml",
    "prompt": "Pick up the thermocouple probe, touch it to the white ball in the dish, then put the probe back",
    "subtasks": ["Pick up the thermocouple probe", "Touch the probe to the white ball", "Put the probe back in its clip", "Move the arm back"],
    "subtask_bounds": ["touch_from_t", "return_from_t", "back_from_t"],
    "cart": {"xy": [0.348, 3.46], "yaw_deg": 90.0},  # stages/lab_thermal_tc.json cell
    "dish": {"xy": [0.17, 3.95], "z": 1.108},  # lab_thermal.yaml hemi.dish_center / dish.surface_z (scenario: the MP-1 top)
    "env": {"LAB_GPU": "1", "LAB_FSTOP": "2.8", "LAB_START_Q": "0,0.3,1.0,0.3,0,0"},
    "start": "tucked", "reset_home": False,
    "props": [], "ball_prop": "densetone", "ball_in": "dish",
    "plan_time_scale": 3.0,
    "max_machine_shift_mm": 3.0,
    # recorder-measured station frames (machine id, affordance suffix), all gated at max_machine_shift_mm
    "station_frames": {"mp1": ["thermal_analyzer_gray", "aff_screen_start"], "bench": ["bench_mobile_1", "aff_top"],
                       "tc_reader": ["handheld_tc_probe", "aff_clip"]},
    "station_info_frames": {},
}
TC_DISH_FLOOR_Z = 1.110  # lab_thermal.yaml hemi.dish_floor_z (MP-1 top 1.108 + the 2 mm glass floor)

# T2 placement ranges (lab frame; +-dx / +-dy m, +-dyaw deg uniform; "r" = uniform over a disc), each checked against
# the composed stage's colliders with learning/data/clearance.py (results in learning/data/T2_NOTES.md):
# - cart: rolled up by hand to its mark, +-15 mm / +-1.5 deg (as T1) where it clears; see the per-task notes;
# - P1 open carton: the scenario's own seeded noise (robots/tools/scenarios/carton.py _noise: +-12 mm x, +-6 mm y,
#   +-2 deg: its base is inset 25 / 10 mm in the closed carton's top), the noise the GPU campaign ran (carton_s1..s3);
# - dish: put down by hand at its spot; the free room around it is small (P1: the one free 150 mm spot on the cluttered
#   table_centre, >= 85 mm from every item: scenarios/carton.py; P2/P7: the bench front edge and the cart's bracket);
# - P2/P7 ball: anywhere within +-15 mm of the dish centre (balance.setup), any orientation (a ball rolled into a dish).
DR = {
    # P1 cart: +x capped at the mark (clearance.py P1 --scan-cart: the left arm at Anvil home passes 18.5 mm over
    # blue_bag_on_table; ~1 mm less per mm of +x, ~3.5 mm per deg of +yaw; at +15 mm / +1.5 deg it is 4.8 mm INSIDE the bag)
    # P1 cart y capped at +5 mm (2026-11-13 23:00Z, from the first 58 scale episodes): with the cart > +5 mm in lab y the
    # scripted left-arm pre-grasp into the carton has no collision-free path (RRT "no path", also at 3x budget): 15/24
    # episodes at +5..+15 mm vs 1/34 at -15..+5 mm. The teacher cannot demonstrate there, so the cart is parked where it can.
    "P1": {"cart": {"dx": [-0.015, 0.0], "dy": [-0.015, 0.005], "dyaw_deg": 1.5}, "carton": {"dx": 0.012, "dy": 0.006, "dyaw_deg": 2.0},
           "dish": {"r": 0.005}},
    # P2/P7 ball: balance.setup's +-15 mm and orientation (identity: the faceted 56-point hull rests on the pan the way
    # the GPU campaign weighed it; a random orientation read +0.21 g high on dev seed 1 vs +0.10..0.12 g in the campaign,
    # beyond the score's 0.15 g tolerance)
    "P2": {"cart": {"dx": 0.015, "dy": 0.015, "dyaw_deg": 1.5}, "dish": {"dx": 0.008, "dy": [0.0, 0.008]},
           "ball": {"dx": 0.015, "dy": 0.015, "any_orientation": False}},
}
DR["P7"] = DR["P2"]
# T3 furnace (sources; clearance numbers in learning/data/T3_NOTES.md):
# - cart: rolled up by hand to its mark at the furnace bench; narrower than T1's +-15 mm / 1.5 deg and one-sided (P4b) or
#   none (P4c): the campaign never moved the furnace cell and its reach is marginal (handoff_gpu-furnace.md: over the lip
#   the boat hand is 6 mm from the map and straight lines out of the mouth fail IK 12-46 %), so only a dev-checked band ships;
# - P4b boat on the staging spot: T1's boat range (the same spot and clutter: +-10 mm along the bench, +-4 mm across, +-3 deg);
# - P4c boat on the hearth: P4b's own end-state spread on GPU (demo/results/loop/P4b_furnace_load_cartA_gpu{,_s0.._s3}:
#   x -2.1617..-2.1665, y 1.0000..1.0021, yaw within 0.3 deg mod 90) -> +-3 mm x, +-2 mm y, +-0.5 deg;
# - ball: furnace_loop.main setup (seeds != 0): a random spot on the boat floor, +-25 mm square, any orientation
#   (run_transfer.random_quat); mass / friction as T1 (the same densetone).
# P4b cart A: one-sided toward the furnace (-x) and toward -y: the right arm's 30 cm door stroke is a straight line at the
# edge of its reach (furnace.move_door: one pinch orientation for the whole stroke). Dev s1 (-1.2, -9.2 mm, -0.85 deg) and
# s2 (-9.0, +0.5 mm, +0.15 deg) opened the door at pitch 20; s3 (-0.7, +4.8 mm, -0.29 deg) found no orientation (IK branch
# flip at 98 % of the stroke) and failed in 64 s
# P4b boat dx: the hold-out keeps +-10 mm; recording draws (training / validation seeds) use [-10, +5] mm (overseer,
# 2026-11-14): with the boat >= +6 mm toward the room the teacher's wrist-camera ring fit sees too little of the rim and
# loses the boat (11 of 13 there vs 1 of 47 below, DATASETS.md "P4b failure buckets"); a scripted-teacher perception
# limit (Praxis does not use that pipeline), so it is a known teacher limitation on the hold-out, not a narrower test
DR["P4b"] = {"cart": {"dx": [-0.010, 0.0], "dy": [-0.010, 0.0], "dyaw_deg": 1.0},
             "boat": {"dx": 0.010, "dx_record": [-0.010, 0.005], "dy": 0.004, "dyaw_deg": 3.0},
              "ball": {"dx": 0.025, "dy": 0.025, "any_orientation": True}}
# P4c cart B: at its mark (no offset). The deep push is at the edge of the left arm's reach: on dev seed 1 the cart at
# (+6.9, +0.8 mm, -0.45 deg) left no pitch-30 push plan (the campaign's 7/7 all pushed at pitch 30) and the pitch-40 one had
# no approach above the push start ('push: no approach above the start'); the draws still happen (range 0).
# P4c boat: P4b's end spread, but only on the side the push was validated: the push plan's pitch 30 (the campaign's 7/7,
# pole camera y 1.0009-1.0010) is lost when the boat sits ~1.5 mm further -y (dev s1: perceived y 0.9995 -> pitch 40 -> 'no
# approach above the start'; dev s2 at +1.7 mm: pitch 30, pushed home), and never deeper than the hand-over (-x = a
# deeper push start for an arm at the edge of its reach): x 0..+3 mm, y 0..+2 mm, +-0.5 deg
DR["P4c"] = {"cart": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0}, "boat": {"dx": [0.0, 0.003], "dy": [0.0, 0.002], "dyaw_deg": 0.5},
              "ball": {"dx": 0.025, "dy": 0.025, "any_orientation": True}}
# P5 (conservative: the teacher is 3 valid of 7 on GPU; every valid start was the stage's own boat pose):
# - cart B: at its mark (range 0, the draws still happen), as P4c: P4c leaves it there and the reach is marginal
#   (handoff_unload-2.md 'Cart': an offline screen of 24 poses found nothing better; at (-1.766, 0.992) the door works but
#   the pull fails; at yaw 185 the right arm loses the door's north wedge);
# - boat on the hearth: from the campaign's start (-2.24, 0.99, yaw 0) toward P4c's own GPU end spread (x -2.2378..-2.2390,
#   y 0.9926..1.0011, yaw 0.2..9.2 deg: T3_NOTES.md), one-sided and narrow: x 0..+1.5 mm (never deeper), y 0..+4 mm,
#   yaw 0..+2 deg (the pull grasp is planned from the pole camera's fix; wall_recentre corrects <= 10 mm);
# - ball on the boat floor: Unload's _setup draws +-20 mm x / +-15 mm y, any orientation; narrowed to where the campaign
#   pulled it: s3 (-16.6, -7.9 mm) had no pull plan; s6 (1.5, -4.7) and s4b (17.7, 0.3) valid, s1 (0.5, +13.5) pulled
#   with the roll step (invalid only by bench creep) -> x +-15 mm, y -5..+10 mm. Mass / friction as P4b/P4c (the same ball).
DR["P5"] = {"cart": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0}, "boat": {"dx": [0.0, 0.0015], "dy": [0.0, 0.004], "dyaw_deg": [0.0, 2.0]},
             "ball": {"dx": 0.015, "dy": [-0.005, 0.010], "any_orientation": True}}
# P6 (conservative: the teacher is ~53 % on GPU, 9 of 17; all at the scenario's own layout):
# - cart: at its mark (range 0): the campaign never moved the thermal cell; the probe draw / return are straight strokes
#   next to the reader's housing whose IK already fails on some seeds (GPU s8b/s13: 'beside the clip' IK at 35-50 %);
# - dish: at its spot on the MP-1 top (not moved: the top is 1.108 m up, the dish's rim 2 cm from the holder);
# - ball: tc_setup's own draw, +-10 mm square from the dish centre, identity orientation, dropped 0.5 mm, 120-step
#   settle; mass 24.5-27.5 g as T1; its friction is NOT varied (the teacher's failure is a friction margin: the ball
#   creeps under the 45 deg probe at tan(a/2) vs mu, gpu-campaign.md s2 'P6 ball creep');
# - thermal state: out of the furnace at exit_temp_c (200 C) exit_age_s (90 s) +-10 s ago (tc_setup).
DR["P6"] = {"cart": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0}, "ball": {"dx": 0.010, "dy": 0.010, "any_orientation": False}}
TC_EXIT_AGE_JITTER_S = 10.0  # thermal.tc_setup: exit_age_s + uniform(-10, 10)

LIGHTS = {  # prim paths in the composed lab stage (scenes/lab/physical_ai_lab.usda referenced at /World/Lab)
    "highbay": "/World/Lab/Lights/highbay_1/emitter",
    "fill": "/World/Lab/Anchors/surface_lab_coat/Lights/showcase_fill",
}
LIGHT_BASE = {"highbay": {"intensity": 92782.8, "cct_k": 5000.0}, "fill": {"intensity": 60.0}}

# distractor props (lab-equip assets; static look-alikes of things on the lab's benches), level >= 2
DISTRACTORS = {
    "kimwipes_box": "assets/equipment/kimwipes_box/kimwipes_box.usda",
    "acetone_wash_bottle": "assets/equipment/acetone_wash_bottle/acetone_wash_bottle.usda",
    "ss_crucible_4in": "assets/equipment/ss_crucible_4in/ss_crucible_4in.usda",
    "foam_sample": "assets/equipment/foam_sample/foam_sample.usda",
}
# free bench spots (lab x, y) near the T1 dish, checked against the scanned clutter (see README); a distractor is
# put on one of them with +-1 cm / any yaw
DISTRACTOR_SPOTS_T1: list[list[float]] = []  # filled after the clearance check (level 2 only)


def split_of(seed: int) -> str:
    if HOLDOUT_SEEDS[0] <= seed <= HOLDOUT_SEEDS[1] or EVAL_SEEDS[0] <= seed <= EVAL_SEEDS[1]:
        return "holdout"  # every evaluation block samples like the hold-out (see EVAL_SEEDS)
    if TRAIN_SEEDS[0] <= seed <= TRAIN_SEEDS[1]:
        return "train"
    return "dev"


def _u(rng, lo, hi) -> float:
    return float(rng.uniform(lo, hi))


def _clipped_normal(rng, sigma, lim, n) -> list[float]:
    return np.clip(rng.normal(0.0, sigma, n), -lim, lim).round(6).tolist()


def _quat(rng) -> list[float]:  # uniform random rotation, [x y z w] (run_transfer.random_quat)
    u = rng.random(3)
    return [math.sqrt(1 - u[0]) * math.sin(2 * math.pi * u[1]), math.sqrt(1 - u[0]) * math.cos(2 * math.pi * u[1]),
            math.sqrt(u[0]) * math.sin(2 * math.pi * u[2]), math.sqrt(u[0]) * math.cos(2 * math.pi * u[2])]


def placement_ranges(task: str) -> dict:
    """Per randomized object: nominal lab xy, base z and its range (learning/data/clearance.py checks these)."""
    T = TASKS[task]
    if task == "T1":  # the ranges hard-coded in sample() below
        return {"cart": {"xy": T["cart"]["xy"], "z_base": 0.0, "dx": 0.015, "dy": 0.015, "dyaw_deg": 1.5},
                "dish": {"xy": T["dish"]["xy"], "z_base": T["dish"]["z"], "r": 0.012},
                "boat": {"xy": T["boat"]["xy"], "z_base": T["boat"]["z"], "dx": 0.010, "dy": 0.004, "dyaw_deg": 3.0}}
    out = {}
    for name, rg in DR[task].items():
        if name == "ball":
            continue
        out[name] = {"xy": T[name]["xy"], "z_base": T[name].get("z", 0.0), **rg}
    return out


def _lohi(v) -> tuple[float, float]:
    """A range: +-v, or [lo, hi]."""
    return (float(v[0]), float(v[1])) if isinstance(v, (list, tuple)) else (-float(v), float(v))


def _sample_t2(task: str, seed: int, level: int) -> dict:
    """T2 tasks (P1, P2, P7): the same params layout as T1 (cart, dish, ball, light, cams, distractors, server) plus
    the task's own props (P1: the open carton; no ball params: the carton's own balls are picked). Every draw happens
    at every level (level 0 multiplies the placement offsets by 0), so a seed's draws line up across levels."""
    T, dr = TASKS[task], DR[task]
    rng = np.random.default_rng([int(seed), int(hashlib.md5(task.encode()).hexdigest()[:8], 16), int(level)])
    p: dict = {"task": task, "tier": T["tier"], "phase": T["phase"], "seed": int(seed), "split": split_of(int(seed)), "level": int(level),
               "prompt": T["prompt"], "start": T["start"]}
    full = level >= 1
    k = 1.0 if full else 0.0

    def box(name):
        n, rg = T[name], dr[name]
        dx, dy, dw = (_u(rng, *_lohi(rg[a])) for a in ("dx", "dy", "dyaw_deg"))
        out = {"xy": [round(n["xy"][0] + k * dx, 5), round(n["xy"][1] + k * dy, 5)], "yaw_deg": round(n.get("yaw_deg", 0.0) + k * dw, 4)}
        if "z" in n:
            out["z"] = n["z"]
        return out

    p["cart"] = box("cart")
    if "carton" in dr:
        p["carton"] = box("carton")
    dx, dy = T["dish"]["xy"]
    rg = dr["dish"]
    if "r" in rg:  # anywhere within r of its spot
        a, r = _u(rng, 0, 2 * math.pi), rg["r"] * math.sqrt(rng.random())
        ox, oy = r * math.cos(a), r * math.sin(a)
    else:  # a box: +-dx, dy = [lo, hi] (P2/P7: never further over the bench's front edge than the nominal spot)
        ox, oy = _u(rng, -rg["dx"], rg["dx"]), _u(rng, *rg["dy"])
    yaw = _u(rng, 0, 360)  # a round dish: any orientation
    p["dish"] = {"xy": [round(dx + k * ox, 5), round(dy + k * oy, 5)], "yaw_deg": round(k * yaw, 3), "z": T["dish"]["z"]}
    if T.get("ball_prop"):
        b = dr["ball"]
        off = [round(_u(rng, -b["dx"], b["dx"]), 5), round(_u(rng, -b["dy"], b["dy"]), 5)]  # balance.setup: +-15 mm, also at level 0
        quat = [round(v, 6) for v in _quat(rng)]
        if not b.get("any_orientation", False):  # balance.setup's orientation (identity), see DR["P2"]["ball"]
            quat = [0.0, 0.0, 0.0, 1.0]
        m, mu_s = round(_u(rng, 0.0245, 0.0275), 5), round(_u(rng, 0.31, 0.41), 4)  # as T1 (sources in the module docstring)
        p["ball"] = {"offset_xy": off, "quat_xyzw": quat, "mass_kg": m if full else None, "static_mu": mu_s if full else None,
                     "dynamic_mu": round(0.92 * mu_s, 4) if full else None, "size": "d25"}
    hb, cct, fl = _u(rng, 0.6, 1.4), _u(rng, 4000, 6500), _u(rng, 0.5, 1.5)  # the same room and lights as T1
    p["light"] = {"highbay_scale": round(hb, 4) if full else 1.0, "cct_k": round(cct, 1) if full else 5000.0,
                  "fill_scale": round(fl, 4) if full else 1.0}
    jit = full and p["split"] != "holdout"  # Praxis-view jitter: training augmentation only (as T1)
    cams = {"praxis_top": {"dpos": _clipped_normal(rng, 0.010, 0.02, 3), "drot_deg": _clipped_normal(rng, 1.0, 2.0, 3)}}
    for c in ("praxis_wrist_l", "praxis_wrist_r"):
        cams[c] = {"dpos": _clipped_normal(rng, 0.0015, 0.003, 3), "drot_deg": _clipped_normal(rng, 0.5, 1.0, 3)}
    p["cams"] = cams if jit else {c: {"dpos": [0, 0, 0], "drot_deg": [0, 0, 0]} for c in cams}
    p["distractors"] = []  # no free-spot survey for the T2 stations yet (level 2 = level 1)
    p["server"] = {"base_stage": T["base_stage"], "env": dict(T["env"])}
    return p


def _sample_t3(task: str, seed: int, level: int) -> dict:
    """T3 furnace tasks (P4b, P4c): the cart, the boat (P4b: on its staging spot; P4c: on the hearth in the mouth), the
    densetone on the boat floor (furnace_loop.main setup: +-25 mm, any orientation, also at level 0, as the routine does
    for every seed != 0), the ball's mass / friction, light and Praxis-view jitter as T1/T2. Every draw happens at every
    level (level 0 multiplies the placement offsets by 0)."""
    T, dr = TASKS[task], DR[task]
    rng = np.random.default_rng([int(seed), int(hashlib.md5(task.encode()).hexdigest()[:8], 16), int(level)])
    p: dict = {"task": task, "tier": T["tier"], "phase": T["phase"], "seed": int(seed), "split": split_of(int(seed)), "level": int(level),
               "prompt": T["prompt"], "start": T["start"]}
    full = level >= 1
    k = 1.0 if full else 0.0

    def box(name):
        n, rg = T[name], dr[name]
        dx, dy, dw = (_u(rng, *_lohi(rg[a])) for a in ("dx", "dy", "dyaw_deg"))
        if "dx_record" in rg and p["split"] != "holdout":  # recording draws only: the same uniform draw, rescaled
            lo, hi = _lohi(rg["dx"])
            rlo, rhi = _lohi(rg["dx_record"])
            dx = rlo + (dx - lo) * (rhi - rlo) / (hi - lo)
        out = {"xy": [round(n["xy"][0] + k * dx, 5), round(n["xy"][1] + k * dy, 5)], "yaw_deg": round(n.get("yaw_deg", 0.0) + k * dw, 4)}
        if "z" in n:
            out["z"] = n["z"]
        return out

    p["cart"] = box("cart")
    p["boat"] = box("boat")
    b = dr["ball"]
    off = [round(_u(rng, *_lohi(b["dx"])), 5), round(_u(rng, *_lohi(b["dy"])), 5)]  # (+-v: the same draw as _u(rng, -v, v))
    quat = [round(v, 6) for v in _quat(rng)]
    m, mu_s = round(_u(rng, 0.0245, 0.0275), 5), round(_u(rng, 0.31, 0.41), 4)
    r = 0.014  # lab_furnace.yaml densetone.diameter / 2
    bx, by = p["boat"]["xy"]
    # where the ball is authored in the episode stage = where apply() puts it (the boat floor + r + 2 mm, the routine's drop)
    p["ball"] = {"offset_xy": off, "quat_xyzw": quat, "mass_kg": m if full else None, "static_mu": mu_s if full else None,
                 "dynamic_mu": round(0.92 * mu_s, 4) if full else None, "size": "d25",
                 "lab_xyz": [round(bx + off[0], 5), round(by + off[1], 5), round(p["boat"]["z"] + BALL_FLOOR + r + 0.002, 5)]}
    hb, cct, fl = _u(rng, 0.6, 1.4), _u(rng, 4000, 6500), _u(rng, 0.5, 1.5)
    p["light"] = {"highbay_scale": round(hb, 4) if full else 1.0, "cct_k": round(cct, 1) if full else 5000.0,
                  "fill_scale": round(fl, 4) if full else 1.0}
    jit = full and p["split"] != "holdout"
    cams = {"praxis_top": {"dpos": _clipped_normal(rng, 0.010, 0.02, 3), "drot_deg": _clipped_normal(rng, 1.0, 2.0, 3)}}
    for c in ("praxis_wrist_l", "praxis_wrist_r"):
        cams[c] = {"dpos": _clipped_normal(rng, 0.0015, 0.003, 3), "drot_deg": _clipped_normal(rng, 0.5, 1.0, 3)}
    p["cams"] = cams if jit else {c: {"dpos": [0, 0, 0], "drot_deg": [0, 0, 0]} for c in cams}
    p["distractors"] = []
    p["server"] = {"base_stage": T["base_stage"], "env": dict(T["env"])}
    return p


def _sample_p6(task: str, seed: int, level: int) -> dict:
    """P6 (thermocouple): the cart (range 0), the ball in its dish on the MP-1 (thermal.tc_setup: +-10 mm, identity
    orientation, also at level 0, as the routine does for every seed), its mass (friction NOT varied), its thermal
    state (exit age +-10 s), light and Praxis-view jitter as T1/T2. Every draw happens at every level."""
    T, dr = TASKS[task], DR[task]
    rng = np.random.default_rng([int(seed), int(hashlib.md5(task.encode()).hexdigest()[:8], 16), int(level)])
    p: dict = {"task": task, "tier": T["tier"], "phase": T["phase"], "seed": int(seed), "split": split_of(int(seed)), "level": int(level),
               "prompt": T["prompt"], "start": T["start"]}
    full = level >= 1
    k = 1.0 if full else 0.0
    n, rg = T["cart"], dr["cart"]
    dx, dy, dw = (_u(rng, *_lohi(rg[a])) for a in ("dx", "dy", "dyaw_deg"))
    p["cart"] = {"xy": [round(n["xy"][0] + k * dx, 5), round(n["xy"][1] + k * dy, 5)], "yaw_deg": round(n["yaw_deg"] + k * dw, 4)}
    b = dr["ball"]
    off = [round(_u(rng, *_lohi(b["dx"])), 5), round(_u(rng, *_lohi(b["dy"])), 5)]
    m = round(_u(rng, 0.0245, 0.0275), 5)
    age = round(_u(rng, -TC_EXIT_AGE_JITTER_S, TC_EXIT_AGE_JITTER_S), 3)
    r = 0.014  # lab_thermal.yaml densetone.diameter / 2
    cx, cy = T["dish"]["xy"]
    p["ball"] = {"offset_xy": off, "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "mass_kg": m if full else None, "static_mu": None, "dynamic_mu": None,
                 "size": "d25", "exit_age_offset_s": age,
                 # where the episode stage authors it = where apply() drops it (tc_setup: dish floor + r + 0.5 mm)
                 "lab_xyz": [round(cx + off[0], 5), round(cy + off[1], 5), round(TC_DISH_FLOOR_Z + r + 0.0005, 5)]}
    hb, cct, fl = _u(rng, 0.6, 1.4), _u(rng, 4000, 6500), _u(rng, 0.5, 1.5)
    p["light"] = {"highbay_scale": round(hb, 4) if full else 1.0, "cct_k": round(cct, 1) if full else 5000.0,
                  "fill_scale": round(fl, 4) if full else 1.0}
    jit = full and p["split"] != "holdout"
    cams = {"praxis_top": {"dpos": _clipped_normal(rng, 0.010, 0.02, 3), "drot_deg": _clipped_normal(rng, 1.0, 2.0, 3)}}
    for c in ("praxis_wrist_l", "praxis_wrist_r"):
        cams[c] = {"dpos": _clipped_normal(rng, 0.0015, 0.003, 3), "drot_deg": _clipped_normal(rng, 0.5, 1.0, 3)}
    p["cams"] = cams if jit else {c: {"dpos": [0, 0, 0], "drot_deg": [0, 0, 0]} for c in cams}
    p["distractors"] = []
    p["server"] = {"base_stage": T["base_stage"], "env": dict(T["env"])}
    return p


def sample(task: str, seed: int, level: int = 1) -> dict:
    """The episode's randomization (pure function of task, seed, level). level 0 = nominal scene (only the ball's
    spot and orientation vary, as in the GPU gate); 1 = full DR without distractors; 2 = + distractors."""
    if task == "P6":
        return _sample_p6(task, seed, level)
    if TASKS[task].get("tier") == "T3":
        return _sample_t3(task, seed, level)
    if task != "T1":
        return _sample_t2(task, seed, level)
    T = TASKS[task]
    rng = np.random.default_rng([int(seed), int(hashlib.md5(task.encode()).hexdigest()[:8], 16), int(level)])
    p: dict = {"task": task, "phase": T["phase"], "seed": int(seed), "split": split_of(int(seed)), "level": int(level),
               "prompt": T["prompt"], "start": T["start"]}
    full = level >= 1
    cx, cy = T["cart"]["xy"]
    p["cart"] = {"xy": [round(cx + (_u(rng, -0.015, 0.015) if full else 0), 5), round(cy + (_u(rng, -0.015, 0.015) if full else 0), 5)],
                 "yaw_deg": round(T["cart"]["yaw_deg"] + (_u(rng, -1.5, 1.5) if full else 0), 4)}
    dx, dy = T["dish"]["xy"]
    a, r = _u(rng, 0, 2 * math.pi), 0.012 * math.sqrt(rng.random())
    p["dish"] = {"xy": [round(dx + (r * math.cos(a) if full else 0), 5), round(dy + (r * math.sin(a) if full else 0), 5)],
                 "yaw_deg": round(_u(rng, 0, 360) if full else 0.0, 3), "z": T["dish"]["z"]}
    bx, by = T["boat"]["xy"]
    p["boat"] = {"xy": [round(bx + (_u(rng, -0.010, 0.010) if full else 0), 5), round(by + (_u(rng, -0.004, 0.004) if full else 0), 5)],
                 "yaw_deg": round(T["boat"]["yaw_deg"] + (_u(rng, -3, 3) if full else 0), 3), "z": T["boat"]["z"]}
    ang, rad = _u(rng, 0, 2 * math.pi), 0.026 * math.sqrt(rng.random())
    mu_s = round(_u(rng, 0.31, 0.41), 4) if full else 0.36
    p["ball"] = {"offset_xy": [round(rad * math.cos(ang), 5), round(rad * math.sin(ang), 5)], "quat_xyzw": [round(v, 6) for v in _quat(rng)],
                 "mass_kg": round(_u(rng, 0.0245, 0.0275), 5) if full else None, "static_mu": mu_s if full else None,
                 "dynamic_mu": round(0.92 * mu_s, 4) if full else None, "size": "d25"}
    p["light"] = {"highbay_scale": round(_u(rng, 0.6, 1.4), 4) if full else 1.0, "cct_k": round(_u(rng, 4000, 6500), 1) if full else 5000.0,
                  "fill_scale": round(_u(rng, 0.5, 1.5), 4) if full else 1.0}
    # camera jitter is a TRAINING augmentation: hold-out (and chaos) episodes use the nominal Praxis views (agreed with
    # praxis-train); the draws still happen so every other param of a seed is the same either way
    jit = full and p["split"] != "holdout"
    p["cams"] = {"praxis_top": {"dpos": _clipped_normal(rng, 0.010, 0.02, 3) if full else [0, 0, 0],
                                "drot_deg": _clipped_normal(rng, 1.0, 2.0, 3) if full else [0, 0, 0]}}
    for c in ("praxis_wrist_l", "praxis_wrist_r"):
        p["cams"][c] = {"dpos": _clipped_normal(rng, 0.0015, 0.003, 3) if full else [0, 0, 0],
                        "drot_deg": _clipped_normal(rng, 0.5, 1.0, 3) if full else [0, 0, 0]}
    if not jit:
        p["cams"] = {c: {"dpos": [0, 0, 0], "drot_deg": [0, 0, 0]} for c in p["cams"]}
    p["distractors"] = []
    if level >= 2 and DISTRACTOR_SPOTS_T1:
        k = int(rng.integers(0, 3))
        spots = rng.permutation(len(DISTRACTOR_SPOTS_T1))[:k]
        names = list(DISTRACTORS)
        for i, s in enumerate(spots):
            sx, sy = DISTRACTOR_SPOTS_T1[int(s)]
            p["distractors"].append({"name": f"distractor_{i}", "asset": names[int(rng.integers(0, len(names)))],
                                     "xy": [round(sx + _u(rng, -0.01, 0.01), 5), round(sy + _u(rng, -0.01, 0.01), 5)],
                                     "yaw_deg": round(_u(rng, 0, 360), 2)})
    p["server"] = {"base_stage": T["base_stage"], "env": dict(T["env"])}
    return p


# ---------------------------------------------------------------------------------------------- the episode stage
def _rel(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(path, start)


def _custom_layer_data(base: Path) -> str:
    """The base stage's ``customLayerData = {...}`` block, verbatim. The server applies the ROOT layer's
    renderSettings (lab-world's physical-camera exposure: serve_lab.LabIsaacBackend.start), so the episode layer
    must carry it or every camera renders at Kit's default exposure (far too dark)."""
    txt = base.read_text()
    i = txt.find("customLayerData = {")
    if i < 0 or i > txt.find("\n)\n"):
        return ""
    j, depth = txt.index("{", i), 0
    for k in range(j, len(txt)):
        depth += {"{": 1, "}": -1}.get(txt[k], 0)
        if depth == 0:
            return "    " + txt[i:k + 1] + "\n"
    return ""


def stage_text(params: dict, stage_path: Path, overrides: dict | None = None) -> str:
    """The episode's USD layer: sublayers the task's base stage and overrides only what the params vary. Every
    override is a pre-sim scene setup (the cart rolled up, the dish / boat set down, the room's light, the ball
    taken from the carton); nothing is changed while the robot runs. ``overrides`` (chaos suite) may replace any
    key of params (e.g. a different ball size, a surface friction)."""
    p = {**params, **(overrides or {})}
    base = ROOT / p["server"]["base_stage"]
    sub = _rel(base, stage_path.parent)
    L = []
    L.append("#usda 1.0\n(\n" + _custom_layer_data(base) + "    defaultPrim = \"World\"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    upAxis = \"Z\"\n")
    L.append(f"    doc = \"praxis-data episode stage: {p['task']} seed {p['seed']} level {p['level']} (learning/data/randomize.py)\"\n")
    L.append(f"    subLayers = [\n        @{sub}@\n    ]\n)\n\n")
    L.append("over \"World\"\n{\n")
    c = p["cart"]
    L.append(f"    over \"Bench\"\n    {{\n        double3 xformOp:translate = ({c['xy'][0]}, {c['xy'][1]}, 0)\n        float xformOp:rotateZ = {c['yaw_deg']}\n    }}\n\n")
    L.append("    over \"Props\"\n    {\n")
    T = TASKS[p["task"]]
    for key, prim in T["props"]:  # the props the task's DR places (T1: dish, boat; P1: carton, dish; P2/P7: dish)
        d = p[key]
        L.append(f"        over \"{prim}\"\n        {{\n            double3 xformOp:translate = ({d['xy'][0]}, {d['xy'][1]}, {d['z']})\n            float xformOp:rotateZ = {d['yaw_deg']}\n        }}\n\n")
    bl = p.get("ball")
    if T.get("ball_prop") and bl:  # the ball's size / mass / friction (P1 picks the carton's own balls: no ball params)
        ball_meta = f" (\n            variants = {{\n                string size = \"{bl.get('size', 'd25')}\"\n            }}\n        )" if bl.get("size", "d25") != "d25" else ""
        L.append(f"        over \"{T['ball_prop']}\"{ball_meta}\n        {{\n")
        if bl.get("lab_xyz"):  # T3: the ball authored where apply() puts it (on the boat floor, following the boat's DR)
            q = bl["quat_xyzw"]
            L.append(f"            double3 xformOp:translate = ({bl['lab_xyz'][0]}, {bl['lab_xyz'][1]}, {bl['lab_xyz'][2]})\n"
                     f"            quatf xformOp:orient = ({q[3]}, {q[0]}, {q[1]}, {q[2]})\n")
        if bl.get("mass_kg"):
            L.append(f"            float physics:mass = {bl['mass_kg']}\n")
        if bl.get("static_mu") is not None:
            L.append(f"            over \"Looks\"\n            {{\n                over \"denstone57\"\n                {{\n"
                     f"                    float physics:dynamicFriction = {bl['dynamic_mu']}\n                    float physics:staticFriction = {bl['static_mu']}\n"
                     "                }\n            }\n")
        L.append("        }\n")
    for dd in p.get("distractors", []):
        asset = _rel(ROOT / DISTRACTORS[dd["asset"]], stage_path.parent)
        z = dd.get("z", 0.865)
        L.append(f"\n        def Xform \"{dd['name']}\" (\n            prepend references = @{asset}@\n        )\n        {{\n"
                 f"            double3 xformOp:translate = ({dd['xy'][0]}, {dd['xy'][1]}, {z})\n            float xformOp:rotateZ = {dd['yaw_deg']}\n"
                 "            uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateZ\"]\n        }\n")
    L.append("    }\n\n")
    li = p["light"]
    hb, fl = LIGHT_BASE["highbay"], LIGHT_BASE["fill"]
    L.append("    over \"Lab\"\n    {\n        over \"Lights\"\n        {\n            over \"highbay_1\"\n            {\n                over \"emitter\"\n                {\n"
             f"                    float inputs:colorTemperature = {li['cct_k']}\n                    float inputs:intensity = {round(hb['intensity'] * li['highbay_scale'], 2)}\n"
             "                }\n            }\n        }\n\n")
    L.append("        over \"Anchors\"\n        {\n            over \"surface_lab_coat\"\n            {\n                over \"Lights\"\n                {\n"
             f"                    over \"showcase_fill\"\n                    {{\n                        float inputs:intensity = {round(fl['intensity'] * li['fill_scale'], 3)}\n"
             "                    }\n                }\n            }\n        }\n")
    for extra in p.get("stage_extra", []):  # chaos: raw extra overs inside /World/Lab (e.g. a bench surface material)
        L.append(extra)
    L.append("    }\n}\n")
    return "".join(L)


def server_spec(params: dict, out_dir: str | Path, overrides: dict | None = None) -> dict:
    """Write the episode stage under ``out_dir`` and return {"stage": <path>, "env": {...}} for the server (re)start.
    The path is relative to the repo root when out_dir is inside the repo tree (e.g. learning/data/_gen), else
    absolute (e.g. ~/praxis-data/_gen on a box, outside the tree box.sh sync --delete's)."""
    out = Path(out_dir).expanduser()
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{params['task']}_s{params['seed']}_l{params['level']}" + (f"_{overrides['chaos']}" if overrides and overrides.get("chaos") else "")
    path = out / f"ep_{tag}.usda"
    path.write_text(stage_text(params, path, overrides))
    env = dict(params["server"]["env"])
    if overrides and overrides.get("env"):
        env.update(overrides["env"])
    try:
        stage = str(path.relative_to(ROOT))
    except ValueError:
        stage = str(path)
    return {"stage": stage, "env": env}


# ---------------------------------------------------------------------------------------------- runtime setup
RENDER_SCALE = 2  # Praxis views render at 832x520 (RTX disables post-AA below 300 px) and are downsampled to 416x260


def praxis_cameras_jittered(bench, params: dict, scale: int = RENDER_SCALE) -> list[str]:
    """Add the three Praxis-calibrated views (openyam_bench.policies.praxis.rig) with the episode's extrinsic
    jitter (a perturbation in each camera's own optical frame). Same intrinsics as the rig (16:10, Runway's
    calibration) rendered at ``scale`` x 416x260; the recorder / Praxis client resize to 416x260. Call before
    bench.sim.reset."""
    from openyam_bench.geometry import Pose
    from openyam_bench.policies.praxis.rig import RigFrame, praxis_cameras

    def rotvec_R(v):
        th = float(np.linalg.norm(v))
        if th < 1e-12:
            return np.eye(3)
        k = np.asarray(v, float) / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

    frame = RigFrame.from_description(bench.description)
    have = set(getattr(bench.cameras, "names", []))
    names = []
    for name, kw in praxis_cameras(frame, bench.description).items():
        j = params.get("cams", {}).get(name, {"dpos": [0, 0, 0], "drot_deg": [0, 0, 0]})
        T = Pose.from_list(kw["pose"]).matrix
        dT = np.eye(4)
        dT[:3, :3] = rotvec_R(np.radians(j["drot_deg"]))
        dT[:3, 3] = j["dpos"]
        kw = dict(kw, pose=Pose.from_matrix(T @ dT).to_list(), width=kw["width"] * scale, height=kw["height"] * scale,
                  fx=kw["fx"] * scale, fy=kw["fy"] * scale, cx=kw["cx"] * scale, cy=kw["cy"] * scale)
        if name not in have:
            bench.cameras.add(name, **kw)
        names.append(name)
    return names


def apply(bench, task, params: dict) -> dict:
    """Runtime scenario setup after ``bench.sim.reset(seed, home=False)`` (the task's own setup(), with the params):
    T1: _apply_t1; P1: _apply_carton (carton.setup); P2 / P7: _apply_balance (balance.setup). Every setup ends with a
    0.5 s settle check of what the DR placed (start drift; a placement that collided with the clutter shows up there and
    record_ep flags the episode: setup_ok)."""
    tid = params.get("task", "T1")
    if tid == "P1":
        return _apply_carton(bench, task, params)
    if tid in ("P2", "P7"):
        return _apply_balance(bench, task, params)
    if tid in ("P4b", "P4c"):
        return _apply_furnace(bench, task, params)
    if tid == "P5":
        return _apply_unload(bench, task, params)
    if tid == "P6":
        return _apply_thermal(bench, task, params)
    return _apply_t1(bench, task, params)


def _lab_pos_fn(bench):
    from openyam_bench.geometry import Pose

    S_W = Pose.from_list(bench.description.stage_from_world).matrix

    def lab_pos(name):
        try:
            return (S_W @ np.array([*bench.world[name].pose.position, 1.0]))[:3]
        except Exception:  # noqa: BLE001
            return None

    return lab_pos


def _drift(before: dict, after: dict) -> dict:
    return {n: (None if before.get(n) is None or after.get(n) is None else round(1e3 * float(np.linalg.norm(after[n] - before[n])), 2)) for n in before}


def _apply_carton(bench, task, params: dict) -> dict:
    """P1 = robots/lab_autonomy/carton.setup: arms at Anvil's ready pose (sim.reset(seed, home=True), 4 steps), then
    the ground-truth snapshots the score uses (task.gt_initial: the carton's free balls; task.props0: every prop's start
    pose). Here a 0.5 s settle (120 steps) comes before the snapshots: the start drift of the dish and the open carton
    body (its machine frame carton/aff_pick_area) says whether the placement collided; the free balls' settle is
    reported (they nest <= ~0.7 mm into their pockets)."""
    bench.sim.reset(int(params["seed"]), home=True)
    bench.sim.step(4)
    lab_pos = _lab_pos_fn(bench)
    carton = task.cc["machine"]

    def snap():
        b = task.gt_balls()  # also sets task._gt_carton (the carton body's live frame)
        return {"sample_dish": lab_pos("sample_dish"), carton: getattr(task, "_gt_carton", None)}, b

    before, b0 = snap()
    bench.sim.step(120)
    after, b1 = snap()
    balls = [float(np.linalg.norm(b1[k] - b0[k])) for k in b1 if k in b0]
    task._gt_carton0 = None  # the score's carton-moved reference = this settled start
    task.gt_initial = task.gt_balls()
    task.props0 = {p.name: np.asarray(p.pose.position, float) for p in bench.world.list()}
    return {"start": "anvil_home", "start_lab": {n: (None if v is None else np.round(v, 4).tolist()) for n, v in after.items()},
            "setup_drift_mm": _drift(before, after), "balls_gt": len(task.gt_initial), "props": len(task.props0),
            "carton_balls_settle_max_mm": round(1e3 * max(balls), 2) if balls else None}


def _apply_balance(bench, task, params: dict) -> dict:
    """P2 / P7 = robots/lab_autonomy/balance.setup (arms at the scenario's start pose LAB_START_Q from the server): the
    ball lies in its dish at the params' spot (balance.setup: +-15 mm from the dish centre; here at any orientation),
    put on the dish floor as T1 does (run_transfer.place_prop), then the 0.5 s settle check of the dish and the ball."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    bench.sim.step(4)
    cfg = task.cfg
    name = cfg["densetone"]["prop"]
    r = cfg["densetone"]["diameter"] / 2
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
    cx, cy = params["dish"]["xy"]
    ox, oy = params["ball"]["offset_xy"]
    floor_z = params["dish"]["z"] + DISH_FLOOR  # the dish floor's top (carton.score / the balance stage: ball z = dish z + 16.5 mm)
    p0 = (W_S @ np.array([cx + ox, cy + oy, floor_z + r + 0.001, 1.0]))[:3]
    place_prop(bench, name, [*p0.tolist(), *params["ball"]["quat_xyzw"]])
    if params["ball"].get("mass_kg"):  # the score's "true" mass is THIS ball's (lab_balance.yaml true_mass_g = the nominal 26.023 g)
        task.cfg["balance"]["true_mass_g"] = round(1e3 * float(params["ball"]["mass_kg"]), 3)
    lab_pos = _lab_pos_fn(bench)
    names = ["sample_dish", name]
    before = {n: lab_pos(n) for n in names}
    bench.sim.step(120)
    after = {n: lab_pos(n) for n in names}
    info = {"start": "tucked (LAB_START_Q)", "ball_start_lab": [round(cx + ox, 4), round(cy + oy, 4)],
            "true_mass_g": task.cfg["balance"].get("true_mass_g"),
            "start_lab": {n: (None if v is None else np.round(v, 4).tolist()) for n, v in after.items()}, "setup_drift_mm": _drift(before, after)}
    try:
        info["ball_lab_start"] = np.round(task.lab_pose_ball(), 4).tolist()
    except Exception:  # noqa: BLE001
        pass
    return info


def _apply_furnace(bench, task, params: dict) -> dict:
    """P4b / P4c = robots/lab_autonomy/furnace_loop.main's setup() for 'P4b_A' / 'P4c' (arms tucked from LAB_START_Q):
    the densetone at a random spot on the boat floor (the boat's live floor centre task.gt_boat() + the params' offset,
    r + 2 mm above it, the params' orientation; run_transfer.place_prop), the 301 programmed by the lab (preset_setpoint:
    machine.set setpoint_c / ramp_rate_c_per_min), then the 0.5 s settle check: the boat, the ball and (P4c) the door,
    which must stay at its hand-over lift on its stick-slip hold (furnace-2: 0.7-0.9 mm settle)."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    cfg, fc = task.cfg, task.fc
    name, r = cfg["densetone"]["prop"], cfg["densetone"]["diameter"] / 2
    S_W = Pose.from_list(bench.description.stage_from_world).matrix
    W_S = np.linalg.inv(S_W)
    floor_lab = (S_W @ np.array([*task.gt_boat(), 1.0]))[:3]  # the boat's floor centre (its live ball-site frames)
    ox, oy = params["ball"]["offset_xy"]
    p0 = (W_S @ np.array([floor_lab[0] + ox, floor_lab[1] + oy, floor_lab[2] + r + 0.002, 1.0]))[:3]
    place_prop(bench, name, [*p0.tolist(), *params["ball"]["quat_xyzw"]])
    if fc.get("preset_setpoint"):  # the lab programmed the 301 (it keeps its program through power-off)
        task._req("machine.set", id=fc["machine"], name="setpoint_c", value=float(fc["setpoint_c"]))
        if fc.get("ramp_rate_c_per_min"):
            task._req("machine.set", id=fc["machine"], name="ramp_rate_c_per_min", value=float(fc["ramp_rate_c_per_min"]))
    lab_pos0 = _lab_pos_fn(bench)

    def lab_pos(n):  # the boat is a machine (no bench.world entry): its floor centre from its live ball-site frames
        if n == task.bc["prop"]:
            g = task.gt_boat()
            return None if g is None else (S_W @ np.array([*g, 1.0]))[:3]
        return lab_pos0(n)

    names = [task.bc["prop"], name]
    before = {n: lab_pos(n) for n in names}
    door0 = task.joint("door_lift")
    bench.sim.step(120)
    after = {n: lab_pos(n) for n in names}
    door1 = task.joint("door_lift")
    drift = _drift(before, after)
    drift["furnace_door"] = round(1e3 * abs(door1 - door0), 2)
    info = {"start": "tucked (LAB_START_Q)", "ball_offset_mm": [round(1e3 * ox, 1), round(1e3 * oy, 1)],
            "boat_floor_lab": np.round(floor_lab, 4).tolist(), "door_lift_start": round(door1, 4),
            "setpoint_c": fc["setpoint_c"], "ramp_rate_c_per_min": fc.get("ramp_rate_c_per_min"), "preset_setpoint": bool(fc.get("preset_setpoint")),
            "start_lab": {n: (None if v is None else np.round(v, 4).tolist()) for n, v in after.items()}, "setup_drift_mm": drift}
    return info


def _apply_unload(bench, task, params: dict) -> dict:
    """P5 = robots/lab_autonomy/furnace_unload._setup (arms tucked from LAB_START_Q; no 301 programming there): the
    densetone at the params' spot on the boat floor (the boat's live floor centre task.gt_boat() + offset, r + 2 mm above
    it, the params' orientation; run_transfer.place_prop), then the 0.5 s settle check of the boat, the ball and the shut
    door (P4c's end after the cool-down)."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    cfg = task.cfg
    name, r = cfg["densetone"]["prop"], cfg["densetone"]["diameter"] / 2
    S_W = Pose.from_list(bench.description.stage_from_world).matrix
    W_S = np.linalg.inv(S_W)
    floor_lab = (S_W @ np.array([*task.gt_boat(), 1.0]))[:3]
    ox, oy = params["ball"]["offset_xy"]
    p0 = (W_S @ np.array([floor_lab[0] + ox, floor_lab[1] + oy, floor_lab[2] + r + 0.002, 1.0]))[:3]
    place_prop(bench, name, [*p0.tolist(), *params["ball"]["quat_xyzw"]])
    lab_pos0 = _lab_pos_fn(bench)

    def lab_pos(n):  # the boat is a machine (no bench.world entry): its floor centre from its live ball-site frames
        if n == task.bc["prop"]:
            g = task.gt_boat()
            return None if g is None else (S_W @ np.array([*g, 1.0]))[:3]
        return lab_pos0(n)

    names = [task.bc["prop"], name]
    before = {n: lab_pos(n) for n in names}
    door0 = task.joint("door_lift")
    bench.sim.step(120)
    after = {n: lab_pos(n) for n in names}
    door1 = task.joint("door_lift")
    drift = _drift(before, after)
    drift["furnace_door"] = round(1e3 * abs(door1 - door0), 2)
    return {"start": "tucked (LAB_START_Q)", "after": "P4c cool-down (fresh server: door shut, chamber at ambient)",
            "ball_offset_mm": [round(1e3 * ox, 1), round(1e3 * oy, 1)], "boat_floor_lab": np.round(floor_lab, 4).tolist(),
            "door_lift_start": round(door1, 4),
            "start_lab": {n: (None if v is None else np.round(v, 4).tolist()) for n, v in after.items()}, "setup_drift_mm": drift}


def station_frames(task, spec: dict) -> dict:
    """Live body frames (machine.list affordance origins, bench world; physics views, live under GPU) of the machines in
    ``spec`` {key: [machine id, affordance suffix]}; None for a machine / affordance the server does not list."""
    ms = task._req("machine.list")
    out = {}
    for key, (mid, aff) in spec.items():
        m = next((x for x in ms if x["id"] == mid), None)
        T = None if m is None else next((a["T_world"] for k, a in m["affordances"].items() if k.endswith(aff)), None)
        out[key] = None if T is None else np.asarray(T, float)[:3, 3]
    return out


def thermal_ball_lab_xyz(params: dict) -> list[float]:
    """P6's ball spot (lab): ``lab_xyz`` as sampled (= dish centre + offset_xy, rounded), unless ``offset_xy`` was changed
    after sampling (a lab-day carry, learning.eval.labday.carry_params 'dish_ball' P7 -> P6, writes offset_xy only): then
    dish centre + offset_xy. Sampled params give lab_xyz unchanged (bit for bit)."""
    x, y, z = params["ball"]["lab_xyz"]
    cx, cy = TASKS[params["task"]]["dish"]["xy"]
    ox, oy = params["ball"]["offset_xy"]
    if abs(cx + ox - x) > 1e-4 or abs(cy + oy - y) > 1e-4:
        x, y = round(cx + ox, 5), round(cy + oy, 5)
    return [x, y, z]


def _apply_thermal(bench, task, params: dict) -> dict:
    """P6 = robots/lab_autonomy/thermal.tc_setup (arms tucked from LAB_START_Q): the ball in its dish at the params' spot
    (dish centre + offset, the dish floor + r + 0.5 mm, identity orientation; run_transfer.place_prop), 120 steps (tc_setup's
    settle, measured here as the start drift of the dish, the reader and the ball), then its thermal state written on the
    prop (prop.set temperature_c = exit_temp_c, temperature_t0 = now - (exit_age_s + the params' offset)), as tc_setup.
    Also snapshots the station frames (TASKS['P6'] station_frames / station_info_frames) for record_ep's machine_ok."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    T = TASKS[params["task"]]
    pc, name = task.pc, task.cfg["densetone"]["prop"]
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
    x, y, z = thermal_ball_lab_xyz(params)
    p0 = (W_S @ np.array([x, y, z, 1.0]))[:3]  # = task.lab(dish centre + offset, dish_floor_z + r + 0.5 mm)
    place_prop(bench, name, [*p0.tolist(), *params["ball"]["quat_xyzw"]])
    lab_pos = _lab_pos_fn(bench)
    names = ["sample_dish", pc["prop"], name]
    before = {n: lab_pos(n) for n in names}
    bench.sim.step(120)
    after = {n: lab_pos(n) for n in names}
    age = float(pc["exit_age_s"]) + float(params["ball"].get("exit_age_offset_s", 0.0))
    r0 = task._req("prop.set", prop=name, name="temperature_c", value=float(pc["exit_temp_c"]))
    t_now = float(r0["t"])
    task._req("prop.set", prop=name, name="temperature_t0", value=t_now - age)
    task.note("setup", caption=f"P5 hand-off (scenario): ball out of the furnace at {pc['exit_temp_c']:.0f} C, {age:.0f} s ago",
              exit_temp_c=pc["exit_temp_c"], exit_age_s=round(age, 1))
    spec = {**T.get("station_frames", {}), **T.get("station_info_frames", {})}
    task._praxis_frames0 = station_frames(task, spec)
    info = {"start": "tucked (LAB_START_Q)", "ball_offset_mm": [round(1e3 * v, 1) for v in params["ball"]["offset_xy"]],
            "exit_temp_c": pc["exit_temp_c"], "exit_age_s": round(age, 1),
            "start_lab": {n: (None if v is None else np.round(v, 4).tolist()) for n, v in after.items()}, "setup_drift_mm": _drift(before, after),
            "station_frames0": {k: (None if v is None else np.round(v, 4).tolist()) for k, v in task._praxis_frames0.items()}}
    try:
        info["ball_lab"] = task.to_lab(bench.world[name].pose.position).round(4).tolist()
    except Exception:  # noqa: BLE001
        pass
    return info


def machine_shifts(task_id: str, task, gt: dict) -> tuple[dict, dict]:
    """(gated, info) station shifts in mm at the end of the episode, for record_ep's machine_ok (TASKS max_machine_shift_mm).
    P4b / P4c: the GT score's furnace_shift_mm / bench_shift_mm. P5: the GT score's station_moved_mm {furnace, bench}
    (None for both when the score had no station frames). P6: measured here, the live frames now vs _apply_thermal's
    snapshot; a gated machine the server did not list at the start (a static part of the lab) is left out and named in
    info['absent']; one listed at the start but not now -> None (fails the gate)."""
    T = TASKS[task_id]
    if task_id in ("P4b", "P4c"):
        return {k: gt.get(k) for k in ("furnace_shift_mm", "bench_shift_mm")}, {}
    if T.get("machine_shift_gt"):
        mv = gt.get(T["machine_shift_gt"]) or {}
        return {k: mv.get(k) for k in T["machine_shift_keys"]}, {}
    f0 = getattr(task, "_praxis_frames0", None) or {}
    gate_spec, info_spec = T.get("station_frames", {}), T.get("station_info_frames", {})
    try:
        now = station_frames(task, {**gate_spec, **info_spec})
    except Exception as e:  # noqa: BLE001
        return {k: None for k in gate_spec}, {"error": repr(e)}

    def mm(k):
        return None if f0.get(k) is None or now.get(k) is None else round(1e3 * float(np.linalg.norm(now[k] - f0[k])), 2)

    absent = [k for k in gate_spec if k in f0 and f0[k] is None]
    gated = {k: mm(k) for k in gate_spec if k not in absent}
    info = {k: mm(k) for k in info_spec}
    if absent:
        info["absent"] = absent
    return gated, info


DISH_FLOOR = 0.002  # sample_dish (Corning 3160-152): floor top 2 mm above its base (lab_autonomy.carton.CartonPick.score)


def _apply_t1(bench, task, params: dict) -> dict:
    """T1 (P4a): the ball put on the dish floor (as the harness did in the GPU campaign, run_transfer.place_prop), then
    a 0.5 s settle check of the dish / boat / ball."""
    from openyam_bench.geometry import Pose
    from lab_autonomy.run_transfer import place_prop

    cfg = task.cfg
    r = cfg["densetone"]["diameter"] / 2
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)  # lab (stage) -> bench world
    S_W = np.linalg.inv(W_S)
    floor_z = cfg["randomize"]["fixture_floor_z"] - 0.865 + params["dish"]["z"]
    cx, cy = params["dish"]["xy"]
    ox, oy = params["ball"]["offset_xy"]
    p0 = (W_S @ np.array([cx + ox, cy + oy, floor_z + r + 0.001, 1.0]))[:3]
    place_prop(bench, cfg["densetone"]["prop"], [*p0.tolist(), *params["ball"]["quat_xyzw"]])

    def lab_pos(name):
        try:
            return (S_W @ np.array([*bench.world[name].pose.position, 1.0]))[:3]
        except Exception:  # noqa: BLE001
            return None

    names = ["sample_dish", "alumina_boat_crucible", cfg["densetone"]["prop"]]
    before = {n: lab_pos(n) for n in names}
    bench.sim.step(120)
    after = {n: lab_pos(n) for n in names}
    drift = {n: (None if before[n] is None or after[n] is None else round(1e3 * float(np.linalg.norm(after[n] - before[n])), 2)) for n in names}
    return {"ball_start_lab": [round(cx + ox, 4), round(cy + oy, 4)],
            "start_lab": {n: (None if after[n] is None else np.round(after[n], 4).tolist()) for n in names},
            "setup_drift_mm": drift}


def holdout(task: str, n: int, level: int = 1) -> list[dict]:
    """The hold-out set: seeds HOLDOUT_SEEDS[0] .. +n-1, full params each."""
    return [sample(task, HOLDOUT_SEEDS[0] + i, level) for i in range(n)]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="print / write randomization params")
    ap.add_argument("task", nargs="?", default="T1")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--holdout", type=int, default=0, help="write learning/data/holdout/<tier>_<phase>.json (T1_P4a, T2_P1, ...) with N entries")
    a = ap.parse_args()
    if a.holdout:
        T = TASKS[a.task]
        out = ROOT / "learning/data/holdout" / f"{T.get('tier', a.task)}_{T['phase']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = {"task": a.task, "tier": T.get("tier", a.task), "phase": T["phase"], "level": a.level, "prompt": T["prompt"],
               "rule": f"hold-out seeds {HOLDOUT_SEEDS[0]}..{HOLDOUT_SEEDS[1]} (this file: the first {a.holdout}); training seeds "
                       f"{TRAIN_SEEDS[0]}..{TRAIN_SEEDS[1]}; dev seeds {DEV_SEEDS[0]}..{DEV_SEEDS[1]} never trained on. params = "
                       "learning.data.randomize.sample(task, seed, level); apply with server_spec() + apply().",
               "generator": "learning/data/randomize.py", "episodes": holdout(a.task, a.holdout, a.level)}
        out.write_text(json.dumps(doc, indent=1))
        print(out)
    else:
        print(json.dumps(sample(a.task, a.seed, a.level), indent=1))
