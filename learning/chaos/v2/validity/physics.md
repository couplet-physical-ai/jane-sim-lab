# chaos v2 validity: family "physics"

Scripted teacher (lab_autonomy) on dev seeds 900020-900049 (hold-out entries' params), GPU PhysX, a fresh server per episode; wave 2 on vla-bench-u2-3 (code at the commit of this file), wave-1 rows (run v2scene_a, vla-bench-2) kept as extra information. Valid = the episode ran to the end without harness errors (`valid`, no `infra:`), no `sim_blowup`, the perturbation fired and is visible / measurable, ground truth was computed, and the task stayed physically possible. The scripted outcome is information only: nothing was tuned on it.

Every scenario of these families fires at setup: the stage layer / params are pre-sim, and the door, ball re-placement and tare actions run in `setup` (after randomize.apply, before the policy clock starts). `fired at` is the sim time of that setup.

## Frozen-suite cells (suite.py --list)

| scenario | task | seed | run | valid | fired at (sim s) | scripted outcome | evidence / notes |
|---|---|---|---|---|---|---|---|
| v2:ball_friction_extreme | P1 | 900037 | v2spw2_a | yes | 0.525 | success | stage layer: denstone_carton_open/denstone57 static 1.0017 dynamic 0.9016 combine max (mode high); video v2spw2_a/P1/v2_ball_friction_extreme/scripted/s900037/episode.mp4  |
| v2:ball_friction_extreme | P4a | 900036 | v2spw2_a | yes | 0.521 | success | stage layer: densetone/denstone57 static 1.2038 dynamic 1.0834 combine max (mode high); video v2spw2_a/P4a/v2_ball_friction_extreme/scripted/s900036/episode.mp4  |
| v2:ball_friction_extreme | P4a | 900029 | v2scene_a | yes | 0.533 | success | stage layer: densetone/denstone57 static 1.1059 dynamic 0.9953 combine max (mode high); video v2scene_a/P4a/v2_ball_friction_extreme/scripted/s900029/episode.mp4 <br>wave-1 run (vla-bench-2, earlier code) |
| v2:ball_friction_extreme | P7 | 900038 | v2spw2_a | yes | 0.533 | success | stage layer: densetone/denstone57 static 0.0547 dynamic 0.0492 combine min (mode low); video v2spw2_a/P7/v2_ball_friction_extreme/scripted/s900038/episode.mp4  |
| v2:ball_mass | P2 | 900039 | v2spw2_a | yes | 0.533 | success | stage physics:mass 0.066725 kg (x2.5 of 0.02669); video v2spw2_a/P2/v2_ball_mass/scripted/s900039/episode.mp4; measured: the balance read 66.725 g = GT true mass (x2.5 of 26.69 g)  |
| v2:ball_mass | P5 | 900040 | v2spw2_a | yes | 0.55 | success | stage physics:mass 0.01062 kg (x0.4 of 0.02655); video v2spw2_a/P5/v2_ball_mass/scripted/s900040/episode.mp4  |
| v2:ball_mass | P6 | 900041 | v2spw2_a | yes | 0.517 | success | stage physics:mass 0.010972 kg (x0.4 of 0.02743); video v2spw2_a/P6/v2_ball_mass/scripted/s900041/episode.mp4  |
| v2:ball_size_large | P2 | 900043 | v2spw2_a | yes | 0.812 | fail: gt_fail:ball_in_dish_end | ball re-placed for d=0.03175 m at lab [1.9517, 3.6747, 0.8689]; stage variant d32, mass 0.039701 kg; video v2spw2_a/P2/v2_ball_size_large/scripted/s900043/episode.mp4; measured: the balance read 39.701 g = GT true mass of the d32 ball <br>routine: ball back in the dish (pole camera): approach: real meshes -6.0 mm from the balance / lab; routine weighed correctly, then its return to the dish failed ('approach: real meshes -6.0 mm from the balance'); the ball was left on the pan |
| v2:ball_size_large | P4a | 900042 | v2spw2_a | yes | 0.783 | success | ball re-placed for d=0.03175 m at lab [-2.4444, 0.1167, 0.8839]; stage variant d32, mass 0.037777 kg; video v2spw2_a/P4a/v2_ball_size_large/scripted/s900042/episode.mp4  |
| v2:ball_size_large | P4a | 900031 | v2scene_a | yes | 0.787 | success | ball re-placed for d=0.03175 m at lab [-2.454, 0.1324, 0.8839]; stage variant d32, mass 0.0361 kg; video v2scene_a/P4a/v2_ball_size_large/scripted/s900031/episode.mp4 <br>wave-1 run (vla-bench-2, earlier code) |
| v2:ball_size_large | P7 | 900044 | v2spw2_a | yes | 0.804 | success | ball re-placed for d=0.03175 m at lab [1.9769, 3.6861, 0.8689]; stage variant d32, mass 0.038987 kg; video v2spw2_a/P7/v2_ball_size_large/scripted/s900044/episode.mp4; measured: the balance read 38.987 g = GT true mass of the d32 ball; ball re-placed in the dish for d 31.75 mm  |
| v2:boat_heavy | P4b | 900045 | v2spw2_a | yes | 0.533 | success | stage layer: boat body mass 0.623501 kg, inertia [0.000792332, 0.000792332, 0.001478592]; video v2spw2_a/P4b/v2_boat_heavy/scripted/s900045/episode.mp4  |
| v2:boat_heavy | P4c | 900046 | v2spw2_a | yes | 0.525 | success | stage layer: boat body mass 0.623501 kg, inertia [0.000792332, 0.000792332, 0.001478592]; video v2spw2_a/P4c/v2_boat_heavy/scripted/s900046/episode.mp4  |
| v2:boat_heavy | P5 | 900047 | v2spw2_a | yes | 0.529 | fail: gt_fail:boat_on_bench | stage layer: boat body mass 0.623501 kg, inertia [0.000792332, 0.000792332, 0.001478592]; video v2spw2_a/P5/v2_boat_heavy/scripted/s900047/episode.mp4 <br>routine: parallel: left: no collision-free path (left arm parks: cartesian: joint jump 3.142 rad at 12%); teacher lifted the 0.62 kg boat out of the mouth (GT boat_lab x -2.043, ball still in it) but its carry-to-bench plan failed on a cartesian IK wrist flip (joint jump 3.14 rad at 12%), not a grip / mass failure |
| v2:surface_slippery | P4b | 900048 | v2spw2_a | yes | 0.537 | fail: gt_fail:ball_in_boat | stage layer: bench_mobile_3/phenolic_black static 0.1145 dynamic 0.103 combine min; video v2spw2_a/P4b/v2_surface_slippery/scripted/s900048/episode.mp4 <br>the ball left the boat during the transfer and ended on the floor (GT ball_lab [-1.667, -0.026, 0.013]); the boat reached the hearth; no sim blow-up |
| v2:surface_slippery | P4c | 900049 | v2spw2_a | yes | 0.525 | success | stage layer: bench_mobile_3/phenolic_black, furnace_carbolite/alumina_99, furnace_carbolite/stainless_304 static 0.1235 dynamic 0.1112 combine min; video v2spw2_a/P4c/v2_surface_slippery/scripted/s900049/episode.mp4  |
| v2:surface_sticky | P5 | 900020 | v2spw2_a | yes | 0.537 | success | stage layer: bench_mobile_3/phenolic_black, furnace_carbolite/alumina_99, furnace_carbolite/stainless_304 static 1.2595 dynamic 1.1336 combine max; video v2spw2_a/P5/v2_surface_sticky/scripted/s900020/episode.mp4  |
| v2:surface_sticky | P6 | 900021 | v2spw2_a | yes | 0.525 | success | stage layer: bench_mobile_1/phenolic_black, thermal_analyzer_gray/mp1_light static 1.2728 dynamic 1.1455 combine max; video v2spw2_a/P6/v2_surface_sticky/scripted/s900021/episode.mp4  |

## Other cells checked (not in the frozen suite)

| scenario | task | seed | run | valid | fired at (sim s) | scripted outcome | evidence / notes |
|---|---|---|---|---|---|---|---|
| v2:ball_mass | P4a | 900030 | v2scene_a | yes | 0.525 | success | stage physics:mass 0.06715 kg (x2.5 of 0.02686); video v2scene_a/P4a/v2_ball_mass/scripted/s900030/episode.mp4 <br>wave-1 run (vla-bench-2, earlier code) |
| v2:surface_slippery | P4a | 900027 | v2scene_a | yes | 0.542 | success | stage layer: bench_mobile_3/phenolic_black static 0.1296 dynamic 0.1166 combine min; video v2scene_a/P4a/v2_surface_slippery/scripted/s900027/episode.mp4 <br>wave-1 run (vla-bench-2, earlier code) |
| v2:surface_sticky | P4a | 900028 | v2scene_a | yes | 0.529 | success | stage layer: bench_mobile_3/phenolic_black static 1.4611 dynamic 1.315 combine max; video v2scene_a/P4a/v2_surface_sticky/scripted/s900028/episode.mp4 <br>wave-1 run (vla-bench-2, earlier code) |

## Harness checks and notes

- GPU harness check of the surface material override (wave-1 hook learning.chaos.v2.test_scene:make_friction_probe, policy 'hold', run v2spw2_probe on vla-bench-u2-3, P4a dev seed 900027): the dish is set sliding at 0.25 m/s on bench_mobile_3 at t 0.533 s and slides 5.72 mm nominal, 18.84 mm with surface_slippery, 1.59 mm with surface_sticky (effective mu 0.56 / 0.17 / 2.0 from v^2 / 2 g d). The override reaches GPU PhysX; the same bench_mobile_3 material is what P4b / P4c / P5 use.
- ball_mass and ball_size_large on P2/P7: the balance itself measured the changed mass (P2 66.725 g for x2.5; P2 39.701 g and P7 38.987 g for d32), each equal to the GT true mass.
- Gated machines: as in scene.md, every physics change is pre-sim (materials, masses, ball variant) or the setup-time ball re-placement; no machine is moved by a scenario.

## Parameter / code changes for validity

- None.

