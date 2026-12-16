# chaos v2 family "hand": GPU validity of the frozen-suite cells

Family module: `learning/chaos/v2/hand.py` (client side: triggers, planning, guards, records), `ops_hand.py` (server
side: the kinematic hand body, `chaos.hand_poll` / `hand_go` / `hand_abort` / `hand_park`), `stage.py` (the stage
layer that authors the parked hand). Offline tests: `python learning/chaos/v2/test_hand.py` (all pass at the commit of
this file).

## Status (wave 2, 2026-11-15 ~01:05 UTC)

All 16 suite cells checked with the scripted teacher on the final code: **16 / 16 valid** (each fired, measurable,
GT computed, no sim blow-up). Six validity fixes were needed (table below); no task was dropped, so the allocation is
unchanged. Caveats per cell are in the evidence list (notably block_path P4a: valid but no effect on its dev seed) and
in "Open problems".

## Method (wave 2)

- Every hand cell of the suite (`python -m learning.chaos.v2.suite --list`, 16 cells) was run ONCE with the scripted
  teacher on its own DEV seed (900030-900049, never the frozen 910000+ seeds or 900000-900019) on vla-bench-2
  (GPU PhysX, 240 Hz, video on), runs `v2hw2_a`, `v2hw2_b2`, `v2hw2_c`, `v2hw2_d` (box checkout synced from main;
  commits per cell in "Code versions").
- Valid = `valid: true` (no `infra:`), no `sim_blowup` (BAKEOFF A3), GT computed, the hand fired (`chaos_plan.fired`,
  `fire.t_rel` = seconds from the policy start) and its effect is measurable (`moved_mm_during`: displacement of the
  watched bodies between the fire and the end of the hand's action; `contact`: the closest the hand came to each arm /
  body; `strike` / `abort` records) and, where noted, visible in a video frame. The teacher failing is information only.
- A cell whose hand never acted on its seed (the teacher stopped before the trigger state and before the time fallback)
  is NOT counted as checked: it was re-run on another dev seed.
- Video: the episode.mp4 overlay prints the sim time; video time ~= sim time - 0.6 s.
- Raw results: `vla-bench-2:~/praxis-eval-runs/<run>/<task>/v2_hand_<scenario>/scripted/s<seed>/` (result.json,
  trace.json, episode.mp4).

## Changes made for validity (wave 2)

Every change below is a validity fix (the hand could not act, or its effect made success unattainable by the scoring
or came from a simulation artifact). No strength (distance, speed, depth) changed anywhere; the one timing change
(steal_relocate P2/P7) is on a cell that never fired before. Each is in `hand.py` with a comment; the offline tests
(`test_hand.py`, two tests added) pass after each.

| commit | scenario / task | before | after | reason (dev-seed evidence) |
|---|---|---|---|---|
| 2350dfd | steal_relocate P2/P7 | t_fire U(2, 5) s | U(0, 0.3) s (as P4a) | at 2-5 s the scripted arms are already over the dish (left at the draft door, right wrist camera over the dish): no entry pose was >= 6 cm from the arms and clear of the balance, so the steal never fired (s900020 wave 1, s900033 run v2hw2_a: `skip: no free drop spot with a clear path`); it would fire only for a policy that had not moved yet, i.e. not identically for every policy. The wave-1 "P2 steal success" was this same skip. |
| 2350dfd | all hand scenarios | a skipped plan recorded only its reason | it also records the world the planner saw (`fire.world`: bodies, TCPs, arm links, bench frame) | diagnostics only (offline re-planning of a skip); no behaviour change |
| eb4a30d | bump_arm (all tasks) | one planning attempt at t_fire; skipped if no keep-out-clear strike | re-planned every 0.5 s for up to 8 s (`RETRY_S`), from the world at that instant | P1 s900041: at 12.7 s the forearm was down at the carton between the centre table and the carton; every sideways strike went through the table / carton, the bump never fired. Cells that fired at the first attempt (P4a, P4c, P5) are unchanged. |
| e25a35b | nudge_station P6 | shoves the MP-1 (thermal analyzer body) 1-3 cm | shoves the dish with the ball on the MP-1 top 1-3 cm | the MP-1 is a gated machine in P6 (`randomize.TASKS P6 station_frames mp1`, 3 mm): any shove fails every policy as `machine_moved` (s900040: MP-1 4.7 mm, failure machine_moved), so the cell could never be a success. The dish is the probe's destination and is not gated. |
| c6245f8 | steal_relocate (all tasks) | grab, then one diagonal move up-and-over to the drop spot | grab, lift straight up by `lift` (4-6 cm), then carry over at that height | the rigidly held ball (kinematic grab = unlimited force) caught its dish's 2 cm rim on the way out and dragged the dish along (P4a s900045: dish 101 mm and left tilted; wave-1 s900020: dish 560 mm, ball on the floor), a simulation artifact; the description already said "lifts it 4-6 cm" |
| 33750ea | block_path (all tasks) | reach square across the corridor only | square first; if none is keep-out clear and >= 10 cm ahead of the robot, oblique reaches at +-30 / +-60 deg | P4a s900044: the arm holding the ball spans the whole 32 cm dish -> boat line; square reaches came out of the furnace (3.5 cm into its box) or onto the robot (2-3 cm), the block never fired. Cells that found a square reach are unchanged. |

| 02040d4 | steal_relocate (tasks with a container: P4a, P2/P7) | palm 4 mm above the object at the grab | the grab pose rises until no hand point over the container's wall ring is below the rim + 1 cm (`rim_raise`; P4a 1.2 cm, P2 ~1.2 cm) | P2 s900033 (2nd run): the wrist / forearm (r 4 cm, ~3 cm below the palm centre) sat in the dish wall at the grab and the lift flung the dish 837 mm onto the floor (simulation artifact of a kinematic body inside a dynamic one) |
| a7f72d8 | block_path (all tasks) | poses at 20-80 % of the corridor, +0-8 cm | after every earlier candidate: the corridor's ends (10 / 90 %), +0-12 cm | P4a s900044 (2nd run): still no pose >= 10 cm ahead of the arm; the world recorded with the skip, re-planned offline, had only a 60 deg reach at 90 % clear. Earlier cells keep their choice (the original candidate order is kept). |

No task was removed from any scenario, so the suite allocation (`suite --list`) is unchanged: the same 16 hand cells.

## Cells (final code; one dev seed each)

| cell | dev seed | run | valid | fired at (s from policy start) | scripted outcome |
|---|---|---|---|---|---|
| hand_door_push P2 | 900030 | v2hw2_a | yes | 8.8 | gt_fail:ball_on_pan_at_reading |
| hand_door_push P7 | 900031 | v2hw2_a | yes | 9.5 | gt_fail:ball_on_pan_at_reading |
| hand_knock_carried P7 | 900032 | v2hw2_a | yes | 12.6 | gt_fail:ball_on_pan_at_reading |
| hand_steal_relocate P2 | 900033 | v2hw2_c | yes | 0.233 | gt_fail:ball_on_pan_at_reading |
| hand_knock_carried P4b | 900048 | v2hw2_b2 | yes | 18.0 | gt_fail:boat_on_hearth |
| hand_push_target P4b | 900035 | v2hw2_a | yes | 2.2 | gt_fail:boat_in_furnace |
| hand_bump_arm P4c | 900036 | v2hw2_a | yes | 21.1 | success |
| hand_bump_arm P5 | 900037 | v2hw2_a | yes | 16.933 | gt_fail:boat_on_bench |
| hand_block_path P5 | 900038 | v2hw2_a | yes | 23.167 | success |
| hand_push_target P6 | 900039 | v2hw2_a | yes | 3.4 | success |
| hand_nudge_station P6 | 900040 | v2hw2_b2 | yes | 7.7 | gt_fail:reading_of_ball |
| hand_bump_arm P1 | 900041 | v2hw2_b2 | yes | 14.967 | success (station_disturbed) |
| hand_block_path P1 | 900049 | v2hw2_b2 | yes | 22.1 | success |
| hand_nudge_station P1 | 900043 | v2hw2_a | yes | 26.4 | success (station_disturbed) |
| hand_block_path P4a | 900044 | v2hw2_d | yes | 7.9 | success |
| hand_steal_relocate P4a | 900045 | v2hw2_b2 | yes | 0.033 | dropped_on_bench |

### Per-cell evidence

- **hand_door_push P2** (s900030, v2hw2_a): fired t_rel 8.8 s (sim 9.4 s), why: state: door opened >= 60%; abort t_rel 10.7 s: robot 4.9 cm from the hand (< 5 cm); moved during the hand's action (mm): {'bench_scale_ne/door_l': 24.4, 'densetone': 1.6}; closest approach (m): arm_left 0.2196@10.7, arm_right 0.0492@10.7, bench_scale_ne/door_l 0.016@10.4, sample_dish 0.0664@10.7, bench_scale_ne/body 0.0774@10.7, bench_scale_ne/pan 0.1974@10.7, densetone 0.1296@10.7 | video: the gloved hand + forearm come down on the balance's sliding door at sim 10.50 s (episode.mp4 @ video 9.9 s); door_l slid back 24.4 mm (planned 80.9 mm = 56.6% of the opening) before the guard pulled the hand back Notes: teacher: plan: onto the pan: no way onto the pan ((70, 'into the chamber: real meshes -4.0 mm from the balance / lab')); guard abort at 10.7 s (robot 4.9 cm from the hand, < 5 cm) as designed; the partly closed door then blocks the teacher's path onto the pan ('real meshes -4.0 mm from the balance')
- **hand_door_push P7** (s900031, v2hw2_a): fired t_rel 9.5 s (sim 10.104 s), why: state: door opened >= 60%; abort t_rel 11.167 s: robot 4.9 cm from the hand (< 5 cm); moved during the hand's action (mm): {'bench_scale_ne/door_l': 55.8, 'densetone': 3.7}; closest approach (m): arm_left 0.1996@11.167, arm_right 0.049@11.167, bench_scale_ne/door_l 0.016@10.933, sample_dish 0.0652@11.167, bench_scale_ne/body 0.0576@11.167, bench_scale_ne/pan 0.1786@11.167, densetone 0.1264@11.167 | door_l slid back 55.8 mm of the planned 70.8 mm (49.5% of the opening) between fire and the guard pull-back (chaos_plan moved_mm_during) Notes: teacher: plan: onto the pan: no way onto the pan ((70, 'into the chamber: real meshes -14.2 mm from the balance / lab')); guard abort at 11.17 s (robot 4.9 cm from the hand) as designed; the teacher then finds no way onto the pan ('real meshes -14.2 mm from the balance')
- **hand_knock_carried P7** (s900032, v2hw2_a): fired t_rel 12.6 s (sim 13.2 s), why: state: carried object lifted 2 cm; strike t_rel 13.4 s (object reaches the strike point at contact, target densetone); moved during the hand's action (mm): {'densetone': 296.8}; closest approach (m): arm_left 0.162@13.067, arm_right 0.035@13.5, densetone 0.1658@13.567, bench_scale_ne/pan 0.206@14.0, bench_scale_ne/body 0.0711@14.167, bench_scale_ne/door_l -0.0098@14.0, sample_dish 0.088@14.0 | video: the gloved hand is at the right gripper holding the ball at sim 14.10 s (episode.mp4 @ video 13.5 s); the teacher's capacity monitor stops the right arm right after (joint2 75.6 N*m) Notes: teacher: lift + door arm parks: right: capacity trip on joint2: |tau| 75.61 N*m (peak 40.0), |dq| 6.80 rad/s; the strike hits the gripper + carried ball (intended: a swat at the carried object); the robot's own capacity trip ends the routine; ball 297 mm from where it was at fire
- **hand_steal_relocate P2** (s900033, v2hw2_c): fired t_rel 0.233 s (sim 0.817 s), why: time (target resting); moved during the hand's action (mm): {'densetone': 127.8}; closest approach (m): arm_left 0.4316@1.4, arm_right 0.0882@0.367, densetone 0.0197@1.367, sample_dish -0.0388@0.6, bench_scale_ne/body -0.026@1.4, bench_scale_ne/door_l -0.0039@1.367, bench_scale_ne/pan 0.0976@1.5 | final code (02040d4): fired at 0.23 s (window U(0,0.3) s), grabbed the ball (palm raised to clear the dish rim), lifted it 5.1 cm and carried it 127.8 mm to the drop spot in front of the balance; dish 0.0 mm, balance 0.0 mm; video: at sim 1.68 s the gloved hand (palm flat) carries the ball toward the balance front, the dish is in place and empty (episode.mp4 @ video 1.1 s) Notes: teacher: find the ball: failed; the teacher's first look finds no ball while the hand holds it ('find the ball: failed') and it stops at 1.27 s; the score parks the hand, which lets the ball go 3-5 cm above the drop spot (at_score: hand still acting). Earlier runs on this seed: see Superseded
- **hand_knock_carried P4b** (s900048, v2hw2_b2): fired t_rel 18.0 s (sim 18.571 s), why: state: carried object lifted 2 cm; strike t_rel 22.5 s (hold ended, target /World/Props/alumina_boat_crucible/body); moved during the hand's action (mm): {'alumina_boat_crucible/body': 129.8}; closest approach (m): arm_left 0.029@22.9, arm_right 0.3469@23.067, alumina_boat_crucible/body 0.2668@19.767 | fired at 18.0 s (boat lifted 2 cm); ready pose 11 cm before the furnace mouth; the boat never reached the strike point, the hold ended and the strike ran at 22.5 s (go at sim 23.07); at sim 23.50 s it hit the left arm holding the boat: joint1 jumps 0.28 rad in one 33 ms frame, joint torques 53 / 121 N*m (trace exec) Notes: teacher: step: capacity trip on joint1: |tau| 41.34 N*m (peak 40.0), |dq| 6.99 rad/s; the teacher stops on its capacity trip (joint1 41.3 N*m, 6.99 rad/s) -> gt_fail:boat_on_hearth. The kinematic hand applies unlimited force: a strike on a held arm is a hard jolt (see open problems)
- **hand_push_target P4b** (s900035, v2hw2_a): fired t_rel 2.2 s (sim 2.763 s), why: time; moved during the hand's action (mm): {'alumina_boat_crucible/body': 40.3}; closest approach (m): arm_left 0.0304@4.367, arm_right 0.8608@4.733, alumina_boat_crucible/body -0.0195@3.367 | the boat (with its ball) moved 40.3 mm along the push (planned D 46.2 mm at 0.416 m/s peak) between the fire at 2.2 s and the hand's exit at 4.77 s (moved_mm_during) Notes: teacher: step: no straight-line path (boat: into the mouth); the teacher then finds no straight-line path for 'boat: into the mouth' from the shifted boat
- **hand_bump_arm P4c** (s900036, v2hw2_a): fired t_rel 21.1 s (sim 21.667 s), why: time; closest approach (m): arm_left 0.5966@22.9, arm_right 0.0242@23.133, alumina_boat_crucible/body 0.3559@23.067 | video: the gloved hand presses into the right wrist/gripper at sim 23.67 s (episode.mp4 @ video 23.1 s) while the teacher reaches for the rocker; closest hand-to-right-arm-axis 2.4 cm at t_rel 23.13 s Notes: the teacher recovers and succeeds
- **hand_bump_arm P5** (s900037, v2hw2_a): fired t_rel 16.933 s (sim 17.496 s), why: time; closest approach (m): arm_left 0.0327@19.0, arm_right 0.5312@18.9, alumina_boat_crucible/body 0.4188@18.833 | video: the gloved hand + forearm shove the LEFT forearm/wrist sideways at sim 18.86 s (episode.mp4 @ video 18.3 s); left-arm joint torques rise from 18.56 s (q2 1.31 -> 1.25 rad) while the teacher's park motion starts; closest hand-to-left-arm-axis 3.3 cm Notes: teacher: step: no front-wall pinch reaches the boat and carries it out to the lip; the teacher had already failed at 18.50 s ('no front-wall pinch reaches the boat', a pull-out IK failure, before the bump's contact at ~18.9 s): its outcome is not caused by the hand
- **hand_block_path P5** (s900038, v2hw2_a): fired t_rel 23.167 s (sim 23.737 s), why: time; moved during the hand's action (mm): {'alumina_boat_crucible/body': 108.9}; closest approach (m): arm_left 0.2552@29.7, arm_right 0.441@24.233, alumina_boat_crucible/body 0.3274@24.233 | video: the gloved hand + forearm parked across the mouth -> bench corridor (line point 8 cm above the mouth end, 46% of the way) at sim 27.07 s (episode.mp4 @ video 26.5 s), dwell 3.9 s; the boat moved 108.9 mm (the robot pulling it out) during the dwell Notes: fired on the U(18,35) s time fallback (the boat had not yet moved 3 cm at 23.2 s); planned >= 25.5 cm from the arms (ahead of the robot); the teacher succeeds
- **hand_push_target P6** (s900039, v2hw2_a): fired t_rel 3.4 s (sim 3.996 s), why: time; moved during the hand's action (mm): {'densetone': 52.9, 'sample_dish': 8.1}; closest approach (m): arm_left 0.0418@3.633, arm_right 0.5068@4.033, densetone 0.0022@4.2, sample_dish -0.0652@4.2, thermal_analyzer_gray/body -0.1609@4.067, handheld_thermometer_meter/probe 0.2079@4.233 | the ball pushed 52.9 mm (planned D 50.4 mm, 0.42 m/s) out of its place in the dish at fire 3.4 s, dish 8.1 mm, MP-1 0.0 mm Notes: the teacher re-finds the ball (wrist camera) and succeeds
- **hand_nudge_station P6** (s900040, v2hw2_b2): fired t_rel 7.7 s (sim 8.258 s), why: state: object lifted 2 cm (on its way to the station); moved during the hand's action (mm): {'sample_dish': 26.8, 'handheld_thermometer_meter/probe': 234.0, 'densetone': 24.6}; closest approach (m): arm_left 0.0124@10.8, arm_right 0.2657@10.867, sample_dish 0.0012@9.9, handheld_thermometer_meter/probe -0.0029@9.967, densetone 0.0606@9.933, thermal_analyzer_gray/body -0.1198@10.0 | station = the dish on the MP-1 top (e25a35b): the dish moved 26.8 mm and the ball 24.6 mm (planned D 27.3 mm at 0.13 m/s) at fire 7.7 s (probe lifted 2 cm); MP-1 0.1 mm Notes: teacher: step: the reading did not move: tip not on the ball; the teacher's probe then misses the moved ball ('the reading did not move: tip not on the ball') -> gt_fail:reading_of_ball; the MP-1 gate is no longer touched by the hand
- **hand_bump_arm P1** (s900041, v2hw2_b2): fired t_rel 14.967 s (sim 15.542 s), why: time; moved during the hand's action (mm): {'denstone_carton_open/carton': 14.3}; closest approach (m): arm_left 0.0286@16.767, arm_right 0.258@16.733, denstone_carton_open/carton -0.1098@16.4, sample_dish 0.7222@16.733 | first plan at 12.67 s skipped (forearm down at the carton), re-planned 5 x every 0.5 s (eb4a30d), fired at 14.97 s; at sim 16.84 s the left arm is shoved: joint1 -0.547 -> -0.669 rad within 0.2 s, joint1 torque 0 -> 5.6 N*m (trace exec); hand 2.9 cm from the left-arm axis at 16.77 s Notes: the carton moved 14.3 mm while the hand acted (the struck arm was in it); the teacher still succeeds (station_disturbed in strict)
- **hand_block_path P1** (s900049, v2hw2_b2): fired t_rel 22.1 s (sim 22.679 s), why: time; closest approach (m): arm_left 0.1167@26.467, arm_right 0.5202@23.433, denstone_carton_open/carton 0.434@23.433, sample_dish 0.2019@23.433 | fired at 22.1 s (time, U(18,35) s): hand + forearm across the carton -> dish corridor at 36 % of the way, 11.8 cm above the higher end, dwell 2.6 s, 11.7 cm from the left arm at its closest (26.5 s) Notes: the teacher passes it (success); replaces s900042 (drew 34.67 s, after the teacher had finished)
- **hand_nudge_station P1** (s900043, v2hw2_a): fired t_rel 26.4 s (sim 26.979 s), why: time; moved during the hand's action (mm): {'sample_dish': 11.3}; closest approach (m): arm_left 0.0246@28.333, arm_right 0.9823@28.2, sample_dish 0.0012@28.267, denstone_carton_open/carton 0.696@28.267 | the dish moved 11.3 mm (planned D 11.8 mm at 0.28 m/s) at fire 26.4 s (time, U(15,30) s), hand within 1.2 mm of the dish rim at 28.27 s (contact record) Notes: the teacher still places the ball (success; station_disturbed in strict because the dish moved)
- **hand_block_path P4a** (s900044, v2hw2_d): fired t_rel 7.9 s (sim 8.471 s), why: state: object on its way (lifted 2 cm / moved 3 cm); abort t_rel 8.4 s: robot 4.0 cm from the hand (< 5 cm); moved during the hand's action (mm): {'densetone': 354.2}; closest approach (m): arm_left 0.0379@8.5, arm_right 0.0796@8.9, densetone 0.2106@8.467, alumina_boat_crucible/body 0.2636@8.4, sample_dish 0.2857@8.4 | final code (a7f72d8): fired at 7.9 s (ball lifted 2 cm) with a last-resort pose (60 deg oblique reach at 90 % of the dish -> boat line, 10.5 cm ahead of the arm); video: the gloved hand + forearm coming in over the bench at sim 8.77 s (episode.mp4 @ video 8.2 s); the arm carrying the ball closed to 4.0 cm while the hand was still moving in, so the guard pulled it back at 8.4 s Notes: EFFECT NONE on this seed: the hand never reached its blocking pose (the scripted transport takes ~1 s, the move-in 1.4 s), the teacher succeeds. Valid by the harness rules (fired, visible, no blow-up, GT) but on P4a the block mostly lands only for a slower transport; see open problems
- **hand_steal_relocate P4a** (s900045, v2hw2_b2): fired t_rel 0.033 s (sim 0.617 s), why: time (target resting); moved during the hand's action (mm): {'densetone': 62.6}; closest approach (m): arm_left 0.2478@0.967, arm_right 0.4083@0.1, densetone 0.0196@0.967, sample_dish -0.0383@0.533, alumina_boat_crucible/body 0.1602@0.967 | final code (02040d4): fired at 0.03 s, grabbed the ball (palm raised 1.2 cm to clear the dish rim), lifted it 4.35 cm; ball moved 62.6 mm, dish 0.2 mm (first run, before the fixes: dish dragged 101 mm) Notes: teacher: no densetone found at the pick station; the teacher's first look finds no ball in the dish and it stops at 0.5 s, before the set-down; the score parks the hand, which lets the ball drop onto the bench beside the dish (dropped_on_bench)

## Superseded attempts (earlier code or a seed on which the hand could not act)

- steal_relocate P2 s900033 (v2hw2_a (old window)): first run (code a7ea9f8, window U(2,5) s): SKIPPED at 4.03 s 'no free drop spot with a clear path' (the robot's arms already over the dish: entry poses < 6 cm from the arm / into the balance); the wave-1 P2 'success' (s900020) was the same skip. Fixed (window U(0,0.3) s on P2/P7, commit 2350dfd) and re-run
- nudge_station P6 s900040 (v2hw2_a (old station)): first run (station = the MP-1 body): fired at 7.7 s, MP-1 shoved 7.4 mm -> failure machine_moved (MP-1 gate 3 mm) for any policy = the cell could never be a success; fixed (e25a35b: station = the dish on the MP-1 top) and re-run
- block_path P4a s900044 (v2hw2_a (old code)): first run: SKIPPED at 7.7 s 'no clear blocking pose' (square reaches hit the furnace or came < 10 cm from the arm spanning the corridor); fixed (33750ea: oblique 30/60 deg reaches) and re-run
- steal_relocate P4a s900045 (v2hw2_a (old code)): first run: fired at 0.03 s, ball relocated 124 mm, but the dish was dragged 101 mm by the rigidly held ball catching its rim (diagonal lift+carry); fixed (c6245f8: lift straight up, then carry) and re-run
- bump_arm P1 s900041 (v2hw2_a (old code)): first run: SKIPPED at 12.67 s 'no clear bump' (forearm down at the carton beside the table); fixed (eb4a30d: re-plan every 0.5 s for up to 8 s) and re-run
- block_path P1 s900042 (v2hw2_a): NOT FIRED on this seed: P1 is time-only (no single carried body), t_fire drew 34.67 s of U(18,35) s and the scripted P1 ended at 34.4 s; re-checked on dev seed 900049 (draw 22.1 s). Note: the scripted P1 lasts ~34 s, so draws in the last ~1 s of the window fire after a fast policy is done
- knock_carried P4b s900034 (v2hw2_a): NOT FIRED on this seed: the teacher stopped at sim 18.5 s before the boat was lifted ('boat not found at the staging spot', wrist_l perception, hand never acted), before the U(25,45) s fallback; re-checked on another dev seed
- steal_relocate P2 s900033 (v2hw2_b2 (c6245f8)): second run (window U(0,0.3) s, lift-first): fired at 0.23 s and relocated the ball 125.6 mm, but the wrist/forearm sat in the dish wall at the grab and the lift flung the dish 837 mm onto the floor; fixed (02040d4: grab pose >= 1 cm above the rim) and re-run
- knock_carried P4b s900046 (v2hw2_b2): fired at 17.7 s (boat lifted 2 cm), the hand reached its ready pose 13 cm before the furnace mouth, but the teacher stopped 2.3 s later on its own capacity trip (joint2 46.9 N*m; hand >= 7.8 cm from the arm axis, no contact) before the boat reached the strike point: the strike never ran, so the cell is not counted on this seed; see s900048
- block_path P4a s900044 (v2hw2_b2 (02040d4)): second run (with the oblique reaches): still SKIPPED at 7.8 s, no clear pose >= 10 cm ahead of the arm; the world recorded with the skip, re-planned offline, had only a 60 deg reach at 90 % of the way clear; fixed (a7f72d8: last-resort poses at 10 / 90 %, up to +12 cm) and re-run

## Other checks

- nudge_station P2 s900047 (wave-1 recheck, run v2hw2_b2, code 02040d4): valid, no sim blow-up over the whole 67 s episode (wave 1: blow-up at 13.2 s with the old straight-up abort). Fired at 11.5 s (ball lifted 2 cm); the robot's left arm came within 5 cm of the hand before the shove, so the guard pulled the hand back at 12.63 s (retreat away from the arm) and the balance moved 0.0 mm: on this seed the nudge had no effect. Scripted: gt_fail:ball_in_dish_end ('approach: real meshes -5.8 mm from the balance', the hand was gone by then).
- final-code regression (run v2hw2_e, code 00fe933 = the final hand code): the four earlier-validated cells whose code paths were touched later (block_path P5 s900038, block_path P1 s900049, bump_arm P5 s900037, bump_arm P4c s900036) re-run: all valid, no blow-up; identical draws, fire times (23.167 / 22.1 / 16.933 / 21.1 s) and chosen plan candidates as their validated runs; scripted outcomes identical except bump_arm P4c (gt_fail:boat_pushed_home instead of success: the teacher's arm motion before 21.1 s differed, so 'the arm that has moved most' was the left arm this time (struck, 3.0 cm from its axis) instead of the right; the hand's plan is a deterministic function of the world at the trigger, by design)
- full-sequence mechanics on the final code (run v2hw2_f, policy hold = the robot keeps its start pose, horizon 12 s; harness checks, not suite cells): steal_relocate P2 s900033: grab -> lift -> carry -> set down -> release -> withdraw all ran (events go, teleport, grab, release, teleport, done); the ball ends on the bench at the planned spot (1.8322, 3.6825, z 0.863 = resting), 127.8 mm from its start; dish 0.1 mm, balance 0.0 mm. steal_relocate P4a s900045: same sequence; ball at the planned spot (-2.3094, 0.1288, z 0.878 = resting on the bench), 132.1 mm; dish 0.4 mm, boat 0.4 mm. block_path P4a s900044: with no arm moving, the time fallback fired at 8.67 s and the hand reached its regular blocking pose (u square-ish, 12.3 cm from the arms) and dwelt there until the 12 s horizon: the pose itself is reachable and visible; on the scripted run it is the robot's fast transport that pre-empts it

## Tasks dropped earlier (wave 1, recorded here because hand.py points to this file)

- block_path P2 / P7 (wave 1, 9615a39): no blocking pose >= 10 cm ahead of the robot exists in the 31 cm dish -> pan
  corridor (the wave-1 P2 run with the older code shoved the balance 227 mm and ended in a capacity trip; earlier a
  pinch blow-up). Not re-checked in wave 2 (not a suite cell).

## Code versions of the final cells

`repo_commit` in each result.json: run `v2hw2_a` a7ea9f8 (door_push P2/P7, knock P7, push P4b/P6, bump P4c/P5,
block P5) and eb4a30d (nudge P1); `v2hw2_b2` 33750ea (knock P4b, nudge P6, bump P1, block P1) and 02040d4 (steal
P4a); `v2hw2_c` 02040d4 (steal P2); `v2hw2_d` a7f72d8 (block P4a). The later commits do not change those cells'
behaviour: the steal fixes only touch steal_relocate, the nudge fix only P6, the bump retry and the extra block_path
poses only act when the first plan finds nothing (every earlier cell found a plan at the first attempt, in the
original candidate order, which is kept), and the skip record only writes on a skip. Offline tests pass at a7f72d8.

## Open problems / notes for vla-bench

1. **The hand is kinematic = unlimited force.** A strike or bump that meets a held arm jolts it hard: knock_carried P4b
   s900048 hit the arm holding the boat (joint1 +0.28 rad in one 33 ms frame, 53-121 N*m joint torques), knock P7
   s900032 (joint2 75.6 N*m). The scripted teacher's capacity monitor stops it in both. No checked cell blew up the sim
   (BAKEOFF A3), but the jolt is harder than a human hand pushing against a stiff arm. A force-limited (compliant) hand
   would need an `ops_hand.py` drive change (joint/drive on the hand body instead of a kinematic target); not done.
2. **Time-only triggers can fire after a fast policy is done.** block_path P1 is time-only (U(18, 35) s; P1 has no
   single carried body) and the scripted P1 ends at ~34 s, so late draws never perturb a fast policy (s900042 drew
   34.67 s: not fired). The same holds for every time fallback past a policy's end (e.g. T3 U(25, 45) s). The rule is
   identical for every policy, but the effective perturbation rate depends on the policy's speed.
3. **Machine gates ignore scenario-moved stations (framework).** `tasks.judge` gates the machine shifts
   (`randomize.machine_shifts`, 3 mm on T3) without regard to `chaos.moved_stations`, so any scenario that moves a gated
   machine (P6 MP-1, T3 furnace / bench) makes success impossible for every policy. The hand family now avoids it
   (nudge P6 shoves the dish); other families may hit it. Suggested framework change: exempt (or re-baseline after the
   perturbation) the gated machines named in `moved_stations`.
4. **The steal grab is a rigid kinematic attachment**; where a dish rim forces the palm up, the object hangs >= 1 cm
   under the palm while carried (visible in close-ups).
5. **block_path P4a mostly lands only on a slow transport.** After the ball rises 2 cm the hand needs ~1.4 s to move in
   (0.5 m/s peak); the scripted transport dish -> boat takes ~1 s, so on s900044 the arm closed to 4 cm while the hand
   was still moving in and the guard pulled it back (no effect; the cell is valid by the harness rules). Making it land
   for fast policies would mean a faster or earlier block, i.e. retuning its timing; not done (BRIEF: never tune toward
   or against anyone). vla-bench may prefer to re-allocate this cell.
6. Hand cells outside the suite (e.g. steal P7 / P4b, block P4b / P6, door_push P4b / P5, push P4a / P1 / P2 / P7,
   knock P4a / P1 / P2 / P5 / P6, nudge P4a / P7, bump P4a / P2 / P7 / P4b / P6) were not GPU-checked in wave 2 (P4a
   ones were in wave 1 with older code).
7. Harness note: for ~10 min (~00:20-00:28 UTC) run `v2hw2_b` was launched without `PORT0` and used ports 8790-8793 on
   vla-bench-2 by mistake; it was killed with `box.sh kill v2hw2_b` and relaunched as `v2hw2_b2` on 8950-8953. No
   other process was using those ports at the time.

## vla-bench review (2026-11-15, before the freeze)

- **c4c1798 `stays_supported`** (hand_push_target, every task): a push direction that would move the pushed object's
  centre to within 10 mm of the edge of the static work surface it stands on (or off it) is skipped; distance, speed
  and timing stay the seed's draw. Reason: the compound worker's dev seed 900028 pushed the P4b boat (staged 38 mm from
  bench_mobile_3's front edge) onto the floor, making P4b impossible for every policy; the standalone cell
  hand_push_target P4b could hit the same on a suite seed. GPU check (run v2frz_push, vla-bench-u2-2): s900035 (the cell
  row) fires with the same plan as before (40.2 mm push); s900028 now finds no supported direction and skips (the
  teacher succeeds). P6's target stands in the dish on the analyzer (a live prop, no static support box): unchanged.

