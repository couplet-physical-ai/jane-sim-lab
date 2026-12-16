# chaos v2: the "hell suite" (vla-bench)

Status: **IN CONSTRUCTION** (not frozen; nobody may run a candidate on it until the "Freeze" section has a sha).

Many more and much harsher perturbations than chaos v1, across **all taught tasks** (P4a, P1, P2, P7, P4b, P4c, P5,
P6), applied identically to the scripted teacher, Praxis and every candidate. v1 (`learning/chaos/`, frozen 1f04642)
stays as it is and stays comparable with Praxis.

## Families (target)

| Family | What | Module |
|---|---|---|
| hand | the **chaos hand**: an external kinematic body (a gloved hand/forearm) that pushes, knocks, grabs and steals objects mid-task (and puts them down somewhere reachable), blocks the path, nudges stations, bumps the robot arm | `hand.py`, `ops_hand.py` |
| sensing | light dim/warm/flicker, glare into a camera, hard side light, occlusion of part of a view, camera drop-outs and frozen frames, heavy noise, extrinsic miscalibration, exposure / white-balance shifts | `sensing.py`, `ops_sensing.py` |
| scene | wrong / extra / missing objects, object poses far outside the training ranges, half-open doors, leftovers from a previous task, cart parked badly | `scene.py`, `ops_scene.py` |
| physics | slippery or sticky surfaces, ball friction high/low, mass and size changes | `physics.py` |
| temporal | mid-task restarts from a random stage, latency spikes / control stalls | `temporal.py`, `ops_temporal.py` |
| compound | 2-3 of the above at once | `compound.py` |

## Rules

- Realistic: every perturbation is something that happens in a real lab. No limits, clamps, damping or rate limits
  in the robot or the sim (solver numerics exempt). The robot model, its URDF and its controller are never touched.
- Identical for every policy: same seed → same draw (`scenario_rng("v2:<name>", seed)`), same trigger times (sim time
  from the policy start), same hooks inside the scripted executor's frames and inside every learned loop.
- **Validity only**: a scenario is checked with the scripted teacher on dev seeds (900020-900049, never the suite seeds
  910000+). It must run to the end, fire visibly (video/trace evidence), let ground truth be computed, and leave the
  task physically possible. Its severity is **never** tuned on any result (the teacher failing is allowed and
  expected for many scenarios). Each check is recorded in `validity/<family>.md`.
  A scenario must not itself move a **gated machine** of its task (P4b/P4c/P5 furnace + furnace bench, P6's analyzer
  frames: `randomize.machine_shifts`, 3 mm): the success gate measures them from the episode start and cannot tell a
  scenario's move from the policy's, so such a cell is impossible for every policy (a validity row failing
  `machine_moved` because of the scenario is invalid; the hand family moved nudge_station P6 onto the dish, e25a35b).
- Disclosed properties (review 2026-11-15): the chaos hand is a kinematic body (it pushes with whatever force the
  contact needs; strikes on an arm give 50-120 N·m joint torque spikes and capacity trips, which the A3 blow-up
  census may count as a "policy precursor"); time-window triggers can fire after a fast policy has finished a step;
  block_path P4a had no effect on the teacher's dev seed (the transport is faster than the hand's approach).
- `train_ok`: about two thirds of the scenarios may be used by vla-data for chaos-DR recording on its own seeds. The
  rest are never in training, so the report can show seen vs unseen. **The split is FINAL** (`train_ok.json`,
  2026-11-15 ~01:15Z, before any chaos-DR production recording; `suite.check_train_ok()` runs at the freeze): no
  scenario changes sides; a scenario dropped from the suite for validity keeps its flag; one added later is unseen.
- Frozen before the first candidate run: scenario code, the suite cell list (`suite.py`: family, scenario, task,
  seeds 910000+, frozen params) and this README's Freeze section with the sha. A later change voids the suite for
  every policy it was run on.

## Suite size (plan)

16 (scenario, task) cells × 2 seeds = 32 episodes per family per policy, about 190 per policy for 6 families
(`suite.py`: the family's scenarios take turns, each visiting the tasks in a rotated order, so every family spreads
over all tasks). The size is set by bench capacity (a T2/T3 episode is ~30 min of lane time) and fixed at the freeze,
before any result. Per-family N ≈ 32 gives about ±15-point intervals for the Phase-2 "≥ scripted in every family" bar.

## Freeze

**FROZEN 2026-11-15 ~02:50Z** (vla-bench, after the validity review; overseer approval on the sha, cell counts and
review changes). The frozen commit is the one that adds this section, `suite_cells.json` and `suite_params.json`; its
sha is recorded in learning/eval/BAKEOFF.md (A11).

- Scenario code hash `97512c5e54084c22` (`suite.code_hash()`: sha256 of every learning/chaos/v2/*.py except suite.py
  and the tests). `suite.load_frozen()` refuses to plan if it changes; a change voids the suite for every policy.
- **96 cells x 2 seeds = 192 episodes per policy**, seeds 910000-910191 (unique), params frozen in suite_params.json
  (`randomize.sample(task, seed, level 1)`).
- Cells per family: hand 16, sensing 16, scene 16, physics 16, temporal 16, compound 16 (32 episodes each).
- Seen / unseen (train_ok.json, final since 9bc521a): 47 scenarios, 24 train_ok / 23 unseen; suite cells 52 seen / 44
  unseen (hand 11/5, sensing 10/6, scene 10/6, physics 11/5, temporal 10/6, compound 0/16).
- Validity: all 96 cells valid with the scripted teacher on a dev seed (validity/<family>.md|json). Scripted success on
  those dev seeds (information only, never a target): hand 7, sensing 9, scene 9, physics 13, temporal 9, compound 10
  of 16.
- Changed during the review: hand_push_target support check (c4c1798, validity/hand.md "vla-bench review"): a push
  direction that would leave the pushed object's centre within 10 mm of its work surface's edge is skipped (the P4b
  boat was pushed onto the floor on a dev seed, making the task impossible for every policy). No strength, timing or
  train_ok flag changed; no cell dropped or added by the review (the compound worker swapped cmp_flicker_push P4b for P4a
  earlier, 49dcfdc, for the same reason).
- Known properties, disclosed with every chaos v2 table: the chaos hand is kinematic (strikes give 50-120 N·m torque
  spikes; the A3 census may count them as a policy precursor); time-window triggers can fire after a fast policy has
  finished a step; block_path P4a had no effect on the teacher's dev seed; the first chaos tick is in the 0.5 s start
  settle (identical for every policy; compounds with a restart hold their parts' ticks until after the pre-roll);
  start time jitters ~0.04 s on the same seed (GPU PhysX, not bit-reproducible).
- **Teacher-dependent setup**: the mid-task restarts (temporal restart_early / restart_late, compound
  cmp_brownout_restart / cmp_heavy_restart) pre-roll the scripted teacher to a subtask boundary before the policy
  clock. On the deterministic teacher planner (354a5b2) the P2/P7 pre-roll to close_from_t fails at the carry back to
  the dish (BAKEOFF A9's regression; vla-data fixing). Such a row is re-run up to 3 times (BAKEOFF A7) and is then
  invalid for EVERY policy ("setup: failed 3 times"), listed per cell. The pre-roll runs the bench's teacher at the
  row's commit (recorded per row).
- Film clips (pre-registered, BAKEOFF §7: the first seed of each family): hand_block_path P4a 910000, camera_dropouts
  P4a 910032, cart_parked_badly P4a 910064, ball_friction_extreme P4a 910096, restart_early P2 910128,
  cmp_brownout_restart P2 910160.
- Plan: `python -m learning.eval.plan --suite chaos_v2 --task all --policies ... -o plan.json` (192 per policy).
