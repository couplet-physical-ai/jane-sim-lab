# learning/eval: the referee for the Praxis post-training benchmark

Owner: the praxis-eval thread.

The same harness scored the VLA bake-off (Nov 14-16, 2026): protocol [BAKEOFF.md](BAKEOFF.md), results and write-up
[../vla/BAKEOFF.md](../vla/BAKEOFF.md).

One harness runs **any policy** on the same lab GPU stage with the same seeds, the same scenario setup and the same chaos
hooks, and scores it the same way:

- `scripted`: the lab's station routine (`robots/lab_autonomy`, the GPU-campaign code), with its own robot verdict;
- `praxis`: a Praxis-1 checkpoint served by praxis-train's bridge (`ws://<ip>:8001/ws`, `/health` reports `checkpoint_id`),
  driven through praxis-train's `learning.praxis.policy.make_policy` (fallback for round 0: openyam-bench's
  `PraxisPolicy` with the Praxis-calibrated cameras, the Nov 11 zero-shot setup).

## Fairness rules the code enforces

| Rule | Where |
|---|---|
| Fresh Isaac server per episode (sim.reset does not restore equipment joints) | `batch.py` `Server` |
| GPU PhysX on the authored scene (cuda:0, GPU dynamics + broadphase, TGS 240 Hz); a row that is not is **invalid** | `episode.py` (`/tmp/labrobots_physx_<port>.json` from `robots/tools/serve_lab.py`) |
| Same start pose (the task's server env, e.g. P4a = Anvil home), same `sim.reset(seed)`, same scenario setup: praxis-data's `learning.data.randomize.apply(bench, task, params)` for hold-out entries | `episode.py` `run` |
| Hold-out seeds only (≥ 900000, praxis-data's reserved range); none may appear in the training episode lists | `plan.py`, `batch.py`, `round.py` |
| Every policy in a (task, condition) cell runs the **same** seed set, or the round is refused | `round.py` |
| Chaos: `learning.chaos.SCENARIOS[name]` (praxis-data). `setup(bench, task, rng, params)` once after the nominal setup; `events=[(t, fn)]` and `tick(bench, t)` every 1/30 s frame, `t` = sim seconds since the policy started. The same hooks run inside the scripted routine's executor frames and inside the Praxis loop | `episode.py` `Ctx.chaos_tick` via the `EvalCapture` frame hook |
| Ground truth is for scoring only; no policy ever reads it | `tasks.py` monitors |

## What one episode measures (`result.json`)

- `success`: scripted = robot verdict AND ground truth; Praxis = ground truth only (no internal verdict).
  `success_gt` (GT alone, both), `success_strict` (success with every station object within 3 mm).
- Ground truth = the station's own end-of-run score (`lab_autonomy`, the function the GPU campaign used; P4a:
  ball at rest on the boat floor, inside its walls).
- `time_to_complete_s`: sim seconds from the policy start to the start of the final unbroken stretch of the 10 Hz GT
  trace in the goal region (successes only). Identical detector for both policies.
- `policy_end_s` / `sim_s`: when the policy stopped; Praxis episodes end `success_hold_s` (2 s) after the goal state
  is reached and held at rest, or at the task horizon (P4a: 45 s; the scripted routine takes ~12-13 s).
- Contact: `peak_torque_ratio` (measured joint torque / rated peak, per arm), `peak_speed_ratio_max`,
  `capacity_trips` = frames with any joint above rated peak torque (same rule for both; Praxis commands are sent as
  is, with no limits added, per the NO-LIMITS rule).
- Drift: `drift_mm` for every prop and machine (machines: median affordance displacement), `station_drift_mm` = max over
  the task's station objects, `station_ok` = ≤ 3 mm.
- `failure_mode` from the GT trace and final state: `no_contact`, `pushed_not_lifted`, `dropped_back_in_dish`,
  `dropped_on_bench`, `missed_boat_rim`, `in_boat_not_at_rest`, `still_held_at_end`, `ball_on_floor`, `exception`,
  `station_disturbed`; scripted rows also carry the routine's own `robot_reason`.
- Praxis: calls, mean round trip, max IK residual, the cameras it saw, the bridge `/health` (checkpoint id).
- `episode.mp4`: hero view 1920x1080 + the policy's own camera as an inset (scripted: the robot camera the routine
  shows; Praxis: its exterior view), H.264 yuv420p +faststart, checked on close.

## Running

```bash
# devbox: plan from the hold-out, sync, launch detached on the eval box, watch, pull
PYTHONPATH=. ~/.venvs/praxis-eval/bin/python -m learning.eval.plan --task P4a --policies scripted praxis \
    --praxis-url ws://<praxis-box-private-ip>:8001/ws --checkpoint r0-base --n 20 --round 0 -o /tmp/r0.json
BOX=praxis-eval-1 learning/eval/box.sh sync
BOX=praxis-eval-1 learning/eval/box.sh launch r0 /tmp/r0.json 3       # 3 lanes (ports 8790-8792)
BOX=praxis-eval-1 learning/eval/box.sh status r0
BOX=praxis-eval-1 learning/eval/box.sh pull r0                        # -> learning/eval/runs/r0 (not committed: videos)
PYTHONPATH=. ~/.venvs/praxis-eval/bin/python -m learning.eval.round --round 0 --runs learning/eval/runs/r0 \
    --train-episodes <praxis-data meta/episodes.jsonl>
```

`learning/eval/results/round_<k>.{json,md}` are the published tables (per task, condition, policy: N, success %,
Wilson 95%, mean time, top failure modes). The clone must have the LFS assets (`git lfs pull --include="assets/**,scenes/**"`),
or the stage loads without its props and textures.

## T2 / T3 tasks (P1, P2, P7, P4b, P4c; P5, P6)

Same runner, same fairness rules; P4a (the published T1 benchmark) is unchanged in code path and numbers. The new tasks
use praxis-data's recorder as the contract (`learning/data/record_ep.py`):

- **Routine and setup.** The scripted routine is `record_ep.make_task(task, bench, stage, seed)` (reused, not copied),
  on the episode stage that `randomize.server_spec(params)` writes (server env from the params, e.g. T3 / P2 / P7
  `LAB_START_Q`). Then `sim.reset(seed, home=TASKS[task]["reset_home"])` (P1: True), `randomize.apply`, the chaos
  setup, the Executor, a 0.5 s settle, the policy, a **1.0 s** settle (P4a keeps 0.5 s), `chaos.before_score(task)`,
  `task.score()`. The RRT budget is ×3 for scripted (the recorder's `plan_time_scale` for every T2/T3 task).
- **Ground truth** = the routine's own `task.score()` (`tasks.RoutineGT`, `gt_kind="routine"`), not `BallToBoxGT`.
  A learned policy never runs the routine, so the referee does the routine's motion-free start bookkeeping that the
  score reads (`RoutineGT.begin`: P2/P7 `Weigh._start`; P4b/P4c `_start` + `taught_refs()`; P5 `_start` +
  `station_moved("start")`) and takes the instrument reading the routine would have taken, from the simulator, with the
  routine's own rule (`RoutineGT.sample`, 10 Hz):
  P2/P7 balance: the first moment the ball has rested on the pan (score()'s on-pan geometry) with the display powered
  and stable for 0.5 s (the routine: stable + 0.3 s settle) → `readings["mass_g"]`, `gt_on_pan`;
  P6 thermocouple: the routine's settle rule (up < `settle_band_c` over `settle_window_s`, > air + 5 C, not falling
  faster than 0.7 C/s) → `reading`, `gt_ball_at_read`, `gt_contact_at_read`. For scripted episodes the referee only
  reads positions (the routine's RRT seeds are `len(task.events)`; a note would change its plans).

| Rule | Scripted | Learned (Praxis / hold) |
|---|---|---|
| `success` | robot verdict AND GT AND `setup_ok` AND `machine_ok` AND no exception (= `is_episode_successful`) | GT AND `setup_ok` AND `machine_ok` |
| `setup_ok` | every `setup_drift_mm` except the ball < 2 mm | same |
| `machine_ok` | T3: every `randomize.machine_shifts` value ≤ `max_machine_shift_mm` (3 mm; None fails); T2: no gate (True) | same |
| `success_strict` | success AND `station_drift_mm` ≤ 3 mm | same |

`station_drift_mm` = max of the gated machine shifts (P4b/P4c furnace + bench from the GT, P5 GT `station_moved_mm`,
P6 MP-1 + bench_mobile_1 + TC reader), the GT's own station keys (P1 `carton_moved_mm`, P2/P7 `bench_moved_mm`) and the
referee snapshot of `station_objects` (P1 `sample_dish`; P2/P7 `bench_scale_ne`, `sample_dish`); names the snapshot did
not find are in `station_objects_missing`. On T3 strict equals success (the 3 mm gate is already in it).
`failure_mode`: `success` (`station_disturbed` if strict fails) / `exception` / `setup_bad` /
`gt_fail:<first failing part of the score>` / `machine_moved` / `robot_verify_miss`. The parts (`tasks.gt_checks`, in
subtask order, e.g. P2 `ball_on_pan_at_reading`, `reading_within_tol`, `ball_in_dish_end`, `door_shut_end`; P4b
`door_open`, `boat_in_furnace`, `boat_on_hearth`, `ball_in_boat`) are the row's `progress.checks`; round tables count them
per cell ("T2 / T3 ground-truth parts"). `time_to_complete_s` is None (no live goal test: several scores settle the sim).
Scripted rows also carry the recorder's `subtask_bounds`.

Learned policies run to the horizon (no early stop: the scores need settles, so the goal cannot be tested live).
Horizon = 2 × the teacher's sim time per successful episode (rows / 15 Hz, DATASETS.md cuts; P5/P6 the T3_NOTES dev
episodes), rounded up to 5 s: P1 70 s (34.5 s), P2 135 s (65.5 s), P7 140 s (67.9 s), P4b 60 s (28.6 s), P4c 65 s
(30.4 s), P5 140 s (68.8 s), P6 115 s (55.1 s). Per-task batch wall cap (`episode_timeout_s`, the recorder's): P1 3600,
P2/P7 5400, P4b 3600, P4c 5400, P5 6000, P6 5400 s.

```bash
# 1-episode GPU smoke per task (dev seed 1: plan.py fills randomize.sample params, specs marked "dev")
for t in P1 P2 P7 P4b P4c; do
  PYTHONPATH=.:robots ~/.venvs/praxis-eval/bin/python -m learning.eval.plan --task $t --policies scripted hold --dev-seeds 1 -o /tmp/smoke_$t.json
done
# hold-out: --task P4b --policies scripted praxis --praxis-url ws://<ip>:8001/ws --checkpoint <ck> --n 20 (learning/data/holdout/T3_P4b.json)
```

**Not verified on a GPU yet** (built offline: `python -m learning.eval.test_t2t3` with fakes, plans for every task):
the whole T2/T3 episode against a live server; that the referee's balance / thermocouple readings agree with the
routine's on a scripted run; the snapshot names `bench_scale_ne` / `sample_dish` for P2/P7 drift; that P2/P7's balance is
on and tared at the start (the routine presses the keys if not; a learned policy would have to); `report.py` /
`sidebyside.py` still draw the P4a-specific views.
