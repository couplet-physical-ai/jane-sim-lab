# learning/data: demonstration datasets for the Praxis-1 post-training (praxis-data thread)

Owner: praxis-data. Consumers: praxis-train (`learning/praxis/`), praxis-eval
(`learning/eval/`). The teacher is the scripted lab autonomy (`robots/lab_autonomy`) on GPU PhysX: `cuda:0`, the
authored TGS scene at 240 Hz, asserted at server start by `robots/tools/serve_lab.py`. These are the same runs the
GPU campaign gated, as described in `robots/docs/gpu-campaign.md`. Nothing in `robots/` changes.

## Pieces

| File | Runs on | What |
|---|---|---|
| `randomize.py` | anywhere | `sample(task, seed, level)` returns params, a pure function of its inputs. `server_spec(params, out_dir, overrides)` writes the episode stage. `praxis_cameras_jittered(bench, params)` and `apply(bench, task, params)` do the runtime setup. The recorder and praxis-eval run this same code. |
| `praxrec.py` | server | `PraxisRecorder` plugin: rows at 15 Hz of sim time, link6 poses from the PhysX tensor view, 6 cameras. Also chaos ops: `praxrec.camera_fx`, `praxrec.prop_velocity`, `praxrec.usd_set`. |
| `serve_rec.py` | box | `robots/tools/serve_lab.py` with the plugin added. Same CLI. |
| `record_ep.py` | box | One episode: `run_phase`'s sequence plus DR plus the recorder. Writes `episode.json` (labels) and `events.json`. |
| `worker.py` | box | One port and a list of seeds. Starts a fresh server per episode (up to 4 tries; Isaac 6.2 parse segfaults). Restartable: skips seeds that already have `episode.json`. |
| `aggregate.py` | devbox | Episode directories to LeRobot v2.1 datasets `<id>_success/` and `<id>_failed/`. |
| `box/` | box | `run_worker.sh`, `launch.sh` (detached, staggered workers), and `disable_autostart.sh`. The last one stops and disables the AMI's copies of teammate's services, on boxes WE launched only (overseer-approved). |
| `holdout/T1_P4a.json` | | The T1 hold-out set: 50 full param sets. |
| `dagger/` | box + devbox | VLA bake-off Phase 2 corrections (DAgger): monitor, teacher take-over hook for `learning/eval/episode.py`, noisy-replay test policy, correction labels and bake-off-schema aggregation. The teacher's resume-from-state code is `robots/lab_autonomy/resume.py`. See `dagger/README.md`. |
| `labday_rec/` | box + devbox | VLA bake-off Phase 2 lab-day chained teacher recording: the scripted teacher records vla-bench's lab-day chains (`learning/eval/labday.py`) step by step with carry-over state; chain seeds 600000-699999 are reserved for it (dev 0..999); bake-off-schema aggregation with chain columns. See `labday_rec/README.md`. |

## Seeds (agreed with praxis-train and praxis-eval)

- `0..999`: dev and gate runs, never trained on.
- `1000..899999`: training.
- `900000..900999`: hold-out. T1 uses `900000..900049`.

`aggregate.py` only takes `split == "train"` episodes. It can also refuse every seed in a hold-out file
(`--exclude-seeds-file`). praxis-train's converter drops seeds below 1000 and every hold-out seed.

## Dataset schema (LeRobot v2.1, agreed with praxis-train)

- **`meta/`**:
  - `info.json`: `codebase_version` v2.1, fps 15, `chunks_size` 1000, `data_path`, `video_path`, `features`
    with the state names.
  - `episodes.jsonl`: per episode, `tasks: [prompt]`, `length`, `seed`, `phase`, `split`, `level`, `stage`,
    `repo_commit`, `success_robot`, `success_gt`, `setup_ok`, `is_episode_successful`, the full `randomization`
    params, `setup` (start poses and drift), `subtask_bounds_s`, `gt`, `sim_s`.
    `station_drift_mm` (recordings from 2026-11-14 ~05:20Z, main below; null before): per body (`boat`, `dish`,
    `bench_mobile_1..3`, `balance`, `furnace`, `mp1`, `tc_reader`), its largest displacement in mm from its position at
    the episode's first row, read by the recorder at every row (15 fps); null if the body is not in the stage.
    `station_drift_max_mm`: the largest of those over the bodies the task must leave in place (all but the boat for
    P4b / P4c / P5, which carry or push it). Filter "strict" demos on it (e.g. <= 3 mm, the T3 station rule).
  - `tasks.jsonl`, `subtasks.jsonl`.
  - `episodes_stats.jsonl`, `stats.json`.
  - `rig.json`: arm base poses, `stage_from_world`, and every camera's mount, pose and K.
- **Rows**: one per 1/15 s of sim time. `timestamp = i/15` exactly, and video frame i is row i. Each row has:
  - `observation.state[14]`: measured positions.
  - `action[14]`: the controller's position targets on that tick, i.e. the trajectory setpoint.
  - `action.gripper_torque[2]`.
  - `observation.link6.{left,right}[7]`: `x y z qw qx qy qz` in the bench world frame, read from PhysX.
  - `is_episode_successful`.
  - `subtask_index`: 0 pick, 1 place, 2 move back.
- **State order**: `BenchDescription.state_names()`. Per arm, **`finger_joint1` comes first**, then `joint1..joint6`;
  left arm, then right arm.
- **Videos**: 416x260, H.264 yuv420p, 15 fps, crf 18, GOP 15, no B-frames.
  - `observation.images.praxis_top`, `praxis_wrist_l`, `praxis_wrist_r`: the Praxis-calibrated views
    (`openyam_bench.policies.praxis.rig`) plus the episode's extrinsic jitter. They render at 832x520 because
    RTX post-AA is off below 300 px, then a LANCZOS downsample brings them to 416x260.
  - `observation.images.top`, `wrist_l`, `wrist_r`: the cell's own pole and wrist cameras, centre-cropped to 16:10.
- **Labels**: `is_episode_successful` = robot verdict AND GT AND a clean setup (dish start drift < 2 mm) AND no
  crash. Failures go to the separate `<id>_failed` dataset, with the same schema.

## Randomization (realistic ranges only; no limits, clamps or added damping anywhere)

See the `randomize.py` docstring for the ranges and their sources. In short:

- **Placement**: cart ±15 mm / ±1.5°, dish ±12 mm, boat ±10/±4 mm / ±3°. The ball goes anywhere on the dish floor
  within 26 mm of centre, at any orientation.
- **Ball physics**: mass 24.5–27.5 g; static μ 0.31–0.41 (third-party lab).
- **Lighting**: high-bay ×0.6–1.4 at 4000–6500 K; fill ×0.5–1.5.
- **Praxis views**: top ±2 cm / ±2°; wrists ±3 mm / ±1°.

Level 0 is the nominal scene (ball spot only). Level 1 is the full set above, and is what the training and
hold-out sets use. Level 2 adds distractors.

## Running

The paths below are on the box after `BOX=<box> robots/tools/box.sh sync`.

```bash
ssh <box> 'bash -s' < learning/data/box/disable_autostart.sh          # once per new box launched from the AMI
ssh <box> 'bash ~/lab-robots/learning/data/box/launch.sh T1 1 ~/praxis-data/eps/T1 25 8781:1000-1003 8782:1004-1007'
ssh <box> 'cat ~/praxis-data/eps/T1/_worker_*.jsonl'                  # one line per finished episode
rsync -az <box>:praxis-data/eps/T1/ data/eps/T1/                       # then, on the workstation:
.venv/bin/python learning/data/aggregate.py --eps data/eps/T1 --out data/ds --id t1_p4a_r1
```

On the box, ~4 servers share one RTX PRO 4500 (32 GB). An episode is about 14 s of sim and 5–7 min of wall time
at that load.

## Chaos-DR recording (Phase 2)

The scripted teacher records demonstrations while a randomly drawn chaos scenario happens to it: a bump, a slippery
ball, a camera fault, the chaos hand, and so on. Trained policies then see bad states and the teacher's recoveries.
Only teacher successes are kept: the success label and aggregate's `_success` / `_failed` split are the same as for
nominal recording.

| File | What |
|---|---|
| `chaos_dr.py` | `draw(task, seed, registry, families=None, compound=0, keep=None, dev=False, allow_eval_suite_for_dev=False)` returns `(scenario_name, params)` and is deterministic. `build(name, params)` returns the scenario object (a `Compound` for two scenarios), the registry's `scenario_rng` and `apply_overrides`, and the episode record. `python -m learning.data.chaos_dr --task T1 --seeds 3000-3099 --chaos-dr learning.chaos.v2` previews the draws without the sim. |
| `record_ep.py`, `worker.py` | `--chaos-dr <registry>[:family,family]`, `--chaos-dr-compound P`, `--chaos-dr-keep keep.json`, `--chaos-dr-dev` and `--allow-eval-suite-for-dev`. The draw runs through exactly the `--chaos` hook path; `--chaos` itself is unchanged. The worker writes the draw to `<ep>/chaos_dr.json`, and record_ep re-draws and refuses a mismatch. Episode dirs are named `<task>_s<seed>_l<level>_dr-<scenario>`. |
| `chaos_dr_report.py` | Teacher survival per (task, scenario) from a run dir (`episode.json` plus `_worker_*.jsonl`), with a Wilson 95% interval. It writes the keep file for `--chaos-dr-keep`. |
| `tests/` | Offline pytest with a stub registry (`fake_chaos_registry.py`): `PYTHONPATH=. .venv/bin/python -m pytest -q learning/data/tests`. |

**Seed ranges (chaos-DR, v2).** Survival survey: **700000-709999**. Production recording (`--chaos-dr-keep`):
**710000-799999**. Dev dry runs: dev seeds 0..999 with `--chaos-dr-dev`. Never >= 900000 (refused), and not
400000-499999 or 600000-699999 (other recording campaigns).

**Campaign on a box.** `learning/data/box/chaosdr_queue.py survey` writes the survey queue: N (default 5) seeds per
(task, train_ok scenario) cell from 700000-709999, picked by their deterministic draw, round-robin over the cells, T2/T3
tasks first. `chaosdr_queue.py production --keep keep.json` interleaves 710000+ over the tasks that keep a scenario.
`learning/data/box/chaosdr_campaign.sh full PORT...` (from the worker's own box tree, default `~/lab-robots-chaosdr`;
results under `~/vla-data/chaosdr/`: `survey/`, `keep.json`, `survival.md`, `<task>/`) runs one loop per port that pops
one episode at a time (a fresh worker.py per episode; it waits for 7.5 GB free GPU memory, so >= 3 GB stay free), then the report and the keep
file, then production. Stop with its own `~/vla-data/chaosdr/STOP` (never `~/praxis-data/STOP`); to resume, delete the
queue file and start again (finished episodes are skipped).

**Server, stage and hooks (chaos v2).** With `--chaos-dr` the worker starts `learning/eval/serve_eval.py`
(= `serve_rec.py` + EvalOps + the chaos v2 server plugins `learning.chaos.v2.server_ops`: the hand body, camera
effects, stall ops); without it `serve_rec.py`, unchanged. A scenario's `stage_layer` wraps the episode stage (the
chaos hand, scene and physics layers) exactly as `learning/eval/batch.server_for`; `chaos_dr.json` names the stage and
the server script. The scenario object is chaos v2's `instantiate(..., task=...)` (a fresh task-bound copy; recording
task T1 is v2's P4a), its setup rng is `scenario_rng("v2:<name>:run", seed)` as in the eval harness, and the
recorder runs the scenario's episode hooks (`on_start`, `before_policy`, `on_frame`, `after_policy`, `after_settle`)
with a scripted-episode context. When a hook has `before_policy` (temporal: stall clock, restart pre-roll) it runs
after the start settle and the recording starts at the policy start: a restart's pre-roll and reboot are setup, not
demonstration, and the subtask bounds come from the teacher's run after it. `episode.json` adds `chaos_events`,
`chaos_hooks`, `chaos_hook_results`, `chaos_fired`, `policy_t0`, `preroll_s`, `moved_stations` and `chaos_invalid` (a
chaos setup failure such as a pre-roll that did not reach its boundary: the teacher did not run; the survival report
lists it and does not count it). The report also leaves out episodes whose perturbation never happened
(`chaos_dr.fired_of(setup.chaos)` False, e.g. a chaos-hand trigger with no clear strike: still valid nominal data) and
drops a cell that never fired in `--min-n` tries. Only scenarios that are train_ok in the registry AND in its frozen
`train_ok.json` are drawn. `chaos_dr.registry_sha256` names the exact scenario code of each episode.

**How a draw works.** The scenario is picked uniformly over the eligible families, then uniformly within the chosen
family. The pick uses its own stream, `[seed, crc32("chaos_dr:pick:<task>")]`. Magnitude and timing are not drawn
again here: each scenario randomises them within its own documented range, from its own
`scenario_rng(name, seed)` and `scenario_rng(name + ":run", seed)`, using the recording seed. As a result,
chaos-DR scenario X on seed s runs exactly what `--chaos X` runs on s.

**Compound mode.** `--chaos-dr-compound P` adds a second scenario from another family with probability P. The first
scenario stays the same pick as in single mode. Stage overrides compose in order, each part keeps its own rng, and
`before_score` runs in reverse order. Optional `compound_ok` / `excludes` attributes on a scenario are honoured.

**Recorded per episode.** `episode.json` gets `chaos_dr: {registry, scenario, params, train_ok}` and `perturbed`.
`params` holds the registry module and the sha256 of its source, the task, seed, split, family filter, keep list, pick
stream and pool, compound p, and for each part its name, family, `train_ok`, documented ranges and rng keys.
`setup.chaos` holds the realised perturbation (fire time, speed, ...), the same as for `--chaos`. `aggregate.py` copies
`chaos_dr` and `perturbed` into `meta/episodes.jsonl`, and `info.json` `praxis_data.perturbed_episodes` counts
the perturbed episodes.

**Rules (hard; `chaos_dr.py` refuses everything else):**

- Only scenarios with `train_ok is True`. Production uses chaos v2 (`learning.chaos.v2`). Naming a held-out
  scenario or family in the filter is refused. A scenario without `train_ok`, or without a task declaration
  (`applies_to(task)` or `tasks`, where `None` means every task), is never drawn.
- Recording seeds are 3000..899999. Seeds 1000..2999 are the nominal rounds' seeds and are refused.
- Hold-out and reserved seeds (>= 900000) are always refused, even in dev mode. They cover the nominal hold-outs,
  chaos v2 910000-919999, lab day 920000-929999 and film 930000-939999.
- Chaos v1 (`learning.chaos`, the frozen eval suite) is never used in production. Pipeline tests may use it only
  with `--allow-eval-suite-for-dev`, on dev seeds 0..999. Those episodes have split `dev` and `train_ok` false, and
  `aggregate.py` refuses both: it skips any `chaos_dr` episode whose `train_ok` is not true.
- `--chaos-dr-dev` allows dev seeds 0..999 with any registry, for dry runs of v2 before production.
- No limits, clamps or damping in the robot or the sim. Perturbations are lab events only.

**Survival filter.** The teacher survives some perturbations and not others. Before production, run a survey on
each task over every train_ok scenario. A survey covers a few hundred production seeds, and its successes are normal
training data. Then run:

```bash
.venv/bin/python learning/data/chaos_dr_report.py --run data/eps/chaos_dr_survey --min-success 0.30 --min-n 5 \
    --keep-out data/eps/chaos_dr_survey/keep.json --md data/eps/chaos_dr_survey/survival.md
```

The report keeps (task, scenario) cells with teacher success >= 30%. It drops a cell below 30% only once N >= 5. A
cell with N < 5 stays in the keep list so it keeps being sampled. Episode timeouts count as teacher failures. Server
start failures and refused draws are listed but not counted. Production recording then uses
`--chaos-dr-keep keep.json`, so each task draws only from its kept scenarios.

**Dry run on a box (dev port, dev seeds, chaos v1 as a stand-in until v2 is on main).** Sync first with
`BOX=<box> robots/tools/box.sh sync`. The command uses its own stop file. `launch.sh` would delete the shared
`~/praxis-data/STOP`, so it is not used here.

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 <box> 'mkdir -p ~/praxis-data/eps/chaos_dr_dry && cd ~/lab-robots && \
  nohup setsid timeout -k 10 10800 bash learning/data/box/run_worker.sh 8799 900-903 1 ~/praxis-data/eps/chaos_dr_dry \
    --task T1 --chaos-dr learning.chaos --allow-eval-suite-for-dev --chaos-dr-compound 0.5 \
    --stop-file ~/praxis-data/STOP_CHAOS_DRY > ~/praxis-data/w8799.log 2>&1 < /dev/null &'
ssh -o BatchMode=yes -o ConnectTimeout=10 <box> 'cd ~/lab-robots && timeout 20 cat ~/praxis-data/eps/chaos_dr_dry/_worker_*.jsonl; \
  timeout 60 python3 learning/data/chaos_dr_report.py --run ~/praxis-data/eps/chaos_dr_dry --min-n 1'
```

Once v2 is on main, run the same command with `--chaos-dr learning.chaos.v2 --chaos-dr-dev` (dev seeds, any task).
Then run the survival survey on production seeds, for example
`WORKER_ARGS="--chaos-dr learning.chaos.v2 --chaos-dr-compound 0.2" launch.sh P2 1 ~/praxis-data/eps/chaos_dr_P2 25 8781:3000-3049 ...`.
After that, record production with `--chaos-dr-keep`.
