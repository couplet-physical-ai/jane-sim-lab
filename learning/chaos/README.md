# learning/chaos: the chaos suite (praxis-data defines it, praxis-eval runs it)

Reproducible perturbations that apply identically to any policy. Each runs on the first 20 T1 hold-out seeds
(900000..900019), so each chaos run pairs with the nominal hold-out run of the same base scene.
For a given seed, the base scene is `learning.data.randomize.sample('T1', seed, 1)` with nominal Praxis cameras.
The perturbation is drawn from `scenario_rng(name, seed)`. Trigger times are in sim time from the first `tick()`.

Hook order, with `learning/data/record_ep.py` as the reference runner:

1. `ov = scen.server_overrides(params)`, then `randomize.server_spec(params, gen, ov)` to write the stage.
2. Start the server with `learning/data/serve_rec.py`. The chaos ops (`praxrec.prop_velocity`, `praxrec.camera_fx`,
   `praxrec.usd_set`) live in its PraxisRecorder plugin.
3. Add the cameras. Then `bench.sim.reset(seed, home=False)`, then
   `randomize.apply(bench, task, apply_overrides(params, ov))`.
4. `scen.setup(bench, task, scenario_rng(name + ':run', seed), apply_overrides(params, ov))`.
5. `scen.tick(bench, t_sim)` every 1/30 s of sim time while the policy runs.
6. `scen.before_score(task)`, then `task.score()`. Ground truth uses the true ball size under `different_ball`.

| Scenario | What happens |
|---|---|
| `nudge_ball` | mid-episode bump: the ball is set rolling at 0.20-0.30 m/s in a random direction, 1.0-2.5 s in (before the grasp) |
| `nudge_boat` | mid-episode bump: the alumina boat is shoved at 0.35-0.50 m/s in a random direction (slides 12-25 mm or into its neighbours), 4-7 s in (while the ball is carried) |
| `pose_far` | object pose well outside the training range: dish 30-40 mm further back (train +-12 mm), ball 34-44 mm off the dish centre (train <= 26 mm) |
| `distractors_near` | two lab objects right next to the dish: 4 in stainless crucible + ceramic foam sample |
| `light_change` | the high-bay dims to 30 % and warms to 3000 K, 2-4 s in |
| `camera_noise` | Gaussian pixel noise sigma 15/255 on every camera, whole episode |
| `camera_dropout` | each camera frame dropped (black) with p = 0.15, whole episode |
| `different_ball` | a 3/4 in Denstone 57 ball (19 mm, 8.2 g) instead of the 1 in (28 mm, 26 g) |
| `friction_low` | slippery ball: friction static 0.15 / dynamic 0.14 (train 0.31-0.41) |
| `cart_offset` | cart parked off its mark: +35-50 mm away from the bench, 25-40 mm sideways, 3-5 deg |
| `obstacle_mid_reach` | a 4x4x25 cm static stand appears between dish and boat, 1.5-3 s in |

No limits, clamps or damping are added anywhere. Every perturbation is something that happens in a real lab.
Spots near the dish were checked against the scanned clutter on bench_mobile_3, using stage bounding boxes.
`distractors_near` and `obstacle_mid_reach` sit in free cells, and `pose_far` moves the dish into the only free
direction (lab -x).

## Status: FROZEN 2026-11-13 ~19:50Z

Each scenario was checked mechanically with the scripted teacher on seed 900000; pose_far was also run on 900001.
The checks covered the trigger firing in sim time, the effect visible in the recorded views, and 240 Hz GPU PhysX.

- Scripted robot + GT success: nudge_ball, nudge_boat, distractors_near, camera_noise, camera_dropout (37/204 frames
  black on every policy camera), friction_low, obstacle_mid_reach, pose_far (2/2).
- GT success only (the robot's verify misses the placed ball, as in 4/58 nominal training episodes): light_change and
  cart_offset.
- Scripted fails by design: different_ball. The teacher's taught 28 mm size prior rejects the 19 mm ball.

## Changes before the freeze (calibrated against the scripted robot)

Two scenarios were retuned during the mechanical checks above, in commit 1f04642. Both were calibrated on the scripted
teacher only, and both landed before any Praxis checkpoint ran a chaos episode. No policy result informed them.

| Scenario | Before (60f84b2) | Frozen (1f04642) | Why |
|---|---|---|---|
| `nudge_boat` | shove 0.15-0.25 m/s | shove 0.35-0.50 m/s | The alumina boat slid only 3-6 mm at the old speed (mu ~0.5, slide = v^2 / 2 mu g), which is no perturbation. The new range slides it 12-25 mm. |
| `pose_far` | ball 40-55 mm off the dish centre, dish 35-45 mm back | ball 34-44 mm off centre, dish 30-40 mm back | 40-55 mm left only 4-19 mm between the ball and the dish wall, so the scripted planner found no collision-free grasp on seed 900000. 34-44 mm is still far outside training (ball <= 26 mm, dish +-12 mm). |

Rule: no scenario changes after 1f04642 unless both policies (scripted and the Praxis checkpoint being compared) are
re-run on the changed scenario. A report that compares rounds must use one frozen version for all of them.

