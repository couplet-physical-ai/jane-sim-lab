# Paradigm 5: Scripted + Jev

Thread vla-jev, VLA bake-off (BRIEF.md, "Paradigm 5"). Code: `learning/vla/jev/`. Scored against scripted-alone,
the VLA candidates and Praxis on the same frozen suites, with the bake-off referee (`learning.eval.referee`, A8 GT).

## The two parts

1. **Mainline** = the scripted lab_autonomy teacher with every edge-case branch WITHHELD, by instance-level
   monkeypatches applied at the start of the policy clock (`mainline_t1t2.py` P4a/P1/P2/P7, `mainline_t3.py`
   P4b/P4c/P5/P6). Nothing under `robots/lab_autonomy` is edited. The pre-registered rule, the 24 withheld branches,
   the borderline branches kept and the per-task sensor/GT audit are in `WITHHELD_t1t2.md` and `WITHHELD_t3.md`.
   - P4a: retry after a failed pick, put-back + bad-spot retry, retry after verify, re-centre iterations >= 2,
     next pre-grasp yaw after an execution failure.
   - P1: grasp-height side-step, second look with the hand camera, skip a failed inspect roll.
   - P2/P7: re-centre iterations >= 2, re-grasp, door re-push, door re-open.
   - T3: door top-up strokes, pinch re-centre, second boat look, push strokes >= 2, close strokes >= 2,
     execution fallbacks, P6 contact follow / re-aim / ball re-check / wider probe look / probe upright.
   A withheld branch fails the routine its own way (`reason = "withheld:<id>: ..."`) and reports to the supervisor.
   The chaos v2 restart pre-roll (setup, before the policy clock) runs the full teacher, as for every other policy.
2. **Jev supervisor** (`supervisor.py`, an episode hook: `hooks: ["learning.vla.jev.supervisor:make_hook"]`,
   `jev: {"mode": "jev"}`; `"mainline"` = the mainline alone, the control rows).
   - **Monitor (async, in `on_frame`)**: every 1/3 s of sim time, when no request is in flight: the robot's own
     top + wrist_l + wrist_r frames (the last frame the RTX annotator delivered: one 30 Hz frame old,
     CAMERA_LAG.md) as JPEG (max side 640, min side >= 280), plus its own sensors (gripper opening / effort /
     closed-on-object per arm, arm moving) and the routine's own caption (its stage). Questions: Choice
     CONTINUE / PAUSE / ABORT_STAGE + Noul "a person's hand in the work area". The answer applies only once the
     sim clock passes t_obs + the call's measured wall latency (latency-faithful).
     - PAUSE (P >= 0.5 and hand >= 0.65, 1 vote): the arm stops where it is (executor stop) and holds until 2
       clearly-clear votes (P(PAUSE) < 0.3 and hand < 0.3; an uncertain vote keeps the hold; <= 8 s), then finishes
       the SAME planned joint path from where it is, re-timed at the contact speed caps (the path's collision
       checks stay valid). Synchronized two-arm moves are not paused.
     - ABORT_STAGE (P >= 0.8, 2 votes): the running motion stops and fails; the routine's own failure path runs.
   - **Decision point (sync)**: when the mainline returns without success (a withheld branch fired, or its own
     check failed), Jev sees the same inputs + the routine's failure reason + the attempt history and picks
     RETRY_STAGE / REGRASP / REPLAN_TO_OBSERVED / WAIT_CLEAR / GIVE_UP (+ a Box on the ball, film overlay only).
     All but GIVE_UP: back off (open grippers that may hold something, 5 cm straight up, park: `resume.back_off`,
     the routine's own planner + executor, robot state only) and run the mainline again from its own perception
     (every routine starts with park + look). WAIT_CLEAR first holds still until Jev sees no hand (<= 8 s).
     At most 3 mainline attempts with motion (the withheld teacher's own retry budget). The robot waits for the
     answer (sim clock advanced by the call's wall latency).
     - Look again: an attempt that ended before any motion (< 0.5 s: its own look found nothing to do, e.g. a hand
       over the dish) is not a motion attempt; the robot holds >= 2 s and until Jev sees no hand, then looks again
       (<= 3 such looks).
     - Retries vary (P4a): never the identical deterministic attempt: a pick that failed after its pre-grasp
       excludes that grasp yaw (from the arm's own joints), a failed place excludes that spot.
     - Look wider (P4a): the dish is empty and Jev says REPLAN_TO_OBSERVED / REGRASP (or a second settled look
       finds it empty): the pick search grows from the dish (8 cm half-square) to the bench round it (14 cm),
       taking only the robot's own depth detections that rest on the table, never in the boat's region. This is a
       capability the full teacher does not have (Jev-layer code, disclosed).
   - **Inline judgement (sync)**: when the mainline's own post-motion check flags a case it has no handling for and
     whose corrective motion is withheld (`door_topup`: a door stroke ended >= 8 mm short; `T1/B.recentre_iterate`: the
     ball still 1-2 mm off the aim after one grasp-height side-step), Jev looks first: GO_ON (Jev's choice) continues as if
     the check had passed, with NO corrective motion (the top-up stroke / further side-steps stay withheld); STOP or
     any error fails the attempt the mainline's way (fails CLOSED). Counted per row (`accept_asks`, `accepted`). This is
     Jev judging that the scene is already good enough, not Jev doing the teacher's correction.
   - Any Jev error / timeout fails OPEN (CONTINUE; at a decision point one retry).

## How general is the Jev layer? (generic vs task-specific pieces, as frozen)

**Generic (same code and wording for all 8 tasks):**
- The monitor question (CONTINUE / PAUSE / ABORT_STAGE + "a person's hand in the work area"), sent every 1/3 s with
  the robot's 3 cameras, sensors and the routine's own caption; PAUSE / resume / ABORT handling in the executor.
- The decision point after a failed attempt (RETRY_STAGE / REGRASP / REPLAN_TO_OBSERVED / WAIT_CLEAR / GIVE_UP), the
  back-off, the 3-motion-attempt budget, look-again after an attempt that made no motion, WAIT_CLEAR holds.
- Latency-faithful timing, fail-open on errors.

**Task-specific pieces (each one written for a task or a failure seen on dev seeds):**
1. `TASK_TEXT`: a one-line task description per task (8 lines), sent as `task` in every question.
2. The decision question adds a "ball" Box for P4a only (film overlay; no control use).
3. Retry variation, P4a only: exclude the failed grasp yaw / place spot (written after nominal P4a 900029 failed 3x
   identically).
4. Look wider, P4a only: widen the pick search from the dish (8 cm) to the bench round it (14 cm), table-resting
   detections only (written after v2 hand_steal_relocate / hand_push_target dev rows). A capability the full
   teacher does not have.
5. Inline judgement, with a question written for each check: `door_topup` (P4b / P4c / P5), with separate
   door-open and door-close wording, and `T1.recentre_iterate` / `B.recentre_iterate` (P4a / P2 / P7, the
   ball-offset question). These are the 3 of the 24 withheld branches that Jev gets an inline question for; the
   other 21 only reach the generic decision point. For the door question, the sensors block also carries
   `furnace_door_lift_mm`, the furnace door-lift reading that the mainline routine already takes. On the close-door
   frames Jev could not see the door: with the images alone it said GO_ON about half the time. The close-door
   question names the reading (`sensors.furnace_door_lift_mm`, 0 = shut); with it, 0 mm gave GO_ON at about 0.9 and
   41 mm gave STOP at about 0.97 (offline, one dev frame set). The open-door question does not name the reading. The door wording was reworded once on dev, after Jev said STOP
   on 7 of 7 asks; the rewording was checked offline on one saved dev frame set.

**Thresholds tuned on dev seeds (900020-029, never the hold-out):**
- `pause_gate` 0.5, from training-split frames.
- `hand_gate` 0.65, raised from 0.5 after false pauses in nominal P2 900021.
- `clear_gate` 0.3, after a resume on hand 0.48 hit the hand.
- `abort_gate` 0.8 with 2 votes.
- `give_up_gate` 0.7.
- `accept_gate` 0.5, which is Jev's own argmax; it was 0.6 before the door rewording.
- `instant_s` 0.5, `look_again_s` 2.0, `wide_m` 0.06.

**Retries:** for T3 tasks, RETRY_STAGE restarts the whole routine from its own park and look. It does not resume
at the failed step. P4c gets no retry (`retry_tasks` leaves it out). On dev, a P4c retry after the door had shut
re-planned the push into the closed door, and each planner call took 27 min of wall time. A failed P4c attempt
therefore ends the row, as it does for the mainline.

## What Jev sees and never sees

Sees: the robot's own 3 cameras, gripper and joint-motion sensors, the routine's own captions and failure reasons.
Never: simulator ground truth, the chaos scenario definitions or parameters, the referee, the hold-out lists.

## GT disclosure (the mainline itself; unchanged from the scripted reference)

From the subagent audits (WITHHELD_*.md): no routine decision reads `bench.world` ball poses. The planner's
collision map is built from the episode's USD stage (static fixtures at their authored / randomised initial
poses, not tracked if moved). P2/P7 read the balance's affordance frames as taught points and the door-slide joint
and display state (door switch / instrument display stand-ins). T3 read the furnace door lift joint, wedge
affordance poses and live furnace/bench body frames (P5 `station_moved`), the 301 power display (P4c), and P6
probe / clip affordance poses and the TC reading (a real instrument display). Debug GT reads are off
(`LAB_DEBUG_GT` unset).

## Latency (TypeSafe api.typesafe.ai, model jev default)

- Devbox, 3 images (416x260 sample frames), monitor questions: p50 99 ms, p95 196 ms (n=20); decision: p50 87, p95 157.
- From vla-bench-3 (us-east-1): p50 105, p95 217 ms (n=12). In-episode smoke (P4a 900020): 31 calls, 0 errors,
  p50 102 ms, p95 188 ms, ~3.3k input tokens per call.

## Outputs per episode

`jev_events.json` (film overlay: t_sim / t_video / t_policy, action, reason <= 8 words, frames = the exact JPEGs Jev
got in `jev_frames/` with Jev's own Box outputs in pixel xyxy), `jev_calls.jsonl` (every call), and the row's
`hook_results.jev` (withheld ids applied / fired, attempts, calls, errors, latency, pauses, aborts, decisions).

## Run / score

```
python -m learning.vla.jev.plans {nominal|chaos_v1|chaos_v2_dev|chaos_v2|labday} --config {ml|jev} ... -o plan.json
BOX=<host> learning/vla/jev/jev_box.sh {seed|sync|check|launch RUN PLAN LANES PORT0|status RUN|pull RUN|kill RUN}
python -m learning.vla.jev.score <run dirs...> -o summary.json --md summary.md
```
