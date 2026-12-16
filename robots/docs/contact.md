# Finger-pad contact on the GPU world (era2-contact, jane-hegemon D99)

**Problem.** On Isaac (GPU PhysX, the lanes' server) the wrist force reading (`lab_autonomy/wrist_sense.py`) was exact
off contact and right on average in contact, but swung 2-5 N frame to frame (per-frame peaks of 15-27 N) whenever the
fingers pressed something; the joint torques showed the same. Force-searched fits, a steady press while wiping and tool
use need a quiet contact.

**Cause (measured, `robots/tools/contact_lab/`).** A per-physics-tick trace of the hand and finger links' joint wrenches
(`serve_contact.py`, op `contact.trace`) with the closed fingertips held 7 mm (commanded) into the bench: the contact
was not a contact but a bounce. One fingertip took a single-tick impulse of 40-70 N every 4-5 ticks (53-74 Hz) and
nothing between; at each impulse the wrist joint's velocity reversed from -0.16 to +0.52 rad/s (rebound three times
the approach speed: penetration recovery of a rigid contact, not restitution). A gripped 0.2 kg block pressed on the
bench did the same against the bench (block z swinging 300 um at ~20 Hz). The frame mean of 8 ticks (what the sensor
reports) inherits whatever part of the impulse train falls in its window.

**One setting at a time** (left arm, closed fingertips on the `lab_boat_fill` bench, wrist force along z, bench frame,
tared; `probe.py`: closed-loop holds = force_smoke's admittance hold, last 2 s; open loop = the TCP commanded a fixed
depth past the touch, identical commands in every row; slide = `force_hold_move` 5 N over 6 cm; std of the 30 Hz
frames, in N; tick = mean in-frame std of the 240 Hz ticks):

| world setting | hold 5 N | hold 10 N | hold 20 N | open loop 7 mm (mean, std) | slide 5 N (std, max) | tick std at 10 N |
|---|---|---|---|---|---|---|
| as shipped (rigid pads) | 2.60 | 3.63 | 3.36 | 9.2, 2.74 | 2.86, 10.1 | 15.4 |
| articulation velocity iterations 1 -> 4 | 2.70 | 3.18 | 3.10 | | | 16.4 |
| arm joint friction x 0 | 2.72 | | | | | |
| pads compliant k 1e5 N/m, c 300 N s/m | 1.21 | 1.98 | 1.79 | 11.2, 0.88 | | 7.3 |
| pads compliant k 1e5, c 1000 | 1.66 | | | | | |
| **pads compliant k 3e4, c 200** | **1.05** | **1.01** | **0.95** | **11.6, 0.85** | **1.05, 7.1** | **4.8** |
| pads compliant k 1e4, c 150 | 0.82 | | | | | |

Solver iterations and joint friction do not matter; the pads' contact model does. With a compliant pad the trace
shows both fingertips in continuous contact (5-6 N each, tick std 3 N) and the wrist joint's speed within +-0.05 rad/s.
The open-loop mean at the same commanded depth moves from 9.2 to 11.6 N because the load now sits on both fingertips
(the rigid contact rocked the hand onto one); the closed-loop holds hit their targets either way.

**The fix: the cell's `finger_pads` variant (robots/openyam_cell.usda).** `compliant` = PhysX compliant contact on both
arms' `PhysicsMaterials/finger_pad`: `compliantContactStiffness` 3e4 N/m and `compliantContactDamping` 250 N s/m per
contact point. The Anvil fine-tip fingers carry a dark foam/rubber pad (openyam-bench `specs/openyam.yaml`
gripper.pad_friction: "foam/rubber pad on PLA flange"): a ~2 mm Shore-A 40-60 pad over ~1 cm^2 is ~1e5 N/m, i.e. ~3e4
per point of a 4-point patch; 250 N s/m is about critical for the ~0.5 kg a fingertip carries, and k = 3e4 keeps the
contact's period well above two physics ticks at 240 Hz, so the solver resolves it. The Anvil 0.8 N m squeeze (45.7 N)
compresses the pads ~0.4 mm. Friction (1.0 / 0.8, combine max), restitution and the colliders are the vendor model's;
nothing is limited or clamped. (The sweep row above ran c = 200; the shipped 250 is what the pick-and-place parity
and the T911 search ran.) `rigid` (the default selection for now) = the vendor model as before, so no stage changes
until it selects `compliant`: a stage sets `variants = { string finger_pads = "compliant" }` on its `/World/Bench`
(jane-hegemon's task kit: task.json `"finger_pads": "compliant"`). Whether `compliant` becomes the default is decided on
the pick-and-place parity (jane-hegemon docs/concepts/touch.md).

**Lineage-12 boundary: pad damping 10 (the pad switch, lab-wide).** With the world-l12-boundary scene (480 Hz, every
body's position iterations clamped to min = max 64) and the solver flag
`physxScene:enableExternalForcesEveryIteration` on, the compliant pads' damping is 10 N s/m per point, not 250
(stiffness 3e4 unchanged). c/k = 250/3e4 = 8.3 ms is two 240 Hz steps and 8-70 x the critical damping of a 0.1-8 g
part: the damping force pushed a light free part through both pads and squirted it out (jane-hegemon
set/pad-contact.md, the per-task `pad_contact` switch, now the cell's value). Gate evidence (C1-C12, the light-part
two-hand canary, the named failing cases, a threaded seat, the per-part-mass screen sqrt(k n / m) dt and the cost):
jane-hegemon l12-world/padflag.md.

The sensor is unchanged: `wrist.read` already averages the 240 Hz ticks over the 30 Hz control frame (a box filter, -3
dB at ~13 Hz), the way a streaming F/T sensor's own output filter does.

**Not changed, still rigid:** object-environment contacts (a held part on a fixture, a block on the bench) are rigid
metal/plastic pairs; with the pads compliant the held part is carried by the pads' friction (rigid) and can still
bounce on a fixture. The force moves read the frame mean through a low-pass and a 3-frame confirmation
(`guarded_move(confirm=, alpha=)`; the 60 N stop reads every raw frame).

**Pick-and-place parity** (P4a, jane-hegemon's D83 frozen reference with L2 off, through the lanes' server; nominal +
v1:friction_low + v1:different_ball, reg + hard, 4 seeds each = 24 cells, the same cells and seeds every run; one
g7.8xlarge): rigid pads run A 21/24 success (21 strict, 0 grasp slips), compliant pads 22/24 (22, 0), rigid pads run
B 20/24 (20, 1). The two rigid runs flip 3 of 24 cells between them; the compliant run is within that noise.

**T911 force search** (jane-hegemon tasks/kit/insertion.py `FORCE`, docs/concepts/touch.md): with compliant pads and the
filtered, confirmed guarded stop, seated from a 2 / 3 / 4.5 mm miss: 12/12, 11/12, 5/12 (0.5 and 0.2 mm clearance
together); hard-profile wrist faults 3/6 at 4.5 mm; no guarded stop in free air; the 60 N stop never had to act.

Reproduce: `LAB_CONTACT_CFG='{"pad_compliant": [30000, 200]}' LAB_GPU=1 python robots/tools/contact_lab/serve_contact.py
serve --backend isaac --port 8790 --stage robots/stages/lab_boat_fill.usda --rosbridge-port 0 --no-teleop`, then
`python robots/tools/contact_lab/probe.py --target ws://127.0.0.1:8790 --trace --out probe.json` (`--quick --pre-drop
0.39` for a shorter run). Keys of `LAB_CONTACT_CFG`: serve_contact.py's docstring.

## The part in the pads (era2-pads, jane-hegemon D99 note 8 condition 5)

**Reported:** on T911's force search a gripped pin seemed to sit about 9 mm lower in the pads than the grasp plans (the
guarded descent stopped 4-9 mm higher than a pin resting on the jig's mouth allows), and with rigid pads 3 of 5 pins
"slid in during the descent" (the hand sank 29 mm).

**Measured** (`robots/tools/contact_lab/pad_offset.py`: ground-truth part pose in the measured TCP frame, forward
kinematics of the encoders, minus the plan's: the part's centre PAD_X ahead of the TCP, the fingertips `grip depth`
below its top, as `tasks/kit/routine.py PickPlace.grasp_poses`; and T911 itself, the kit's own pick and force path,
with the same ground truth logged at every routine note and around every force move; dz > 0 = lower in the hand):

| check | rigid pads | compliant pads |
|---|---|---|
| fingertips below the TCP (closed tips touched on the bench, 2 N) vs spec TIP_BELOW_TCP 22.70 mm | 23.21-23.60 mm | 22.97-23.06 mm |
| carton 55 x 45 x 75 mm, 0.18 kg, grip 45 mm: dz after close / lift / 2 s hold / 15 cm carry | +0.63 / +0.63 / +0.63 / +0.63 mm | +0.45 (all four) |
| T911 pin 20 x 20 x 50 mm, 0.157 kg, grip 38 mm (the kit's pick, transport, over the hole) | +0.2 to +0.35 mm (3 picks) | +0.06 to +0.34 mm (5 picks) |
| the same pin on the flat bench, grip 38 mm, squeeze 1.6 N*m: close / lift / hold / carry | | +0.58 mm (all four) |
| **after the force path's second squeeze** (`fit.force` `force_grip_torque` 1.6 N*m, before the tare) | +0.3, +0.9 (nominal, after the search); **+7.0** (4.5 mm miss) | **+9.1, +9.1, +9.3, +5.9** (T911); **+10.7** (flat bench) |

The colliders are the Anvil fingers' (USD hulls = URDF = spec: tips at hand z 102.7 mm, TCP at 80 mm), the TCP is the
spec's, and the pick puts the part where the plan says within 1 mm, on either pad. **The offset is a slip at the second
squeeze.** The executor's force close (`_GripJob`) restarted its light find phase on fingers that already held the part:
target at the fingers, FIND_TORQUE 0.2 N*m. Through the Anvil gripper law (PD 326.7 N/m + the closing feed-forward,
ramped down within 3 mm) the squeeze fell from ~48 N to ~2.8 N in one frame and stayed at ~12 N for the find's 0.1 s
(`tests/test_grip_law.py`, the law model), and the pin slid down through the pads. It is not a model error: a real
Anvil gripper given the same commands lets go the same way (the law is the vendor's), and it happens on rigid pads too
(the 4.5 mm-miss cell); the compliant pads only make it happen every time. So the model stays as it is and the
controls are fixed. The guarded descent then read the slid pin as "the part sits lower than planned".
The rigid-pad "slid in during the descent" was a misreading: ground truth has the pin firmly held (+0.3, +0.9 mm). A
38 mm grip on the 50 mm pin leaves 12 mm below the fingertips, so the pin goes ~13.6 mm into the 25 mm bore before the
fingertips land on the jig's chamfer (guard stop at 12.8 mm below the mouth by the estimate, 13.6 mm by ground truth);
the press seats it after the release.

**The fix (controls layer; nothing in the server or the model, no limit):** a squeeze on fingers that
still hold a part (the last squeeze on that side ended stopped on it and the fingers are within 1 mm of that stop)
skips the find and ramps from the held target and torque to the new ones; an open or an untorqued command clears the
hold. It is OFF on lab main (see the world key below) so lineage 9 keeps the old close; the lab branch
**`pads-default`** (one commit) turns it on together with the compliant pads (`openyam_cell.usda` finger_pads default
`compliant`), so contact physics and the grip change once, at lineage 10.

**After the fix** (pads-default tree = compliant pads + the fixed close): T911 ground truth right after the second squeeze
**+0.07, +0.11, +0.05 mm** (3 picks; the guarded descent then sank 20 mm from 20 mm over the mouth, as planned, and
stopped on the chamfer); flat bench, grip 38 mm: **+0.33 mm** after the second squeeze (+10.7 before), the hand stopped
on the bench **0.48 mm** from where the plan puts it (11.9 before); a held-out task's vial (a 20 x 60 mm cylinder, 0.022 kg, grip
30 mm) +0.44 to +0.47 mm through close, lift, hold, carry, second squeeze. T491 flat box (60 x 40 x 25 mm, grip 12 mm) +0.45 to +0.48 mm through the same, the hand stopped on the bench 1.1 mm from the plan.

**Not the pads: the arm's own tracking error under load** (era2-f8-ft-2's T985 finding: the loaded arm sits ~2.7 mm
toward the robot at the grasp). The part-in-hand numbers above are taken in the MEASURED TCP frame, so they hold the
pad/grasp component only. The arm's error is separate and larger: measured minus commanded TCP (PD sag of the
Anvil MIT gains), flat bench: 1.0-2.1 mm with the hand open at the grasp, 1.5-2.3 mm after the close, 2.8-3.6 mm
lifted, 3.0-4.0 mm held, 4.1-4.8 mm while carrying, 5.9-6.3 mm pressing 5 N; T911 over the hole 3.1 mm low (the
0.157 kg pin). Its horizontal part at the grasp puts the part off-centre along the pads (T911: 0.4-2.0 mm either way).
The fix above does not touch it. The force path's estimate is immune (it compares measured TCPs: forward kinematics
of the encoders, before and after the descent), and corrections from joint readings belong in the routines (the
insertion's settle-and-correct over the hole, T985's at the grasp); nothing is clamped or limited.

**Opt-in, behind the lineage-10 world key (D99 note 17).** The fixed close runs only where the episode
stage's root layer carries `customLayerData` `"exowatt:resqueeze" = "1"` (jane-hegemon task.json `"resqueeze": true`
writes it, beside `"finger_pads": "compliant"`; `learning/eval/episode.py` sets `Executor.resqueeze` from it) or with
`LAB_RESQUEEZE=1`; otherwise the old close, so nothing lineage 9 pins changes. Branch `pads-default` (not merged) is the lab side of the switch: cell default `compliant` and `LAB_RESQUEEZE` default 1. **Would the real gripper
do the same? Yes:** the find phase is ours, not the Anvil firmware's; the vendor law (PD on the finger position
plus the closing feed-forward) loosens on the same commands. The bug was our controls treating a held part as a new
grasp; the routine's second, firmer squeeze is deliberate and stays. **Past exposure:** 0 of 108,561 stored cells
(jane-hegemon lineages 1-8 and lineage 9's READY T9xx records) ever squeezed a held part again: the force path
(`fit.force`) is off in every task and the two-stage close (`LAB_TWO_STAGE`) is off by default
(jane-hegemon `era2/resqueeze-exposure.md`).

**Pads + fix, the touch tables again** (pool box, tree = pads-default): wrist reading frame std (N), closed-loop hold
5 / 10 / 20 N: **1.63 / 0.96 / 1.31** (rigid 2.60 / 3.63 / 3.36, compliant 1.05 / 1.01 / 0.95), slide **1.27** (2.86,
1.05); open-loop holds 1.0-1.1. T911 search, the recommended config, deliberate miss along +x, seated (found, false found)
at 0.5 / 0.2 mm clearance, 3 tries per cell: 2 mm **3/3 (1, 0) / 3/3 (2, 0)** (era2-contact,
old close: 6/6 / 6/6); 3 mm **2/3 (2, 0) / 1/3 (1, 0)** (5/6 / 6/6); 4.5 mm **2/3 (2, 0) / 1/3 (1, 0)** (3/6 / 2/6); no
false find. 5 of the 6 failures are the 5 cells where the pin lay at yaw 170-176 deg (the hand turned ~180 deg): there
the pin sat 2.6-2.8 mm off-centre along the pads ALREADY AT THE CLOSE (ground truth, measured TCP frame; the other cells
-1.2..+1.5 mm), so the search started that much farther off. That is a grasp-position error, not the pads and not the
re-squeeze (it is there before the second squeeze): a world-frame offset at the grasp shows along the pads with a sign
set by the hand's yaw, like T985's ~2.7 mm arm give (era2-sag, D99 note 16); re-check on the assembled lineage-10 world.

**Still not faithful:** a held part against a fixture is rigid metal on metal (only the finger pads are compliant), so a
pressed pin still chatters on the jig's top; the spiral's tilt option reports false finds (its lean alone sinks the
hand 1.4-2.3 mm): do not use it; the arm's give under load is era2-sag's (D99 note 16).

Re-check: `python robots/tools/contact_lab/pad_offset.py --target ws://127.0.0.1:PORT --out off.json [--press]
[--bench-top 0.023]` against `serve_contact.py` or `serve_lab.py` on `robots/stages/lab_boat_fill.usda` (the bench
top 0.023 m at the left arm's spot; `--parts carton,vial,pin,pin_deep,flat`, `--torques 0.8,1.6`; set
`LAB_RESQUEEZE=1` for the fixed close on lab main).

## Pad pairs (lineage 12, jane-hegemon l12-world/padmu.md part 5)

The finger pads carry one PhysX material, `finger_pad` (mu_s 1.0 / mu_k 0.8, combine `max`; openyam-bench
specs/openyam.yaml lists it `source: []`, `confidence: inferred`). PhysX has no per-pair friction table: a contact uses
one combine mode (the higher-priority of its two materials' modes, average < min < multiply < max; `PxMaterial.h`), and
the kit's part materials author none (average), so every pad pair is max(1.0, part) = 1.0 / 0.8.

For a part class whose **sourced** elastomer pad-pair range excludes 1.0 the cell carries a per-class pad pair
(`robots/padpairs/openyam_padpairs.usda`, a sublayer of this cell):

- a copy of the 24 finger-pad hulls (`<finger>/pad<class>_cN/hull`: the same points, transforms, contact / rest offsets,
  torsional radii and convex-hull cooking as the vendor hulls; the finger links' mass, inertia and COM are authored, so
  the copies change no mass) bound to `finger_pad_<class>` (the sourced value, combine `max`; compliance = the
  `finger_pads` variant, as `finger_pad`);
- collision groups under `PadPairs`: `PadMain` (the 24 vendor hulls) filtered against `Parts_<class>`; `Pad_<class>`
  (the copies) filtered against `NotParts_<class>`. The kit's episode stage (jane-hegemon `tasks/kit/padpairs.py`, task.json
  `pad_pairs`) fills `Parts_<class>` with its class items and `NotParts_<class>` with `</World>` minus those items
  (omni.physx 110.4 does not read `physics:invertFilteredGroups`, hence the complement group);
- the copies' collisions are off in the variant `pad_pairs = "off"` (the sublayer's default selection) and on only in
  `pad_pairs = "on"`, which the kit selects together with the two collections; both values live in the variants (a local
  opinion would be stronger than any variant). A stage that does not opt in is unchanged.

A class item meets only the copies (its pad pair = max(class value, part)); every other item meets only the vendor
pads (1.0 / 0.8, as before); no part's material, collider or non-pad pair changes.

Classes:

| class | parts | pad pair mu_s / mu_k | source |
|---|---|---|---|
| paper | paper, card, cardboard, cartons, kraft, corrugated board | **0.65 / 0.52** | rubber on cardboard, clean and dry, mu_s 0.5-0.8 (Engineering ToolBox, *Friction and friction coefficients*, web.archive.org capture 2026-10-31) -> mid 0.65; mu_k = 0.8 x mu_s (the pad material's own ratio: inferred) |

Not a class (1.0 inside a sourced range, or no sourced pad-pair range): glass, metals, hard plastics (rubber on solids
1.0-4.0, RoyMech tribology table; rubber on metal 1.0, tribology-abc; soft rubber on glass 1.2-1.6, Roth, Driscoll & Holt
1942, J. Res. NBS 28:439); polypropylene / polyethylene (no sourced rubber-polyolefin value; rubber on solids 1.0-4.0
covers them).

Regenerate after a hull change: `robots/tools/padpairs_cell.py robots/openyam_cell.usda <snippet> paper 0.65 0.52`,
then `robots/tools/padpairs_assemble.py <snippet> robots/padpairs/openyam_padpairs.usda`; check with
`robots/tools/padpairs_check.py robots/openyam_cell.usda` (24 copies, 0.0 mm from their sources, the groups, the
copies' collisionEnabled False by default / True with pad_pairs = on).
Measurements: l12-world/padmu.md section 5.
