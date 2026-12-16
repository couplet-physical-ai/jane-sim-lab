# The arm's actuators as recorded (jane-hegemon D103)

Worker era2-actuator, Nov 24 2026. The operator's ruling D103: every physical spec of the real arm that is on record goes into the
simulated arm's model, the motor torque ceiling first, and **hard stops never**: no end stops, travel stops, e-stops, trips or
workspace bounds, anywhere. Heat and torque monitors live in the controls layer (`robots/lab_autonomy/capacity.py`), which
this change does not touch.

## How a stage gets it

The OpenYAM cell (`robots/openyam_cell.usda`) has a variant set `actuators`:

- `ideal` (**default**): the vendor model as before. Every drive has `maxForce = inf` and the openyam-bench server sets
  1e9. The composed stage is byte-identical to the lab layer: flattened `lab_boat_fill` 821965c6b1793b26, the cell
  125795c1fbadfcd6, `lab_furnace_a` 4ef5b79ceb5e0482 (sha256/16 of the flattened text, measured on the box).
- `recorded`: each driven joint's `drive:*:physics:maxForce` is the recorded torque ceiling, with its source beside it in
  the cell file, plus PhysX's drive performance envelope (`PhysxDrivePerformanceEnvelopeAPI`, speed terms neutral).

A stage selects it on `/World/Bench`: `variants = { string actuators = "recorded" }` (jane-hegemon kit: task.json
`"actuators": "recorded"`). `serve_lab.LabIsaacBackend` calls `lab_autonomy/actuators.py` after the arms are set up. If
no arm joint of the composed stage carries a finite authored `maxForce`, nothing is touched. Otherwise PhysX's max effort
on those drives is set to the authored value. With the envelope API on, PhysX bounds the drive's force **plus** the
controller's feed-forward joint force (gravity compensation, the gripper's closing force) by that max force, so the
whole MIT torque `kp (q* - q) + kd (dq* - dq) + tau_ff` is bounded, as on the real driver. The server's control law
runs unchanged.

## What PhysX does, measured on the lanes' Isaac 6.2 (GPU, TGS, 240 Hz; `probe_act.py`, left J1, drive gains 0)

| test | no envelope API | envelope API, neutral speed terms | envelope API, DC speed terms (5.86 rad/s, 0.123 rad/s per N m) |
|---|---|---|---|
| 40 N m joint force under maxForce 28: acceleration vs maxForce 1e9 | 1.00 (not bounded) | **0.706 = 28/40** (bounded) | n/a |
| PD drive pushing J1 3 rad away (maxForce 28): top speed | 18.4 rad/s | 18.4 rad/s | 5.6 to 5.7 rad/s (the motor's droop while driving) |
| J1 coasting from 8 rad/s, no drive effort | 7.9 to 7.0 (friction) | same | same: the speed term is **not** a clamp on the joint |
| PD braking J1 from 5.5 rad/s, 12 ticks | 4.7 to 0.0 | same | **5.3 to 4.0**: braking taken away |
| PD braking J1 from 7.0 rad/s | 6.1 to 1.0 | same | 6.9 to 6.1 |

A real DC motor loses torque with speed only while it drives. When it brakes, the back-EMF helps it. PhysX's envelope
applies the droop to the drive's effort whatever its direction, so a fast-moving joint could not be stopped. The
torque-speed curve therefore stays out: the speed terms are neutral (known gap below).

The first build put the feed-forward into the drive's position target (`q* + tau_ff/kp`), which also bounds the sum. That
build moved where PhysX's static joint friction holds the empty arm inside its band: a far empty rest sat 4.4 mm low
instead of about 1 mm, with J2 at +4.4 mrad and J3 at -4.4 mrad, the band's edges. The envelope keeps the server's
control law as it is, so it is the variant's way. The fold is kept only as the fallback for a cell that authors a ceiling
without the envelope API.

## Record table

Class: **V** = vendor figure, **V-plot** = read off a vendor plot, **M** = measurement of our arm, **I** = inference (not a
figure on record: never modelled, listed as a gap). Model today = variant `ideal`.

| property | J1-J3 DM-J4340P-2EC | J4-J6 DM-J4310-2EC | gripper DM-J4310-2EC | source | class | model today | `recorded` |
|---|---|---|---|---|---|---|---|
| motor peak torque | 40 N m (V1.1; V1.0: 27) | **7 (V1.1**, the revision the lab models: `lab_autonomy/capacity.py` ARM_CAPACITY.peak 7; V1.2: 12.5) | **7 (V1.1)** (V1.2: 12.5) | Damiao manuals p.7 (DM-J4310-2EC V1.1 datasheet: peak torque 7 N m); Anvil docs: gripper rated / max force 150 / 350 N = the same motor at 3 / 7 N m | V | none (1e9) | **binding on J4-J6 and the gripper since world-l12-peak** (physical peak = min(TMAX, peak): 7 < 10; J1-J3: 28 < 40, TMAX binds) |
| driver MIT torque range TMAX (factory) | **28 N m** | 10 N m | 10 N m = 571.6 N on finger_joint1 (r 0.0174949 m/rad, Anvil SDK); squeeze on a part = half | Seeed reproduction of the Damiao datasheet; i2rt YAM driver uses +-28 / +-10 | V | none | **modelled** (world-l12-peak, overseer ruling 08:13Z Nov 29 2026: the ceiling = the motor's physical peak = min(TMAX, motor peak)): drive maxForce **28 / 7 / 400.1 N** (7 / 0.0174949; was 28 / 10 / 571.6 = TMAX) |
| rated (continuous) torque | 12 (V1.1; V1.0: 9) | 3.5 (V1.2; V1.1: 3) | 3.5 | Damiao manuals | V | no (controls-layer heat model uses 12 / 3) | not a ceiling; heat is the controls layer's (Hegemon) |
| no-load speed, 24 V | 5.86 rad/s (56 rpm) | 20.94 rad/s (200 rpm) | 20.94 rad/s = 0.366 m/s finger | Damiao manuals | V | none | **gap** (see above) |
| torque-speed slope, 24 V | -1.21 rpm/N m (stall extrapolated 47.6 N m) | -17.9 rpm/N m (12.4) | same motor | Damiao T-N curves | V-plot | none | **gap** |
| rated speed | 36 rpm | 120 rpm | 120 rpm | Damiao | V | none | not a model figure |
| bus voltage | motors rated 24 V; the OpenYAM standalone kit ships a 24 V PDU; our Devbox 2.0 robot supply (800 W) voltage not stated | | | Damiao, Anvil | V (partial) | n/a | the 24 V figures above apply if the arm runs at 24 V |
| gear ratio | 40:1 | 10:1 | 10:1, then rack r 0.0174949 m/rad | Damiao; Anvil SDK | V | yes (armature) | same |
| rotor inertia -> armature | 2.0e-5 kg m^2 x 40^2 = 0.032 | 1.8e-5 x 10^2 = 0.0018 | 2.94 kg per finger joint | Seeed (V1.0 / V1.1 values; newer revisions not published) | V | yes | same |
| controller gains, law | kp 40/65/65, kd 3/4.5/4.5, gravity FF | kp 25/12/12, kd 0.7/0.2/0.2 | kp 0.1, kd 0.04 N m/rad; 0.8 N m closing FF inside 3 mm | Anvil loader `openyam_quest_teleop.yaml` | V (live readback: arm-give-measurement.md) | yes | same |
| gripper rated / max force | | | 150 / 350 N (= the motor at 3 / 7 N m) | Anvil docs; Damiao DM-J4310-2EC V1.1 datasheet (peak 7 N m) | V | (follows from the motor) | **400.1 N on finger_joint1** = 7 N m / 0.0174949 m/rad, the motor's physical deliverable min(TMAX 10, peak 7) (squeeze on a part = half, 200 N; overseer rulings 08:13Z / 08:30Z Nov 29 2026) |
| thermal: time constant, thermal resistance, cut-off temperature | not published | not published | not published | Damiao manuals, Seeed: none | - | - | **gap**: the controls layer's 60 s is an assumption (I) |
| link masses and inertias | Anvil SDK v2 URDF inertials | | hand 0.7 kg, fingers 0.036 kg, camera 0.15 kg | Anvil SDK | V | yes | same |
| control rate | real joint loop 500 Hz (CAN) / 1 kHz (CAN-FD); `/joint_states` 500 Hz; the MIT PD runs inside the driver | | | Anvil docs | V | twin: 240 Hz physics, implicit PD drive | same (difference noted) |
| feedback quantisation (MIT) | position 16 bit over +-12.5 rad (3.8e-4 rad); velocity 12 bit over +-10 rad/s (i2rt; factory +-8); torque 12 bit over +-28 N m (0.0137) | velocity +-30 rad/s (0.0147); torque +-10 N m (0.0049) | as J4-J6 | i2rt mapping of the MIT protocol | V (derived) | no | **gap** (sensing layer, not the motor model) |
| encoders | 2 x 16-bit single-turn magnetic (motor + output side), V1.1 | same (V1.2) | same | Damiao | V | no | gap (same layer) |
| command quantisation (MIT) | kp 0-500 / 12 bit (0.122); kd 0-5 / 12 bit (0.00122) | | | i2rt / Damiao | V (derived) | no | gap |
| backlash | not published; 10-30 arcmin is a guess for the gear class | | | - | I | no | out |
| joint friction | static 0.30, dynamic 0.255, viscous 0.30 | 0.06, 0.051, 0.03 | finger 1.0 N, 5 N s/m | i2rt feed-forward value; OpenArm identification on the same motors 0.40 / 0.166 | I | yes (asset, as before) | same (known gap of note 16) |
| joint travel ranges | -150..180, 0..210, 0..230 deg | -95..95, -90..90, -135..105 deg | 0..0.05 m per finger | Anvil SDK | V | never modelled | **never** (D103 ruling 2) |
| Anvil SDK `max_dps` 216 / 720 deg/s, `tcp_max_mps` 1.5 | | | | Anvil SDK | V (a controller setting) | no | never in the model (a rate limit; controls layer) |

**Hardware revision.** Anvil does not say which Damiao revision it ships. Since world-l12-peak (overseer ruling 08:13Z
Nov 29 2026, D103 motor saturation: the ceiling is the motor's physical peak) the `recorded` ceilings are min(TMAX, motor
peak) with 4340P V1.1 (TMAX 28 < peak 40: 28) and 4310 **V1.1** (peak 7 < TMAX 10: **7** on J4-J6 and the gripper, 400.1 N
on finger_joint1), the revision `lab_autonomy/capacity.py` ARM_CAPACITY.peak (7) already assumes. Before it, the wrist and
gripper followed `openyam-bench specs/openyam.yaml` `ref_effort` 4310 V1.2 (TMAX 10 < peak 12.5: 10). With 4340P V1.0 the
J1-J3 ceiling would be 27. Reading the `hw_ver` register on one unit settles it.

**Which ceiling binds.** 28 N m is the MIT protocol's torque range: the feed-forward command and the torque feedback are
encoded within it. Damiao does not publish whether its firmware also caps the PD part computed on the motor at TMAX, or
only at the current limit (peak 40 N m). D103 names 28. A stall test closes it: hold one joint against a rigid stop with
a large position error and read the phase current.

## Known gaps (not modelled, with what would close them)

1. **Torque-speed droop:** PhysX's envelope also takes braking away (table above). It would need a quadrant-aware motor
   model in PhysX, or a measured speed-torque test on the real arm plus a per-tick server model. At the ceiling, the droop
   would bind only above 2.4 rad/s on J1-J3 and 4.0 rad/s on J4-J6.
2. **Heat:** there is no vendor thermal figure. The controls layer's I^2t model and its 60 s time constant are
   assumptions. Closing it takes a winding-temperature log on the real arm (driver register) under a held load.
3. **Hardware revision** of the motors (above).
4. **Feedback and command quantisation, encoder resolution:** these belong to the sensing layer, not the motor model.
5. **Backlash, gear and link compliance, friction:** not on record. The one-hour load test is in `arm-give-measurement.md`.
