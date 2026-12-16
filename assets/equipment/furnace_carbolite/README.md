# furnace_carbolite: Carbolite Gero CWF 13/65 chamber furnace (65 L, 1300 C), 301 + 132 controllers

The Materials Lab box furnace on bench_mobile_3 (west wall). The robots open its vertical-lift door, put
MSE alumina boat crucibles (`alumina_boat_crucible`) with densetones on the hearth, close the door, switch it on and set the temperature.

`furnace_carbolite.usda` (defaultPrim `/furnace_carbolite`), built by `build_furnace_carbolite.py`;
behaviour `behavior_furnace_carbolite.py`; lab pose `placement.json`.

## Identification

| | |
|---|---|
| Make / model | Carbolite Gero CWF 13/65 (65 L, 1300 C max, 1200 C continuous), **Carbolite 301 controller + 132 over-temperature controller** |
| Confidence | **confirmed**: catalogue part (CWF 13/65 with 301 + 132); lab equipment list ("Carbolite CWF 1300 box furnace"); scan: CARBOLITE GERO logos, "CWF 1?00" badge, case 0.78 W x 0.888 H, red control fascia with a 48 x 48 controller (key row at the bottom) and a 48 x 24 over-temperature controller |
| Off the shelf | yes |

## Dimensions, mass, sources

| Quantity | Value | Source / confidence |
|---|---|---|
| External H x W x D | 885 x 780 x 945 mm; 1245 mm high with the door open | Carbolite CWF product data sheet (CWF 12/65 = 13/65 dims): official; scan W 0.78, H 0.888 |
| Chamber H x W x D | 278 x 388 x 595 mm (65 L) | data sheet: official; the manual (MEN-CWF1365 10.0) rounds it to 280 x 390 x 595 |
| Door | vertical lift, 360 mm net rise (1245 - 885) | data sheet: official |
| Mass | **165 kg** total (door 13.2 kg, keys/rocker grams, body the rest) | data sheet "Weight 165 kg": official (see *Weight: 165 vs 100 kg* below); door from part geometry (1.2 mm steel skin, bonded refractory plug 500 kg/m3, arms): estimate |
| Max power | 14 000 W (240 V) | data sheet: official |
| Heat-up | 55 min to 1200 C (empty) | data sheet: official (catalogue says 45) |
| Hearth height | 360 mm above the bench (door bottom / entrance lip) | scan (lip top 1.216 - bench 0.856): measured |
| Hearth tiles, chimney | two loose alumina hearth tiles on the chamber floor (visual split, one collision slab, 10 mm: estimate); chimney tube 50 mm x 120 mm on the roof, 0.2 m behind centre (visual only; the scan has no top coverage: position/size estimates) | manual: official that they exist |
| Lab pose | (-2.540, 1.055, 0.865) yaw 0 (front +x into the room) | scan: back 7 mm off the west wall, width centred on the scan |

### Weight: 165 kg (data sheet) vs 100 kg (manual)

The manual's section 10.0 gives "net weight 100 kg". The Carbolite CWF product data sheet
(downloaded 2026-11-12 from carbolite-gero.com/files/450793/product-data-sheet-cwf.pdf, sha256 d685ef3235abe120...,
1300 C table) lists, for CWF 13/5, 13/13, 13/23,
13/36, 13/65: **30, 47, 68, 100, 165 kg**. 100 kg is the **CWF 13/36** (36 L) column of the same table, so the
manual figure (which we cannot open here: Drive only) is most likely the 36 L value carried into the 65 L manual,
or a mis-read. Physics agrees with 165: 14 kW heating to 1200 C in 55 min needs a lumped heat capacity of
~33 kJ/K (the behaviour model), i.e. tens of kg of hot-face refractory on top of a ~45 kg steel case (4.5 m2 of
1.2 mm sheet + frame). The asset keeps **165 kg (official, data sheet)**; if someone weighs the unit or reads the
manual's table line and it says 100 kg for the 13/65, change `MASS_TOTAL` (the body link absorbs it).

Mass: explicit `physics:mass` per link (eqkit `mass_part`); the body's colliders are a solid-ish
insulation shell around the open chamber (hearth, walls, roof, back) so the boats and arms meet real
surfaces.

## Mechanisms (joints, stops, drives)

| Joint | Kind | Stops | Drive (real device) |
|---|---|---|---|
| `door_lift` (body -> door) | prismatic Z | -0.5 mm (door on the entrance lip) .. 360 mm (arm tabs on the case-side stop blocks) | counterbalance k 5 N/m (long soft spring), 123.6 N up at closed (door weight 129.6 N): 6 N residual weight closed, 7.8 N open (k 20 left 12.8 N open, only 1.2 N under the 14 N pad hold: the door crept down in Isaac); damping 40 N s/m = arm pivot friction (estimates; real door: counterbalanced parallel arms) |
| (door hold, no joint of its own) | on `door_lift` | any height | **Coulomb stick-slip friction** standing in for the two spring-loaded friction pads (20 N each, resin-bonded lining mu_s ~0.40): hold force **16 N** (`exowatt:door_hold_force_n`). The behaviour runs it on door_lift's own drive: counterbalance spring + a friction spring (16 kN/m) to an anchor it drags along beyond **1 mm** of presliding (`exowatt:door_hold_presliding_m`), aimed one step ahead. The door sticks below 16 N and slides at 16 N. Until 2026-11-13 these were two 9.6 g pad bodies (`brake_l/_r`, prismatic springs); see *GPU door-hold fix* |
| `rocker_pivot` (instrument switch) | revolute Y | 0 = OFF .. -24.9 deg = ON (paddle corners on the switch body) | over-centre snap spring (drive, target flipped by the behaviour at mid-travel) |
| `key_page`, `key_timer`, `key_down`, `key_up` (301 keys) | prismatic X | 0 (flange on the bezel bars) .. -1.5 mm (bottomed) | elastomer dome ~4 N (k 20 N/m aimed 200 mm out), damping 10 N s/m, silicone keypad material e 0.05, contactOffset 0.5 mm / restOffset 0 on keys + bezel + key bars (estimates; see *Key fix*); `exowatt.tol` 0.3 mm (real 1.5 mm stroke) |

No joint limits anywhere; every end is collision geometry.

## Robot interface

Lab frame (Z up, m); asset placed at (-2.540, 1.055, 0.865) yaw 0, so lab = asset + (-2.540, 1.055, 0.865).

1. **Door handles** `door/aff_handle_l` / `door/aff_handle_r` (pull_handle, joint `door_lift`, action_dir +Z):
   black lift wedges at the door's lower corners, 28 mm wide (grip across y), 30 mm deep.
   - closed: handle_l lab (-2.079, 1.300, 1.283), handle_r lab (-2.079, 0.810, 1.283);
   - open: same x, y; z + 0.300 at `open_at` (1.583) and + 0.360 at the top stop (1.643);
   - **One-corner lift (lab-robots' arm pinches handle_l only)**: machine scenario `door_one_corner_lift_holds_at_0_30`
     lifts the closed door with a +Z push on `door/aff_handle_l` alone (force-limited speed servo, <= 60 N: 0.15 m/s,
     0.04 m/s for the last 30 mm), stops pushing at door_lift >= 0.30 m, releases and waits 5 s. Isaac 6.1 CPU
     (2026-11-12 06:45Z, `--only machine`): **PASS**, released at 0.3001 m, 0.3005 m after 5 s: drift **+0.36 mm**
     (err +0.5 mm vs 0.30); force mean **27.2 N**, 24.5 N at release (the 60 N peak is the servo's breakaway kick at
     v = 0; breakaway needs ~26 N). Same on Isaac 6.2 CPU (`validation/isaac62_machine.*`, 07:20Z): drift +0.36 mm,
     27.2 N mean. Under **GPU dynamics** (`--gpu-full`, 07:22Z, `validation/isaac61_gpufull.*`): **PASS**, released at 0.3000 m,
     0.30035 m after 5 s: drift **+0.34 mm**, 27.2 N mean, 24.6 N at release. Lifting by one handle does not jam the
     door: the prismatic guide takes the moment. (The door rising unassisted in lab-robots' 6.2
     stage was the composed scene's physxScene:enableStabilization, not the asset; lab-world is turning it off.)
   - travel 0 .. 0.360 m straight up; force to start opening **~25 N** (Isaac 05:38Z run: 26.0 N on handle_l; 6 N residual
     weight after the counterbalance, against the 16 N friction hold); it stays at any height; close by pushing
     the door face down (`door/aff_close_push`, ~15 N).
   - **Starting a scene with the door open** (e.g. a clip that continues from an open door): author the door
     BODY's pose, `over "door" { double3 xformOp:translate = (0.4205, 0, 0.36 + lift) }` (asset frame; z is up). The
     furnace is maximal-coordinate rigid bodies + joints (no articulation root), so `PhysicsJointStateAPI` on
     `joints/door_lift` is ignored by PhysX: with it alone the door starts closed. With the body pose at lift 0.278 the
     friction hold takes the load in the first 0.1 s (1.4 mm settle, pad-era measurement) and the door then holds for 3 s, composed stage, Isaac 6.1
     GPU (`tools/isaac/door_hold_test.py`, `validation/door_hold_open_start.json`).
2. **Interlock**: the CWF's door safety switch (manual 5.3: "isolates all live conductors within the
   heating element circuit(s) when the door is opened") is modelled as **behaviour logic, not a contact
   microswitch**: `Behavior.step` reads the `door_lift` coordinate; > 5 mm open -> `exowatt:door_open =
   true` -> element power 0 (`heating` false, `element_power_w` 0) in the thermal model, and the open mouth
   radiates (chamber cools). Closing the door re-enables the elements (the 301 keeps controlling).
3. **Start control**: there is **no run key**. The instrument switch `rocker/aff_on` (toggle, joint
   `rocker_pivot`, action_dir -X: press the top 'I' half inward) energises the controllers and the 301 then
   heats to its setpoint at once (CWF manual 4.1). Lab pose of `aff_on`: (-2.110, 0.845, 1.093); travel
   0 -> -24.9 deg (the paddle top moves ~5 mm in); snap at mid-travel, design force ~5 N at the paddle
   edge (see validation for the measured value). OFF: `rocker/aff_off` (bottom half).
   Setpoint by keys (301 manual 1.2.7): press `key_page/aff_page` once (display `SP"C`), then
   `key_up/aff_up` / `key_down/aff_down` (+-1 C per press, keep pressed = repeat, x10 after 3 s). Keys
   (push_button, action_dir -X, 1.5 mm stroke, ~4 N): page (-2.107, 0.960, 1.048), timer (-2.107, 0.970,
   1.048), down (-2.107, 0.980, 1.048), up (-2.107, 0.990, 1.048); 7 x 4 mm caps at 10 mm pitch.
   Up+Down held 1.5 s = HOLd (output off) / leave HOLd (`body/aff_hold_chord`, lab (-2.107, 0.985, 1.048)). Timer key = start the
   timer. Simulation shortcut: write `exowatt:setpoint_c`.
4. **Chamber**: hearth (alumina) at **lab z 1.225**; door opening **y 0.861 .. 1.249**, **z 1.225 .. 1.503**
   (388 x 278 mm), chamber x -2.780 (back) .. -2.185 (mouth), door face x -2.094, entrance lip front x -2.068.
   With the door at `open_at` (0.30 m) its bottom edge is at lab z 1.525 (22 mm above the opening top).
   Place sites: `body/aff_boat_front_l` / `body/aff_boat_front_r` (alumina_boat_crucible origin = boat
   bottom centre, yaw 0, approach -Z; two boats side by side, 20 mm apart): lab (-2.305, 1.115, 1.225) /
   (-2.305, 0.995, 1.225), boats span lab x -2.355..-2.255 (70 mm behind the mouth); `body/aff_hearth_front`
   (-2.305, 1.055, 1.225); `body/aff_hearth_centre` (-2.483, 1.055, 1.225).
5. **State attrs** on `/furnace_carbolite` (`exowatt:`): `power`, `setpoint_c`, `working_setpoint_c`,
   `ramp_rate_c_per_min`, `timer_min`, `timer_type`, `timer_state`, `timer_left_min`, `chamber_temp_c`,
   `output_pct`, `element_power_w`, `heating`, `door_open`, `program_state`
   (off | control | hold | end | ot_trip), `running` (= control), `ot_setpoint_c`, `ot_tripped`,
   `ambient_c`, `time_scale`, `sample_temp_c`, `sample_count`, `display`, `command` (hold | run |
   timer_start | timer_reset | ot_reset). Densetones (prims named `densetone*`) get `exowatt:temp_c`.
   Heat-up model: one lumped node, C 32.9 kJ/K, loss 3.66 W/K, 14 kW: 25 -> 1200 C in 55.0 min at full
   power (initial 25.5 C/min), holds 1300 C at 33 % output, cools with tau 2.5 h door closed; 301 PID
   (Xp 15 C, Ti 400 s, Td 60 s: estimates); ball: radiative + convective lumped sphere (28 mm, 26 g).
   **Behaviour outside the harness: confirmed.** `Behavior(stage, "/World/.../furnace_carbolite")` +
   `step(dt)` every physics tick needs no ctx: `harness` defaults to None and joint coordinates come from
   the USD link transforms relative to `<root>/body` (vs. the pose at construction), so the physics
   poses must be written back to USD (omni.physx `updateToUsd`, the default) and Behavior must be created
   while the furnace is at its authored pose (door closed, switch OFF). Tested offline with pure pxr
   (rocker rotated -> power on, door lifted 0.30 m -> heating off, closed -> heating on).
6. **Reach from lab-robots' right arm base (-2.08, 0.545, 0.882)**: rocker 0.37 m, keys 0.45-0.48 m: in
   reach. handle_r closed 0.48 m: in reach, but lifting it to `open_at` puts it 0.75 m away (z 1.583):
   **out of reach for a ~0.6 m arm** (it can lift the door only ~0.14 m from there). handle_l (0.86 m)
   and the boat sites inside the chamber (0.67 m, through the 278 mm opening) are **out of reach** from
   that base.

## Behaviour (Carbolite 301 + 132)

See the docstring of `behavior_furnace_carbolite.py`: power on -> control to SP (`SP"C`, ramp `SPrr`,
0 = off); Page cycles home -> SP"C -> SPrr -> timer; Up/Down change; Up+Down 1.5 s = HOLd; Timer key:
start / hold 1.5 s = pause or reset; timer types t1-t5 (t1 default, assumed); 132 trips above
`ot_setpoint_c` (1315 C, estimate) and latches until `command = ot_reset`.

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`: `run_remote.sh furnace_carbolite -- --support 0.865`. See the status
line below (kept current with the committed output).

Status (2026-11-12, furnace-4, `--support 0.865`, run 05:38Z): **PASS**. load, rest, mass (165.0 kg), travel (all 8 joints:
brake pads lo -7.0 mm, overshoot 0), affordances (door handles start at 26.0 / ~25 N) and machine (13/13 scenarios,
including door_closed_heating_resumes: door to the lip within 0.5 s) all PASS. Run sha256 f91930bb1ac2. The committed
usda (55bd30a5...) differs only in the `aff_hearth_front` note text (furnace_tray -> boats); the physics is identical.
Behaviour update 2026-11-12 (gpu-furnaces): added the machine scenario `door_one_corner_lift_holds_at_0_30` (14 scenarios); the usda is unchanged (sha 55bd30a5). `--gpu-full` re-run 07:22Z with it: travel FAIL (keys +0.7-0.8 mm, same as below), rest WARN (pad landing), load / mass / affordances / machine 14/14 PASS. The CPU `isaac61.*` is the 05:38Z full run; the new scenario passed CPU in a `--only machine` run (06:45Z, 14/14).
**`--gpu-full` at the harness's 32 GPU partitions (2026-11-12 07:48Z, asset unchanged, sha 55bd30a5,
`validation/isaac61_gpufull.*`): PASS.** load, mass (165.0 kg), travel 8/8 (all 4 keys hi 0.0 / lo -1.5 mm, on both
stops), affordances (keys start at 4.33 N, door handles 22.6-22.9 N, rocker 4.75 N) and machine 14/14 PASS; rest WARN
only for the brake_l landing transient (0.41 m/s at 0.025 s, then settled to 0.000 mm/s). This confirms the root cause
below: with 32 partitions the unchanged keys sit on their stops under GPU dynamics.
`-- --gpu` of this build (sha 55bd30a5): **PASS** (05:57Z). Earlier `-- --gpu-full` at PhysX's default 8 partitions
(06:06Z / 07:22Z, superseded by the 32-partition run above): **FAIL on travel only**, plus a rest WARN.
- The 4 keys overshoot their outer stop (bezel) by 0.7-0.8 mm under GPU dynamics (tol 0.3 mm); door, pads and rocker
  travel pass.
- rest: WARN for a brake-pad landing transient (0.36 m/s at 0.04 s, then settled).
- load, mass, affordances and machine (13/13): PASS.
- **Root cause (gpu-furnaces, 2026-11-12, scratch GPU probe on key_page; CONVENTIONS 'Short-stroke keys', GPU
  dynamics addendum): GPU solver partition overflow.**
  - The 165 kg body carries far more constraints than PhysX's default `gpuMaxNumPartitions` 8. The key's dome drive
    and its stop contact land in the accumulated overflow partition, so the key ends 0.76 mm inside the stop.
  - With the scene's `physxScene:gpuMaxNumPartitions` 32 and the asset unchanged: hi +0.014 mm, lo -1.493 mm, both
    on the stops. At 16 partitions: 0.43 mm.
  - Without the drive, the same push holds exactly.
  - Not the cause: CCD, contact offsets, maxDepenetrationVelocity, velocity iterations, body0/body1 order.
  - Fix: set 32 partitions on the lab scene and in the harness. The asset-side alternative, a separate
    controller-module body for the keys, is not built.
  - The asset physics is unchanged.

### Key fix (301 keys, 0.7 g, 1.5 mm stroke): what worked

Isaac 6.1 scratch runs zzf3a..q (`--only travel`), 2026-11-12. Before: hi ended +0.5 mm past the outer stop, lo
oscillated 0 .. -1.5 mm and ended -0.7 mm. The three causes, all in the asset:

1. **Bounce: restitution.** Keys were `abs_plastic` (e 0.5, combine min with the 0.5 bezel): the gram key bounced
   off both stops at every governor pulse, so the 0.3 s mean sat 0.2-0.4 mm off the stop and never plateaued.
   Keys are now `silicone_keypad` (local material: silicone rubber 1150 kg/m3, **e 0.05**, the actuator of a
   rubber-dome keypad does not bounce). This was the decisive change (zzf3k e 0.5 FAIL vs zzf3l e 0.05 PASS,
   everything else equal).
2. **Contact offset.** With default offsets the key stalled 0.7 mm before the bezel (zzf3j). `physxCollision:
   contactOffset` **0.5 mm**, `restOffset` **0** on the key colliders AND the bezel + the two key bars they hit
   (0.2 mm also passes). The cap has 0.5 mm clearance to each key bar.
3. **Overdamped dome.** Damping 2 N s/m let a few newtons fling the 0.7 g key a whole stroke within one 240 Hz
   step (47 m/s per step), so it hit the stops ballistically; **10 N s/m** (implicit drive, c dt / m ~ 60) makes
   the key move at ~ (F - 4 N) / 10 N s/m. 60 also passes but no faster settling.
   Kept: soft long dome spring k 20 N/m aimed 200 mm out (k dt^2 / m = 0.5, the chiller rule k <= 3 m/dt^2 holds),
   32 position iterations. Changed nothing alone: CCD on/off, 64 vs 32 position iterations.
   Result: hi 0.1 mm / lo -1.5 mm, overshoot <= 0.1 mm, settle 0.08 s, 4.16 N; affordance pushes start at 4 N.

### Pad and door fix (furnace-4, 2026-11-12): what worked

Isaac 6.1 runs: zzf4a/b/c scratch (`--only travel,machine`), then the full run.

1. **Brake pads (travel `lo` overshot the case side by 3.7-3.8 mm, not plateaued).**
   - Cause: a 5 g ABS pad on a stiff 2000 N/m drive, i.e. k dt^2/m = 6.9, the stiff-drive case from the CONVENTIONS
     key recipe.
   - Fix: the physical friction plunger. A 9.6 g friction-lining pad (e 0.05) is pressed by a soft, long spring
     (k 300 N/m aimed 67 mm out = a near constant 20 N). The door hold is Coulomb friction (pad force x mu).
   - With that pad, plunger damping 10 still chattered under the speed-governed push (overshoot 3.7 mm);
     **60 N s/m** (c dt/m ~26) and 150 both pass: lo -7.0 mm, overshoot 0.0, settle 0.16 s.
   - With the soft spring, high damping no longer lets the door creep: `door_stays_open` passes at 60 and 150. The
     4 mm/s creep that furnace-3 saw at 150 came from the stiff 2000 N/m pad spring.
2. **`door_closed_heating_resumes`: the door stopped at 0.277 m on the way down.**
   - Cause: an internal-edge snag. The door panel slides 0.5 mm in front of the case front plane (x 0.420).
     That plane was made of two collider boxes, `c_side_l/r` (up to the chamber top, z 0.638) and `c_roof` (above
     it). Their horizontal seam at z 0.638 caught the door's bottom edge exactly at lift 0.2775 m: door bottom at
     0.3605 + 0.2775 = 0.638.
   - It was not a cylinder collider (the door path has none), so `rolling=True` does not apply.
   - It reproduced every time with pad damping 60 (trace 0.277 m from 0.5 s on).
   - Fix: the case front is now its own plates, set 5 mm deep: two full-height jamb plates (`c_front_jamb_l/r`)
     and a head plate (`c_front_head`). Seams in the door's sliding plane now run only vertically, parallel to the
     motion. `c_side` / `c_roof` stop 5 mm behind the plane.
   - zzf4c (plates + damping 60): travel PASS, machine PASS (door from 0.358 m to the lip within 0.5 s at 50 N).

### GPU pad fix (lab-world, 2026-11-13)

- Symptom (lab-robots, GPU dynamics, fixed furnace bench): closing the OpenYAM gripper on the door's lift wedge
  (Anvil law, ~50 N squeeze) launched the whole 152 kg furnace 7-19 cm across the bench top and pulled the arm 15 cm
  with it (per-frame trace: furnace and TCP move together from the frame the fingers bite, 0.9 m/s).
- Bisection on the lab_furnace_a stage, GPU, real robot pinch: pads removed = clean (0.1 mm); pad damping 60 -> 2 =
  clean; damping 60 with a 30 g or 240 g pad (c dt/m 8.3 / 1.0) still launches; bench wheel locks are not involved.
  A pure two-finger squeeze without the robot (tools/isaac/mech_test.py --case pinch, 20-50 N) never triggered it.
- Fix: pad damping 2 N s/m (plunger-in-bore friction; 60 was a CPU anti-chatter tuning of the hand-push travel test).
  The pads are travel-tested by their own spring. CPU suite PASS; GPU robot pinch: furnace 0.3 mm, door lifted 28 cm
  and held after let-go.

### GPU door-hold fix (lab-world, 2026-11-13, replaces the pad-damping fix above)

- The pad-damping fix held only for one arm approach. With lab-robots' start pose (LAB_START_Q=0,0.3,1.0,0.3,0,0,
  LAB_FSTOP=2.8) the same pinch still launched the furnace 142 mm on lab-render (same build as their box: Isaac Lab 3 /
  Sim 6.2, md5 6bd38e4d). The friction-lining material did not matter: friction 0 = 157 mm. Pad damping 0 = 187 mm.
  What did matter: filtering the pad <-> door contact pair or the pad <-> body pair = 0.1-0.2 mm. The 9.6 g pad
  squeezed between the 13 kg door and the 152 kg case was the energy source once the gripper loaded the door sideways.
- Fix: no pad bodies. The hold is the behaviour's Coulomb stick-slip law on door_lift (see the joint table).
  Presliding: 0.2 mm (80 kN/m) threw a let-go door 30 cm on GPU. Without the one-step look-ahead, the stiff spring acted
  as a k dt viscous drag and the robot could lift the door only 68 mm. 3 mm let a let-go door sag 6.5 mm.
  1 mm worked in both cases.
- Verified: CPU suite PASS (door_one_corner_lift_holds_at_0_30 drift -2.3 mm, door_stays_open, close + heat).
  Real robot on GPU (tools/isaac/robot_pinch/door_open_check.py, lab-robots' start pose): furnace moved 1.6 mm, door
  lifted 280 mm and held to 0.0 mm for 4 s after let-go. Also regression-tested in tools/isaac/disturb_suite.py
  (`robot_door`).

### Open issues

- `door_stays_open` needed the softer counterbalance (k 5 N/m; above).
- Robot reach to handle_l and to the chamber from the right-arm base: see Robot interface item 6.

## Rebuild

```
uv run python assets/equipment/furnace_carbolite/build_furnace_carbolite.py
uv run python assets/equipment/furnace_carbolite/behavior_furnace_carbolite.py   # offline thermal check
```
