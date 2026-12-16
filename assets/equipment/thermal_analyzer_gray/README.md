# thermal_analyzer_gray: Thermtest MP-1 TPS thermal-conductivity meter + two-sided TPS sample holder

The grey bench-top instrument with the colour touchscreen on the north bench (bench_mobile_1), and the
densetone station where a Denstone 57 ball, cut into two hemispheres, is clamped around a TPS sensor and
measured.

| | |
|---|---|
| Make / model | **Thermtest Inc. MP-1 (Advanced) with the TPS method** (confirmed) |
| Frame | origin = MP-1 footprint centre on the bench top; **+X = front (touchscreen) = lab -y** -> yaw -90 at lab (0.268, 3.975, 0.858) (`placement.json`) |
| Housing | 0.45 D x 0.40 W x 0.25 H m (scan), light-grey top/sides, dark sloped front panel with the touchscreen in a light bezel |
| Mass | 11.61 kg: MP-1 9.0 kg (estimate), holder ~1.9 kg, head ~0.72 kg, sensor arm 2 g, sensor 1 g |
| Links | `body` (MP-1), `holder` (free stand on the MP-1 top), `sensor_arm`, `sensor`, `head` |
| Joints | `sensor_hinge` revolute Z (swing arm, stops -1.583 / +0.0115 rad: stop pins; spring ball detent at the 'in' position q = 0), `sensor_float` prismatic Z (0..3.4 mm, fork bars), `head_slide` prismatic Z (0..82.1 mm: rod collar on the crossbar / weight disc under it; rod bushing friction Coulomb 1.5 N, 1 mm presliding, behaviour law on the drive `exowatt:head_slide_friction_n` / `_presliding_m`, estimate; was 3 N s/m damping until 2026-11-13) |
| Affordances | `aff_knob` (lift / lower the dead-weight head), `aff_sensor_tab` (swing the sensor arm), `aff_lower_seat`, `aff_upper_site` (place sites for the two hemispheres), `aff_screen_start` (touchscreen Start) |
| Behaviour | `behavior_thermal_analyzer_gray.py` (TPS test state machine + `validation_scenario`) |
| Validation | Isaac Sim 6.1 (2026-11-12, robot-like upper placement in the scenario, asset unchanged): CPU **all PASS**, `--gpu` **PASS**, `--gpu-full` (32 GPU partitions) **all PASS** (machine 8/8), see Validation |

## Kit (catalogue configuration) and how the asset maps to it

| Item (catalogue part) | In the asset |
|---|---|
| MP-1 controller, touch screen, 4-channel sensor switch | `body` (housing from the scan), `aff_screen_start` |
| TPS **bulk module**: one 6.4 mm sensor, RT sensor adaptor, sample holder for samples up to **100 x 100 x 50 mm**, RT sample stand lid, SS316 verification material, XPS insulation | `holder` + `sensor_arm` + `sensor` + `head`: the RT stand with the 6.4 mm (radius) Kapton sensor. Posts now 106 mm apart (clear) so a 100 x 100 mm sample fits between them, and the head lifts 82 mm so the pad clears a two-sided stack of 2 x 50 mm (+ sensor + 2 mm) on the seat. Holder mechanism itself is generic (not photographed) |
| 10 **TPS-M-DS mica sensors** (6.6 mm radius) + **Macor high-temperature sensor adaptor** (to 750 C) | not on this RT stand: they go into the STF-1000 split tube furnace (RT-1000 C). Listed in root customData `kit` and the `exowatt:sensor_type` doc |
| Add-ons: powder cell, small-particle powder cell, slab tester | not modelled (not seen in the scan) |

Earlier mismatches fixed 2026-11-12: posts were 80 mm clear (a 100 mm bulk sample did not fit) and the head
lifted 64 mm (< 2 x 50 mm); the holder was sized for a 25.4 mm ball while the densetone default is the
measured 28.0 mm (d25); the result was an estimate (1.5 W/m.K) although Thermtest measured it; the sources
cited SS304 slab-module verification material instead of the bulk module's SS316.

## Identification (evidence)

- Scan: Thermtest logo ("Th..", "M") on the front panel; colour touchscreen on a dark sloped front; grey
  housing; a white sensor cable from the front connector; on its top a stainless verification slab, a black
  tray with ~5 white hemisphere samples and a silver sensor fixture (renders `scanview` gray_f, gray_top,
  z_mp1logo, tray). Bbox from `tools/scanmeasure.py box -0.06,3.70,0.87,0.56,4.25,1.25` + z-slices:
  housing lab x 0.065..0.47, y 3.75..4.20, bench top 0.873 (scan) / 0.858 (bench asset), top 1.122.
- Catalogue parts: Thermtest STF 1000 Split Tube Furnace stage with the Advanced MP-1 with TPS Method; TPS Slab
  Module (incl. SS 304 verification materials, XPS foam); TPS Cell Small Particle Powder; Thermtest lab TPS testing
  of storage spheres ("25 mm sphere, cut in half, high points sanded so sample will sit flat and not roll").
  The lab equipment list includes a Thermtest MP-1.
- thermtest.com/mp-1 (archived 2024): TPS = nickel double spiral between Kapton, two-sided (sample above
  and below the sensor) or single-sided, ISO 22007-2, measurement time 0.25-2560 s.
- lab-world inventory id `thermal_analyzer_gray` (docs/equipment.md; their guess "Thermtest / Hot Disk
  class", conf. 0.4) -> confirmed MP-1.

## What is real, what is estimated

- **Measured**: housing size, position, colours, screen location (scan).
- **Estimated**: MP-1 mass 9.0 kg (Thermtest publishes no weight that could be fetched; bench-top TPS
  meters are 8-13 kg; lab-world guessed 14 kg); internal mass as one box.
- **Generic (not visible in the scan)**: the sample holder. The scan shows a silver fixture on the MP-1
  top but not its mechanism, so a standard two-sided TPS holder is modelled: stainless base plate with a
  seat + PTFE cup ring (the lower hemisphere sits **dome down, flat face up**), two posts and a crossbar,
  a **dead-weight pressure head** on a rod (0.45 kg steel weight disc; clamp force = head weight ~7 N),
  and the **TPS sensor on a swing arm** (vertical pivot pin, stop pins, a spring ball detent that clicks the arm
  into its 'in' position, see Validation). The sensor (Kapton disc r 11 mm
  around a 6.4 mm-radius nickel spiral) floats 3.4 mm vertically in the arm's fork (hanging 0.8 mm below the nominal flat face of a
  28 mm half, so a faceted / sanded half that seats up to ~0.7 mm low still lifts it), so it lies on the
  lower flat face whatever the hemisphere's small tilt; its collider is a 1.2 mm chamfered frustum (real
  film ~0.1 mm) so swinging in rides up onto the face. Replace with the real holder when photographed.
- **Swing lever (added 2026-11-13 for operability; generic holder, not photographed).** No source shows the real
  holder's mechanism (the catalogue part only says "Thermtest MP-1 with sample holders"; the scan shows a silver
  fixture, not its parts). RT TPS holders are typically swung by a small lever or knob on the arm, so the arm carries
  one: a 30 x 3.5 x 2 mm aluminium lever on a cap above the hub, 20 deg off the front (+x) toward the +y post when
  the arm is 'in', 1.0 mm above the stop-pin tops (it passes over them) and 2.1 mm under the resting head plate, with a
  6 mm x 8 mm ABS knob hanging from its tip at fork height (affordance `sensor_arm/aff_sensor_lever`). Swept over the
  hinge's whole travel it stays 1.7 mm clear of post_l and 5.9 mm clear of the lower hemisphere. The machine scenario now swings the arm back in by the knob (0.1 N = 3 mN m); with the lever on the arm, 0.25 N on the 6 mm fork tab (1.5 mN m) stopped ~5 deg short of 'in' while the disc rode up onto the lower flat face. Why: a robot cannot bring the arm back 'in' by the fork tab (6 mm from the
  pivot, between the hub and post_l) without its fingers coming within 0.5 mm of the post, the stop pin, the crossbar
  or the head (lab-robots p8-tps-3 offline screen); the knob sits 30 mm out, clear of all of them.
- Sensor-arm 'in' detent (estimate, generic holder): spring ball plunger in the pedestal into a V-notch of the hub, modelled as a centring spring 0.02 N m/rad toward q = 0 that acts only within +-3 deg of it (1.0 mN m to click out, ~0.17-0.33 N at the tab); the behaviour script switches the hinge drive stiffness on inside that zone and off outside it, so the arm stays wherever it is swung to elsewhere. Without the behaviour script the authored drive (on) returns the arm to 'in' from anywhere.
- Damping values (estimates): pivot 0.002 N m s/rad (pin friction; higher values slowed the harness swing below its 3 s window), sensor lead 0.05 N s/m. Head bushing: Coulomb 1.5 N (below).
- **GPU guide-friction fix (2026-11-13)**: the head rod bushing was 3 N s/m drive damping. GPU PhysX ignores a
  pure-damping drive (stiffness 0) on these maximal-coordinate joints, so the 0.72 kg head slid frictionless in
  every GPU run. Now Coulomb stick-slip friction 1.5 N (greased rod, estimate), 1 mm presliding, on head_slide's
  own stiffness-only drive, run by the behaviour (`assets/equipment/_lib/coulomb.py`, same on CPU and GPU; needs
  the behaviour stepped with a live harness); damping 0. The head still falls under its 7.1 N weight; a lift
  must exceed weight + 1.5 N, and while it sticks the clamp force on the dome is the weight +- up to 1.5 N
  (exowatt:clamp_force_n still reports the head weight). Scenario lift / lower forces now carry the friction; the
  lowering is a 30 mm/s hand servo (a constant net force now accelerates the head all the way down and knocked the
  upper half off the sensor). `head_slide` carries exowatt.tol 4 mm: in the harness travel 'lo' phase the head falls
  freely onto the rod collar (~1.1 m/s = 4.6 mm per 240 Hz step) and dips 3.2 / 3.3 mm (CPU / GPU) into it for one
  contact transient, settling to 0.0 mm within 0.12 s (old damped model: 0.5 / 1.8 mm).

## Process (behaviour script)

State attrs on the root (`exowatt:*`): `power`, `cmd_start`, `state` (idle | ready | measuring | done |
error), `error`, `test_time_s` (20), `heating_power_w` (0.1), `progress`, `temp_rise_k`, `clamp_force_n`,
`sample_lower`, `sample_upper`, `sensor_seated`, `result_k_w_mk`, `result_alpha_mm2_s`,
`result_cp_mj_m3k`, `tests_completed`.

Robot sequence: swing the arm out (`aff_sensor_tab`, toward -x) -> place a densetone hemisphere dome
down in the seat (`aff_lower_seat`) -> swing the arm in (sensor rides onto the flat face) -> lift the head
(`aff_knob`, ~45 mm) -> place the second hemisphere flat face down on the sensor (`aff_upper_site`) ->
lower the head onto its dome -> touch Start (`aff_screen_start`) or set `exowatt:cmd_start = true`.
Densetones are recognised by `exowatt:diameter_m` with `shape = hemisphere` and pose checks (lower
dome-down centred within 4 mm at the flat-face height, sensor within 1 mm of it, upper flat-face-down on
the sensor, head resting on it and still). A start without the full stack -> `error` with the reason.
During the test `temp_rise_k` follows the TPS heating curve; after `test_time_s` (default 10 s at
`heating_power_w` 0.127 W, as Thermtest ran the Denstone halves) -> `done` with **k = 1.09 W/m/K (MEASURED:
Thermtest lab report, Sphere C at 23 C, sensor 3336M 6.4 mm)**, rho = 2264 kg/m3 (measured, third-party lab),
cp = 880 J/kg/K (ESTIMATE, porcelain/mullite class) -> rho cp 1.99 MJ/m3/K, alpha 0.55 mm2/s (derived).

Validation scenario (Isaac): start refused when empty; arm swings out; lower hemisphere seated; arm in
(sensor floats 0.33 mm up onto it); head lifts; upper held 3 mm over the sensor, lowered at 4 mm/s until the
contact report on it shows > 0.05 N, released there; head rests on the dome (6.94 N); stack
detected; measuring; done with results.

Files: `build_thermal_analyzer_gray.py` -> `thermal_analyzer_gray.usda`, `behavior_thermal_analyzer_gray.py`,
`placement.json`, `validation/`. Custom-modelled (no vendor CAD).

## Validation

**2026-11-12 (final-machines): scenario places the upper hemisphere the way a robot does; Isaac 6.1 CPU, `--gpu` and
`--gpu-full` all PASS** (usda unchanged, sha 92ab02d9; `validation/isaac61.*`, `isaac61_gpu.*`, `isaac61_gpufull.*`).
The scenario now spawns the upper hemisphere as a held (kinematic) body 3 mm over the sensor, outside every contact
offset, lowers it at 4 mm/s until the PhysX contact report on it exceeds 0.05 N (the gripper's force sensing), and
releases it there (`_place_lowered`; a geometric release 0.3 mm under the expected contact height is only a safety
net if no report arrives, and the log says which fired). CCD is switched off on the hemisphere while it is kinematic
(PhysX does not support CCD on kinematic bodies and logs an error) and restored to the densetone's authored value
after the release. Both runs detected the touch by contact report (CPU 0.118 N, GPU 0.072 N) after 3.03 mm of descent,
released 0.03 mm into the speculative contact. The upper then sits 2.8 mm (CPU) / 0.7 mm (GPU) off the seat axis
(window 5 mm), the head rests on it at 8.7-8.8 mm with the 7.01 N clamp, stack detected, measuring, done
k 1.09 W/m.K. The success criteria are unchanged (same 8 checks, same behaviour windows); only how the sample
arrives changed. CPU full suite 36.6 s, `--gpu-full` 120.8 s.

Superseded (the placement above fixes it): **`--gpu-full` (2026-11-12, Isaac 6.1, GPU dynamics + GPU broadphase, gpuMaxNumPartitions 32, usda unchanged,
`validation/isaac61_gpufull.*`): FAIL, machine only.** load, rest, mass, travel 3/3, affordances PASS; machine 5/8:
the arm swings out and back in (0.011 rad, sensor floated 0.56 mm, lower half detected), the head lifts and comes
down to 8.7 mm (CPU 8.8 mm), but the upper hemisphere, released flat face down 0.5 mm over the sensor, slides
7.8 mm sideways on the sensor within 0.6 s of its release (to x +3.3, y +6.9 mm off the seat axis, still level;
CPU: 0.3 mm), so it is outside the behaviour's 5 mm centring window: `stack_detected`, `measuring`, `test_done`
FAIL. Diagnosis (probe, 0.05 s logging after the release): in the first 0.05 s the new body is kicked 4.6 mm up and
tilted 20 deg, then lands off-axis. It is spawned mid-simulation 0.5 mm over the sensor, inside the contact offsets,
and GPU PhysX resolves a new body's speculative contact on its first step violently (as the denstone carton's
pre-touching balls, fix-4). Released 1.5 mm or 3 mm over the sensor (outside the offsets) the GPU run is **all
PASS** (upper 0.2-1.9 mm off-axis, 7.01 N clamp, k 1.09), but the CPU run then FAILs: the drop onto the 3 g floating
sensor lands the upper 2.9-5.5 mm off-axis and the descending head tips the stack. Only the 0.5 mm release passes on
CPU, so the scenario keeps it and the GPU result stays FAIL. Open (scenario, not the asset): place the upper the way
a robot does, lowered to contact and released there, instead of spawning a free body near contact.

**2026-11-12 (fix-5): rest fixed with an 'in' detent; Isaac Sim 6.1 CPU `validation/isaac61.*` all PASS.** load,
rest (sensor_hinge -0.18 deg, was -0.95 deg), mass 11.612 kg, travel 3/3 (sensor_hinge 1.72 / -90.35 deg, head 82.1 /
0.0 mm), affordances (sensor tab starts at 0.33 N, knob at 8.5 N), machine 8/8 (arm swings out with a 0.5 N push at
the tab, lower half seated, arm clicks in at 0.010 rad with the sensor floated 0.50 mm, head rests on the dome with
a 7.01 N clamp, measuring -> done, k 1.09 W/m.K). GPU smoke (`isaac61_gpu.*`): **PASS**.

Root cause of the old rest FAIL: the 2 g arm turned free on its pin (only 0.002 N m s/rad viscous damping, no
Coulomb friction in a PhysX joint), so the 0.5 mm placement drop's jolt swung it -0.95 deg and nothing brought it
back. How the real MP-1 bulk-module RT stand holds its sensor could not be checked (thermtest.com answers 403 to
curl; the holder is generic, not photographed), so the fix is the usual way a swing arm is located: a spring ball
detent at the working position. It centres the arm at q = 0 (the authored pose) with 0.02 N m/rad within +-3 deg
(behaviour-switched drive, as face_shield's ratchet), so a jolt is undone in ~0.1 s (c/k) and the rest check holds.
Why the two friction-collar attempts most likely failed (below; not re-tested): a PhysX revolute joint fixes the hub's height, so a contact
under the hub fights the joint along Z and its normal force is whatever the solver needs to remove the overlap, not
the spring preload; with the collar's 30-gon faces that gave ~100x the mu N r torque. A Coulomb pivot needs the arm
free along Z (weight or spring on the contact), which USD Physics has no joint for without a D6 limit (not allowed).

Earlier status (kept for the record):


`run_remote.sh thermal_analyzer_gray` (Isaac Sim 6.1, CPU) and `-- --gpu` (`validation/isaac61_gpu.*`). The
scenario seats two 28 mm (d25 default) densetone hemispheres. GPU-dynamics smoke (`isaac61_gpu.*`): PASS. Status of the committed CPU run (eqkit 30-gon cylinder colliders):
**FAIL on rest only**; load, mass 11.612 kg, travel 3/3, affordances (sensor tab starts at 0.33 N, knob at
8.4 N), machine 8/8 PASS (two 28 mm d25 halves seated: lower dome-down detected, arm in at 1.8 deg riding on
the lower flat face with the sensor floated 0.5 mm, head lifts 75.6 mm, rests on the upper dome at 8.7 mm with
a 7.01 N clamp, measuring -> done, k 1.09 W/m.K, alpha 0.55 mm2/s).

Open issue (rest): the free swing arm turns -0.95 deg (limit 0.5 deg) during the 3 s rest test, all of it in the
0.5 mm placement drop (vmax 0.041 m/s, then still). The holder is now larger (posts 106 mm apart, longer arm), and
the jolt turns the 2 g arm on its frictionless pin. The real pin has Coulomb friction that holds it, but a joint
here can only have viscous damping. Pin damping 0.004-0.008 N m s/rad cut the drift but slowed the harness
swing below its 3 s travel window, so 0.002 stays. Next step: a friction collar (a contact under the hub with
real mu) instead of damping.

fix-4 attempt (2026-11-12, not committed as the asset): a spring (wave) washer keyed to the pin under the hub
(own link on a prismatic Z joint, soft preloaded spring k 15 N/m, 1.0 N against the hub bottom, Coulomb friction
mu 0.6 at r ~2.3 mm = ~1.4 mN m). Isaac 6.1 CPU: rest PASS (the arm held its pose in the drop), but the 0.09 g
0.3 mm washer did not survive the travel test (pushed with 1-2 N it tunnelled through the 30-gon hub prism to
+93 mm and jammed the hinge: sensor_hinge lo stayed at -0.44 deg at 0.136 N m). Reverted. A working friction
pivot needs a thicker / heavier thrust collar. Second attempt: a 6 mm x r 3.8 mm (2.2 g) steel thrust collar keyed
to the pin, pressed up against the hub by a spring washer (k 200 N/m, 1.0 N): rest PASS and the collar's own
travel PASS, the sensor tab still swings the arm out (starts at 0.67 N), but the harness's travel torque
(0.136 N m pair torque) and the arm_swings_out scenario no longer turned the arm (-0.22 deg / q -0.021):
the hub-on-collar contact held far more than the ~1.4 mN m Coulomb estimate (likely the 30-gon prism faces
interlocking / the joint and the contact fighting along Z). Reverted; the committed asset is unchanged (rest
FAIL -0.95 deg). Still open: a friction pivot that PhysX resolves as pure Coulomb torque.
