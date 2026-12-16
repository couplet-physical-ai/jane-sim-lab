# handheld_tc_probe: handheld type-K thermocouple reader + pen-style surface probe

Functional stand-in for the handheld thermocouple meter the 2026-11-11 scan shows standing upright in front of the
Thermtest MP-1 on bench_mobile_1 (lab-world's static placeholder `handheld_thermometer_meter`, docs/equipment.md:
"handheld 4-channel thermocouple thermometer/datalogger (Omega/Extech style)"). Built by the lab-robots thermal-station
worker for the materials-testing loop phase P6 (a robot touches a type-K surface probe to a ball that just came out of
the furnace and reads its temperature).

`handheld_tc_probe.usda`, defaultPrim `/handheld_tc_probe`, built by `build_handheld_tc_probe.py` (eqkit).

## What it is

| | |
|---|---|
| Make / model | **generic**, Omega Engineering HH800-series class reader + 88000-series class pen-style surface probe. Not confirmed from a catalogue part; the scan shows only the meter |
| Reader | 86 W x 43 D x 205 H mm, orange rubber boot, 60 x 40 mm LCD, keypad: **matched to the scan bbox** (86 x 43 x 211 mm) |
| Probe | pen-style surface probe: 15 mm x 100 mm handle, 3.2 mm x 90 mm stainless shaft, 6 mm flat surface tip: **inferred** (common geometry of this probe class) |
| Probe clip | a 30 mm tall tube with a 12 mm bore on the reader's right side (+Y): the shaft drops through it, the 17 mm strain-relief collar rests on its rim. **Design choice of this twin** (the scan shows no probe): many handheld meters carry the probe in a boot clip; it gives the robot a fixed place to take it from and return it to |
| Probe cable | **omitted** (no visual, no collider): a coiled cable from the reader's socket to the handle end. A non-colliding visual was not worth its cost; the reader and probe are not physically tethered in the twin |
| Mass | 0.405 kg: reader 0.36 kg (ESTIMATE: 1-2 channel handheld TC thermometers with boot and 3 AA cells are 0.3-0.4 kg), probe 0.045 kg (ESTIMATE) |
| Links | `body` (reader + clip, free, rests on the bench by friction), `probe` (free rigid body standing in the clip) |
| Joints | none |
| Affordances | `probe/aff_handle` (grasp, top-down pinch 35 mm below the handle top), `probe/aff_tip` (the junction: flat 6 mm tip), `body/aff_clip` (place site: shaft down into the clip), `body/aff_display` (the LCD) |

## Frame

Origin = centre of the reader's footprint on the bench (z = 0), +X = front (display), +Z up. Placed at lab
(0.185, 3.7265, 0.858), yaw -90 (display toward the room, lab -y), the scanned meter's footprint (`placement.json`);
the clip then sits on the lab +x side. lab-robots' `thermal_tc` scenario (robots/tools/scenarios/thermal.py)
deactivates the placeholder and references this asset at that pose as `/World/Props/handheld_thermometer_meter`.

## Behaviour (`behavior_handheld_tc_probe.py`)

State on the root (`exowatt:*`): `reading_c` (what the LCD shows, 0.1 C), `tip_contact` (path of the body the tip
touches, '' = air), `object_temp_c` (that body's true temperature), `time_s` (the behaviour clock = sim time),
`probe_in_clip`; inputs `power`, `ambient_c` (23 C), `tau_s` (3 s).

- **Which body the tip touches**: the PhysX contact report on the `probe` link (PhysxContactReportAPI, authored by the
  build), counting only contacts of the tip collider (`probe/collision/tip`); FOUND/PERSIST add a pair, LOST removes
  it (a resting pair that falls asleep keeps its last state). A handle touching something is no measurement.
- **Probe lag**: `dT_p/dt = (T_obj - T_p) / tau_s`, tau_s = 3 s (ESTIMATE for a pen-style surface probe on a ceramic
  surface; real ones are quoted 1-10 s depending on the junction and contact). In air the probe relaxes to `ambient_c`.
- **Touched body's temperature**: a prim (or ancestor) carrying `exowatt:temperature_c` (T0) and
  `exowatt:temperature_t0` (the sim time when it had T0, s) is a hot sample cooling in still lab air,
  lumped capacitance (Biot = h (d/6) / k = 24 x 0.0047 / 1.09 = 0.10 at 200 C, 0.06 at 100 C: lumped is a fair model):

      m cp dT/dt = - h_c(T) A (T - T_inf) - eps sigma A (T^4 - T_inf^4),   A = pi d^2

  - m = the prim's `physics:mass` (densetone d25: **26.0 g**, measured, measured), d = `exowatt:diameter_m` (28 mm)
  - cp = `exowatt:cp_j_kgk` if authored, else **880 J/kg/K** (ESTIMATE: porcelain / mullite-quartz fired ceramics
    0.84-0.92 kJ/kg/K, handbook class value; the same value lab-equip's MP-1 behaviour uses for Denstone 57)
  - eps = `exowatt:emissivity` if authored, else **0.9** (ESTIMATE: oxide ceramics 0.85-0.95 at 300-500 K)
  - h_c: free convection around a sphere, **Churchill (1983)**: Nu = 2 + 0.589 Ra^1/4 / [1 + (0.469/Pr)^(9/16)]^(4/9),
    air k and nu as power-law fits through Incropera Table A.4 (250-500 K, < 2 %), Pr 0.70, at the film temperature
  - conduction into the dish through the point contact and the probe's own heat draw are neglected
  - result: h_c 11.9 + h_rad 12.2 W/m2/K at 200 C (8.4 + 6.1 at 50 C); 200 C -> 175 C after 60 s, 139 C after 180 s,
    74 C after 600 s (time constant ~6.5 min at 200 C)
  A body without that state is at room temperature (`ambient_c`).

The lab runtime writes the hand-off state on the ball (`prop.set` op of robots/lab_autonomy/machines.py, scenario
setup only: the P5 hand-off, the ball's furnace-exit temperature and time).

## Validation (Isaac Sim 6.1, lab-sim)

See `validation/isaac61.{json,txt}` (CPU) and `validation/isaac61_gpu.{json,txt}` (GPU dynamics smoke): load, rest,
mass and the machine scenario (`validation_scenario`): reads ambient at rest; a 200 C densetone held (kinematic, as in
a gripper) under the tip and raised at 4 mm/s until the probe reports the tip contact; the reading after one tau is
1 - 1/e of the step; the ball's model temperature matches an independent 10 ms Euler integration; the reading settles
on the ball (< 2 C after 5 tau); taken away, the reading falls back toward the air. Results: see the Status section.

## Status

**2026-11-12, Isaac Sim 6.1 (lab-sim), usda as committed: CPU all PASS, `--gpu` PASS, `--gpu-full` all PASS.**
load, rest (v_end 0.000 mm/s, drift 0.000 mm: the probe stands in its clip, collar on the rim), mass 0.405 kg (PhysX
= customData), machine 6/6 (identical on CPU and GPU dynamics): reads 23.0 C at rest; the tip contact with the held
200 C ball is detected (the pair registers 1.5 mm after the geometric touch: the probe is lifted that far on its
rim before PhysX reports it, the ball is a faceted hull 0.3 mm proud of r); after tau the reading made 0.634 of the
step (1 - 1/e = 0.632); the ball's model temperature 192.286 C after 17.3 s vs an independent 10 ms Euler
integration 192.281 C (cooling rate 0.46 K/s at 200 C, h_c 11.9 W/m2/K); the reading settles on the ball (192.4 vs
192.3 C); the ball taken away, the reading falls back to 31.5 C within 3 tau, `tip_contact` empty.
Travel: no joints. Affordances: info only (no joint to actuate).

## Rebuild

    .venv/bin/python assets/equipment/handheld_tc_probe/build_handheld_tc_probe.py
    EQ_WORKER=thermal assets/equipment/_lib/run_remote.sh handheld_tc_probe            # CPU
    EQ_WORKER=thermal assets/equipment/_lib/run_remote.sh handheld_tc_probe -- --gpu   # GPU dynamics smoke
