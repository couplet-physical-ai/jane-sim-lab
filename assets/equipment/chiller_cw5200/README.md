# chiller_cw5200: S&A (TEYU) CW-5200 industrial water chiller, T-503 controller

The recirculating chiller that feeds the chilled water (10-20 C) of the Thermtest STF-1000 insert in the
Carbolite TS1 tube furnace (`furnace_tube_carbolite`). It stands on the floor at the west end of
bench_mobile_1, its back to the north wall.

`chiller_cw5200.usda`, defaultPrim `/chiller_cw5200`. Origin = centre of the footprint on the floor,
**+X = the front** (T-503 controller, ALARM / NORMAL lamps, I/O rocker), +Y = right-hand side seen from the
front, +Z up. Functional: `behavior_chiller_cw5200.py` (state on `/chiller_cw5200` as `exowatt:*`).

## What it is

| | |
|---|---|
| Make / model | **S&A / TEYU CW-5200**; variant **CW-5200DHTY (AC 1P 110 V, 60 Hz)** assumed for a US outlet (not recorded; TH = 220-240 V, 24 kg) |
| Identified | **confirmed** by the catalogue part ("S&A CW-5200 chiller") and **likely** in the scan (white cabinet, louvred inlet on one long side near the front, T-503 / rocker / label on the short front face, fill cap on top, black top handles) |
| Lab placement | `placement.json`: (-0.998, 3.992, 0), yaw -90 (front faces south) |
| Off the shelf | yes |

## Geometry, mass, performance (sources)

| Quantity | Value | Source / confidence |
|---|---|---|
| Size | 58 L x 29 W x 47 H cm (with handles) | TEYU CW-5200 product page: official |
| Cabinet top | 0.405 m above the floor | scan (`scanmeasure` top at 0.405, 0.138 m2): measured |
| Handles | 2 black U handles across the width, bar 25 x 20 mm, 45 mm above the top, at x +0.21 / -0.22 | TEYU photos (scaled by the 290 mm front width): estimate. Model height 0.45 m vs catalogue 0.47 m: the 2 cm gap is unexplained (feet / handle height) |
| Net weight | 23 kg (DH); +6 L water = **29.0 kg** in service | TEYU: N.W. 23 kg (DHTY), official; water: tank capacity |
| Mass layout | shell 0.8 mm steel (7.0 kg incl. feet, handles, cap), compressor 9 kg low at the back, condenser + fans 3 kg, tank / pump / evaporator 3 kg, electrics + piping the rest, water 6 kg | split: **estimate**; total official |
| Cooling capacity | 1430 W (4879 Btu/h) nominal | TEYU: official (held constant: no capacity curve published) |
| Temperature | control range 5-35 C, stability +-0.3 C, two modes (constant / intelligent) | TEYU: official |
| Pump | 0.05 kW, max 1.2 bar, rated flow 8 L/min (TH/DH column) | TEYU: official |
| Tank | 6 L (TEYU CW-5200TI page; the CW-5200 table lists "8 L / 6 L" across its variant columns) | official, variant mapping uncertain |
| Power | DH: 0.57 kW max, compressor 0.44 kW | TEYU: official |
| Inlet / outlet | OD 10 mm barbs on the back (visual) | TEYU: official |

### Scan reconciliation

lab-world's placeholder used 0.70 x 0.29 x 0.40 m. Re-measured (`tools/scanmeasure.py box
-1.20,3.60,0.03,-0.80,4.44,0.60`): x -1.155..-0.840 (0.315 m), y 3.702..4.415 (0.71 m incl. the rear
clutter), flat top at **0.405 m**. Slices along y show a full-height box from the front face (y 3.702) to
y ~4.36; north of that the scan merges with the wall, cord and hoses. Reconciled: **width** matches (0.29 +
blur); **height**: the catalogue 47 cm includes the top handles: the cabinet top is at 0.405 and the handles
(thin black bars, flattened in the LiDAR mesh: dark recesses at both ends of the top in the texture) rise above
it; **length**: the cabinet is modelled at the catalogue 0.58 m from the scanned front face; the extra
0.08-0.13 m behind it (rear barbs, hoses, cord, fan guards) is not modelled. The louvred condenser inlet is on
the west face near the south (front) end, the controller / rocker label on the south face: same layout as
the TEYU photos (inlet on the left side, near the front) -> front faces south.

## Mechanisms (no limits; physical stops only)

| Joint | Type | Stops | Spring / damping |
|---|---|---|---|
| `rocker_pivot` (I/O power switch) | revolute Y | 0 = OFF ('O' pressed) .. -0.413 rad (-23.6 deg) = ON: paddle corner on the switch body both ways | over-centre snap: angular drive 0.02 N m/rad aimed 1 rad beyond the stop on the paddle's side, the behaviour flips the target at the centre; damping 0.02 N m s/rad (estimates). Same design as `furnace_carbolite`'s validated rocker |
| `key_up`, `key_down` (T-503) | prismatic X | 0 (flange on the bezel back) .. -0.5 mm (flange on the dome base) | k 200 N/m aimed 8 mm out: 1.6 N preload, 1.7 N bottomed (a near constant-force tactile dome; force: estimate); damping 0.5 N s/m. `exowatt.tol` 0.2 mm. 0.3 mm radial clearance cap-to-hole, default contact offsets, 64 position iterations. **Why soft:** with k 2000 N/m (k dt^2 / m = 30 for the 1.2 g key at 240 Hz) the PhysX drive acts as a rigid constraint and the key does not move even at 84 N (scratch runs zzch_a..d, also with contactOffset 0.2 / 1 mm and CCD); k 200 (k dt^2 / m = 3) travels cleanly. Rule: k <= ~3 m / dt^2 |

## Machine state API (`/chiller_cw5200`, `exowatt:`)

| attr | meaning |
|---|---|
| `power` (bool, read) | follows the rocker |
| `mode` (string, writable) | `constant` (water held at `setpoint_c`) or `intelligent` (room - 2 C, the TEYU factory default). Authored `constant` |
| `setpoint_c` (writable / keys) | constant-mode setpoint, 5-35 C; authored 15 C (STF-1000 needs 10-20 C) |
| `water_temp_c` | tank / supply water temperature |
| `ambient_c` (writable) | room temperature, 25 C |
| `heat_load_w` (writable input) | heat returned by the load (the tube furnace's STF-1000 jacket writes this) |
| `compressor_on`, `cooling_w` | refrigeration state and the capacity being removed (1430 W or 0) |
| `flow_lpm`, `flow_ok` | pump flow (8 L/min when powered, 0 if blocked / level low) |
| `supply_ok` | `flow_ok` and 10 <= water <= 20 C: **the tube furnace's coolant interlock input** |
| `flow_blocked`, `water_level_ok` (writable) | fault injection |
| `alarm`, `alarm_code` | ALARM lamp; `flow`, `E2` (water > 40 C), `E1` (room > 45 C); thresholds estimates |
| `display` | T-503 display text: water temp, the setpoint for 3 s after a key, or the alarm code |
| `time_scale` (writable) | thermal seconds per physics second |

Model (docstring of the behaviour): one lumped node C = 27.6 kJ/K (6 L water + 2.5 kJ/K hardware, estimate);
C dT/dt = load + 50 W pump + 4 W/K (room - T) - 1430 W x compressor; on/off compressor in a +-0.3 C band.
25 -> 15 C with a 300 W load in about 4.5 min (2.3 C/min); holds 15 +-0.3 C; a 2 kW load (above capacity) warms the
water at +1.2 C/min. Keys: UP / DOWN = +-0.1 C per press, held 1 s -> 10 / s; UP + DOWN held 5 s toggles the
mode (the T-503 key map is an estimate; TEYU publishes only the modes and the alarm list).

## Robot interface

The front (+X) faces south into the aisle west of bench_mobile_1. Lab poses at the placement (yaw -90:
asset (x, y, z) -> lab (-0.998 + y, 3.992 - x, z)):

- Power ON: press `rocker/aff_on` (top half of the I/O rocker), asset (0.303, 0.097, 0.343) -> lab
  (-0.901, 3.689, 0.343), push direction lab +y (into the face), ~2-5 N. OFF: `rocker/aff_off`
  (bottom half, z 0.328).
- Setpoint: `key_up/aff_up` and `key_down/aff_down`, asset (0.2955, -0.027, 0.339 / 0.329) -> lab
  (-1.025, 3.6965, 0.339 / 0.329), fingertip push lab +y, 1.6-1.7 N; or write `exowatt:setpoint_c`.
- Carry handles `body/aff_handle_front`, `body/aff_handle_back`: 29 kg filled, not a single-arm job.
- The controls sit 0.33-0.34 m above the floor: low for a bench-mounted arm.

## Validation

`validation/isaac61.txt` (Isaac Sim 6.1 headless, lab-sim, on the floor): **PASS, all checks**.

- load, rest (0.000 mm/s, 0 drift), mass 29.0006 kg.
- travel: key_up / key_down 0 <-> -0.5 mm (settle 0.5 s, 3.4 N); rocker 0 <-> -23.65 deg (stop).
- affordances: keys start moving at 1.6-1.7 N; rocker `aff_on` at 4.7 N, snaps to ON.
- machine scenario (7 checks): off at start; rocker ON -> power, flow 8 L/min; UP -> 15.1, 2 x DOWN -> 14.9 C
  (real key presses through PhysX); 25 -> 15.2 C in 15 thermal min with a 300 W load, supply_ok; 2 kW
  overload -> 22.2 C after 5 min, supply_ok false; blocked loop -> `flow` alarm; rocker OFF.

`validation/isaac61_gpu.txt` (`--gpu`: GPU dynamics + GPU broadphase, as in lab-world's composed stage, 3 s free settle): **PASS**.

`validation/isaac61_gpufull.txt` (`--gpu-full`: the whole suite under GPU dynamics at the harness's 32 GPU partitions
2026-11-12 08:05Z, usda unchanged, sha 14fcedd5): **PASS, all checks**. load, rest (0 drift), mass; travel:
key_up / key_down 0 <-> -0.5 mm on both stops (settle 0.5 s at 3.4 N), rocker 0.10 / -23.76 deg; affordances (keys
start at 1.5-1.6 N, rocker 4.7 N); machine 7/7 (PhysX key presses UP -> 15.1, 2 x DOWN -> 14.9 C, pull-down 15.2 C,
overload 22.2 C, flow alarm). The 06:19Z FAIL below was at PhysX's default 8 partitions (superseded).

Earlier run at 8 partitions (06:19Z): **FAIL on travel only**; load, rest, mass, affordances (keys start at 1.6-1.7 N,
rocker 4.7 N) and machine (7/7, including the PhysX key presses UP -> 15.1, 2 x DOWN -> 14.9 C) PASS.
- key_up hi ends 0.3 mm past its outer stop (tol 0.2 mm); key_down hi +0.1 mm, lo stalls at -0.1 of -0.5 mm.
- Cause: GPU solver partition overflow on the body the keys sit on (PhysX default gpuMaxNumPartitions 8; see
  CONVENTIONS 'Short-stroke keys', GPU dynamics addendum). It was probed on furnace_carbolite's key: 0.76 -> 0.014 mm
  at 32 partitions. Fix: the scene's gpuMaxNumPartitions 32, confirmed on the chiller by the 08:05Z PASS above. The asset is unchanged.

## Rebuild

```
uv run python assets/equipment/chiller_cw5200/build_chiller_cw5200.py
uv run python assets/equipment/_lib/check_static.py chiller_cw5200
assets/equipment/_lib/run_remote.sh chiller_cw5200
```
