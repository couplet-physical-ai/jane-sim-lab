# bench_scale_ne: Sartorius Entris II BCA1203I-1S precision balance (1220 g x 1 mg)

The balance at the NE end of the east bench (on `bench_mobile_2`, against the north wall).

| | |
|---|---|
| Make / model | **Sartorius Entris II BCA1203I-1S** (Advanced line, 1 mg, glass draft shield) - likely (catalogue part names the model; the scan is consistent) |
| Frame | origin = footprint centre on the bench top; **+X = front (display/keys) = lab -y** -> yaw -90 at lab (2.645, 4.255, 0.852) (`placement.json`) |
| Outer dims | 0.317 (D, x) x 0.219 (W, y) x 0.345 (H) m (catalogue) |
| Mass | 5.35 kg: ABS housing shells 3 mm (~2.0 kg), glass doors/panes (~1.0 kg), weighing cell + electronics 2.2 kg (estimate), pan 226 g |
| Links | `body`, `pan`, `door_l`, `door_r`, `door_top`, `key_onoff`, `key_tare` |
| Joints | `pan_load` prismatic Z (force restoration, stops -2.0 / +1.5 mm), `door_l_slide` / `door_r_slide` prismatic X (side glass doors, stops -150 / +1.5 mm; rail friction Coulomb 1.0 N, 1 mm presliding), `door_top_slide` prismatic X (top glass door, -120 / +1.5 mm; Coulomb 0.75 N), door friction = behaviour law on each slide's drive (`exowatt:<joint>_friction_n` / `_presliding_m`, estimates; was 8 N s/m damping until 2026-11-13), `key_onoff` / `key_tare` prismatic Z (-0.5 / +0.3 mm, soft preloaded return 1.6 N at rest / 1.73 N bottomed, k 120 N/m, exowatt.tol 0.1 mm) |
| Affordances | `door_l/aff_grip_l`, `door_r/aff_grip_r`, `door_top/aff_top_handle` (pull back), `pan/aff_pan` (place site, 120 mm pan), `key_onoff/aff_key_onoff`, `key_tare/aff_key_tare` (push) |
| State (`exowatt:*`) | `power`, `reading_g` (net, 1 mg), `gross_g`, `tare_g`, `stable`, `cmd_tare`, `doors_closed`; config `door_{l,r,top}_slide_friction_n`, `door_{l,r,top}_slide_presliding_m` |
| Behaviour | `behavior_bench_scale_ne.py` (+ `validation_scenario`: zero, open top door, place a densetone, close, read, tare) |
| Validation | Isaac Sim 6.1, key-recipe build (2026-11-12, usda sha f525c4d2): CPU **PASS** all checks (load, rest, mass 5.349 kg; travel 6/6: doors to -150/-120 mm, pan -2.0/+1.5 mm, keys -0.5 mm (3.43 N) / +0.3 mm; affordances: doors start at 1.2 N, keys press; machine 4/4: empty zero 0.000 g, top door opens, densetone 26.022 g vs true 26.023 g with all doors closed, tare key -> -0.002 g). `--gpu-full` (whole suite under GPU dynamics, 32 partitions): **PASS** all checks (keys on both stops, densetone 26.024 g, tare -> -0.001 g). `--gpu`: **PASS** (08:48Z). Room-cleanup build (2026-11-12 19:1xZ, usda sha 9ea6774c: control-strip colours, door rails trimmed flush with the top frame, clearer shield glass; mass 5.336 kg): CPU **PASS** all checks, `--gpu` **PASS** |

## Identification

- Catalogue parts: the lab's balance is a Sartorius Entris II BCA1203I-1S; no moisture analyzer is listed.
- Scan: a light-grey body with a round ~110-120 mm pan (top z ~0.925 = 73 mm above the bench), a dark display
  panel with a small red mark at the front (lab -y), ~0.30 m deep (renders bs_top, bs_w; `tools/scanmeasure.py
  box 2.46,4.08,0.845,2.84,4.45,1.05`). No draft shield in the scan: **glass is invisible to the phone LiDAR**,
  so a 345 mm glass shield leaves only the base, which is what we see. The other candidate,
  `moisture_analyzer_white`, has a solid white hood with a round window and a large sloped colour screen, i.e.
  not the Entris II's glass shield; so the Entris II is `bench_scale_ne`.
- Catalogue (shop.sartorius.com, article BCA1203I-1S, fetched 2026-11-12): 219 x 317 x 345 mm (W x D x H),
  weighing chamber height 240 mm, pan 120 mm, max capacity 1200 g, readability and repeatability 1 mg,
  linearity 2 mg, stabilization <= 1.0 s, manual draft shield, internal isoCAL, graphic display with touch
  technology, 100-240 VAC / 15 VDC 0.53 A.

## Modelling (real vs estimated)

- Looks (room-cleanup pass, review A048): the front display block is the Entris II's dark control strip (`panel_dark`), keys graphite `key_cap` in anthracite `key_bezel` (local aliases of abs_plastic: same density and friction, colour only); the outer door rails end flush with the top frame (they ran 52 mm past the shield front); shield glass opacity 0.15 (0.25 rendered frosted).

- Real (catalogue): outer dims, chamber height, pan diameter, capacity, readability, stabilization time.
- Estimated from product photos: base height 70 mm, chamber floor 85 mm, door travel (side 150 mm, top
  120 mm), key positions, housing shell 3 mm ABS, 2.2 kg weighing cell + electronics (Sartorius publishes no
  net weight on the fetched page), door rail friction (Coulomb, see below).
- **GPU guide-friction fix (2026-11-13)**: the door rail friction was 8 N s/m drive damping (chosen because at
  2 N s/m a jolt from the top door hitting its open stop slid both side doors 18 mm open). GPU PhysX ignores a
  pure-damping drive (stiffness 0) on these maximal-coordinate joints: the doors slid exactly as with damping 0
  on GPU (CPU damped them ~20 %), i.e. frictionless in every GPU run. Now Coulomb stick-slip friction on each
  slide's own drive, run by the behaviour (`assets/equipment/_lib/coulomb.py`, stiffness-only drive, same on CPU
  and GPU): side doors 1.0 N, top door 0.75 N (glass 345 / 255 g on a plastic rail, ~0.3 x weight; estimates),
  1 mm presliding, damping 0, stick damping 0 (`exowatt:<joint>_stick_damping_nsm`; > 0 kept the bodies awake and
  failed the rest check). The doors stick below that force: a 0.8 N push on the side door grip moves it 1.8 / 3.4 mm
  (GPU / CPU, presliding creep) where the damped / frictionless model let it run 46-47 mm (composed-lab press,
  `tools/isaac/mech_test.py`). The top-door jolt: re-opening the top door into its open stop with 5 N moves the closed
  side door < 0.6 mm (CPU and GPU); the machine scenario's harder slams (constant 3 N, the top door hits its stops at
  ~1.4 m/s with no viscous drag left) still slide both side doors 9 mm open on CPU and 1 mm on GPU (damping 8 had
  0.0 / 0.1 mm; damping 2 had 18 mm). The scenario only reads the balance, so it passes; a robot moving the top door
  at hand speed does not slam it.
  Needs the behaviour stepped with a live harness (validation ctx, lab-robots MachinesPlugin, mech_test);
  without one the doors are frictionless.
- **Weighing system**: the real Entris II holds the pan at its zero position with electromagnetic force
  restoration (closed loop, deflection ~0) and measures the force it needs. Modelled as the pan on a prismatic
  joint whose PD drive is the restoring force (k = 7000 N/m stand-in for the closed loop, c = 40 N s/m; the pan's
  weight is in the drive target, so the empty pan rests at q = 0), and the **reading is the real normal force on
  the pan**: a PhysX contact report on the pan link (`PhysxContactReportAPI`, threshold 0), summing the vertical
  contact impulses / dt of every pair between the pan and a body that is not part of the balance (`PanLoad` in
  the behaviour). While a load is on the pan, the pan is kept awake (PhysX wake_up every step), as the real
  servo never stops measuring: a sleeping pair sends no reports, and holding the last pre-sleep mean froze the tail
  of the set-down (+0.1-0.2 g, 2026-11-14). With an empty pan the island sleeps as before. Displayed = 1 s mean
  (catalogue stabilization <= 1.0 s), rounded to 1 mg, minus the tare. Isaac 6.1: a 26.023 g densetone (28 mm
  default) reads **26.022 g** (was 20.680 g for 20.593 g with the earlier deflection reading: a 1 mg load moves a
  7000 N/m pan by 1.4 nm, below float32 pose resolution). The deflection reading remains as the fallback when
  contact reports are unavailable. Overload stop: the stem bottoms on the base at -2.0 mm (~1.43 kg); lift-off
  stop: collar under the floor plate at +1.5 mm.
- The keys are touch keys on the real balance ("graphic display with touch technology"); here they are 0.5 mm
  keys so a robot press is physical and detectable (stand-in). Return force: a soft preloaded spring, k = 120 N/m
  with its target 13.6 mm above the top stop, i.e. 1.6 N at the top stop and 1.73 N bottomed (a tactile-dome-like
  plateau; force class estimate, 1.5-2.5 N for membrane/elastomer keys), damping 0.5 N s/m: the CONVENTIONS
  short-stroke key recipe + GPU addendum for the 0.87 g cap (k dt^2/m = 2.4, c dt/m = 2.4, both <= 3).
  History: k = 20 N/m aimed 100 mm (below) passed CPU but chattered under GPU dynamics (`--gpu-full` 2026-11-12:
  +0.6 / +1.0 mm over the top stop, stalled at -0.1 of -0.5 mm, tare scenario -0.054 g). **Key-stall root cause (found 2026-11-12)**: the earlier 1500 N/m spring on the 0.87 g
  cap (natural frequency 209 Hz, omega*dt = 5.5 at the 240 Hz step) is beyond what the PhysX joint drive
  integrates: with the key's collision switched off and 20 N pushing it down, the drive pushed the cap UP by
  2.4 mm (61 mm with zero damping) instead of 12 mm down, so the flange was pinned against the bezel (the
  "+0.2 mm stall at 80 N"). Not a wedge: bezel clearance (0.6 mm), contact offset, CCD, solver iterations and
  the angular-velocity clamp changed nothing. With k = 20 N/m (omega*dt 0.63) the key rests on its top stop at
  0 N and bottoms at >= 3 N. Key colliders: contact offset 0.5 mm, rest offset 0; the PhysX angular-velocity
  clamp is raised on the caps (solver default, not hardware).
- Doors: no limits; stops are collision geometry (side doors: a tab at the door top runs in the slot between the
  top frame and the outer rail and hits a stop block; closed = front post; top door: handle ridge hits a rear
  block / front edge hits the front stop).

Files: `build_bench_scale_ne.py` (+ local helper `weighkit.py`) -> `bench_scale_ne.usda`,
`behavior_bench_scale_ne.py`, `placement.json`, `validation/`.

## Open issues (honest status at commit)

- The keys are a stand-in for touch keys (see above); dome force 1.6 N is an estimate.
- Weighing cell mass 2.2 kg and the internal layout are estimates (no Sartorius net weight fetched).
- **Key recipe applied (gpufull-machines, 2026-11-12)** to `weighkit.key()` (shared with moisture_analyzer_white):
  k 20 -> 120 N/m, target 100 mm -> 13.6 mm past the top stop, damping 0.05 -> 0.5 N s/m, dome force 2.0 -> 1.6 N;
  key contact offsets 0.5 mm / rest 0 unchanged; no solver-iteration change. CPU PASS (08:10Z) and `--gpu-full` PASS
  (08:26Z, harness 32 GPU partitions): keys reach -0.5 / +0.3 mm on both, densetone 26.022 / 26.024 g (true 26.023 g),
  tare -0.002 / -0.001 g. The earlier `--gpu-full` FAIL (k 20 N/m, 8 partitions) is superseded.
- `--gpu` smoke of this build (08:48Z, `validation/isaac61_gpu.*`): PASS. CPU, `--gpu` and `--gpu-full` are all of usda sha f525c4d2.

## Composed lab stage under GPU dynamics (root cause found 2026-11-12: not this asset)

The composed-stage blow-up under GPU dynamics (the whole balance leaps ~0.9 m at physics step 2, then flies off
by km) is caused by the **mobile benches' solver velocity iteration count**, not by the balance.
`bench_mobile_1/2/3` author `physxRigidBody:solverVelocityIterationCount = 64` (with 128 position iterations) on
all 16 links of each bench (`bench_mobile_1/cabinet_bench.py`, `SOLVER_VEL_IT`). Under GPU TGS, a scene with
more than 4 velocity iterations gives nonphysical impulses to bodies that have nothing to do with the benches:
this balance, `moisture_analyzer_white`, `denstone_carton_closed`, `table_centre` and the denstone balls. PhysX
itself warns "rigid ... with more than 4 velocity iterations being added to a TGS scene".

Evidence (Isaac Sim 6.1, lab-sim, `_lib/composed_settle.py`, lab-world stage with
`enableStabilization = 0`, TGS 240 Hz, GPU dynamics + GPU broadphase, timeline stepping, 1 s, 309 bodies):

| config | bench_scale_ne max | moisture_analyzer_white max | bodies > 20 mm |
|---|---|---|---|
| as authored | 3.8e8 mm (pan; body 5.1e7 mm) | 12 457 mm | 290 |
| `--scene-override physxScene:maxVelocityIterationCount=4` | **2.1 mm** (= the 2 mm drop from z 0.852 onto the 0.850 bench top) | **9.0 mm** (9 mm drop from z 0.867 to 0.858) | 75 (only `denstone_carton_open` balls settling, <= 365 mm) |
| bench_mobile_* links at 4 velocity iterations (session layer) | **2.1 mm** | **9.0 mm** | 75 (same) |
| `--keep bench_scale_ne,bench_mobile_2` | 2.4 mm | - | 0 |
| `--keep bench_scale_ne,bench_mobile_2,bench_mobile_1` | 3.9e8 mm | - | 7 (all balance links) |
| same + bench_mobile_* at 4 velocity iterations | 2.2 mm | - | 0 |

Bisect, all in the composed stage with GPU dynamics, 0.25-0.5 s, direct stepping:
- Equipment halves: the trigger is in the first half; then `bench_mobile_1` alone, added to the balance +
  `bench_mobile_2`, reproduces it bit for bit (step 2: body +174 mm).
- Bench velocity iterations 4 makes it stable; 8 and 16 blow up later (1.3 m / 4.8 m at 0.25 s); 32 jumps at
  step 2. Changing only bench_mobile_1 to 32/4 (bench_mobile_2 still at 128/64) does not help. Giving the
  balance's own links 128/64 changes nothing (identical numbers): GPU TGS appears to use the scene-wide
  maximum, not a per-body count. Exact cylinders vs convex (`/physics/collisionApproximateCylinders`), the
  wheel colliders and scene CCD also change nothing.
- Inside the balance, its three sliding doors are the most sensitive part: body + doors blows up; body + pan,
  body + keys, body + one door are stable; the doors' joint collision off makes the balance stable in the
  minimal repro. In the full stage, though, everything else still explodes (denstone cartons to km), so it is
  not a balance fix. Door damping 0 / no drive, the balance's contact offsets (default or 5 mm) and the pan
  drive (k 0 or c 0) do not help.

Fix (outside this asset's paths): `cabinet_bench.py` should use <= 4 velocity iterations (keep the 128
position iterations: in TGS the position iterations do the convergence work), or lab-world's
`/World/PhysicsScene` should author `physxScene:maxVelocityIterationCount = 4`. The bench owner must re-validate
the benches' caster/lock chain after the change. No change to the balance was needed or made.

Repro (lab-sim, from a synced checkout):
`flock -w 2400 /tmp/lab-equip-validate.lock /opt/IsaacSim/python.sh assets/equipment/_lib/composed_settle.py
scenes/stage/physical_ai_lab_stage.usda --seconds 1 --watch bench_scale_ne,moisture_analyzer_white
[--scene-override physxScene:maxVelocityIterationCount=4] [--keep bench_scale_ne,bench_mobile_2,bench_mobile_1]`.
