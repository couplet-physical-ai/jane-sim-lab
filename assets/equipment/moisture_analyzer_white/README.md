# moisture_analyzer_white: halogen moisture analyzer (white, sloped colour screen, hinged heating hood)

| | |
|---|---|
| Make / model | **unconfirmed** (generic). The class is a halogen moisture analyzer; the white housing with red trim points to an Ohaus MB-series unit (likely/unconfirmed). Not confirmed from a catalogue part |
| Frame | origin = footprint centre on the bench top; **+X = front (screen/keys) = lab -y** -> yaw -90 at lab (0.730, 4.000, 0.867) (`placement.json`) |
| Dims | 0.36 (D, x) x 0.21 (W, y) x 0.175 (H) m (scan) |
| Mass | 4.17 kg: ABS shells 3 mm + 2.0 kg internals (halogen heater, weighing cell, electronics; estimate) + 0.25 kg lamp/reflector in the hood (estimate) + pan |
| Links | `body`, `keypad` (membrane keypad module, FixedJoint `keypad_mount` to the body), `pan`, `hood`, `key_onoff`, `key_tare`, `key_start` |
| Joints | `hood_hinge` revolute about the rear top edge (+ = open; stops: skirts on the chamber surround / hood tail flat on the open-stop pad / hinge block at 52.1 deg; `open_at` 45 deg), `pan_load` prismatic Z (force restoration k 7000 N/m, stops -2.0 / +1.5 mm), 3 keys prismatic Z (-0.5 / +0.3 mm, soft preloaded return 1.6 N at rest / 1.73 N bottomed, k 120 N/m, exowatt.tol 0.1 mm) |
| Affordances | `hood/aff_hood_lip` (lift the hood), `pan/aff_pan` (place site, 90 mm pan), `key_*/aff_key_*` (push) |
| State (`exowatt:*`) | `power`, `reading_g`, `gross_g`, `tare_g`, `stable`, `cmd_tare`, `cmd_start`, `hood_closed`, `state` (idle/drying/done/error), `error`, `setpoint_c` (105), `chamber_temp_c`, `program_time_s`, `elapsed_s`, `sample_moisture_frac`, `start_mass_g`, `moisture_pct` |
| Behaviour | `behavior_moisture_analyzer_white.py` (weighing from the pan's normal force + drying program + `validation_scenario`) |
| Validation | Isaac Sim 6.1 (2026-11-12, bezel contact-offset build, final-machines): CPU **PASS** all checks (densetone 26.023 g, drying done), `--gpu` **PASS**, `--gpu-full` (32 GPU partitions) **PASS** all checks (keys at +0.3 / -0.5 mm, hood lip 49.6 deg, densetone 26.022 g, drying done); usda sha 0b615456; see GPU key_tare fix |

## Identification (evidence)

- Scan (renders ma_p, ma_p2, ma_top, lab-world crop `moisture_analyzer_white.jpg`): a white housing, a large
  sloped colour screen at the front with a red trim line under it, and at the rear a solid white hood with a
  round dark window over a round pan. The top is solid at z 1.042 (0.175 m above the bench), the top
  footprint is 0.22 x 0.27 m and the body runs y 3.81..4.17 (`tools/scanmeasure.py` z-slices).
- It is **not** the Sartorius Entris II. That balance has a rectangular glass draft shield (which the
  LiDAR cannot see) and a small display. This unit has a solid hood and a big screen. The Entris II
  is `bench_scale_ne`.
- Catalogue parts: no moisture analyzer is listed. The lab's
  list says "small balance or moisture analyzer (not sure which)". The model therefore stays
  unconfirmed. Vendor pages (Ohaus/Mettler) blocked the fetch, so no catalogue numbers are used.

## Modelling (real vs estimated)

- Measured (scan): overall size, screen and hood layout, colours.
- Estimated: internal layout (base 50 mm, chamber floor 66 mm, 90 mm pan, chamber surround up to 96 mm), hood
  hinge at the rear top edge, open stop 52.1 deg (hood tail meeting the hinge block; found by sweeping a 9^3
  point grid of every hood collider, corners alone had missed an edge and reported 71.6 deg), keys, masses, and
  the heater
  dynamics (first order, tau 40 s to the 105 C setpoint) and the drying curve (tau 60 s).
- **Hood jam root cause (found 2026-11-12)**: the hood's front skirt reached down to the old 62 mm rim, 3 mm
  behind the control block; hinged at the rear top edge, a skirt point 110 mm below the axis sweeps forward by
  110 mm x sin(theta), i.e. into the control block at 1.3 deg (the reported stall). Fixed with real-hood
  geometry: the chamber surround (body) now rises to 96 mm, level with the control block top, and the hood
  skirts end 0.5 mm above it, so every skirt point rises as the hood opens.
- Weighing works as in `bench_scale_ne` (see its README): the reading is the real normal force on the pan from
  a PhysX contact report (pairs held while asleep), shown as a 1 s mean rounded to 1 mg. Isaac 6.1: a
  26.023 g densetone reads 26.023 g with the hood closed (was 20.949 g for 20.593 g with the deflection reading).
- Keys: same soft preloaded return as bench_scale_ne (shared `weighkit.key()`; see its README for the key-stall root
  cause and the 2026-11-12 key recipe: k 120 N/m aimed 13.6 mm past the top stop, damping 0.5 N s/m, 1.6 N dome).
- Drying program: Start (key or `cmd_start`) needs power, the hood closed and a stable sample over 0.5 g.
  The displayed mass then drops by m0 x `sample_moisture_frac` x (1 - exp(-t/60 s)); at `program_time_s`
  the state goes to `done` with `moisture_pct`. Denstone 57 absorbs <= 0.4 % water (NorPro), so the default
  fraction is 0.2 % for a ball from lab air.

Files: `build_moisture_analyzer_white.py` (+ local helper `weighkit.py`, a copy of bench_scale_ne's) ->
`moisture_analyzer_white.usda`, `behavior_moisture_analyzer_white.py`, `placement.json`, `validation/`.

## GPU key_tare fix (final-machines, 2026-11-12)

- **Symptom:** under `--gpu-full` (32 GPU partitions) key_tare rested 0.13-0.14 mm over its 0.3 mm top stop (tol 0.1 mm)
  while key_onoff / key_start, same recipe on the same `keypad` body, sat at 0.00-0.03 mm.
- **It is not the key's position or mass.** A/B runs, all `--gpu-full --only travel`, key_tare hi 0.43-0.44 mm in every
  one:
  - the keypad in a 3 mm pocket of the case, so no key is near the case;
  - the keypad link origin and `keypad_mount` frame moved 35 mm off the middle key;
  - the keypad COM moved 8 mm;
  - the keypad at 3x mass (0.06 kg);
  - **tare moved to y = +0.07 with start in the middle: key_tare still failed and key_start at y = 0 passed;**
  - key_tare created first instead of second: still key_tare.
  The failing key follows the prim name, not the geometry or the authoring order. This is consistent with the order
  in which PhysX colours the constraints (omni.physx keeps its own order).
- **Cause: the keypad body had more constraints than GPU partitions.** GPU PhysX colours each body's constraints into
  at most `gpuMaxNumPartitions` (32) partitions; the overflow is solved Jacobi-style (CONVENTIONS GPU addendum). The
  keypad carried 3 keys x (4 flange + 4 cap pairs with the bezel boxes, cap and flange pairs with the plate, the key
  joint) + `keypad_mount` = 34. The 4 cap pairs per key were idle: the cap passes the bezel hole with 0.6 mm clearance,
  inside the 0.5 + 1.0 mm contact offsets, so each was a speculative pair that never carried force.
- **Fix (build script, solver numerics only):** the 12 bezel boxes get `physxCollision:contactOffset` 0.05 mm
  (`BEZEL_CO`). Cap-to-bezel pairs are then 0.5 + 0.05 = 0.55 mm < 0.6 mm clearance and are not generated: 3 x 6 + 3 +
  1 = 22 constraints on the keypad. The flange still meets the bezel face-on at the top stop; geometry, masses, drives,
  stops and `exowatt.tol` (0.1 mm) are unchanged. Probe: a 0.2 mm bezel offset (0.7 mm > 0.6, cap pairs kept) left
  key_tare at 0.43 mm; 0.05 mm gives hi 0.33 / 0.34 / 0.32 mm (onoff / tare / start) and lo -0.50 mm on all three.
- **Tried and rejected** (both regressed CPU):
  - Split the keypad into a bezel-frame body and a backer body. With the joints on the frame, keys chattered on CPU and
    key_tare / key_start affordances were NOT OPEN under GPU. With the joints on the backer, all keys went 0.2 mm past
    the top stop on CPU. Keep a key's joint and both of its stops on one body.
  - Cap collider on top of the flange, removing the cap-plate pair. On CPU the keys sank 0.2 mm into the bottom stop
    (shortened cap) or chattered at the bottom (full-height cap).
  `weighkit.py` is unchanged.
- Why tol = 0.4 x stroke (0.2 mm) did not help (previous worker): `exowatt.tol` is also the affordance "started moving"
  and "open" threshold, so widening it changes what the press test accepts. The resting offset itself was still there,
  and the key_tare press ended NOT OPEN at +0.1 mm. It was not re-tried; the tolerance stays at 0.1 mm.

- **Validation of this build (usda sha 0b615456, Isaac 6.1, `--support 0.858`):** CPU **PASS** all checks (keys
  +0.3 / -0.5 mm, densetone 26.023 g, drying done 0.019 %), `--gpu` **PASS**, `--gpu-full` **PASS** all checks
  (load, rest, mass, travel 5/5, affordances, machine 6/6; densetone 26.022 g, drying done). bench_scale_ne and
  the shared `weighkit.py` are untouched.

## Open issues (honest status at commit)

- Identity unconfirmed (see Identification): dims and layout are from the scan, internals are estimates.
- Heater and drying-curve time constants are estimates.
- **GPU fixes (gpufull-machines, 2026-11-12), build usda sha b906d37e (key_tare top-stop item fixed since, see GPU key_tare fix):**
  - Hood open stop: an `open_stop_pad` on the body whose face lies flat under the hood tail's bottom face at the
    same 52.05 deg (the stop was only the hinge block's rear top edge on that face: an edge contact 1-12 mm from the
    axis). Result: the GPU lip-pull overshoot went 3.97 deg (FAIL) -> within tolerance (`hood/aff_hood_lip` PASS,
    final 49.6 deg), hood travel 52.91 deg (overshoot 1.39, tol 2).
  - Keys: a `keypad` module body (1 mm membrane plate under the caps, the bezels, 0.02 kg estimate taken from the
    internals; total mass unchanged) on one FixedJoint to the case (CONVENTIONS GPU addendum, fix 2). Result:
    key_tare's GPU bottom-stop sink 0.2 mm -> 0.0; under GPU dynamics key_tare now rests **0.14 mm above its top stop
    (tol 0.1 mm: travel FAIL)**, key_onoff / key_start 0.00-0.03 mm. **Open.** (Widening exowatt.tol to the
    recipe's 0.4 x stroke = 0.2 mm made that travel pass but the key_tare affordance then FAILed, NOT OPEN at
    +0.1 mm; reverted, not shipped.)
  - Status of this build (all three runs of usda sha b906d37e): CPU `--support 0.858` **PASS** all checks (09:04Z;
    densetone 26.023 g, drying done 0.019 %); `--gpu` **PASS** (09:05Z); `--gpu-full` (09:01Z, 32 partitions)
    **FAIL on key_tare travel only** (hi 0.43 vs 0.30 mm stop, 0.14 mm over, tol 0.1 mm); load, rest, mass, hood /
    pan / key_onoff / key_start travel, all affordances (hood lip PASS) and machine 6/6 (densetone 26.023 g, drying
    done) PASS under GPU dynamics.
  - The history below is of the previous build.
- **Validation of the key-recipe build (gpufull-machines, 2026-11-12, usda sha b6665aa4):** CPU `--support 0.858`
  **PASS** all checks (08:11Z; keys -0.5 / +0.3 mm, densetone 26.023 g, drying done 0.019 %). `--gpu-full` (whole
  suite under GPU dynamics, 32 partitions, 08:43Z) **FAIL on two items**; load, rest, mass, hood / pan / key_onoff /
  key_start travel, key affordances and machine 6/6 (densetone 26.022 g, drying done) PASS:
  - `key_tare` lo ends 0.2 mm inside its bottom stop (-0.7 of -0.5 mm, tol 0.1 mm) at the 3.43 N test push;
  - `hood/aff_hood_lip`: the lip pull takes the hood 3.97 deg past its 52.05 deg open stop (transient; final 51.4
    deg). The open stop is the hinge block's rear top edge against the hood tail's flat bottom face, 1-12 mm from
    the hinge axis: an edge contact at a tiny moment arm (same family as the furnace_tube_carbolite latch).
  `--gpu` smoke of this build (08:48Z): PASS.

## Composed lab stage under GPU dynamics (2026-11-12)

In lab-world's composed stage (GPU dynamics, TGS 240 Hz, as authored), this analyzer is thrown off its bench
(12.5 m in 1 s; hood +393 mm at physics step 2). The cause is not this asset. The mobile benches author
`solverVelocityIterationCount = 64`, and GPU TGS with more than 4 velocity iterations destabilises unrelated
bodies. With `physxScene:maxVelocityIterationCount = 4` on the scene, or the bench links at 4, it rests within
**9.0 mm** at 1 s (the 9 mm drop from its placement z 0.867 onto the bench top at 0.858). Full evidence and repro: `bench_scale_ne/README.md`
("Composed lab stage under GPU dynamics"). No asset change was needed.

