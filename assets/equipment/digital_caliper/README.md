# digital_caliper: Uline H-7352 digital caliper, 0-6 in (0-153 mm), stainless steel

A catalogue part in the lab.
**Not seen in the 2026-11-11 scan, not placed** (no `placement.json`): nothing caliper-shaped on the bench tops
(renders of bench_mobile_1/2/3, table_centre, worktable_east, test_rig, cabinet_short_1 tops).

`digital_caliper.usda`, defaultPrim `/digital_caliper`, lying flat on a bench, display up.

## What it is

| | |
|---|---|
| Make / model | Uline H-7352 Digital Caliper (confirmed: catalogue part) |
| Range / accuracy / resolution | 0-6 in (**153 mm**) / +/-0.02 mm / 0.01 mm (Uline page, official) |
| Construction | stainless steel beam and jaws, LCD slider with ZERO/ON keys, SR44 cell (official) |
| Shape | standard 150 mm digital caliper: overall 233 mm, beam 16 x 3.5 mm, outside jaws 40 mm deep, inside jaws 14 mm: **inferred** (Uline publishes no drawing; Mitutoyo 500-196-30 class) |

## Frame

Origin = beam centre-line at the measuring faces (x = 0 is the measuring zero), on the bench (z = 0).
+X along the beam toward its far end (the slider opens toward +X), +Y from the outside jaws toward the inside
jaws / display, +Z up. Footprint x -0.009..0.224, y -0.040..0.034, height 16 mm (slider housing).

## Links, joint, stops

| Link | Parts | Mass |
|---|---|---|
| `body` | beam, fixed outside + inside jaws, end-stop block on the beam top, two feet (jaw end, beam end) it rests on | 120.4 g (stainless 304 volume x 7900 kg/m3) |
| `slider` | moving outside + inside jaws (steel), housing wrapped around the beam with 0.3 mm running clearance, LCD, keys, thumb roller, depth rod (visual) | 52.1 g (steel jaws 12.1 g + housing/PCB/cell 40 g **estimate**) |

Total **0.173 kg** (Mitutoyo-class 150 mm calipers: 168 g; Uline unit weight 0.96 lb = 435 g includes the
padded case and screwdriver, so it is not the instrument mass).

`joints/slide`: free **prismatic** along +X (no limits). Physical stops (collision geometry):
- **q = 0**: jaws closed, outside and inside measuring faces touch at x = 0;
- **q = 0.153 m**: the slider housing strikes the stop block at the end of the beam (= Uline's 153 mm range).

Friction: **Coulomb stick-slip 1.0 N** (gib / thumb roller; **estimate**: the real slide has noticeable friction),
1 mm presliding, a behaviour law on the slide's own drive (`exowatt:slide_friction_n` / `slide_presliding_m`,
`assets/equipment/_lib/coulomb.py`); damping 0. Lying flat the
caliper rests on its two beam feet; the slider's back cover is 0.3 mm above the bench, so the slider rides on
the beam only. All colliders: contactOffset 0.5 mm, restOffset 0 (sub-mm parts and clearances).

**GPU guide-friction fix (2026-11-13)**: until then the slide had 5 N s/m drive damping only. GPU PhysX ignores a
pure-damping drive (stiffness 0) on these maximal-coordinate joints, so the slide was frictionless in every GPU
run (CPU damped it). The Coulomb law runs on a stiffness-only drive and behaves the same on CPU and GPU; it needs
the behaviour stepped with a live harness (validation ctx, lab-robots MachinesPlugin, mech_test). Consequence for
gravity opening/closing: the 120.4 g beam slides in the held slider only when 1.18 N x sin(tilt) > 1.0 N, i.e.
tilts > ~58 deg (20 deg: 0.40 N, 40 deg: 0.76 N, stuck); a push on the slider must exceed 1.0 N.
Without viscous drag a fast push accelerates the 52 g slider freely: a 1.5 N push for 0.4 s on a free caliper
slammed it into the 7 mm end-stop block at ~2 m/s (8 mm per 240 Hz step) and it tunnelled (CPU) / went NaN (GPU) in the
composed lab: the friction anchor was aimed one step ahead (q + v dt), so when the stop halted the slider the drive
pushed k v dt (8 N at 2 m/s) into it. coulomb.py now caps that lead at the presliding distance (lab-world
2026-11-13); with it the slam stops at 153.0 mm on GPU without CCD (slider CCD hung the GPU run). The slide springs back up
to its 1 mm presliding distance when a push is released (elastoplastic friction model).

## Machine state (behavior_digital_caliper.py)

| attribute | meaning |
|---|---|
| `exowatt:reading_mm` | display = slide coordinate x 1000 - zero_mm, rounded to 0.01 mm |
| `exowatt:zero_mm` | origin offset set by the ZERO key |
| `exowatt:cmd_zero` | write true = press ZERO at the current opening |
| `exowatt:power` | LCD on (auto shut-off not modelled); off -> reading 0 |

The ON/ZERO keys are not separate joints (cmd attribute instead).

## Affordances

| Frame | Type | Use |
|---|---|---|
| `slider/aff_slider` | pull_handle (joint slide, +X opens) | pinch the 38 mm x 16 mm slider housing from above and slide |
| `slider/aff_thumb_roller` | lever (joint slide, +X) | fingertip on the knurled roller under the beam edge for fine positioning |
| `body/aff_beam` | grasp | pinch the 16 mm beam across its width to pick the caliper up |
| `body/aff_measure` | place_site | between the outside jaws, 24 mm from the beam edge, jaw mid-plane z 3.25 mm |

How to measure (lab-robots): hold the beam, put the part against the fixed jaw face at `aff_measure`, push the
slider -X until it stops on the part (push > the 1.0 N slide friction, ~0.3-0.5 N beyond it), read `exowatt:reading_mm`.

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`, `run_remote.sh digital_caliper` (on the floor): load / rest / mass PASS,
travel PASS (153.0 mm and 0.0 mm, overshoot 0), affordances WARN (the 0.17 kg caliper is dragged along the
bench by the pull when free-standing, as a real one would be; anchored run opens to 153.0 mm at 0.58 N),
machine scenario PASS:

- closed reads 0.00 mm; slider pushed open stops at the end stop (152.8-153.0 mm);
- a 28 mm densetone (default d25: 56-point hull, facet distance 13.34 mm, circumradius 14.34 mm) held between
  the outside jaws, slider closed on it with 0.5 N, then 0.3 N: **reads 28.21 mm** (pass band 26.7-28.7 mm);
  the beam stayed put (0.2 mm); ZERO at the ball then reads 0.0x mm.

GPU-dynamics smoke (`-- --gpu`, `validation/isaac61_gpu.*`): **PASS**.
Full suite under GPU dynamics (`-- --gpu-full`, `validation/isaac61_gpufull.*`, 2026-11-12): **PASS** (load, rest,
mass, travel 153.0 / 0.0 mm, machine 5/5: densetone reads 28.22 mm; affordances WARN as on CPU). One GPU-only
note: the anchored `aff_thumb_roller` pull (force ramps to 7.8 N at the stop) overshoots the 153 mm end stop by
3.1 mm before settling back at 153.0 mm (CPU: no overshoot); the free-standing pulls and the travel test stop
cleanly. The CPU run was repeated with the anchored-travel harness change: unchanged PASS.

Test fixture in the scenario: the ball is "held in the hand": gravity off, no contact with the test floor
(the jaw mid-plane is only 3.25 mm above the bench) and guided along the measuring axis by a world prismatic
joint, so it cannot squirt out of the 3.5 mm thick jaws over a facet. It collides with the caliper normally.

## Open issues

- Slider friction is a behaviour law (Coulomb on the drive): without the behaviour stepped with a harness the
  slide is frictionless. The 1.0 N is an estimate, not measured on the Uline unit.
- Depth rod and inside-jaw measurement are geometric only (no depth reading scenario).

## Rebuild

```
uv run python assets/equipment/digital_caliper/build_digital_caliper.py
```
