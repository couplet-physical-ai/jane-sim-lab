# sample_dish: borosilicate Petri dish bottom, 150 x 20 mm (densetone bench station)

The bench station for one densetone on bench_mobile_3's staging area, next to the CWF furnace and the
furnace tray. lab-robots' autonomous transfer picks the ball from here (or places it here).

`sample_dish.usda`, defaultPrim `/sample_dish`: a **single rigid body at the root** (a prop, like
`densetone`), origin = centre of the dish's bottom face (z = 0 is the bench top), symmetric about Z.

## What it is

| | |
|---|---|
| Make / model | Corning PYREX 3160-152 Petri dish 150 x 20 mm (bottom only, no cover) |
| Identified | **assumed** (no dish is visible in the 2026-11-11 scan at this pose; this is the station chosen for the robot cell: a real catalogue item large enough for the open gripper around a 1 in ball) |
| Variant `size` | none: the default already is the robot-station size (ID 146 mm >= the 144 mm lab-robots needs), so no `robot_station` variant is required |
| Lab placement | `placement.json`: (-2.44, 0.13, 0.865) yaw 0, bench_mobile_3 top z 0.865 (lab-robots' stand-in pose); no mount, rests by friction |

## Dimensions and mass

| Quantity | Value | Source / confidence |
|---|---|---|
| OD x height | 150 x 20 mm | Corning catalogue 3160-152 "PYREX 150x20 mm Petri Dish with Cover" (ecatalog.corning.com, fetched 2026-11-12): official |
| Wall, floor | 2.0 mm, 2.0 mm | **estimate** (pressed borosilicate dishes of this size are 1.5-2.5 mm; lab-robots' stand-in uses a 2 mm floor) |
| ID, inner depth | 146 mm, 18 mm | derived |
| Mass | **0.116 kg** | lathe mesh volume x borosilicate 3.3 2230 kg/m3 (materials.py `glass`): computed; no catalogue weight published |
| Friction glass-glass/ceramic | mu_s 0.5, mu_d 0.4, e 0.6 | materials.py `glass` (ASM / Engineering Toolbox) |

Mass is authored explicitly (eqkit, from the watertight visual lathe mesh); the colliders are a 2 mm
floor disc plus 32 straight 2 mm wall boxes (convex, exact for PhysX).

## Robot clearance (lab-robots requirement)

Each open Anvil finger needs a free footprint 49 x 34 mm beside the 25.4 mm ball (lab-robots,
`robots/lab_autonomy/transfer.py` FINGER_X / FINGER_Y, from the finger collision hulls), with the ball
PAD_X = 15 mm ahead of the TCP. For the 28 mm default densetone (28.0 mm, 26.0 g, measured) at the dish
centre, per-finger opening r + 10 mm = 24 mm: the farthest footprint corner is at hypot(24 + 34, 24.5 +
15) = 70.2 mm < 73.0 mm inner radius: both open fingers land on the free glass floor at every yaw (2.8 mm
margin; 25.4 mm ball: 69.0 mm). Ball centre 16 mm above the dish bottom for the 28 mm default. The fingertips (4 mm above the
floor) stay 14 mm below the 20 mm rim.

## Affordances

| Frame | Type | Use |
|---|---|---|
| `aff_place_centre` | place_site | dish centre on the floor (z 2 mm); approach -Z |
| `aff_rim_px`, `aff_rim_nx` | grasp | pinch the 2 mm wall from above (fingers close radially) to slide or lift the dish |

The flat floor does not centre the ball: a ball released while moving rolls to the wall. Not for hot
balls (borosilicate 3.3 thermal-shock resistance ~160 K for thin ware: handbook estimate); hot balls go in `alumina_boat_crucible`.

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`: `run_remote.sh sample_dish -- --support 0.865` (bench top 0.865):
**PASS** load / rest (v_end 0.000 mm/s, drift 0.000 mm) / mass (PhysX 0.11606 kg); prop roll-out 0.8 mm.

With a densetone 20 mm off-centre on the floor (validation composition built by
`build_sample_dish.py <scratch_id>`, not committed; output in `validation/with_ball/`), re-run with the 28 mm /
26.0 g default ball (faceted collider): **PASS**, dish + ball 0.1421 kg, rest end speed 0.000 mm/s, drift 0.000 mm.

## Rebuild

```
uv run python assets/equipment/sample_dish/build_sample_dish.py
```
