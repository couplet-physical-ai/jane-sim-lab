# foam_sample: ceramic foam sample, 2 in dia x 2 in

A black open-cell ceramic foam cylinder, 50.8 mm in diameter and 50.8 mm high, resting on the deck of the test cart
(`test_rig`). In the twin it is a small graspable lab object (and a distractor in the chaos suites).

## Identification: **generic**

| | source |
|---|---|
| open-cell ceramic foam, 2 x 2 in cylinder, 10 / 20 / 30 ppi | catalogue part |
| 10-12 % relative density on a carbon core | public data sheet |
| a black foam cylinder of this size stands on the cart deck among other small items | scan top view, lab (1.53, 0.74), z 1.21, **measured-from-scan** |

## Asset

| | |
|---|---|
| Frame | origin = centre of the bottom face; +Z = cylinder axis |
| Geometry | one rigid body `body`, one cylinder collider r 25.4 mm x 50.8 mm (the true envelope) |
| Density | 398 kg/m3 = 0.11 x 3210 (ceramic struts) + 0.03 x 1500 (carbon core, **estimate**) |
| Mass | **0.041 kg** (from the collider volume x density) |
| Material | `ceramic_foam`: mu_s 0.8 / mu_d 0.7 (rough open-cell ceramic on metal, **estimate**), restitution 0.1 (struts crush, **estimate**); colour black/dark grey (scan) |
| ppi | `exowatt:ppi` attribute (default 20); it does not change the model |

## Affordance

| aff | type | use |
|---|---|---|
| `body/aff_grasp` | grasp | 10 mm below the top, approach from +Z, fingers across the 50.8 mm diameter, grip depth 15 mm. Light grip: ceramic struts |

## Placement

`placement.json`: standing on the cart deck at lab (1.53, 0.74, 1.209), where the scan shows it.

## Validation

**PASS** (Isaac 6.1): load / rest / mass PASS (PhysX 0.041 kg). Prop check: pushed at 0.1 m/s on the floor, it
slides 0.6 mm and stops in 0.41 s (it stands on its flat face).

Files: `build_foam_sample.py` -> `foam_sample.usda`, `placement.json`.
