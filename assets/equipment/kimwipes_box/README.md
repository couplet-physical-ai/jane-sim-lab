# kimwipes_box: Kimtech Kimwipes low-lint wipers, 1-ply 12 x 12 in, box of 198 (Uline S-12814)

A catalogue part in the lab.
**Not seen in the 2026-11-11 scan, not placed** (no `placement.json`): no Kimwipes box on the instrument benches
(bench_mobile_1/2 around the thermal and moisture analyzers and the bench scale), nor on the other bench tops,
the centre table, the wire shelf or the cabinet tops. (lab-world's `boxed_tool_with_grey_case` on the centre
table is a black/teal product box, not a Kimwipes carton.)

`kimwipes_box.usda`, defaultPrim `/kimwipes_box`: a **single rigid body at the root** (a prop), origin = centre of
the bottom face (z = 0 = the bench), long side along X, printed front +Y, +Z up.

## What it is

| Quantity | Value | Source / confidence |
|---|---|---|
| Make / model | Kimberly-Clark Kimtech Kimwipes, K-C 34133, sold as Uline S-12814 (15 boxes / case) | Uline page + catalogue part: confirmed |
| Box | **12 1/4 x 4 3/4 x 3 9/16 in = 311 x 121 x 90.5 mm** (L x W x H) | Uline "Box" dimension: official |
| Sheets | 198 per box, 1-ply, 11 3/4 x 11 3/4 in | official |
| Mass | **0.363 kg** = wipers 317 g (198 x 0.0891 m2 x 18 g/m2) + carton 46 g (0.153 m2 x 300 g/m2) | computed; basis weights are **estimates** |
| Cross-check | Uline unit weight 15 lb per case of 15 = 454 g per box incl. a share of the shipping case (~60-90 g) | official-derived: consistent |

The wipe stack fills the carton, so the mass is uniform over the box (explicit mass/inertia); one box
collider (cardboard friction mu_s 0.45, materials.py). Visual: white carton, generated side print
(textures/side.jpg: KIMTECH / Kimwipes / 198 wipers, green band; not the exact Kimberly-Clark artwork), the
oval dispensing opening and one wipe popped up 50 mm (visual only).

## Affordances

| Frame | Type | Use |
|---|---|---|
| `aff_wipe` | grasp | pinch the popped-up wipe from above and pull +Z to dispense (tearing/dispensing not simulated) |
| `aff_box_height` | grasp | approach -Y into the long side, fingers top/bottom across the 90.5 mm height: only where the box overhangs a bench edge |

The box is 121 mm wide, wider than the OpenYAM stroke (110 mm): it cannot be picked flat from above. Stand it on
its long side (121 mm tall) and grasp across the 90.5 mm from above, grasp it at a bench edge, or push/slide it.

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`, `run_remote.sh kimwipes_box` (floor): **PASS** load / rest (v_end 0.000 mm/s,
drift 0.000 mm) / mass (PhysX 0.36342 kg); prop slide-out from 0.1 m/s: 0.8 mm (info). GPU-dynamics smoke
(`-- --gpu`, `validation/isaac61_gpu.*`): **PASS**.

## Rebuild

```
uv run python assets/equipment/kimwipes_box/build_kimwipes_box.py
```
