# lab_coat: Uline S-15377W-M women's lab coat, white, size M, hung on the wire shelf

A catalogue part in the lab; the scan shows it
hanging from the north end of the wire shelf's top deck. **Placed** (`placement.json`): it replaces lab-world's
visual-only placeholder **`lab_coat_on_wire_shelf`** (lab-world should drop that prop).

`lab_coat.usda`, defaultPrim `/lab_coat`: a **rigid draped-coat shell** hung by its collar loop on an S-hook (see
"Cloth" below for why rigid, and the cloth trial that does work).

## What it is

| Quantity | Value | Source / confidence |
|---|---|---|
| Make / model | Uline S-15377W-M Women's Lab Coat - White, Medium | catalogue part + Uline page: confirmed |
| Size | chest 35 1/2-37 1/2 in, shoulder 17 3/4 in, **back length 38 3/8 in (0.975 m)**, sleeve 31 1/2 in | Uline page: official |
| Fabric | 80/20 poly/cotton, button front, chest + 2 side pockets | official |
| Mass | **0.331 kg** coat (Uline unit weight 0.73 lb, includes its poly bag) + 0.010 kg S-hook = **0.341 kg** | official; hook computed (4 mm steel wire ~100 mm). The brief suggested 0.6 kg; the catalogue weight wins |
| Hung shape | 1.06 m from the hook to the hem (z 2.09 -> 1.028 lab), 0.39 m wide, 0.04 m (collar) to 0.17 m (hem) thick | measured-from-scan (`tools/scanmeasure.py box 2.30,1.20,1.00,2.70,1.70,2.20`: z 1.028-2.092, y 1.243-1.635, x 2.376-2.55 in front of the shelf) |

## Frame, links, how it hangs

Origin = the hook's seat on the top-deck front wire of `wire_shelf` (z = 0 = deck top, lab z 2.150), +X away
from the shelf (toward the room), +Y along the shelf front, +Z up.

- `hook`: zinc-plated steel S-hook (4 mm wire): shank in front of the deck truss, lower bar along X at z -35 mm
  (x 10-30 mm), upturned tip. In the lab it is **mounted to `wire_shelf/body`** (placement.json `mount`).
- Looks (cleanup east, 2026-11-12): the VISUAL `coat/visual/shell` is a scan-shaped drape (`DRAPE` sections from the
  scan's white faces per 5 cm: a teardrop 0.15-0.25 m wide down to z 1.8, full 0.39 m from z 1.4 to the hem, front
  fold ripples, smooth normals, outward winding), with lofted sleeves and fold-following patch pockets; the
  COLLIDER `coat/collision/shell` is still the convex loft below (physics, mass and CoM unchanged). Review A003: the
  loft used to be wound inside-out (negative volume); both meshes now wind outward.
- `coat`: one rigid body, convex lofted shell (superellipse sections from the scan) + a **collar hanging loop of
  4 capsules around the hook bar**: the coat hangs by contact (loop resting on the bar) and can be lifted off.
  Its CoM is 53 mm in front of the loop, so its back leans on the front edges of the decks at 1.76 / 1.36 m
  (as in the scan). Uniform mass over the shell volume (CoM 0.65 m below the hook). Angular damping 0.5, linear
  0.3 (fabric / air: a hung coat does not swing like a rigid pendulum; estimate).
- `standalone_only` (lab-world deactivates it): `world_anchor` + `hook_fix` (fixes the hook to the world for
  standalone validation) and two static strips = the wire_shelf deck front trusses the coat leans on.

Material `polycotton` (local registration): friction 0.55/0.45, restitution 0.05 (estimate, textile).

## Placement

`placement.json`: (2.551, 1.440, 2.150), yaw 180, mount `wire_shelf/body` link `hook`. x 2.551 = the front
edge of wire_shelf's top deck plate (centre 2.778 - (18 in - 4 mm)/2), y 1.44 = the scanned coat centre,
z 2.150 = top deck. The shell then spans lab x 2.381-2.551, y 1.245-1.635, z 1.028-2.09 = the scan.
Evidence: `evidence/coat_from_west_persp.png`, `coat_from_north_persp.png` (perspective renders, view json
alongside), `coat_ortho_looking_east_x2.20-2.75.png`, `coat_ortho_top_x2.20-3.05_y1.10-1.80.png`.

## Affordances

| Frame | Type | Use |
|---|---|---|
| `coat/aff_collar` | grasp | pinch the bunched collar below the loop (approach -X), lift >= 30 mm and pull +X to unhook; reverse to hang |
| `coat/aff_front` | grasp | fabric fold on the front (the rigid stand-in has no real fold; use the collar to lift) |

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`, `run_remote.sh lab_coat`: **PASS** load / rest (v_end 0.000 mm/s, drift
0.000 mm: hangs on the hook, leaning on the deck strips) / mass (PhysX 0.34112 kg). GPU-dynamics smoke
(`-- --gpu`, `validation/isaac61_gpu.*`): **PASS** (rigid shell). Placed at the placement.json pose (`-- --place=2.551,1.440,2.150,180 --only load,rest`,
`validation/placed/`): **PASS** (drift 0.003 mm: the standalone hook fix follows the placement).

## Cloth (real deformable) - tried, works headless; not the shipped default

`cloth_trial/cloth_trial.py` (time-boxed experiment, run on lab-sim with Isaac 6.1 `python.sh`): the coat as an
Isaac 6.1 **surface deformable** (`OmniPhysicsSurfaceDeformableSimAPI` via `omni.physx.scripts.deformableUtils`,
GPU dynamics + GPU broadphase): a 0.45 x 2.15 m sheet (737 vertices, 1320 triangles) folded over a static bar
at z 2.10, mass 0.331 kg (areal density from the catalogue weight, 0.5 mm thick, 676 kg/m3), Young's modulus
5 MPa, friction 0.6/0.5. Result (`cloth_trial/cloth_trial.json`, `cloth_trial_run.log`): **runs headless in
12 s wall (4 s simulated), no errors from PhysX, hangs on the bar and settles by t = 1.7 s** (max nodal speed
0.001 m/s, then 0; hem z 1.066, top 2.129), no penetration of the deck-front proxy. The only error line is the
tensors API: nodal positions are not exposed on the CPU tensor view (`CpuSimulationView::
getSimulationNodalPositions is not implemented yet`), so the trial reads the USD points instead.

Why it is not the default asset: the equipment harness (`_lib/validate_isaac.py`) validates rigid bodies only
(rest / mass through the rigid-body tensor view), a cloth needs GPU dynamics in the composed stage, and the
cloth has to be attached to the S-hook (collar) rather than folded over a long bar; that last step was not done
in the time box. Next step for a cloth coat: a `physics` variant that deactivates `/lab_coat/coat` and adds the
surface-deformable mesh with a `PhysxAutoDeformableAttachmentAPI` to `hook` (see the trial script).

## Rebuild

```
uv run python assets/equipment/lab_coat/build_lab_coat.py
```
