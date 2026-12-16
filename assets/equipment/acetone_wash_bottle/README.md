# acetone_wash_bottle: Uline S-25280 safety wash bottle, acetone, 500 mL

A catalogue part in the lab.
**Not seen in the 2026-11-11 scan, not placed** (no `placement.json`): no wash bottle on any bench top, shelf
or table in the renders (bench_mobile_1/2/3, table_centre, worktable_east, test_rig, cabinet_short_1, wire_shelf).

`acetone_wash_bottle.usda`, defaultPrim `/acetone_wash_bottle`: a **single rigid body at the root** (a prop),
origin = centre of the bottom face (z = 0 = the bench), +X = the way the angled nozzle points, +Z up.

## What it is

| Quantity | Value | Source / confidence |
|---|---|---|
| Make / model | Uline S-25280 Safety Wash Bottle - Acetone, 500 mL (sold 6 per pack) | Uline page + catalogue part: confirmed |
| Materials | bottle and tubes LDPE, cap polypropylene (red), GHS "ACETONE" label | Uline page: official |
| Cap | 53 mm closure; cap OD 59 mm | 53 mm official; OD **estimate** (3 mm skirt) |
| Intake (dip) tube | 5 3/4 in = 146 mm | official |
| Body | 75 mm OD x 165 mm + 12 mm shoulder, 1 mm wall; overall height 245 mm incl. delivery tube | **estimate** (wide-mouth 500 mL wash bottle class, Nalgene/Bel-Art ~75 x 175 mm); Uline gives no dimensions |
| Empty mass | **69.6 g** (bottle + cap + tubes) | Uline unit weight 0.92 lb per pack of 6 / 6 (official-derived; may include a share of packaging) |
| Liquid | **50 % of 500 mL acetone = 250 mL = 196.1 g**, a 60 mm deep column | fill fraction is a stated assumption; acetone 784.5 kg/m3 at 20 C (CRC Handbook) |
| Total mass | **0.266 kg** | sum |

The fill is a rigid mass (cylinder at the bottom, no sloshing); change `FILL_FRACTION` in the build script for
another fill (`exowatt:fill_fraction` and `geometry.liquid_kg` record it). Mass/CoM/inertia are authored
explicitly (shell as a 1 mm LDPE tube, cap + tubes 16 g at the top, liquid column), CoM 39 mm above the bottom.

Colliders: body cylinder (r 37.5 mm, 169 mm) and cap cylinder as 30-sided convex prisms, delivery tube and nozzle capsules. Physics material:
`ldpe_bottle` (local registration of `ldpe_bag` with restitution 0.3: a half-full squeeze bottle is a dead mass;
LDPE 920 kg/m3 ASM, friction estimate). Visual: lathe mesh, translucent natural LDPE, red PP cap, label band
(textures/label_acetone.jpg, generated: ACETONE, DANGER, GHS flame + exclamation, CAS 67-64-1).

## Affordances

| Frame | Type | Use |
|---|---|---|
| `aff_body` | grasp | approach -X (from the nozzle side), fingers across Y on the 75 mm body at mid height; squeezing dispenses in reality (not modelled) |
| `aff_cap` | grasp | 59 mm red cap, for a quick lift (the delivery tube rises above it) |

## Validation (Isaac Sim 6.1, lab-sim)

`validation/isaac61.{json,txt}`, `run_remote.sh acetone_wash_bottle` (floor): **PASS** load / rest
(v_end 0.000 mm/s, drift 0.000 mm) / mass (PhysX 0.26568 kg); prop roll-out from 0.1 m/s: 1.0 mm with the
authored angular damping 0.05, 1.0 mm also with damping 0 (info; colliders are eqkit's 30-sided prisms since then). GPU-dynamics smoke (`-- --gpu`, `validation/isaac61_gpu.*`): **PASS** (3 s free settle).

## Open issues

- Body dimensions are a class estimate (no Uline drawing); +-5 mm.
- No sloshing and no dispensing physics.

## Rebuild

```
uv run python assets/equipment/acetone_wash_bottle/build_acetone_wash_bottle.py
```
