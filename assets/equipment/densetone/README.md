# densetone: Denstone(R) 57 ceramic ball

What the operator calls the "densetone" is **Denstone(R) 57**, Saint-Gobain NorPro's inert ceramic support
media: a fired aluminosilicate ball used as packed-bed thermal storage media. The OpenYAM arms carry one ball from station to station
(table, cartons, furnace tray, dish, instruments).

**The balls in the room are whole 1 in Denstone 57 balls, 28 mm, 26.0 g** (catalogue part,
confidence strong). The scan measures them at 27-29 mm, inside the NorPro 1 in
tolerance of 23.6-29.2 mm. The lab stock is 12 CF of 1 in Denstone 57 and 12 CF
of 1 in Denstone 2000, in 1 CF cartons. The 3/4 in stock is the `d19` variant.

`densetone.usda`, defaultPrim `/densetone`: a **single rigid body at the root** (a prop). Visual: a smooth
sphere at `/densetone/visual`. Collider: a faceted convex hull at `/densetone/collision` (see Rolling). Grasp
frame: `/densetone/aff_grasp`.

## One parameter: size (plus shape)

| variantSet `size` | Nominal | Diameter (m) | Source of the diameter | Sphere mass | Hemisphere mass | NorPro min crush |
|---|---|---|---|---|---|---|
| d10 | 3/8 in | 0.009525 | nominal | 1.02 g | 0.51 g | 890 N |
| d13 | 1/2 in | 0.0127 | nominal | 2.43 g | 1.21 g | 1646 N |
| d16 | 5/8 in | 0.015875 | nominal | 4.74 g | 2.37 g | 2224 N |
| d19 | 3/4 in | 0.01902 | measured, third-party lab: 19.02 +/- 0.41 mm (lab stock) | 8.16 g | 4.08 g | 4226 N |
| **d25 (default)** | 1 in | **0.0280** | measured in the scan, 27-29 mm (the balls in the room) | **26.02 g** | 13.01 g | 6229 N |
| d32 | 1-1/4 in | 0.03175 | nominal | 37.94 g | 18.97 g | 8896 N |

Masses use the measured geometric density, 2264 kg/m3. Only d19 and d25 are on site; d10/d13/d16 and d32 are catalogue sizes
that are not on site.

```python
prim.GetVariantSets().SetSelection("size", "d19")        # switch size: mass, inertia, colliders follow
prim.GetVariantSets().SetSelection("shape", "hemisphere")  # TPS half-sphere sample
```

- `shape = sphere` (default): origin at the ball centre; at rest on a flat support the centre sits
  `exowatt:rest_height_m` above it (13.73 mm for d25: the down facet of the collider).
- `shape = hemisphere`: the Thermtest TPS sample format. Three balls were sawn in half for Thermtest's MP-1
  report on Denstone 57. Those halves were mailed out, so none are in the room by
  default. Origin at the centre of the flat face, flat face down on z = 0, dome +Z, COM at 3r/8.
- `exowatt:diameter_m`, `exowatt:nominal_size`, `exowatt:crush_strength_min_n`, `exowatt:rest_height_m` follow
  the variant.

## Physics

All contact values were MEASURED on the lab's own balls by a third-party materials lab ("Denstone 57
characterization" report, not published), on 19 mm balls. They are material
properties, so they apply to every size.

| Property | Measured (third-party lab) | Authored | Notes |
|---|---|---|---|
| Density | geometric 2264 +/- 322 kg/m3 (helium 2378) | 2264 kg/m3 | geometric = a whole ball's mass / its caliper volume |
| Static friction, ball-ball | 0.361 +/- 0.057 | 0.36 (material `denstone57`, combine average) | exact for ball-ball (bag, carton piles) |
| Static friction, ball-steel | 0.407 +/- 0.010 | comes out 0.48 vs bare steel, 0.43 vs powder-coat / alumina / glass | PhysX has one value per material, so both pairs cannot be exact |
| Dynamic friction | not measured | 0.33 | estimate, 0.92 x static |
| Restitution, ball-ball | 0.839 +/- 0.132 | 0.84, combine min | |
| Restitution, ball on steel | 0.569 +/- 0.055 | 0.55-0.60 (the steel's value wins with min) | |
| Rolling onset on steel, tan(theta) | 0.216 +/- 0.106 | reproduced by the collider shape (below): 0.196 +/- 0.123 in Isaac 6.1 | |
| Sphericity | 0.936 +/- 0.025 | | |
| Crush, single ball (19 mm) | 11.63 +/- 2.35 kN | NorPro minimum per size in `exowatt:crush_strength_min_n` | |
| Composition | SiO2 64-75 %, Al2O3 19-26 % (NorPro) | | max service 1000 C, Mohs > 6.5 |

### Rolling: a faceted collider, not a sphere

The real balls are not round, so they resist rolling until the support tilts past tan 0.216 +/- 0.106, the
rolling onset the third-party lab measured. PhysX has no rolling friction, and velocity damping cannot hold a ball still on a
slope (an earlier angular-damping model let balls creep). So the collider is a **convex hull of 56 quasi-uniform
points (108 faces) inside the 28 mm visual sphere**: the ball rests on a facet and rolls only when tipped over a
facet edge.

- **The facet count was fitted in PhysX, not on paper.** Geometry predicts tan 0.21 for 42 points, but PhysX tips
  that hull at 0.34, so the count was raised until the Isaac 6.1 tilt test matched: 42 points gave 0.34-0.35,
  64 points 0.28 +/- 0.12, and **56 points 0.196 +/- 0.123 over 19 trials** (`validation/isaac61.txt`, machine
  scenario).
- Size of the hull: circumradius 14.34 mm, mean facet distance 13.34 mm, so the mean caliper width is 28 mm. The
  authored down facet puts the centre 13.73 mm above the support, and the visual sphere dips 0.27 mm into it.
  Grip width across facets is 26.7-28.7 mm.
- Cooked at 10x scale (points x10, scale op 0.1) so PhysX's hull-cooking tolerance cannot merge facets. Contact
  offset 1 mm, rest offset 0. At most 64 points, so the hull stays GPU-compatible.
- Consequences: a ball placed on a flat bench, table, dish floor or tray stays where it is (the harness roll-out
  from 0.1 m/s stops after 0.9 mm). On a slope steeper than about tan 0.2 it rolls. Angular damping 0.02 1/s.
- **Limitation:** at the d19 size PhysX tips the same 56-point hull later, at tan 0.315 +/- 0.106 (18 trials):
  about one standard deviation above the third-party lab's 19 mm measurement. The default d25 is the fitted size.

`behavior_densetone.py` has no runtime behaviour. It holds the validation scenario, a tilt test equivalent to
the third-party lab's: a horizontal force m g tan(theta) at the centre of mass, ramped at 0.06/s, 20 trials in golden-angle
directions, each starting on whatever facet the previous trial left it on. The scenario also checks that the
ball stays put on a flat support.

## Grasp (OpenYAM)

`aff_grasp`: type grasp, any approach, top-down frame authored. Grip width is about the diameter (28 mm default,
26.7-28.7 mm across facets); all sizes fit the 0-110 mm stroke. Crush strength is thousands of newtons, far above
any gripper force. Mass 26.0 g.

## Validation (Isaac Sim 6.1)

`validation/isaac61.txt`: load, rest, mass PASS; machine (tilt test) PASS, 0.196 +/- 0.123 against 0.216
+/- 0.106; stays put on flat. Also run: `--variant shape=hemisphere` load/rest PASS (total mass WARN: root
customData describes the default variant); `--variant size=d19` load/rest PASS, tilt test 0.315 (see Limitation).

## Files

- `build_densetone.py` -> `densetone.usda` (do not hand-edit)
- `behavior_densetone.py` (validation scenario only)
- `validation/isaac61.{json,txt}` (Isaac Sim 6.1 headless)
- Sources: catalogue parts and vendor data sheets

Custom-modelled (no off-the-shelf model exists).
