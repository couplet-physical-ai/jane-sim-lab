# denstone_carton_closed: Saint-Gobain NorPro Denstone 57 carton (closed, taped)

The closed brown corrugated carton printed "NorPro DENSTONE" on the floor north of the centre table: the
bottom of the two-carton stack whose upper, open carton (`denstone_carton_open`) is the robots' densetone
pick station (lab-world anchor `robot_bay_cartons`).

| | |
|---|---|
| Make / model | **Saint-Gobain NorPro, Denstone(R) 57 Support Media, "1 CF Carton"** (carton: confirmed by the print; contents size: inferred) |
| Frame | origin = footprint centre on the floor, +X = lab +x (yaw 0) at lab (-0.115, 2.315, 0) (`placement.json`) |
| Outer dims | 0.50 (x) x 0.38 (y) x 0.345 (z) m |
| Mass | **38.47 kg** = board 1.09 kg + media 37.38 kg (1 CF x 1320 kg/m3) |
| Links | `body` (one rigid body, free on the floor, no joints) |
| Affordances | `body/aff_top` (place site: the open carton stands here), `body/aff_lift_xp` (side-face grasp; 38 kg: two-arm lift only) |
| Print | PIL-drawn NorPro carton art on all 4 faces (`carton_art.py` -> `textures/side_long.png`, `side_short.png`): NorPro, DENSTONE SUPPORT MEDIA, tick-box list with 57 Balls ticked, SIZE 1" (25 mm), PRODUCTION DATE, Saint-Gobain mark, MADE IN USA, white lot label on the long faces (content from the catalogue part; layout re-drawn) |
| Validation | Isaac Sim 6.1: **PASS** (load, rest, mass; travel SKIP: no joints; affordances INFO: place/grasp sites) - `validation/isaac61.*` |

## Identification and sources

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Carton art | see Print above | photos of the real cartons (not published); lab stock 12 CF 1 in D57 + 12 CF 1 in Denstone 2000, 1 CF cartons | official (photos), layout re-drawn |
| Brand / product | Saint-Gobain NorPro Denstone 57 | scan texture: "NorPro" + "DENSTONE" printed on the east (+x) face (lab-world crop `docs/equipment/crops/denstone_box_closed.jpg`) | official (print) |
| Outer size | 0.50 x 0.38 x 0.345 m | lab-world inventory box + `tools/scanmeasure.py box -0.40,2.10,0.30,0.20,2.52,0.80` (horizontal top at z 0.345-0.346) | measured-from-scan (+-1 cm) |
| Carton content | 1 CF of Denstone 57 | catalogue part: Saint-Gobain NorPro "Denstone 57 Support Media 3/4\" (19 mm) ... 1 CF Carton" and "1-1/4\" (32 mm) ... 1 CF Carton" | inferred (carton closed: not seen) |
| Bulk density | 1320 kg/m3 (NorPro range 1250-1394) | NorPro Denstone support-media brochure (see `densetone/README.md`) | official |
| Board | double-wall corrugated, 7 mm, 0.84 kg/m2, RSC blank (2L+2W+35 mm glue flap) x (H+W) | `_lib/materials.py` cardboard (120 kg/m3 x 7 mm); RSC geometry | handbook / estimate |

Mass check: 1 CF = 0.0283 m3 x 1250-1394 kg/m3 = 35.4-39.5 kg of balls + 1.09 kg board = 36.5-40.6 kg
(lab-world estimated 40 kg). The interior (0.486 x 0.366 x 0.317 m = 0.056 m3 = 2.0 CF) is twice the media
volume, so the 1 CF of balls fills the bottom 0.159 m; the media is a mass part there (centre of mass low,
z 0.094 m). A full 2 CF carton would be ~76 kg (not a one-person carton), which does not match how it is
handled in the lab (stacked by hand), so 1 CF is kept.

Stackability: the open carton on top weighs ~9-10 kg as scanned (2 ball layers; 57 kg if it were full,
`denstone_carton_open/README.md`): 0.1-0.56 kN on this
carton's top. A double-wall RSC of this perimeter (1.76 m) has a box-compression strength of several kN
(McKee: BCT = 5.87 x ECT x sqrt(caliper x perimeter) ~ 5.5-6 kN for ECT 48-51 lb/in, 7 mm), so the stack
is fine with a >5x margin even after humidity/time factors; the open carton's 0.45 x 0.36 base sits inside
this top (insets 25 mm in x, 10 mm in y), so its load goes through the taped top flaps into the walls. In
simulation the carton is one rigid body (no crush model).

## Modelling notes

- One box collider for the whole shell (the flaps are taped shut, the contents cannot be reached); visual
  faces + a tape strip on the top seam. Mass = explicit (`mass_part` board + media), not collider density.
- Ball size inside is unknown (the lab has 1 in, 3/4" and 1-1/4" stock, all in the
  same 1 CF cartons); the print's SIZE field shows 1" to match the room's loose balls. Re-measured in the
  scan: z-slices give 0.49-0.52 x 0.37-0.40 m (bulging walls) and the top at 0.345, consistent with a
  NorPro 1 CF carton; the 1 CF mass rule holds (not 2 CF).
- Custom model from the scan (no vendor CAD); materials from `_lib/materials.py` (cardboard).

Files: `build_denstone_carton_closed.py` -> `denstone_carton_closed.usda`, `placement.json`, `validation/`.
