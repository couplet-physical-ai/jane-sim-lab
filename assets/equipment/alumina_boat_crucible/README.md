# alumina_boat_crucible: MSE PRO alumina rectangular boat crucible 100 x 100 x 30 mm with cover

The furnace load of the lab's thermal-cycling runs: densetones go into this white alumina boat, the boat goes
onto the hearth of the Carbolite CWF 13/65 box furnace (`furnace_carbolite`). The lab has five of them.

`alumina_boat_crucible.usda`, defaultPrim `/alumina_boat_crucible`: **two free rigid bodies, no joint**:
`body` (the boat) and `cover` (a flat lid lying on the rim by gravity and friction). Origin = centre of the
boat's bottom face (z = 0 = the bench / hearth it stands on); the boat is square, +X and +Y are its sides.

variantSet `cover`: `on` (default, lid on the rim) | `off` (lid deactivated: the open boat, as in the scan).
`alumina_boat_crucible_with_balls.usda`: composition, boat (cover off) + 6 default 28 mm densetones on the
place sites.

## What it is

| | |
|---|---|
| Make / model | **MSE Supplies MSE PRO** high-purity alumina boat crucible, rectangular, **JA1200 (100 x 100 x 30 mm)** + cover **JA1533** |
| Identified | **confirmed** as the catalogue part: 5 x "alumina rectangular boat crucibles with covers, 100 x 100 x 30 mm ... for testing samples during thermal cycling" . The scan item is **likely** one of them (below) |
| Lab placement | `placement.json`: **found in the scan** (lab-robots may move it after their reach study), bench_mobile_3 (-2.285, -0.041, 0.865), yaw -5 deg. The scan shows it open (no cover visible) |
| Off the shelf | yes (catalogue item; wall thickness not published) |

### Scan evidence (it is lab-world's `white_ceramic_tray_small`)

Top ortho render of bench_mobile_3 south of the furnace (`tools/scanview.py`, 1600 px/m, clip
x -2.55..-2.0, y -0.3..0.4, z 0.80..1.10): a white-rimmed rectangle with a grey, slightly speckled interior,
corners about (-2.334, 0.012), (-2.219, 0.006), (-2.225, -0.094), (-2.363, -0.087): **~115 x 105 mm**
including ~1 cm of texture blur, i.e. the 100 x 100 mm boat. A perspective render shows a shallow white box
with a raised rim and a grey floor. The LiDAR height is only ~15-20 mm above the bench (0.866 -> 0.886):
small low objects are flattened by the ~1-2 cm mesh, so the 30 mm catalogue height is used. lab-world's
0.20 x 0.15 x 0.06 m box for this item included the thermocouple leads and cable around it
(`scanmeasure` of the wider box: 0.17 x 0.16 x 0.09 with cables). Conclusion: **the scanned white tray is
very likely one of the five MSE boats, open, with no cover on it**; the custom `furnace_tray` (a design, not
in the scan) sits at the same staging spot and should be replaced by this asset there.

## Geometry, mass, sources

| Quantity | Value | Source / confidence |
|---|---|---|
| Outer | 100 x 100 x 30 mm | MSE JA1200 catalogue: official |
| Cover | **plain flat plate**, 100 x 100 mm, same footprint as the boat, flush with its walls: **no knob, no ridge, no lip** | MSE JA1533 product photo (msesupplies.com; tagged "AI image" by MSE, i.e. representative): a flat rectangular slab laid on a boat of the same footprint; footprint per the catalogue part ("100 x 100 x 30 mm for both crucible and cover"). Thickness **3 mm estimate** (photo: plate ~1/13 of a 40 mm cover width) |
| Wall, floor | 4.0 mm, 4.0 mm | **estimate**: MSE does not publish it; the JA-series product photo shows a rim ~1/10 of a 40 mm boat width (~4 mm). Floor not visible: taken = wall |
| Corners | square in the model | photo shows small outer radii and filleted inner corners (not modelled; < 5 mm) |
| Inner | 92 x 92 x 26 mm, 220 mL | from the above (estimate-dependent) |
| Material | >99 % alumina, max 1600 C, ramp <= 5 C/min below 1200 C | MSE catalogue: official |
| Density | 3900 kg/m3 | materials.py `alumina_99` (99 % alumina handbook): official class value |
| Mass | **boat 311.8 g + cover 117.0 g = 428.8 g** | colliders' true volume x density: computed; +-1 mm wall = +-25 %. MSE lists 200 g per item = its default shipping weight, not a measurement |
| Friction | mu_s 0.50, mu_d 0.45, e 0.7 | materials.py `alumina_99` |

Colliders are exact convex boxes: floor slab, 4 walls, cover plate.

## Robot interface (lab-robots' Anvil gripper: 0-100 mm between the pads)

All positions in the boat frame (origin = bottom centre). Lab (scan pose): rotate by -5 deg and add
(-2.285, -0.041, 0.865). The boat is square; the **y walls (`yp`, `yn`) are the pinch walls**, the balls sit
in two rows along x so both y walls keep a free strip.

| Affordance | What | Width / depth | Notes |
|---|---|---|---|
| `body/aff_wall_pinch_yp`, `body/aff_wall_pinch_yn` | **the carry grasp**: top-down, straddle one 4 mm wall at mid-wall (x 0), one finger inside, one outside, fingertips 20 mm below the rim | 4 mm, 20 mm deep | inside free strip **17.75 mm** (wall to ball surface) x 92 mm along the wall with all 6 sites loaded (needs >= 14 mm: the finger's lowest 20 mm is 11.4 x 27.5 mm). Cover OFF. The boat hangs from one wall, CoM 46 mm off the grip: 0.26 N*m loaded |
| `body/aff_ball_{0,1}{0,1,2}` | **6 densetone place sites**: rows y = -14.25 / +14.25 mm, x = -30.7 / 0 / +30.7 mm, on the floor (z 4 mm) | ball centre z 18 mm | flat floor: the balls roll; rows touch (0.5 mm gap), 2.7 mm between balls along x. Check the pinch strip is clear before descending |
| `body/aff_body_across` | across-body grasp of the 100 mm outer walls | 100 mm | **not possible with the Anvil** (needs > 100 mm opening); listed for other grippers |
| `cover/aff_slide_cover` | push the cover's -x edge along +x | ~0.6 N | **the cover is NOT top-down pickable** (flat, flush, 3 mm). Slide it: it stays on the rim up to ~45 mm overhang |
| `cover/aff_cover_overhang` | after sliding +40 mm: side grasp, approach -x, fingers close along z on the 3 mm plate | 3 mm, 40 mm deep | the only grasp the real cover offers; frame shown for the slid pose |

**Capacity and the cover:** one layer holds up to 9 x 28 mm balls (3 x 3, 92 mm inner side), but 9 leave no
finger strip; the 6 authored sites keep 17.75 mm free inside both y walls. A 28 mm ball on the 4 mm floor
reaches **32 mm, 2 mm above the 30 mm rim**: the cover then lies on the balls, not on the rim (it does not
close; up to 3.2 mm proud for the largest 1 in ball, 29.2 mm). It closes over 19 mm balls and over 25.4 mm
ones (top 29.4 mm, 0.6 mm to spare). If the real floor is thinner (3 mm), 28 mm balls still stand 1 mm proud.

**Mass for the arm:** boat alone 0.312 kg; boat + cover 0.429 kg; boat + 6 balls (cover off, the pinch
case) **0.468 kg**; + cover 0.585 kg; 9 balls + cover 0.663 kg. All <= 0.8 kg (one arm).

### In the furnace (`furnace_carbolite`, see its README "Robot interface")

Hearth (alumina) at lab z **1.225**, chamber 390 W x 595 D x 280 H mm, door opening y 0.861..1.249. Put the
boat's origin on `furnace_carbolite/body/aff_hearth_front` (-2.305, 1.055, 1.225), yaw 0 (sides along lab
x / y; the y walls are then the pinch walls, the fingers stay inside the 388 mm opening). **Two boats fit
side by side** across the opening: centres y 1.055 -+ 0.060 (20 mm gap, 84 mm to each side wall); three
across (y 0.945 / 1.055 / 1.165, 10 mm gaps) and up to five deep fit. The boat with cover stands 33 mm,
far below the 278 mm opening.

## Validation

Isaac Sim 6.1 headless on lab-sim (`--support 0.865`, the bench_mobile_3 top):

- `validation/isaac61.txt`: boat + cover: **PASS** (load, rest: 0.000 mm/s / 0.000 mm drift after 3 s with
  the cover on the rim, mass 0.42875 kg = authored). No joints (travel SKIP); affordances are grasp / place
  sites (INFO).
- `validation/with_balls/isaac61.txt`: `alumina_boat_crucible_with_balls.usda` (cover off + 6 x 28 mm
  densetones on the place sites): **PASS** (rest 0.000 mm/s at the end, balls settle from 0.5 mm, mass
  0.4679 kg).

`validation/isaac61_gpu.txt` (`--gpu`: GPU dynamics + GPU broadphase, as in lab-world's composed stage, 3 s free settle): **PASS**.

## Rebuild

```
uv run python assets/equipment/alumina_boat_crucible/build_alumina_boat_crucible.py
uv run python assets/equipment/_lib/check_static.py alumina_boat_crucible
assets/equipment/_lib/run_remote.sh alumina_boat_crucible
```
