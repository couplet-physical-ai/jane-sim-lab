# ss_crucible_4in: furnace sample liner, 304 SS NPS 4 Sch 10S pipe, 8.5 in / 4 in tall

The "crucibles" for thermal cycling of media samples in the box furnace: short lengths of stainless pipe standing open on
the gauge-8 hearth plate (`hearth_plate`) in the CWF box furnace. Each one is filled with storage media
(Denstone 57, slag, basalt) and has 3 type-N thermocouples (top, middle, bottom) in alumina tubes.

`ss_crucible_4in.usda`, defaultPrim `/ss_crucible_4in`: a **single rigid body at the root** (a prop), origin =
centre of the bottom ring on its support, +Z up, symmetric (the TC tubes sit at 90 / 180 / 270 deg, so +X is
the free side). **variantSet `height`: `h8_5in` (default) | `h4in`**. Each variant references its own layer in
`variants/`. Both heights are equally plausible on the plate, so the default is arbitrary.

**Not in the scan, not placed** (no `placement.json`). The furnace door is closed in the scan. The only
stainless cylinder seen near the furnace is on bench_mobile_3 at about lab (-2.47, 0.55), next to a bolted
flange. It is about 65 mm tall (scanmeasure top 0.929 on the 0.865 bench) and 0.12-0.14 m across with blur.
That is too short for the 101.6 mm short liner, so it was left unidentified.

### Filled load: `ss_crucible_4in_filled.usda`

A composition of the h8_5in liner, a **rigid media clump** and a free top layer of **7 x 28 mm densetones**
(1 at the centre, 6 on a 29 mm ring). The ball tops sit 2 mm below the rim. The clump is Denstone 57 at bulk
density 1322 kg/m3 (NorPro 1250-1394, mid; contacts as `denstone57`). It is a convex 30-gon prism, 185.4 mm
tall, 1.5 mm clear of the wall, and is a **separate free body** (`variants/media_clump_h8_5in.usda`) standing on
the support inside the open tube. Lifting the liner leaves the media behind, as in reality. Media 2.31 kg
(clump 2.13 + balls 0.18), total 4.17 kg. A full tall liner holds 2.48-2.77 kg at the data-sheet bulk density.

## Setup (modelled)

- a gauge 8 stainless sheet, 13 x 20 in (`hearth_plate`)
- 4 in Schedule 10 stainless liners, 8.5 in and 4 in tall, **open cylinders standing on the sheet** (no welded
  bottom; the plate is their floor)
- 3 thermocouples (top, middle, bottom) per liner in alumina tubes
- an example furnace program: ambient -> 950 C at 15 C/min, 60 min dwell, cool to 500 C

## Geometry, mass, sources

| Quantity | Value | Source / confidence |
|---|---|---|
| Pipe | NPS 4 Sch 10S: OD 114.3 mm, wall 3.05 mm, bore 108.2 mm | ASME B36.19M: official. NPS 4 (the usual "4 inch pipe") is used; a true 4.000 in OD pipe would be NPS 3-1/2 (101.6 mm, same wall) |
| Heights | 215.9 mm (8.5 in), 101.6 mm (4 in) | nominal |
| Material | 304 stainless, 7900 kg/m3 | materials.py `stainless_304`; 304: inferred |
| TC tubes | 3 x alumina 1/4 x 1/8 in (6.35 / 3.18 mm), tips 15 mm above the bottom / mid-height / 15 mm below the rim, standing 30 mm above the rim (kept so plate + liner + tubes = 250 mm stays below the 278 mm CWF door opening), against the wall at 90 / 180 / 270 deg | tube size and layout: **estimate** |
| Mass | **h8_5in 1.856 kg**, **h4in 0.878 kg** (pipe 1.818 / 0.855 kg + TC tubes) | geometry x density: computed. B36.19 lists 5.61 lb/ft = 8.35 kg/m on a carbon-steel basis, i.e. 8.42 kg/m in 304: consistent |
| Media capacity | h8_5in 1.985 L -> **2.48-2.77 kg** Denstone 57 at 1250-1394 kg/m3 bulk; h4in 0.934 L -> 1.17-1.30 kg | NorPro bulk density: official (the wall effect of 28 mm balls in a 108 mm bore lowers the packing) |

Colliders: 24 convex wall segments (round to < 0.1 mm inside). The visual is a true tube. TC tubes are visual
and mass only, so media sit against the wall freely.

## Robot interface

| Affordance | What | Width / depth | Notes |
|---|---|---|---|
| `aff_rim_pinch` | **the only realistic gripper grasp**: top-down pinch of the 3.05 mm wall at +X, one finger inside, one outside, 20 mm down | 3.05 mm, 20 mm | A wrap of the 114.3 mm OD is **impossible** (OpenYAM 0-110 mm, Anvil 0-100 mm). The empty tall liner (1.86 kg) and even the short one (0.88 kg) exceed a 0.8 kg one-arm payload. A filled tall liner (~4.5 kg) is a two-hand job (tongs + furnace gloves in the lab). Once the media reach the rim, the inner finger has no room |
| `aff_media_site` | place site inside, on the hearth plate (open tube) | bore 108.2 mm | drop the first ball at the centre: 54 mm from the wall; 28 mm ball centre z 0.014 |

The liner is open, so lifting it off the plate leaves the media behind. In the lab the filled liners are
loaded and unloaded on the plate (`hearth_plate`), not carried full by the rim.

## Validation

`validation/isaac61.txt` (default h8_5in, Isaac Sim 6.1 headless, lab-sim, on the floor): **PASS** (load; rest
0.000 mm/s, 0 drift; mass 1.8564 kg; prop slide-out 0.8 mm). `validation/h4in/isaac61.txt` (`--variant height=h4in`): **PASS** (mass 0.878 kg). `validation/filled/isaac61.txt`
(`ss_crucible_4in_filled.usda`: liner + clump + 7 balls, 9 bodies): **PASS** (rest 0.000 mm/s, mass 4.169 kg).

`validation/isaac61_gpu.txt` (`--gpu`: GPU dynamics + GPU broadphase, as in lab-world's composed stage, 3 s free settle): **PASS**.

## Rebuild

```
uv run python assets/equipment/ss_crucible_4in/build_ss_crucible_4in.py
uv run python assets/equipment/_lib/check_static.py ss_crucible_4in
assets/equipment/_lib/run_remote.sh ss_crucible_4in            # and: -- --variant height=h4in
```
