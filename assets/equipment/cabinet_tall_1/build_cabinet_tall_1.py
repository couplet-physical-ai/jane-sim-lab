#!/usr/bin/env python3
"""Build cabinet_tall_1.usda: the tall 2-door steel storage cabinet on the lab's WEST wall.

Uline H-2216ABL Industrial Storage Cabinet 36 x 24 x 72 in, assembled, black (Tennsco-made), front +x.
SKUs (catalogue parts): cabinet_tall_1/2 = 2 x H-2216ABL,
cabinet_short_1 = H-1106BL. Geometry/mechanism
code is shared with cabinet_tall_2 and cabinet_short_1 in steel_cabinet.py (same directory).

  uv run python assets/equipment/cabinet_tall_1/build_cabinet_tall_1.py          # this id
  uv run python assets/equipment/cabinet_tall_1/build_cabinet_tall_1.py --all    # all three cabinets
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steel_cabinet as SC  # noqa: E402

SCAN = ("scan: tools/scanview.py renders + tools/scanmeasure.py boxes in the lab frame (final frame, yaw "
        "21.816), 2026-11-11")

# Uline black powder coat (all three SKUs are the 'BL' black variant, catalogue parts). Uline publishes no
# reflectance; base colour = estimate: linear albedo 0.030 (sRGB #303030), the diffuse reflectance of black
# paint/powder coat is ~2-5 % (gloss black ~4 % specular on top, carried by roughness 0.35, semi-gloss).
BLACK_LIN = (0.030, 0.030, 0.031)
BLACK_NOTE = ("Uline black powder coat (SKU suffix BL, catalogue part): PBR base colour linear 0.030 = sRGB "
              "#303030, estimate (black paint diffuse reflectance ~2-5 %), roughness 0.35 (semi-gloss)")

SPECS = {
    "cabinet_tall_1": dict(
        kind="tall", name="Tall steel storage cabinet, west wall",
        colour_srgb=(91, 86, 80),
        identified="confirmed", record_node=6807,
        colour_note="scan median of the door fronts #5b5650 (measured; the scan texture bakes the room lighting: "
                    "the semi-gloss black doors reflect the white walls and read dark grey-brown, see "
                    "cabs_west render); rendered as " + BLACK_NOTE,
        placement=dict(centre_xy=(-2.571, 3.090), yaw_deg=0.0, front="+x",
                       scan_evidence="door front plane x = -2.266 (scanmeasure +x front, 1.08 m2); side panels "
                                     "y = 2.63 / 3.55; top z = 1.825; back ~x -2.88 (wall x -3.019, ~0.13 m gap "
                                     "with conduit/pipe behind)"),
        sources=[SCAN + ": box -2.32,2.68,0.2,-2.25,3.5,1.75 (front, colour), -2.85,2.66,1.80,-2.33,3.5,1.86 "
                 "(top 1.825), top-band ortho"],
        notes="doors closed in the scan; handle (chrome L-lever, down) on the right (north, +y) door at "
              "z ~1.0 m, 40-50 mm from the split; no brand label readable (texture too blurry)"),
    "cabinet_tall_2": dict(
        kind="tall", name="Tall steel storage cabinet, north wall",
        colour_srgb=(48, 48, 48),
        identified="confirmed", record_node=6807,
        colour_note="scan median of the door fronts #3c2c2c (measured; red cast reflected from the red "
                    "Carbolite furnace nearby, luminance ~#303030; scan lighting baked in); rendered as " + BLACK_NOTE,
        placement=dict(centre_xy=(-1.875, 4.106), yaw_deg=-90.0, front="-y",
                       scan_evidence="door front plane y = 3.801 (scanmeasure -y front, 0.54 m2); side panels "
                                     "x = -2.335 / -1.415; top z = 1.829; back ~y 4.41 (wall 4.450)"),
        sources=[SCAN + ": box -2.30,3.76,0.2,-1.45,3.86,1.75 (front, colour), -2.3,3.85,1.8,-1.45,4.4,1.87 "
                 "(top 1.829); z-slices"],
        notes="glossy black doors reconstruct poorly (drips) below ~1.1 m; the handle is not visible in the "
              "scan: assumed identical to cabinet_tall_1 (same model)"),
    "cabinet_short_1": dict(
        kind="short", name="Counter-high steel storage cabinet, west wall",
        colour_srgb=(112, 109, 102),
        identified="confirmed", record_node=7766,
        colour_note="scan median of the door fronts #706d66 (measured; reads mid grey because the semi-gloss "
                    "black doors mirror the brightly lit white wall opposite and the texture bakes that "
                    "lighting; the scan render shows a dark cabinet next to cabinet_tall_1); rendered as " + BLACK_NOTE,
        placement=dict(centre_xy=(-2.756, 2.041), yaw_deg=0.0, front="+x",
                       scan_evidence="door front plane x = -2.527 (scanmeasure +x front, 0.53 m2); door edges "
                                     "y = 1.583 / 2.500; top z ~1.067 (bags on top up to 1.4 m); back ~x -2.99 "
                                     "(wall -3.019)"),
        sources=[SCAN + ": box -2.58,1.62,0.15,-2.5,2.46,1.0 (front, colour), west ortho (door split y 2.04, "
                 "handle hub z ~0.78)"],
        notes="Uline-branded bags (Uline wipers/rags) stored on top; handle on the right (+y) door"),
}


def build_one(asset_id):
    spec = SPECS[asset_id]
    spec["colour_lin"] = BLACK_LIN          # catalogue colour (black); the scan median stays in the README
    res = SC.build(asset_id, spec, out_dir=HERE.parent / asset_id)
    K = res["K"]
    pl = spec["placement"]
    (HERE.parent / asset_id / "placement.json").write_text(json.dumps(dict(
        pose=dict(x=pl["centre_xy"][0], y=pl["centre_xy"][1], z=0.0, yaw_deg=pl["yaw_deg"]),
        mass_kg=round(res["mass"], 2),
        note=f"free-standing on the floor (leveling glides), front {pl['front']}; {pl['scan_evidence']}; "
             f"origin = footprint centre = door front plane - D/2"), indent=1) + "\n")
    import readme_cabinet
    readme_cabinet.write(asset_id, spec, res)
    print(json.dumps(dict(id=asset_id, mass=round(res["mass"], 2),
                          catalogue=round(K["catalogue_mass_lb"] * SC.LB, 2),
                          per_link=res["per_link"], door_stops=res["door_stops"], handle_stops=res["handle_stops"],
                          l_blocked=res["l_blocked"]), default=float))
    return res


if __name__ == "__main__":
    ids = list(SPECS) if "--all" in sys.argv else ["cabinet_tall_1"]
    for i in ids:
        build_one(i)
