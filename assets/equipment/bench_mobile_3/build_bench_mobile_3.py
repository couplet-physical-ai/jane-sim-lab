"""bench_mobile_3: Uline H-12026 Mobile Lab Cabinet Workbench 72 x 30" (west wall, furnace stand).

SKU: the catalogue part the lab uses,
3 x H-12026 = bench_mobile_1/2/3. The earlier
guess (H-12023 on leg pads, because the scan shows no casters) is replaced: the scan cannot resolve the feet
(see README), the catalogue part decides. Same product as bench_mobile_1/2: built by the shared module
bench_mobile_1/cabinet_bench.py (mobile=True, 4 H-7003 locking casters, brakes authored ENGAGED); behaviour =
bench_mobile_1/behavior_bench_mobile_1.py (copied).

Top kept at the scanned z 0.865 (everything placed on it assumes 0.865): the telescoping legs at their lowest
2-in step (catalogue 34-3/8 in = 0.873 m incl. casters + top; scan 8 mm lower, within the scan's layer error),
modelled foot extension below the housing = cabinet_bench foot_exposed_m (18 mm).

    uv run python assets/equipment/bench_mobile_3/build_bench_mobile_3.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "bench_mobile_1"
sys.path.insert(0, str(SHARED))
import cabinet_bench as cb  # noqa: E402

SOURCES = [
    "Catalogue part: 3 x Uline H-12026 (bench_mobile_1/2/3)",
    "Uline H-12026 product page (Wayback 2025): https://www.uline.com/Product/Detail/H-12026 "
    " (adjustable height incl. top 34-3/8..44-3/8 in, 2 in steps; 294 lb)",
    "Uline IH-6993 instructions: https://img.uline.com/is/content/uline/IH-6993pdf",
    "Uline H-7003 casters (5 x 1-1/4\" PU, 1,200 lb/set, 12 lb/set)",
    "Uline H-12023 / H-6998-LAM pages (same cabinet; door opening 61.4\")",
    "Scaniverse scan (lab frame): scan inventory: bench_mobile_3 (bbox x -3.0..-2.17, "
    "y -0.34..1.48, top 0.865); scanview low corner renders + west ortho of the feet (2026-11-12), see README",
]
ID = "bench_mobile_3"
TOP_Z = 0.865                 # scan: top layer z = 0.865 (inventory); kept (furnace, tray, dish, robot cell use it)
POSE = {"x": -2.585, "y": 0.57, "z": 0.0, "yaw_deg": 0.0}

if __name__ == "__main__":
    a, extra, geo = cb.build(
        ID, mobile=True, top_z=TOP_Z, identified="confirmed",
        name="Uline mobile lab cabinet workbench 72 x 30 in (west wall, furnace stand)",
        model="H-12026 Mobile Lab Cabinet Workbench - 72 x 30\"", catalogue_kg=294 * 0.45359237,
        colour=(0.459, 0.447, 0.420), sources=SOURCES,
        notes="Stand of the Carbolite furnace (furnace_carbolite, placed separately by lab-world). SKU H-12026 "
              "(catalogue part, 3 x H-12026). Brakes authored engaged.",
        scan={"top_z": 0.865, "bbox_lab": [-3.0, -0.34, 0.0, -2.17, 1.48, 0.87], "colour_hex": "#75726b",
              "door_bottom_shadow_z": [0.225, 0.25]})
    path, total = cb.finish(a, extra, (cb.TOP_D, cb.TOP_W, TOP_Z),
                            {"pose": POSE, "note": "inventory pose (lab-world bench_mobile_3); Uline H-12026 "
                             "(catalogue part); top 72 x 30-1/8 in at z 0.865 (scan) centred on "
                             "it: x -2.97..-2.20 (west wall -3.019), y -0.34..1.48. Free-standing on its 4 casters, "
                             "brakes authored engaged (furnace stand)."},
                            behavior_src=SHARED / "behavior_bench_mobile_1.py")
    print(path, f"{total:.2f} kg")
