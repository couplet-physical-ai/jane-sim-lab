"""bench_mobile_2: Uline H-12026 Mobile Lab Cabinet Workbench 72 x 30" (north wall, east of bench_mobile_1).

Same product as bench_mobile_1: built by the shared module bench_mobile_1/cabinet_bench.py with this bench's
scanned top height and lab pose; the behaviour script is bench_mobile_1/behavior_bench_mobile_1.py (copied).

    uv run python assets/equipment/bench_mobile_2/build_bench_mobile_2.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "bench_mobile_1"
sys.path.insert(0, str(SHARED))
import cabinet_bench as cb  # noqa: E402

SOURCES = [
    "Catalogue part: 3 x Uline H-12026 (bench_mobile_1/2/3)",
    "Uline H-12026 product page (Wayback 2025): https://www.uline.com/Product/Detail/H-12026",
    "Uline IH-6993 instructions: https://img.uline.com/is/content/uline/IH-6993pdf",
    "Uline H-7003 casters (5 x 1-1/4\" PU, 1,200 lb/set, 12 lb/set)",
    "Uline H-12023 / H-6998-LAM pages (same cabinet)",
    "Scaniverse scan (lab frame): scan inventory: bench_mobile_2 (bbox x 1.05..3.0, "
    "y 3.65..4.42, top 0.85); scanview renders (casters visible at the west corners), see README",
]
ID = "bench_mobile_2"
TOP_Z = 0.850                 # scan: top layer z = 0.85 (inventory; scanmeasure 0.847-0.85)
POSE = {"x": 2.025, "y": 4.035, "z": 0.0, "yaw_deg": -90.0}

if __name__ == "__main__":
    a, extra, geo = cb.build(
        ID, mobile=True, top_z=TOP_Z, identified="confirmed", name="Uline mobile lab cabinet workbench 72 x 30 in (east, north wall)",
        model="H-12026 Mobile Lab Cabinet Workbench - 72 x 30\"", catalogue_kg=294 * 0.45359237,
        colour=(0.478, 0.475, 0.459), sources=SOURCES,
        notes="Parts staging / weighing bench (bucket, bench scale, castings placed separately by lab-world). "
              "Body colour = bench_mobile_1's scan median (same product; this bench's scan median #5d5d5b is "
              "darker from shading/clutter).",
        scan={"top_z": 0.85, "bbox_lab": [1.05, 3.65, 0.0, 3.0, 4.42, 0.85], "colour_hex_scan": "#5d5d5b"})
    path, total = cb.finish(a, extra, (cb.TOP_D, cb.TOP_W, TOP_Z),
                            {"pose": POSE, "note": "inventory pose (lab-world bench_mobile_2); top 72 x 30-1/8 in "
                             "centred on it: x 1.11..2.94, y 3.65..4.42 (wall 4.45). Free-standing on its 4 casters, "
                             "brakes authored engaged."},
                            behavior_src=SHARED / "behavior_bench_mobile_1.py")
    print(path, f"{total:.2f} kg")
