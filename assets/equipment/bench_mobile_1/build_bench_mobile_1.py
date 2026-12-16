"""bench_mobile_1: Uline H-12026 Mobile Lab Cabinet Workbench 72 x 30" (north wall, west of the pair).

    uv run python assets/equipment/bench_mobile_1/build_bench_mobile_1.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_mobile_1"))
import cabinet_bench as cb  # noqa: E402

SOURCES = [
    "Catalogue part: 3 x Uline H-12026 (bench_mobile_1/2/3)",
    "Uline H-12026 product page (Wayback 2025): https://www.uline.com/Product/Detail/H-12026/Cabinet-Workbenches/",
    "Uline IH-6993 instructions (cabinet / lab cabinet workbench): https://img.uline.com/is/content/uline/IH-6993pdf",
    "Uline H-7003 casters (5 x 1-1/4\" PU, 1,200 lb/set, 12 lb/set)",
    "Uline H-12023 / H-6998-LAM pages (same cabinet; door opening 61.4\")",
    "Scaniverse scan (lab frame): tools/scanmeasure.py / scanview.py renders, see README",
]
ID = "bench_mobile_1"
TOP_Z = 0.858                 # scan: top layer z = 0.858 (inventory)
POSE = {"x": 0.129, "y": 4.025, "z": 0.0, "yaw_deg": -90.0}

if __name__ == "__main__":
    a, extra, geo = cb.build(
        ID, mobile=True, top_z=TOP_Z, identified="confirmed", name="Uline mobile lab cabinet workbench 72 x 30 in (west, north wall)",
        model="H-12026 Mobile Lab Cabinet Workbench - 72 x 30\"", catalogue_kg=294 * 0.45359237,
        colour=(0.478, 0.475, 0.459), sources=SOURCES,
        notes="Carries the Carbolite furnace and thermal instruments (placed separately by lab-world).",
        scan={"top_z": 0.858, "body_x_lab": [-0.782, 1.04], "front_y_lab": 3.62, "back_y_lab": 4.43,
              "colour_hex": "#7a7975"})
    path, total = cb.finish(a, extra, (cb.TOP_D, cb.TOP_W, TOP_Z),
                            {"pose": POSE, "note": "inventory pose; top 72 x 30-1/8 in centred on the scanned body "
                             "x -0.78..1.04, top front edge y 3.642 (scan -y face 3.648), back edge 4.41 (wall 4.45). "
                             "Free-standing on its 4 casters, brakes authored engaged."},
                            behavior_src=HERE / f"behavior_{ID}.py")
    print(path, f"{total:.2f} kg")
