"""worktable_east: grey painted steel worktable near the east wall (deep fryer, tubs, canister on it).

Custom model from the scan (no brand/model identifiable): one rigid body (top sheet, apron, 4 square-tube
legs with foot plates). Static, free-standing, no joints.

    uv run python assets/equipment/worktable_east/build_worktable_east.py

Scan measurements (lab frame; tools/scanmeasure.py, 2026-11-12):
  * table box x 1.79..2.58, y 1.50..2.84 (inventory bbox; scanmeasure p2-p98 x 1.799..2.579), top layer z 0.939
    (inventory 0.945, takes the sheet edge); apron band z 0.80..0.94 (inventory slices)
  * legs at z 0.35..0.45: SW (1.886, 1.600), SE (2.444, 1.596), NW (1.93, 2.757); tube section 0.06..0.07 m in
    the mesh (LiDAR blur +-2 cm) -> 2 x 2 in tube (estimate)
  * foot plates at z 0.02..0.08: SW x 1.83..2.02, y 1.49..1.70; NW x 1.84..2.01, y 2.69..2.83
Item frame: pose (2.185, 2.17) yaw -180 -> item +X = lab -X (front toward the room), item y = -(lab y - 2.17).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
from eqkit import Asset  # noqa: E402

IN = 0.0254
RHO = 7850.0
GA14, GA12 = 0.001897, 0.002657             # US standard sheet gauge (m)
ID = "worktable_east"
TOP_D, TOP_W = 0.79, 1.34                   # scan (item x = depth, y = width)
TOP_Z = 0.942                               # scan top layer 0.939..0.945
TOP_T = 0.040                               # top + its formed edge: 1-1/2 in down-turned edge (estimate)
APRON_H = 0.100                             # apron rails below the top edge (scan band 0.80..0.94 incl. top)
LEG = 2.0 * IN                              # 2 in square tube (scan 0.06-0.07 incl. blur; estimate)
LEG_X, LEG_Y = 0.275, 0.580                 # leg centres (scan, mean of 3 legs, +-1.5 cm)
FOOT = (0.10, 0.10, 0.006)                  # foot plate (scan ~0.10-0.19 blurred; estimate 4 x 4 in, 1/4 in)
POSE = {"x": 2.185, "y": 2.21, "z": 0.0, "yaw_deg": -180.0}   # y 2.17 -> 2.21 (scan footprint centre 2.207; clears wire_shelf post_2 by 11 mm)
SOURCES = [
    "Scaniverse scan (lab frame): tools/scanmeasure.py boxes (see build docstring) and scanview renders; "
    "scan inventory: worktable_east (bbox x 1.79..2.58, y 1.50..2.84, top 0.945)",
    "US standard sheet gauge 14 ga = 0.0747 in, 12 ga = 0.1046 in (e.g. engineeringtoolbox sheet-metal gauges)",
    "steel density 7850 kg/m3 (_lib/materials.py steel_powdercoat)",
]

if __name__ == "__main__":
    a = Asset(ID, name="Grey steel worktable (east wall)", make="unknown", model="generic welded steel worktable",
              identified="generic", sources=SOURCES, custom_or_off_the_shelf="custom",
              notes="No brand/model visible in the scan; dims from the scan. Holds the deep fryer, tubs, canister "
                    "and sheet stack (placed separately by lab-world).")
    a.material("steel_powdercoat", color=(0.431, 0.431, 0.424), rough=0.55, metal=0.2)   # scan #6e6e6c
    body = a.link("body")
    zt = TOP_Z
    # top: 14 ga sheet (estimate: light/medium-duty steel worktable tops are 14 ga, heavy-duty 12 ga) with a 1-1/2 in down-turned edge (collider = solid slab, mass = sheet)
    body.box("top", (TOP_D, TOP_W, TOP_T), (0, 0, zt - TOP_T / 2), "steel_powdercoat", mass=False)
    m_top = (TOP_D * TOP_W + 2 * (TOP_D + TOP_W) * TOP_T) * GA14 * RHO
    body.mass_part("top_sheet", m_top, (0, 0, zt - 0.004), size=(TOP_D, TOP_W, 0.008))
    # apron: 14 ga channel rails between the legs, below the top
    za = zt - TOP_T - APRON_H / 2
    for nm, size, c in (("apron_f", (0.02, 2 * LEG_Y - LEG, APRON_H), (LEG_X + LEG / 2 - 0.01, 0, za)),
                        ("apron_b", (0.02, 2 * LEG_Y - LEG, APRON_H), (-LEG_X - LEG / 2 + 0.01, 0, za)),
                        ("apron_l", (2 * LEG_X - LEG, 0.02, APRON_H), (0, -LEG_Y - LEG / 2 + 0.01, za)),
                        ("apron_r", (2 * LEG_X - LEG, 0.02, APRON_H), (0, LEG_Y + LEG / 2 - 0.01, za))):
        body.box(nm, size, c, "steel_powdercoat", mass=False)
        L = max(size[0], size[1])
        body.mass_part(nm, (2 * APRON_H + 2 * 0.03) * L * GA14 * RHO, c, size=size)
    # legs: 2 in square 14 ga tube from the foot plate to the top, foot plates on the floor
    hl = zt - TOP_T - FOOT[2]
    for sx in (1, -1):
        for sy in (1, -1):
            k = ("f" if sx > 0 else "r") + ("r" if sy > 0 else "l")
            c = (sx * LEG_X, sy * LEG_Y, FOOT[2] + hl / 2)
            body.box(f"leg_{k}", (LEG, LEG, hl), c, "steel_powdercoat", mass=True, hollow_wall=GA14)
            body.box(f"foot_{k}", FOOT, (sx * LEG_X, sy * LEG_Y, FOOT[2] / 2), "steel_powdercoat", mass=True)
    a.affordance(body, "top", pos=(0, 0, zt), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes=f"steel top, z = {zt:.3f} m, {TOP_D} x {TOP_W} m (minus items placed by lab-world)")
    a.affordance(body, "edge", pos=(TOP_D / 2, 0, zt - TOP_T / 2), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="grasp", grip_width_m=TOP_T, grip_depth_m=0.03,
                 notes="front edge of the top (1-1/2 in formed edge); static table, not meant to be moved")
    total = sum(lk.mass_props()[0] for lk in a.links.values())
    a.save(dims_m=(TOP_D, TOP_W, zt), extra=dict(top_z=zt, scan=json.dumps(
        {"bbox_lab": [1.79, 1.50, 0.0, 2.58, 2.84, 0.945], "top_z": 0.939, "legs_lab_z04": [[1.886, 1.600],
         [2.444, 1.596], [1.93, 2.757]], "colour_hex": "#6e6e6c"})))
    (a.dir / "placement.json").write_text(json.dumps(
        {"pose": POSE, "mass_kg": round(total, 3),
         "note": "inventory pose (lab-world worktable_east); top 0.79 x 1.34 m centred on it. Free-standing on its "
                 "4 foot plates. y 2.21 (+0.04 m from 2.17; the scan footprint centre is y 2.207): at 2.17 the SE corner overlapped wire_shelf's north end by "
                 "8.4 mm at t=0 (lab-world check_overlap 2026-11-12); the scan puts the table's south edge just "
                 "north of the shelf."}, indent=1) + "\n")
    print(a.path, f"{total:.2f} kg")
