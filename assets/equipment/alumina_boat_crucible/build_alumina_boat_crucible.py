#!/usr/bin/env python3
"""Build alumina_boat_crucible.usda: MSE PRO high-purity alumina rectangular boat crucible 100 x 100 x 30 mm
(SKU JA1200) with its cover (SKU JA1533), the furnace load of the lab's thermal-cycling runs.

Catalogue part: 5 x "MSE Pro high-purity alumina rectangular
boat crucibles with covers, 100 x 100 x 30 mm" ("100 x 100 x 30 mm for both crucible and cover"), used for
testing samples during thermal cycling, holding and keeping the samples separate.

Two FREE rigid bodies, no joint: /alumina_boat_crucible/body (the boat) and /alumina_boat_crucible/cover (flat
lid resting on the rim by gravity + friction). Origin = centre of the boat's bottom face (z = 0 = bench /
hearth), +X / +Y = the two (equal) sides, +Z up. Colliders are exact boxes (floor slab, 4 walls, lid plate)
with the true volume; mass = volume x 3900 kg/m3 (materials.py alumina_99).

variantSet "cover": on (default, lid on the rim) | off (lid deactivated: the open boat, as the scan shows it).

  uv run python assets/equipment/alumina_boat_crucible/build_alumina_boat_crucible.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

HERE = Path(__file__).resolve().parent
ID = "alumina_boat_crucible"
L = W = 0.100          # outer, MSE JA1200: 100 x 100 x 30 mm (catalogue)
H = 0.030
T_WALL = 0.004         # wall thickness: ESTIMATE, scaled from the MSE product photo (rim ~1/10 of a 40 mm boat width);
                       # MSE does not publish it
T_FLOOR = 0.004        # floor thickness: ESTIMATE (= wall; not visible in the photos)
T_COVER = 0.003        # cover plate thickness: ESTIMATE from the MSE cover photo (plate ~1/13 of its 40 mm width);
                       # cover = plain flat plate, same footprint as the boat (MSE JA1533 photo; same footprint as the boat)
BALL_D, BALL_KG = 0.028, 0.026     # densetone default 28.0 mm / 26.0 g (measured, densetone/README.md)
IN = L - 2 * T_WALL                # 94 mm inner side
DEPTH = H - T_FLOOR                # 27 mm inner depth
PITCH = IN / 3                     # ball pitch along x: 30.7 mm (3 per row)
GRID = (-PITCH, 0.0, PITCH)
ROWS_Y = (-0.01425, 0.01425)       # 2 rows: balls span |y| <= 28.25 mm -> 17.75 mm free inside each y wall
FINGER_FREE = IN / 2 - (ROWS_Y[1] + BALL_D / 2)   # free strip inside the +-y walls (lab-robots needs >= 14 mm)
Z_BALL = T_FLOOR + BALL_D / 2      # ball centre on the floor


def main():
    a = Asset(ID, name="MSE PRO alumina rectangular boat crucible 100 x 100 x 30 mm with cover (furnace load)",
              make="MSE Supplies (MSE PRO)", model="JA1200 boat crucible 100x100x30 mm + JA1533 cover",
              identified="confirmed", custom_or_off_the_shelf="off_the_shelf",
              sources=["MSE Supplies product JA1200 'MSE PRO High Purity Alumina (Al2O3) Boat Crucible Rectangular' "
                       "100x100x30 mm, purity >99 %, max 1600 C (msesupplies.com product JSON, fetched 2026-11-12)",
                       "MSE Supplies JA1533 'Cover for 100x100x30 mm' (same site)",
                       "catalogue part: 5 x crucible "
                       "with cover 100 x 100 x 30 mm for thermal cycling (catalogue part)",
                       "density 3900 kg/m3: materials.py alumina_99 (99 % alumina handbook value)",
                       "wall / floor / cover thickness 3 mm: ESTIMATE (not published by MSE)",
                       "scan: open white boat with grey interior on bench_mobile_3 at lab (-2.285, -0.041, 0.865), "
                       "~0.115 x 0.105 m footprint in the top ortho render (lab-world white_ceramic_tray_small)"],
              notes="two free bodies (boat + cover), no joint; cover rests on the rim")
    a.material("alumina_99", color=(0.94, 0.93, 0.89), rough=0.6)
    a.material("alumina_99", as_name="alumina_99_inner", color=(0.80, 0.80, 0.80), rough=0.7)
    body = a.link("body", angular_damping=0.05)
    m = "alumina_99"
    h2 = L / 2
    body.box("floor", (L, W, T_FLOOR), (0, 0, T_FLOOR / 2), m)
    zc = T_FLOOR + DEPTH / 2
    body.box("wall_xp", (T_WALL, W, DEPTH), (h2 - T_WALL / 2, 0, zc), m)
    body.box("wall_xn", (T_WALL, W, DEPTH), (-h2 + T_WALL / 2, 0, zc), m)
    body.box("wall_yp", (IN, T_WALL, DEPTH), (0, h2 - T_WALL / 2, zc), m)
    body.box("wall_yn", (IN, T_WALL, DEPTH), (0, -h2 + T_WALL / 2, zc), m)
    # slightly darker inner floor (scan: grey interior) - visual only
    body.box("floor_inner_skin", (IN, IN, 0.0002), (0, 0, T_FLOOR + 0.0001), "alumina_99_inner", collision=False,
             mass=False)

    cover = a.link("cover", pos=(0, 0, H), angular_damping=0.05)
    cover.box("plate", (L, W, T_COVER), (0, 0, H + T_COVER / 2), m)

    # ---------------------------------------------------------------- affordances (robot interface)
    for s, nm in ((1, "yp"), (-1, "yn")):
        a.affordance(body, f"wall_pinch_{nm}", pos=(0, s * (h2 - T_WALL / 2), H - 0.010), approach=(0, 0, -1),
                     close=(0, 1, 0), type="grasp", grip_width_m=T_WALL, grip_depth_m=0.020,
                     notes=f"TOP-DOWN carry grasp (cover OFF): straddle the {T_WALL*1000:.0f} mm {nm[1]}y wall at mid-wall, "
                           "one finger inside, one outside, fingertips 20 mm below the rim (floor 4 mm below them). "
                           f"Inside strip free of the ball sites: {FINGER_FREE*1000:.2f} mm (wall to ball surface, "
                           "balls on the 6 place sites) x 92 mm along the wall; the finger's lowest 20 mm is 11.4 x 27.5 mm. "
                           "Balls roll on the flat floor: check the strip before descending. The boat hangs from one "
                           "wall: CoM 46 mm off the grip axis, torque 0.26 N*m loaded (0.585 kg)")
    a.affordance(body, "body_across", pos=(0, 0, 0.015), approach=(0, 0, -1), close=(0, 1, 0), type="grasp",
                 grip_width_m=W, grip_depth_m=0.026,
                 notes="across-body grasp of the 100 mm outer walls: needs an opening > 100 mm (a 110 mm-stroke gripper "
                       "has 5 mm per side); NOT possible with the Anvil (0-100 mm between pads). The cover is flush with "
                       "the walls: pads above z 30 mm pinch it too")
    for i, x in enumerate(GRID):
        for j, y in enumerate(ROWS_Y):
            a.affordance(body, f"ball_{j}{i}", pos=(x, y, T_FLOOR), approach=(0, 0, -1), close=(1, 0, 0),
                         type="place_site",
                         notes=f"densetone site (2 rows x 3, x pitch {PITCH*1000:.1f} mm, rows y +-{ROWS_Y[1]*1000:.2f} mm): "
                               f"28 mm ball centre z {Z_BALL:.3f} (boat frame), top {T_FLOOR + BALL_D:.3f} = "
                               f"{(T_FLOOR + BALL_D - H)*1000:.0f} mm ABOVE the {H*1000:.0f} mm rim, so the cover rests on the "
                               f"balls, not on the rim. Keeps {FINGER_FREE*1000:.2f} mm free inside both y walls for "
                               "wall_pinch. Flat floor: balls roll and touch each other (gaps 0.5 mm across rows, "
                               f"{(PITCH-BALL_D)*1000:.1f} mm along)")
    a.affordance(cover, "slide_cover", pos=(-h2, 0, H + T_COVER / 2), approach=(1, 0, 0), close=(0, 1, 0),
                 type="lid_edge", action_dir=(1, 0, 0), grip_width_m=T_COVER, grip_depth_m=0.0,
                 notes="the cover is a PLAIN FLAT PLATE flush with the boat walls (no knob, no ridge, no lip: MSE JA1533 "
                       "photo): NOT top-down pickable. Remove it by pushing its -x edge along +x with a closed finger "
                       "(alumina-on-alumina mu 0.5: ~0.6 N for the 117 g cover; the 312 g boat stays). It stays on the "
                       "rim up to ~45 mm overhang (CoM over the rim)")
    a.affordance(cover, "cover_overhang", pos=(h2 + 0.020, 0, H + T_COVER / 2), approach=(-1, 0, 0),
                 close=(0, 0, 1), type="grasp", grip_width_m=T_COVER, grip_depth_m=0.040,
                 notes="after slide_cover (+40 mm overhang): SIDE grasp only, approach along -x, fingers close along z "
                       "on the 3 mm plate (one finger under the overhang). Frame shown for the slid pose (cover x + 0.040)")

    meta_extra = dict(
        inner_mm=[IN * 1000, IN * 1000, DEPTH * 1000],
        capacity_ml=round(IN * IN * DEPTH * 1e6, 1),
        ball_sites_28mm=6, ball_capacity_28mm_one_layer=9, wall_pinch_free_strip_mm=round(FINGER_FREE * 1000, 2),
        ball_centre_z_m=Z_BALL,
        cover_closes_over_28mm_ball=False,
        cover_closes_over_25p4mm_ball=True,
        lab_scan_state="open (no cover visible)",
    )
    r = a.save(dims_m=(L, W, H + T_COVER), extra=meta_extra)

    # variantSet cover: on | off (re-open the exported layer and author it)
    st = Usd.Stage.Open(str(a.path))
    root = st.GetDefaultPrim()
    vs = root.GetVariantSets().AddVariantSet("cover")
    for v in ("on", "off"):
        vs.AddVariant(v)
    vs.SetVariantSelection("off")
    with vs.GetVariantEditContext():
        st.OverridePrim(f"/{ID}/cover").SetActive(False)
    vs.SetVariantSelection("on")
    st.GetRootLayer().Save()
    pm = r["per_link"]
    print(f"mass boat {pm['body']*1000:.1f} g, cover {pm['cover']*1000:.1f} g, total {r['mass']*1000:.1f} g; "
          f"inner {IN*1000:.0f} x {IN*1000:.0f} x {DEPTH*1000:.0f} mm = {IN*IN*DEPTH*1e6:.0f} mL; 9 balls -> "
          f"{(r['mass'] + 9*BALL_KG)*1000:.0f} g, 6 balls -> {(r['mass'] + 6*BALL_KG)*1000:.0f} g; free strip {FINGER_FREE*1000:.2f} mm")


def build_with_balls(out_dir=HERE, name=f"{ID}_with_balls", rel="..", n=6):
    """Composition: the boat (cover OFF) + n default 28 mm densetones on the place sites (frame = boat frame)."""
    st = Usd.Stage.CreateNew(str(Path(out_dir) / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    st0 = Usd.Stage.Open(str(HERE / f"{ID}.usda"))
    import json
    pm = json.loads(st0.GetDefaultPrim().GetCustomDataByKey("exowatt")["link_mass_kg"])
    root.SetCustomDataByKey("exowatt", {"id": name, "name": f"{ID} (cover off) + {n} densetones (composition)",
                                        "mass_kg": float(pm["body"]) + n * BALL_KG})
    p = st.DefinePrim(f"/{name}/{ID}")
    p.GetReferences().AddReference(f"{rel}/{ID}/{ID}.usda")
    p.GetVariantSets().GetVariantSet("cover").SetVariantSelection("off")
    for i, (x, y) in enumerate([(x, y) for y in ROWS_Y for x in GRID][:n]):
        b = st.DefinePrim(f"/{name}/densetone_{i}")
        b.GetReferences().AddReference(f"{rel}/densetone/densetone.usda")
        UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(x, y, Z_BALL + 0.0005))
    st.GetRootLayer().documentation = (f"{ID} (cover off) with {n} 28 mm densetones on its place sites (boat frame). "
                                       f"Generated by build_{ID}.py.")
    st.GetRootLayer().Save()


if __name__ == "__main__":
    main()
    build_with_balls()
    if len(sys.argv) > 1:      # scratch validation copy: build_...py <scratch_id> (never committed)
        d = HERE.parent / sys.argv[1]
        d.mkdir(exist_ok=True)
        build_with_balls(d, sys.argv[1])
