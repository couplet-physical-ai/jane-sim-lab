#!/usr/bin/env python3
"""Build ss_crucible_4in.usda: stainless schedule-10 pipe liner ("crucible") for thermal cycling of media samples in
the box furnace, with its 3 alumina thermocouple tubes.

Setup: 4 in Schedule 10 stainless liners, 8.5 in and 4 in tall, standing on a gauge 8 stainless sheet 13 x 20 in
(hearth_plate), 3 thermocouples (top, middle, bottom) each in an alumina tube. The liners are OPEN tubes, the
plate is their bottom.

Pipe: NPS 4 Sch 10S, OD 114.3 mm, wall 3.05 mm (ASME B36.19M), 304 stainless (a true 4.000 in OD would be
NPS 3-1/2, 101.6 mm, same wall; NPS 4, the usual "4 inch pipe", is used).

Single rigid body at the root (prop). Origin = centre of the bottom ring on the support (z = 0 = hearth plate).
variantSet height: h8_5in (default) | h4in. Each variant references its own generated layer in variants/.

  uv run python assets/equipment/ss_crucible_4in/build_ss_crucible_4in.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset, Link  # noqa: E402
from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

HERE = Path(__file__).resolve().parent
ID = "ss_crucible_4in"
OD, WALL = 0.1143, 0.00305          # ASME B36.19M NPS 4 Sch 10S: official
RO, RI = OD / 2, OD / 2 - WALL
HEIGHTS = {"h8_5in": 8.5 * 0.0254, "h4in": 4.0 * 0.0254}   # nominal
N_SEG = 24                          # collider wall segments (convex boxes)
TC_OD, TC_ID = 0.00635, 0.00318     # 1/4 in x 1/8 in alumina TC protection tube: estimate (common size)
TC_ABOVE = 0.030                    # tubes stand 30 mm above the rim: estimate, kept < the 278 mm door opening (plate + 216 + 30 = 250 mm)
BALL_D = 0.028
BULK = (1250.0, 1394.0)             # NorPro Denstone 57 bulk density, 3/4 in and up (data sheet): official
TC_ANG = {"top": math.radians(90), "middle": math.radians(180), "bottom": math.radians(270)}   # +x side kept free


def build(variant: str, h: float):
    a = Asset(ID, name=f"furnace sample liner: 304 SS NPS 4 Sch 10S pipe, {h/0.0254:.1f} in tall, 3 alumina TC tubes",
              make="custom (cut from 304 stainless pipe)", model=f"NPS 4 Sch 10S x {h/0.0254:.1f} in",
              identified="confirmed", custom_or_off_the_shelf="custom",
              sources=["setup: 4 in SS Sch 10 liners 8.5 in and 4 in tall on a gauge 8 SS sheet 13 x 20 in, "
                       "3 TCs (top/middle/bottom) in alumina tubes",
                       "ASME B36.19M: NPS 4 Sch 10S OD 114.3 mm, wall 3.05 mm, 5.61 lb/ft = 8.35 kg/m (carbon-steel basis 7.85 g/cc; 304 at 7.90 g/cc: 8.42 kg/m)",
                       "materials.py stainless_304 (7900 kg/m3), alumina_99 (3900 kg/m3)",
                       "alumina TC tube 1/4 x 1/8 in: estimate (common size); TC positions around the wall: estimate"],
              notes="open tube: the hearth plate is its bottom; not in the scan (inside the closed furnace / not seen)",
              out_dir=HERE / "variants")
    a.path = HERE / "variants" / f"{ID}_{variant}.usda"
    a.material("stainless_304", color=(0.60, 0.60, 0.59), rough=0.35)
    a.material("alumina_99", color=(0.94, 0.93, 0.89))
    root = a.root
    lk = Link(a, ID, np.zeros(3), root)
    for nm in ("visual", "collision"):
        a.stage.DefinePrim(f"/{ID}/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.05)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    a.links[ID] = lk
    # visual: true tube; colliders: N_SEG wall boxes (chord-width so the inside stays round to < 0.1 mm)
    lk.cylinder("pipe", RO, h, (0, 0, h / 2), "stainless_304", inner_radius=RI, collision=False)
    seg_w = 2 * RO * math.tan(math.pi / N_SEG)
    rm = (RO + RI) / 2
    for k in range(N_SEG):
        th = 2 * math.pi * k / N_SEG
        lk.box(f"wall{k:02d}", (WALL, seg_w, h), (rm * math.cos(th), rm * math.sin(th), h / 2), "stainless_304",
               rot_deg=(0, 0, math.degrees(th)), visual=False, mass=False)
    # 3 alumina TC tubes inside the wall, tips at bottom / middle / top thermocouple depths
    tips = {"bottom": 0.015, "middle": h / 2, "top": h - 0.015}
    r_tc = RI - TC_OD / 2 - 0.001
    for nm, ang in TC_ANG.items():
        z0 = tips[nm]
        ln = h + TC_ABOVE - z0
        lk.cylinder(f"tc_{nm}", TC_OD / 2, ln, (r_tc * math.cos(ang), r_tc * math.sin(ang), z0 + ln / 2), "alumina_99",
                    inner_radius=TC_ID / 2, collision=False)
    vol = math.pi * RI * RI * h
    a.affordance(lk, "rim_pinch", pos=(rm, 0, h - 0.010), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                 grip_width_m=WALL, grip_depth_m=0.020,
                 notes=f"the only realistic gripper grasp: top-down pinch of the 3.05 mm wall at +x (the TC tubes sit at "
                       "90/180/270 deg, +x is kept free), one finger inside, one outside, 20 mm down. A wrap of the "
                       f"114.3 mm OD is impossible (OpenYAM 0-110 mm, Anvil 0-100 mm). Liner alone {0:.2f} kg (see mass "
                       "in customData) exceeds a 0.8 kg one-arm payload for the tall liner; the media-filled liner "
                       "(+ up to 2.8 kg) is a two-hand / tongs + gloves job. Inner finger blocked once media reach the rim")
    a.affordance(lk, "media_site", pos=(0, 0, 0), approach=(0, 0, -1), close=(1, 0, 0), type="place_site",
                 notes=f"inside the liner on the hearth plate (open tube): {RI*2*1000:.1f} mm bore, "
                       f"{vol*1000:.2f} L; 28 mm densetones fill it at bulk {BULK[0]:.0f}-{BULK[1]:.0f} kg/m3 -> "
                       f"{vol*BULK[0]:.2f}-{vol*BULK[1]:.2f} kg First ball: drop "
                       "it at the centre (54 mm from the wall), ball centre z 0.014")
    r = a.save(dims_m=(OD, OD, h + TC_ABOVE), extra=dict(height_variant=variant, bore_m=2 * RI,
                                                          media_volume_l=round(vol * 1000, 3),
                                                          media_capacity_kg=[round(vol * BULK[0], 2), round(vol * BULK[1], 2)]))
    # fix the placeholder in the rim note now that the mass is known
    st = Usd.Stage.Open(str(a.path))
    p = st.GetPrimAtPath(f"/{ID}/aff_rim_pinch")
    d = dict(p.GetCustomDataByKey("affordance"))
    d["notes"] = d["notes"].replace("Liner alone 0.00 kg (see mass in customData)", f"Liner alone {r['mass']:.2f} kg")
    p.SetCustomDataByKey("affordance", d)
    st.GetRootLayer().Save()
    print(f"{variant}: h {h*1000:.1f} mm, mass {r['mass']:.3f} kg (pipe {8.42*h:.3f} kg by the B36.19 weight, 304), "
          f"bore {2*RI*1000:.1f} mm, {vol*1000:.3f} L -> media {vol*BULK[0]:.2f}-{vol*BULK[1]:.2f} kg")
    return r


def main():
    res = {v: build(v, h) for v, h in HEIGHTS.items()}
    st = Usd.Stage.CreateNew(str(HERE / f"{ID}.usda"))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{ID}").GetPrim()
    st.SetDefaultPrim(root)
    Usd.ModelAPI(root).SetKind("component")
    vs = root.GetVariantSets().AddVariantSet("height")
    for v in HEIGHTS:
        vs.AddVariant(v)
        vs.SetVariantSelection(v)
        with vs.GetVariantEditContext():
            root.GetReferences().AddReference(f"./variants/{ID}_{v}.usda")
    vs.SetVariantSelection("h8_5in")
    st.GetRootLayer().documentation = (f"furnace sample SS liner ({ID}); variantSet height {list(HEIGHTS)} references "
                                       "variants/*.usda. Generated by build_ss_crucible_4in.py; do not hand-edit.")
    st.GetRootLayer().Save()
    return res




# ------------------------------------------------------------------ filled composition (media load: ~2.4 kg D57)
BULK_MID = 0.5 * (BULK[0] + BULK[1])          # 1322 kg/m3 (NorPro 1250-1394, mid)
TOP_RING = 0.029                               # 6 balls on a 29 mm ring + 1 centre (28 mm balls, 1 mm gaps)


def build_filled(out_dir=HERE, name=f"{ID}_filled", rel="..", variant="h8_5in"):
    """Liner (height variant) + a rigid media clump (Denstone 57 at bulk density, a separate free body standing on
    the support inside the open tube) + a free top layer of 7 densetone refs, ball tops 2 mm below the rim."""
    import materials as M
    h = HEIGHTS[variant]
    z_ball = h - 0.002 - BALL_D / 2
    clump_h = z_ball - BALL_D / 2 - 0.0005
    r_cl = RI - 0.0015
    M.MATERIALS["denstone57_bulk"] = dict(M.MATERIALS["denstone57"], density=BULK_MID,
                                          notes="Denstone 57 packed bed as one rigid clump: NorPro bulk density "
                                                "1250-1394 kg/m3 (mid); contact values of denstone57 (third-party lab)")
    clump_id = f"media_clump_{variant}"
    c = Asset(clump_id, name=f"Denstone 57 media clump in the {variant} liner (rigid)", make="Saint-Gobain NorPro",
              model="Denstone 57, 1 in, packed", identified="confirmed", custom_or_off_the_shelf="off_the_shelf",
              sources=["NorPro Denstone 57 data sheet: bulk density 1250-1394 kg/m3"], out_dir=HERE / "variants")
    c.material("denstone57_bulk", color=(0.80, 0.77, 0.70))
    cl = Link(c, clump_id, np.zeros(3), c.root)
    for nm in ("visual", "collision"):
        c.stage.DefinePrim(f"/{clump_id}/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(c.root)
    c.root.AddAppliedSchema("PhysxRigidBodyAPI")
    c.links[clump_id] = cl
    cl.cylinder("media", r_cl, clump_h, (0, 0, clump_h / 2), "denstone57_bulk")
    rc = c.save()
    st = Usd.Stage.CreateNew(str(Path(out_dir) / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    liner = Usd.Stage.Open(str(HERE / "variants" / f"{ID}_{variant}.usda"))
    m_liner = float(liner.GetDefaultPrim().GetCustomDataByKey("exowatt")["mass_kg"])
    from pxr import Gf
    p = st.DefinePrim(f"/{name}/{ID}")
    p.GetReferences().AddReference(f"{rel}/{ID}/{ID}.usda")
    p.GetVariantSets().GetVariantSet("height").SetVariantSelection(variant)
    st.DefinePrim(f"/{name}/media_clump").GetReferences().AddReference(f"{rel}/{ID}/variants/{clump_id}.usda")
    xy = [(0.0, 0.0)] + [(TOP_RING * math.cos(k * math.pi / 3), TOP_RING * math.sin(k * math.pi / 3)) for k in range(6)]
    for i, (x, y) in enumerate(xy):
        b = st.DefinePrim(f"/{name}/densetone_{i}")
        b.GetReferences().AddReference(f"{rel}/densetone/densetone.usda")
        UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(x, y, z_ball + 0.0005))
    m_media = rc["mass"] + len(xy) * 0.026
    root.SetCustomDataByKey("exowatt", {"id": name, "name": f"{ID} ({variant}) filled with Denstone 57 (composition)",
                                        "mass_kg": m_liner + m_media, "media_mass_kg": m_media})
    st.GetRootLayer().documentation = (f"{ID} {variant} + rigid Denstone 57 clump ({rc['mass']:.2f} kg at {BULK_MID:.0f} "
                                       f"kg/m3) + 7 free 28 mm densetones on top. Generated by build_{ID}.py.")
    st.GetRootLayer().Save()
    print(f"filled {variant}: clump {rc['mass']:.3f} kg (h {clump_h*1000:.1f} mm), media {m_media:.3f} kg, "
          f"total {m_liner + m_media:.3f} kg")


if __name__ == "__main__":
    main()
    build_filled()

if __name__ == "__main__" and len(sys.argv) > 1:      # scratch validation copy (never committed)
    d = HERE.parent / sys.argv[1]
    d.mkdir(exist_ok=True)
    build_filled(d, sys.argv[1])
