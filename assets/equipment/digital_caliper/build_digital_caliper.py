#!/usr/bin/env python3
"""Build digital_caliper.usda: Uline H-7352 digital caliper, 0-6 in (0-153 mm), stainless steel.

Lying flat on a bench, display up. Two links: `body` (beam + fixed jaws + end stop) and `slider`
(moving jaws + display housing + thumb roller) on a free PRISMATIC joint along +X. Travel ends are
physical: jaws closed = the measuring faces touch at x = 0 (q = 0); fully open = the slider housing
hits the stop block at the end of the beam (q = 0.153 m, Uline range "0 to 6 in (153 mm)").
The reading (exowatt:reading_mm) is computed by behavior_digital_caliper.py from the joint coordinate.

Frame: origin = centre-line of the beam at the jaw faces, on the bench (z = 0); +X along the beam toward
its far end (the direction the slider opens), +Y from the outside jaws toward the inside jaws / display,
+Z up (display face). Not a footprint-centred origin on purpose: x = 0 is the measuring zero.

  uv run python assets/equipment/digital_caliper/build_digital_caliper.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

ID = "digital_caliper"
RANGE = 0.153            # Uline H-7352: "Range: 0 to 6" (153 mm)"  (official)
# standard 150 mm digital caliper form (inferred: Uline publishes no drawing; Mitutoyo 500-196-30 class:
# overall 233 mm, beam 16 x 3.5 mm, outside jaw depth 40 mm, mass 168 g)
BEAM_W, BEAM_T = 0.016, 0.0035
Z0 = 0.0015              # beam bottom above the bench (the slider's back plate is below it)
ZB, ZT = Z0, Z0 + BEAM_T  # beam z range 1.5 .. 5.0 mm
ZM = (ZB + ZT) / 2       # jaw mid-plane 3.25 mm
GAP = 0.0003             # slider-to-beam running clearance (>= 0.3 mm, brief)
X_TAIL = -0.009          # fixed jaw back edge
X_END = 0.224            # beam far end (overall length 233 mm)
SL_X0, SL_X1 = 0.012, 0.063   # slider housing x extent at q = 0 (63 mm slider incl. jaw root)
STOP_X = SL_X1 + RANGE   # stop block face: housing hits it at q = RANGE
HOUSING_Y = (-0.004, 0.034)
HOUSING_TOP = 0.016      # housing / display top z
JAW_DEPTH = 0.040        # outside jaws reach y = -0.040
IN_JAW = 0.030           # inside jaws reach y = +0.030
HOUSING_KG = 0.040       # ABS housing + PCB + SR44 cell + slider frame: estimate (total -> ~0.17 kg)
# slide friction: Coulomb stick-slip on the slide's own drive, run by the behaviour (assets/equipment/_lib/coulomb.py).
# 1.0 N gib friction (estimate: the real slide has noticeable friction, it does not slide under its own weight lying
# flat or on a gentle tilt), 1 mm presliding (k_f 1000 N/m; 0.5 mm = 2000 N/m on the 52 g slider / 120 g beam was
# numerically violent at 240 Hz: the slide punched 15 mm through the end stop and a free caliper was flung).
# The slide springs back up to the presliding distance when a push is released. GPU guide-friction fix (2026-11-13): until then 5 N s/m drive
# damping, which GPU PhysX ignores on this maximal-coordinate joint (frictionless slide on GPU).
SLIDE_FRICTION_N = 1.0
SLIDE_PRESLIDING_M = 0.001
# pre-sliding (stick) damping: 0. With c > 0 the bodies never sleep (rest check fails) and pushes on the light slider got
# violent (presliding 2 mm, c 6: a free caliper dragged 1-1.8 m vs 36-62 mm with c 0); lab-world 2026-11-13
SLIDE_STICK_DAMPING = 0.0


def stainless(a):
    a.material("stainless_304", color=(0.70, 0.71, 0.72), rough=0.25, metal=1.0)


def main():
    a = Asset(ID, name="Digital caliper 0-6 in / 0-153 mm, stainless steel",
              make="Uline", model="H-7352 Digital Caliper", identified="confirmed",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Uline H-7352 product page (uline.com/Product/Detail/H-7352, fetched 2026-11-12): range 0-6 in "
                       "(153 mm), accuracy +/-0.02 mm, resolution 0.01 mm, stainless steel, SR44 cell, unit weight "
                       "0.96 lb incl. padded case + screwdriver",
                       "catalogue part H-7352",
                       "standard 150 mm digital caliper geometry (Mitutoyo 500-196-30 class: 233 mm overall, beam 16 x 3.5 mm, "
                       "40 mm outside jaws, 168 g): inferred, Uline publishes no drawing",
                       "stainless 304 7900 kg/m3, ABS 1050 kg/m3 (materials.py)"],
              notes="not seen in the 2026-11-11 scan: ships without placement.json")
    stainless(a)
    a.material("abs_plastic", as_name="housing", color=(0.12, 0.12, 0.13), rough=0.5)
    a.material("abs_plastic", as_name="lcd", color=(0.55, 0.60, 0.52), rough=0.2)
    a.material("abs_plastic", as_name="roller", color=(0.30, 0.30, 0.31), rough=0.6)

    body = a.link("body")
    S = "stainless_304"
    # beam
    body.box("beam", (X_END - X_TAIL, BEAM_W, BEAM_T), ((X_END + X_TAIL) / 2, BEAM_W / 2, ZM), S)
    # fixed outside jaw (below the beam edge, -y): root 9 mm wide, blade 7 mm, measuring face at x = 0
    body.box("jaw_out_root", (-X_TAIL, 0.016, BEAM_T), (X_TAIL / 2, -0.008, ZM), S)
    body.box("jaw_out_blade", (0.007, JAW_DEPTH - 0.016, BEAM_T), (-0.0035, -0.016 - (JAW_DEPTH - 0.016) / 2, ZM), S)
    # fixed inside jaw (+y beyond the beam), outer measuring face at x = -0.006
    body.box("jaw_in", (0.006, IN_JAW - BEAM_W, BEAM_T), (-0.003, BEAM_W + (IN_JAW - BEAM_W) / 2, ZM), S)
    # end stop block on the beam top (the slider housing strikes it) + end foot under the beam
    body.box("end_stop", (X_END - STOP_X, 0.012, 0.0045), ((STOP_X + X_END) / 2, BEAM_W / 2, ZT + 0.00225 - 0.0002), S)
    body.box("end_foot", (X_END - 0.2175, BEAM_W, ZB), ((0.2175 + X_END) / 2, BEAM_W / 2, ZB / 2), S)
    body.box("jaw_foot", (-X_TAIL, BEAM_W, ZB), (X_TAIL / 2, BEAM_W / 2, ZB / 2), S)

    sl = a.link("slider")
    # moving outside jaw (face at x = 0, toward -x) and inside jaw
    sl.box("jaw_out_root", (SL_X0, 0.016 - GAP, BEAM_T), (SL_X0 / 2, -(0.016 + GAP) / 2, ZM), S)
    sl.box("jaw_out_blade", (0.007, JAW_DEPTH - 0.016, BEAM_T), (0.0035, -0.016 - (JAW_DEPTH - 0.016) / 2, ZM), S)
    sl.box("jaw_in", (0.006, IN_JAW - BEAM_W - GAP, BEAM_T), (0.003, BEAM_W + GAP + (IN_JAW - BEAM_W - GAP) / 2, ZM), S)
    # housing wrapped around the beam with GAP clearance: back plate, two side walls, top (display)
    hx, hc = SL_X1 - SL_X0, (SL_X0 + SL_X1) / 2
    y0, y1 = HOUSING_Y
    plate_x1 = 0.060
    # back cover: 0.9 mm thick, 0.3 mm proud of the bench (the caliper rests on the beam's two feet, the slider
    # rides on the beam only)
    sl.box("back_plate", (plate_x1 - SL_X0, y1 - y0, ZB - 2 * GAP), ((SL_X0 + plate_x1) / 2, (y0 + y1) / 2, ZB / 2),
           S, mass=False)   # thin back cover: in the housing mass estimate
    wall_h = (ZT + GAP) - (ZB - GAP)
    sl.box("wall_lo", (hx, -GAP - y0, wall_h), (hc, (y0 - GAP) / 2, (ZB - GAP + ZT + GAP) / 2), "housing", mass=False)
    sl.box("wall_hi", (hx, y1 - BEAM_W - GAP, wall_h), (hc, (BEAM_W + GAP + y1) / 2, (ZB - GAP + ZT + GAP) / 2),
           "housing", mass=False)
    sl.box("top", (hx, y1 - y0, HOUSING_TOP - ZT - GAP), (hc, (y0 + y1) / 2, (ZT + GAP + HOUSING_TOP) / 2), "housing",
           mass=False)
    sl.mass_part("housing_pcb_cell", HOUSING_KG, (hc, (y0 + y1) / 2, (ZB + HOUSING_TOP) / 2),
                 size=(hx, y1 - y0, HOUSING_TOP - ZB + GAP))
    # LCD window + buttons (visual), thumb roller (below the beam edge, -y side, knurled wheel axis Z)
    sl.box("lcd", (0.030, 0.012, 0.0004), (0.040, 0.022, HOUSING_TOP + 0.0002), "lcd", collision=False, mass=False)
    for i, bx in enumerate((0.020, 0.028)):
        sl.cylinder(f"button_{i}", 0.003, 0.0012, (bx, 0.008, HOUSING_TOP + 0.0006), "housing", collision=False,
                    mass=False)
    sl.cylinder("thumb_roller", 0.005, 0.004, (0.050, y0 - 0.004, ZM + 0.001), "roller", collision=False, mass=False)
    # depth rod (visual): flush with the beam end at q = 0, protrudes by q
    sl.box("depth_rod", (X_END - 0.060, 0.0015, 0.0012), ((X_END + 0.060) / 2, BEAM_W / 2, ZB + 0.0006),
           S, collision=False, mass=False)

    j = a.prismatic("slide", body, sl, anchor=(0.0, BEAM_W / 2, ZM), axis="X", stop=(0.0, RANGE),
                    damping=0.0,
                    notes="free prismatic. Stops are collision geometry: q = 0 measuring faces (outside and inside "
                          "jaws) touch at x = 0; q = 0.153 the slider housing strikes the end stop block. Gib / "
                          f"thumb-roller friction = Coulomb stick-slip {SLIDE_FRICTION_N} N on this drive, run by the "
                          "behaviour (exowatt:slide_friction_n, estimate: the real slide has noticeable friction). Was "
                          "5 N s/m damping, which GPU PhysX ignores. Lying flat the caliper rests on two beam feet (jaw "
                          "end, beam end), the slider back cover 0.3 mm above the bench",
                    source="Uline H-7352 range 0-153 mm (official); friction estimate")
    # the (zero) drive the behaviour's CoulombJoint writes every physics step: authored, so no schema change in sim
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(0.0)
    d.CreateDampingAttr(0.0)
    d.CreateTargetPositionAttr(0.0)
    d.CreateTargetVelocityAttr(0.0)
    _cd = dict(j.GetPrim().GetCustomDataByKey("exowatt") or {})
    _cd["coulomb_friction"] = SLIDE_FRICTION_N          # the push the validation harness must beat (N)
    j.GetPrim().SetCustomDataByKey("exowatt", _cd)
    # 153 mm stroke: harness default tolerances (2 mm) apply, no exowatt.tol

    a.affordance(sl, "slider", pos=(hc, (y0 + y1) / 2, (ZB + HOUSING_TOP) / 2), approach=(0, 0, -1), close=(0, 1, 0),
                 type="pull_handle", joint="slide", action_dir=(1, 0, 0), grip_width_m=y1 - y0,
                 grip_depth_m=HOUSING_TOP - 0.001,
                 notes="pinch the slider housing (38 mm across Y, 16 mm tall) from above and slide along +X to open, "
                       "-X to close on a part held between the outside jaws")
    a.affordance(sl, "thumb_roller", pos=(0.050, y0 - 0.004, ZM + 0.001), approach=(0, 1, 0), close=(0, 0, 1),
                 type="lever", joint="slide", action_dir=(1, 0, 0), grip_width_m=0.004, grip_depth_m=0.005,
                 notes="knurled thumb roller (10 mm wheel) under the beam edge: push it along +X/-X with a fingertip "
                       "for fine positioning")
    a.affordance(body, "beam", pos=(0.150, BEAM_W / 2, ZM), approach=(0, 0, -1), close=(0, 1, 0), type="grasp",
                 grip_width_m=BEAM_W, grip_depth_m=ZT,
                 notes="pinch the 16 mm stainless beam across its width (fingertips reach 1.5 mm above the bench "
                       "beside it) to pick the caliper up; lift to measure a held part")
    a.affordance(body, "measure", pos=(0.0, -0.024, ZM), approach=(0, 0, -1), close=(1, 0, 0), type="place_site",
                 notes="between the outside jaws, 24 mm from the beam edge, in the jaw mid-plane: put the part here "
                       "against the fixed jaw face (x = 0) and close the slider on it; read exowatt:reading_mm")
    from pxr import Sdf as _S
    T = _S.ValueTypeNames
    a.state_attr("power", T.Bool, True, "LCD on (auto shut-off not modelled)")
    a.state_attr("reading_mm", T.Double, 0.0, "display reading, mm, 0.01 mm resolution = slide coordinate x 1000 - zero")
    a.state_attr("zero_mm", T.Double, 0.0, "origin offset set by the ZERO key / cmd_zero (mm of slide)")
    a.state_attr("cmd_zero", T.Bool, False, "write true to zero the display at the current opening (= ZERO key)")
    a.state_attr("slide_friction_n", T.Float, SLIDE_FRICTION_N, "slide (gib / thumb roller) Coulomb friction (N, "
                 "estimate); behaviour law on the slide's drive (assets/equipment/_lib/coulomb.py)")
    a.state_attr("slide_presliding_m", T.Float, SLIDE_PRESLIDING_M, "slide friction stick zone (m)")
    a.state_attr("slide_stick_damping_nsm", T.Float, SLIDE_STICK_DAMPING, "slide pre-sliding damping (N s/m, only while "
                 "sticking; 0 = off, see build notes)")
    res = a.save(dims_m=(X_END - X_TAIL, IN_JAW + JAW_DEPTH, HOUSING_TOP),
                 extra=dict(geometry=dict(range_m=RANGE, jaw_face_x=0.0, jaw_midplane_z=ZM, measure_y=-0.024,
                                          resolution_mm=0.01, accuracy_mm=0.02)))
    st = Usd.Stage.Open(str(a.path))
    for pr in st.Traverse():      # sub-mm parts and 0.3 mm running clearances: tight contact offsets
        if "/collision/" in str(pr.GetPath()) and pr.HasAPI(UsdPhysics.CollisionAPI):
            pr.AddAppliedSchema("PhysxCollisionAPI")
            pr.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0005)
            pr.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    st.GetRootLayer().Save()
    print(f"[{ID}] mass {res['mass']*1000:.1f} g per link {res['per_link']}")


if __name__ == "__main__":
    main()
