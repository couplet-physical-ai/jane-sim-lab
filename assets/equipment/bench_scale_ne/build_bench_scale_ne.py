#!/usr/bin/env python3
"""bench_scale_ne: Sartorius Entris II BCA1203I-1S precision balance (1220 g x 1 mg, glass draft shield) at the NE
end of the east bench (bench_mobile_2).

Catalogue (shop.sartorius.com BCA1203I-1S): W x D x H 219 x 317 x 345 mm, weighing chamber height 240 mm, pan
dia 120 mm, capacity 1200 g (1220 g Advanced), readability/repeatability 1 mg, linearity 2 mg, stabilization
<= 1.0 s, manual draft shield, internal isoCAL, graphic touch display. Scan: base with the round pan ~8 cm above
the bench, dark display panel at the front (lab -y) and a 0.30 m deep body; the glass draft shield is invisible
to the LiDAR (glass) so the scan shows only the base.

Frame: origin = footprint centre on the bench, +X = front (display) = lab -y (yaw -90).
Links: body (base + draft-shield frame), pan (weighing system), door_l / door_r (side glass doors sliding back),
door_top (top glass door sliding back), key_onoff / key_tare (keys).

  uv run python assets/equipment/bench_scale_ne/build_bench_scale_ne.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
sys.path.insert(0, str(HERE))
from eqkit import Asset  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402
from pxr import Sdf as _S  # noqa: E402,F401
import weighkit as WK  # noqa: E402
import materials as M  # noqa: E402


def alias(name, base, **kw):
    """Local visual alias of a library material (same physics + sources, other colour)."""
    d = dict(M.get(base))
    d.update(kw)
    d["notes"] = (d.get("notes", "") + f" [alias of {base}: colour from the scan / maker photos]").strip()
    M.MATERIALS[name] = d


alias("housing", "abs_plastic", color=(0.86, 0.86, 0.84), rough=0.45)     # scan #898987 (shadowed) / light grey
alias("panel_dark", "abs_plastic", color=(0.12, 0.13, 0.14), rough=0.4)
# Entris II front control strip: anthracite panel, touch keys a shade lighter with a satin finish (maker photos);
# replaces the library-default abs_plastic of the key caps / bezels (review A048)
alias("key_bezel", "abs_plastic", color=(0.16, 0.17, 0.18), rough=0.35)
alias("key_cap", "abs_plastic", color=(0.34, 0.35, 0.36), rough=0.3)
alias("screen", "glass", color=(0.05, 0.07, 0.09), rough=0.15)
alias("shield_glass", "glass", color=(0.85, 0.92, 0.94))
HW = 0.003                           # housing shell wall (ABS, estimate): housing boxes carry shell mass only
M_CELL = 2.2                         # weighing cell (monolithic EMFC system) + electronics + display (estimate)

ID = "bench_scale_ne"
D, W, H = 0.317, 0.219, 0.345        # catalogue x (depth), y (width), z
BASE_TOP = 0.070                     # base housing top under the chamber (estimate from product photos)
FLOOR_TOP = 0.085                    # chamber floor plate top
CH_TOP = FLOOR_TOP + 0.240           # catalogue chamber height 240 mm
X_FRONT_PANE = 0.080                 # front glass of the shield (chamber front)
X_REAR = -D / 2 + 0.022              # rear column front face
YD = 0.1045                          # side door glass inner face |y|
GT = 0.003                           # glass thickness
PAN_X = (X_FRONT_PANE + X_REAR) / 2
# draft-shield door rail friction: Coulomb stick-slip, run by the behaviour on each slide's own drive
# (assets/equipment/_lib/coulomb.py). Glass door on a plastic rail, ~0.3 x its weight (estimates): side doors
# 1.0 N, top door 0.75 N, 1 mm presliding. GPU guide-friction fix (2026-11-13): until then 8 N s/m drive damping,
# which GPU PhysX ignores on these maximal-coordinate joints (pure-damping drive: the doors slid exactly as with
# damping 0 on GPU, CPU damped them ~20 %). Damping 8 had been chosen because at 2 N s/m a jolt from the top door
# hitting its open stop slid both side doors 18 mm open. Checked with the Coulomb hold (Isaac 6.1, 2026-11-13): the
# composed-lab press (top door re-opened with 5 N into its open stop) moves the closed side door < 0.6 mm (CPU and GPU,
# within the presliding); the asset scenario's harder slams (3 N constant push, no viscous drag: the 255 g top door
# hits its stops at ~1.4 m/s) still slide both side doors open 9 mm on CPU / 1 mm on GPU (damping 8: 0.0 / 0.1 mm).
DOOR_FRICTION = {"door_l_slide": 1.0, "door_r_slide": 1.0, "door_top_slide": 0.75}   # N (estimates)
DOOR_PRESLIDING = 0.001                                                              # m
# pre-sliding (stick) damping: 0 (CoulombJoint stick_damping; > 0 rewrote the drive target every step, so the bodies
# never slept and the asset rest check failed, and a 0.8 N push slid a door 8.5 mm on CPU; lab-world 2026-11-13).
# Kept as exowatt:<joint>_stick_damping_nsm for tuning (0.7 x critical would be ~26 / 19 N s/m)
DOOR_STICK_DAMPING = {"door_l_slide": 0.0, "door_r_slide": 0.0, "door_top_slide": 0.0}     # N s/m


def friction_drive(j, friction_n):
    """Author the slide's (zero) linear drive: the behaviour's CoulombJoint writes its stiffness / target every
    physics step, so the drive exists from the start (no schema change while simulating). customData
    exowatt.coulomb_friction (N) tells the validation harness the push it must beat."""
    cd = dict(j.GetPrim().GetCustomDataByKey("exowatt") or {})
    cd["coulomb_friction"] = float(friction_n)
    j.GetPrim().SetCustomDataByKey("exowatt", cd)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(0.0)
    d.CreateDampingAttr(0.0)
    d.CreateTargetPositionAttr(0.0)
    d.CreateTargetVelocityAttr(0.0)
K_PAN, C_PAN = 7000.0, 40.0          # force-restoration stiffness (estimate; see README), damping
T_TOP = 0.012                        # top frame thickness


def main():
    a = Asset(ID, name="Sartorius Entris II BCA1203I-1S precision balance (1220 g x 1 mg)",
              make="Sartorius", model="Entris II BCA1203I-1S (Advanced line)", identified="likely",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Sartorius shop page BCA1203I-1S (fetched 2026-11-12): 219 x 317 x 345 mm, chamber 240 mm, "
                       "pan 120 mm, 1200 g, 1 mg, stabilization <= 1.0 s, manual draft shield",
                       "catalogue part: the lab's balance is a Sartorius Entris II "
                       "BCA1203I-1S (catalogue part)",
                       "Scaniverse scan 2026-11-11: base with a round ~120 mm pan at ~0.08 m, display at the front "
                       "(lab -y), at lab (2.645, 4.255, 0.852); glass shield invisible to LiDAR"],
              notes="catalogue outer dims; internal layout (base height, door travel, keys) estimated from "
                    "product photos; the draft-shield glass is not in the scan")
    a.material("shield_glass", opacity=0.15)   # clear float glass (0.25 rendered as frosted grey in RTX review frames)
    a.material("stainless_304")
    body = a.link("body")
    # base housing (front part with the display panel, under-chamber part)
    body.box("base", (D, W, BASE_TOP), (0, 0, BASE_TOP / 2), "housing", hollow_wall=HW)
    body.box("display_block", (D / 2 - X_FRONT_PANE, 2 * (YD - 0.001), 0.020), ((D / 2 + X_FRONT_PANE) / 2, 0, BASE_TOP + 0.010),
             "panel_dark", hollow_wall=HW)   # dark control strip with display + keys (scan: dark panel at the front)
    body.mass_part("weigh_cell_electronics", M_CELL, (-0.02, 0, 0.035), size=(0.20, 0.15, 0.05))
    body.quad("display", (D / 2 + 0.0005, 0, BASE_TOP * 0.55), (0.12, 0.045), (1, 0, 0), "screen")
    # chamber floor plate ring around the pan stem hole (housing between base top and the plate: 4 posts)
    hole = 0.016
    WK.floor_ring(body, center_xy=(PAN_X, 0), half_x=(X_FRONT_PANE - X_REAR) / 2, half_y=YD - 0.0005,
                  top=FLOOR_TOP, t=0.004, hole_r=hole, mat="housing")
    for i, (px, py) in enumerate(((X_REAR + 0.01, -0.09), (X_REAR + 0.01, 0.09), (X_FRONT_PANE - 0.01, -0.09),
                                  (X_FRONT_PANE - 0.01, 0.09))):
        body.box(f"post_{i}", (0.012, 0.012, FLOOR_TOP - 0.004 - BASE_TOP), (px, py, (BASE_TOP + FLOOR_TOP - 0.004) / 2),
                 "housing", hollow_wall=HW)
    # rear column (full height, inside the door planes) and front glass pane (fixed)
    body.box("rear_column", (X_REAR + D / 2, 2 * (YD - 0.0015), CH_TOP - BASE_TOP), ((X_REAR - D / 2) / 2, 0, (CH_TOP + BASE_TOP) / 2),
             "housing", hollow_wall=HW)
    body.box("front_pane", (GT, 2 * (YD - 0.0005), CH_TOP - FLOOR_TOP), (X_FRONT_PANE + GT / 2, 0, (CH_TOP + FLOOR_TOP) / 2), "shield_glass")
    # front frame posts at the door planes (closed stops of the side doors), outside the doors' y band
    for s in (-1, 1):
        body.box(f"front_post_{'l' if s > 0 else 'r'}", (0.012, 0.010, CH_TOP - BASE_TOP),
                 (X_FRONT_PANE + 0.0045 + 0.006, s * (YD + GT / 2), (CH_TOP + BASE_TOP) / 2), "housing", hollow_wall=HW)
    # top frame: ring around the top-door opening + outer rails for the side doors
    ox0, ox1 = X_REAR + 0.005, X_FRONT_PANE - 0.010           # top opening in x
    oy = 0.080
    zt = CH_TOP + T_TOP / 2
    body.box("top_rear", (ox0 - X_REAR + 0.022, 2 * (YD - 0.0015), T_TOP), ((ox0 + X_REAR - 0.022) / 2, 0, zt), "housing", hollow_wall=HW)
    body.box("top_front", (X_FRONT_PANE + 0.016 - ox1, 2 * (YD - 0.0015), T_TOP), ((X_FRONT_PANE + 0.016 + ox1) / 2, 0, zt),
             "housing", hollow_wall=HW)
    for s in (-1, 1):
        body.box(f"top_side_{'l' if s > 0 else 'r'}", (ox1 - ox0, YD - 0.0015 - oy, T_TOP),
                 ((ox0 + ox1) / 2, s * (oy + YD - 0.0015) / 2, zt), "housing", hollow_wall=HW)
        # outer door rail: from the rear to flush with the top frame's front edge (it used to run D - 0.02 centred and
        # stuck 52 mm out in front of the shield, over the display; nothing rides on that stretch: the door tab and
        # grip stay behind x = X_FRONT_PANE + 0.009 at every door position)
        rx0, rx1 = -D / 2 + 0.010, X_FRONT_PANE + 0.016
        body.box(f"rail_{'l' if s > 0 else 'r'}", (rx1 - rx0, 0.006, T_TOP + 0.008),
                 ((rx0 + rx1) / 2, s * (YD + GT + 0.0015 + 0.003), CH_TOP + (T_TOP - 0.008) / 2 + 0.002), "housing",
                 hollow_wall=HW)

    # side doors: glass panes sliding back (-x); tab at the top front rides in the slot between top frame and rail
    door_len = X_FRONT_PANE + 0.004 - (X_REAR + 0.005)
    travel = 0.150
    for s, nm in ((1, "l"), (-1, "r")):
        yc = s * (YD + GT / 2)
        x0 = X_REAR + 0.005
        lk = a.link(f"door_{nm}", pos=(x0, yc, FLOOR_TOP))
        lk.box("glass", (door_len, GT, CH_TOP - FLOOR_TOP - 0.004), (x0 + door_len / 2, yc, (CH_TOP + FLOOR_TOP) / 2 - 0.001),
               "shield_glass")
        lk.box("grip", (0.010, 0.008, 0.060), (x0 + door_len - 0.008, yc + s * (GT / 2 + 0.004), FLOOR_TOP + 0.10), "housing",
               hollow_wall=HW)
        tab_x1 = x0 + door_len - 0.004
        lk.box("tab", (0.008, GT, 0.010), (tab_x1 - 0.004, yc, CH_TOP + 0.003), "housing", hollow_wall=HW)
        # open stop block in the slot
        body.box(f"stop_{nm}", (0.010, GT, 0.010), (tab_x1 - 0.008 - travel - 0.005, yc, CH_TOP + 0.003), "housing", hollow_wall=HW)
        j = a.prismatic(f"door_{nm}_slide", body, lk, anchor=(x0, yc, FLOOR_TOP), axis="X",
                        stop=(-travel, 0.0005), damping=0.0,
                        notes="side glass door sliding back on its top rail; stops: tab hits the rail stop block "
                              f"(open, -{travel*1000:.0f} mm) / door front edge hits the front post (closed). "
                              f"Rail friction = Coulomb stick-slip {DOOR_FRICTION[f'door_{nm}_slide']} N on this drive, "
                              f"run by the behaviour (exowatt:door_{nm}_slide_friction_n, estimate ~0.3 x glass weight). "
                              "Was 8 N s/m damping (chosen because at 2 N s/m a jolt from the top door hitting its open "
                              "stop slid both side doors 18 mm open), which GPU PhysX ignores",
                        source="estimate from product photos")
        friction_drive(j, DOOR_FRICTION[f"door_{nm}_slide"])
        a.affordance(lk, f"grip_{nm}", pos=(x0 + door_len - 0.008, yc + s * (GT / 2 + 0.006), FLOOR_TOP + 0.10),
                     approach=(0, -s, 0), close=(1, 0, 0), type="pull_handle", joint=f"door_{nm}_slide",
                     action_dir=(-1, 0, 0), grip_width_m=0.010, grip_depth_m=0.006,
                     notes="pinch the vertical grip strip at the door's front edge and slide the door back")
    # top door: glass on top of the frame, slides back; handle ridge at the front hits a rear stop block
    td_x0, td_x1 = ox0 - 0.006, ox1 + 0.006
    tz = CH_TOP + T_TOP
    td = a.link("door_top", pos=(td_x0, 0, tz))
    td.box("glass", (td_x1 - td_x0, 2 * (oy + 0.008), GT), ((td_x0 + td_x1) / 2, 0, tz + 0.0005 + GT / 2), "shield_glass")
    hx = td_x1 - 0.006
    td.box("handle", (0.008, 0.060, 0.008), (hx, 0, tz + 0.0005 + GT + 0.004), "housing", hollow_wall=HW)
    t_top = 0.120
    body.box("stop_top_closed", (0.008, 0.060, 0.010), (td_x1 + 0.0015 + 0.004, 0, tz + 0.005), "housing", hollow_wall=HW)
    body.box("stop_top_open", (0.008, 0.060, 0.006),
             (hx - t_top - 0.008, 0, tz + 0.0005 + GT + 0.002 + 0.0035), "housing", hollow_wall=HW)
    jt = a.prismatic("door_top_slide", body, td, anchor=(td_x0, 0, tz), axis="X", stop=(-t_top, 0.0015), damping=0.0,
                     notes=f"top glass door sliding back; stops: handle ridge hits the rear stop block (open, -{t_top*1000:.0f} "
                           "mm) / front edge hits the front stop (closed). Rail friction = Coulomb stick-slip "
                           f"{DOOR_FRICTION['door_top_slide']} N on this drive, run by the behaviour "
                           "(exowatt:door_top_slide_friction_n, estimate ~0.3 x glass weight); was 8 N s/m damping, "
                           "which GPU PhysX ignores", source="estimate from product photos")
    friction_drive(jt, DOOR_FRICTION["door_top_slide"])
    a.affordance(td, "top_handle", pos=(hx, 0, tz + 0.0005 + GT + 0.004), approach=(0, 0, -1), close=(1, 0, 0),
                 type="pull_handle", joint="door_top_slide", action_dir=(-1, 0, 0), grip_width_m=0.008,
                 grip_depth_m=0.006, notes="pinch the ridge on the top door and slide it back: opens the chamber from above")

    # weighing pan
    pan, pj, geo = WK.weigh_pan(a, body, center_xy=(PAN_X, 0), floor_top=FLOOR_TOP, floor_hole_r=hole, pan_r=0.060,
                                pan_t=0.002, gap=0.006, k=K_PAN, c=C_PAN, over_stop=0.002, lift_stop=0.0015,
                                base_top=BASE_TOP, source="Sartorius catalogue (pan 120 mm); stiffness estimate")
    a.affordance(pan, "pan", pos=(PAN_X, 0, geo["pan_top"]), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 grip_width_m=0.12, grip_depth_m=0.0,
                 notes="place the sample (densetone) on the centre of the 120 mm pan through the top door (or a side "
                       "door); exowatt:reading_g shows the mass after <= 1 s")
    # keys on the display block top (front)
    kz = BASE_TOP + 0.020
    for nm, ky in (("onoff", -0.075), ("tare", 0.075)):
        WK.key(a, body, nm, center=(D / 2 - 0.020, ky), panel_top=kz, mat="key_cap", mat_bezel="key_bezel",
               source="Entris II keypad (position estimate)")

    from pxr import Sdf as S
    T = S.ValueTypeNames
    a.state_attr("power", T.Bool, True, "balance on (toggled by key_onoff)")
    a.state_attr("reading_g", T.Double, 0.0, "displayed net mass (g), 1 mg steps, from the pan's force restoration")
    a.state_attr("gross_g", T.Double, 0.0, "gross load on the pan (g) since zeroing at power-on")
    a.state_attr("tare_g", T.Double, 0.0, "tare (g), set by key_tare or exowatt:cmd_tare")
    a.state_attr("stable", T.Bool, False, "reading stable (stabilization <= 1.0 s per catalogue)")
    a.state_attr("cmd_tare", T.Bool, False, "write true to tare (= Tare key)")
    a.state_attr("doors_closed", T.Bool, True, "all three draft-shield doors closed")
    for jn, fn in DOOR_FRICTION.items():
        a.state_attr(f"{jn}_friction_n", T.Float, fn, f"{jn} rail Coulomb friction (N, estimate ~0.3 x glass "
                     "weight); behaviour law on the slide's drive (assets/equipment/_lib/coulomb.py)")
        a.state_attr(f"{jn}_presliding_m", T.Float, DOOR_PRESLIDING, f"{jn} friction stick zone (m)")
        a.state_attr(f"{jn}_stick_damping_nsm", T.Float, DOOR_STICK_DAMPING[jn], f"{jn} pre-sliding damping (N s/m, "
                     "only while sticking; 0 = off, see build notes)")
    res = a.save(extra=dict(geometry=dict(pan_xy=[PAN_X, 0.0], pan_top=geo["pan_top"], pan_k=K_PAN,
                                          pan_mass_kg=round(geo["m_pan"], 5), capacity_g=1220.0, readability_g=0.001)))
    WK.finish_stage(a.path, key_links=("key_onoff", "key_tare"))
    print(f"[{ID}] mass {res['mass']:.3f} kg, pan {geo['m_pan']*1000:.1f} g, pan top z {geo['pan_top']:.4f}")


if __name__ == "__main__":
    main()
