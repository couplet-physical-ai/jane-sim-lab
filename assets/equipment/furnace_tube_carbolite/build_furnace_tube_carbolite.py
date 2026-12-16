"""Build furnace_tube_carbolite.usda: Carbolite Gero TS1 12/60/150 single-zone split tube furnace 
with the Thermtest STF-1000 high-temperature TPS stage retrofit (RT-1000 C, inert / vacuum, chilled water 10-20 C).

Frame: origin = centre of the furnace footprint (body + control box) on the bench top, +X = the FRONT (control
panel: controller, rocker; body front: lift handle and the two toggle latches at the seam), +Y = to the
right seen from the front = the end that carries the STF insert (end flange, sample carrier, carrier rail),
+Z up. Lab: placed at yaw 180 (front faces lab -x), the insert end points to lab -y.

Links
  body         control box + lower half of the split body + work tube (visual) + tube end flange + carrier rail
  lid          upper half, hinged at the rear (revolute about Y), gas struts (drive), physical stops: lid on
               the lower half (closed) / rear tail on the hinge-bracket ledge (open, strut end, estimate)
  latch_l/_r   over-centre toggle latches at the seam (revolute about Y): hook over a keeper on the lid
  rocker       power switch (same mechanism as furnace_carbolite / chiller_cw5200)
  key_page, key_down, key_up   controller keys (CONVENTIONS short-stroke key recipe)
  carrier      STF sample carrier: water-cooled end cap + handle + rod + sample stage (prismatic along +Y):
               inserted stop = cap on the tube flange; withdrawn stop = handle foot on the rail-end block

  uv run python assets/equipment/furnace_tube_carbolite/build_furnace_tube_carbolite.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Sdf  # noqa: E402

import materials as M  # noqa: E402

import json as _json  # noqa: E402
import os as _os  # noqa: E402
ID = _os.environ.get("FT_ID", "furnace_tube_carbolite")   # FT_ID / FT_VAR: scratch experiments only (never committed)
XP_VAR = _json.loads(_os.environ.get("FT_VAR", "{}"))


def _scratch_overrides(a):
    from pxr import Usd, UsdPhysics
    for ln, kv in XP_VAR.items():
        pr = a.stage.GetPrimAtPath(f"/{a.id}/{ln}")
        for k, an, ty in (("ccd", "enableCCD", Sdf.ValueTypeNames.Bool), ("piter", "solverPositionIterationCount", Sdf.ValueTypeNames.Int),
                          ("viter", "solverVelocityIterationCount", Sdf.ValueTypeNames.Int),
                          ("mdv", "maxDepenetrationVelocity", Sdf.ValueTypeNames.Float)):
            if k in kv:
                pr.CreateAttribute(f"physxRigidBody:{an}", ty).Set(kv[k])
        if "co" in kv:
            for c in Usd.PrimRange(pr):
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    c.AddAppliedSchema("PhysxCollisionAPI")
                    c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(kv["co"]))
                    c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(kv.get("ro", 0.0)))
# ---------------------------------------------------------------- dimensions (see README for sources)
BX, BY = 0.330, 0.335          # body depth (x) x length along the tube (y): scan (front -0.656 / back -0.332; y 3.97..4.29)
CB_X0, CB_X1 = -0.190, 0.195   # control box back / front face: scan (-0.303 / -0.689 lab)
CB_Y = 0.165                   # control box half width: scan red panel 3.96..4.28
CB_H = 0.225                   # control box top: scan base top 1.08 - bench 0.858
Z_SEAM = 0.440                 # split seam = tube axis height: scan seam 1.298 - 0.858
Z_TOP = 0.595                  # body top: scan 1.452-1.457 (data sheet H 575: see README)
BORE_R = 0.030                 # furnace bore 60 mm (data sheet "Furnace dia 60"): official
TUBE_RO, TUBE_RI = 0.025, 0.022   # STF work tube 50 / 44 mm: estimate (fits the 60 mm bore and 40 x 40 x 14 samples)
HEATED_L = 0.150               # heated length 150 mm: official
CH = 0.036                     # half size of the square collision channel left free around the tube axis
X_HINGE = -BX / 2 - 0.010      # hinge axis 10 mm behind the rear face (estimate)
Y_FL0 = 0.255                  # tube end flange inner face (+Y end)
FL_T = 0.015                   # flange thickness
Y_CAP0 = Y_FL0 + FL_T          # end-cap inner face = inserted stop
CAP_T = 0.020
STROKE_C = 0.320               # carrier withdrawal on its rail (estimate: stage fully clear of the tube end)
LID_OPEN = math.radians(70.0)  # strut-end opening angle: estimate (TS photos 60-80 deg)
M_FURNACE = 31.0               # data sheet weight TS1 12/60/150: official
KEY_W, KEY_H, STROKE, CLR = 0.006, 0.005, 0.0005, 0.0003
K_KEY, C_KEY, PRE = 200.0, 0.5, 0.008      # CONVENTIONS key recipe (chiller_cw5200 values)
M_CTRL = 0.25                  # controller module (1/16 DIN class, Eurotherm 3216-type ~0.25 kg): estimate
PANEL_X = CB_X1                # control panel face (the real panel is sloped; modelled vertical)
DISP_C = np.array([PANEL_X, 0.008, 0.195])
KEY_Z = 0.176
KEY_Y = {"page": -0.001, "down": 0.008, "up": 0.017}
SW_C = np.array([PANEL_X, -0.125, 0.153])
RK_W, RK_PH, RK_PT, RK_G = 0.014, 0.011, 0.006, 0.0053


HEEL_SIDES = _os.environ.get("FT_HEEL", "lr")   # latches with the flat heel (FT_HEEL: scratch experiments only)
HEEL_X = (-0.014, -0.008)      # heel pad at the open angle, rel. pivot: face on the case front (x -0.014)
HEEL_Z = (-0.016, -0.006)      # 10 mm tall patch, 6-16 mm below the pivot (estimate)


def latch_open_angle():
    """lever tail corner (rel. pivot (-0.004, -0.016)) meets the case front (rel. x -0.014)"""
    f = lambda p: -0.004 * math.cos(p) - 0.016 * math.sin(p) + 0.014  # noqa: E731
    p = 0.5
    for _ in range(40):
        p -= f(p) / (0.004 * math.sin(p) - 0.016 * math.cos(p))
    return p


def bx(lk, name, lo, hi, mat, **kw):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return lk.box(name, hi - lo, (lo + hi) / 2, mat, **kw)


def main():
    for nm, base, col, rough in (("case_red", "steel_powdercoat", (0.70, 0.10, 0.09), 0.45),
                                 ("case_white", "steel_powdercoat", (0.88, 0.88, 0.87), 0.45),
                                 ("end_grey", "steel_powdercoat", (0.36, 0.38, 0.40), 0.5),
                                 ("box_black", "steel_powdercoat", (0.08, 0.08, 0.08), 0.5),
                                 ("black_plastic", "abs_plastic", (0.03, 0.03, 0.03), 0.5),
                                 ("display", "abs_plastic", (0.05, 0.25, 0.08), 0.2),
                                 ("key_grey", "abs_plastic", (0.20, 0.20, 0.21), 0.5),
                                 ("hose_blue", "abs_plastic", (0.10, 0.25, 0.65), 0.6),
                                 ("hose_clear", "abs_plastic", (0.80, 0.82, 0.85), 0.3)):
        M.MATERIALS[nm] = dict(M.MATERIALS[base], color=col, rough=rough,
                               notes=f"= {base} (physics + sources), colour from the scan")
    # quartz work tube (fused silica 2.20 g/cm3, handbook) and mica (TPS sensor), local registrations
    M.MATERIALS["fused_quartz"] = dict(density=2200.0, mu_s=0.5, mu_d=0.4, e=0.3, fcomb="average", rcomb="min",
        color=(0.85, 0.88, 0.90), rough=0.1, metal=0.0, src=["ASM"],
        notes="fused silica work tube; density handbook, friction/restitution estimates")
    M.MATERIALS["mica"] = dict(density=2800.0, mu_s=0.4, mu_d=0.3, e=0.1, fcomb="average", rcomb="min",
        color=(0.55, 0.40, 0.20), rough=0.4, metal=0.0, src=["ASM"],
        notes="muscovite mica (Thermtest TPS-M-DS sensor laminate); density handbook, friction estimate")

    a = Asset(ID, name="Carbolite Gero TS1 12/60/150 split tube furnace with Thermtest STF-1000 TPS stage",
              make="Carbolite Gero (Verder Scientific); Thermtest Instruments (STF-1000 retrofit)",
              model="TS1 12/60/150 (single zone, 1200 C, 60 mm bore, 150 mm heated) + STF-1000 insert",
              identified="confirmed", custom_or_off_the_shelf="mixed",
              sources=["Carbolite Gero TS range product data sheet (carbolite-gero.com/files/450679/product-data-sheet-ts-range.pdf, "
                       "2026-11-12, excerpt not redistributed): TS1 12/60/150: 1 zone, 1200 C, bore 60 mm, heated 150 mm, heat-up 99 min, "
                       "tube 430 mm (air) / 600 mm (modified atmosphere), H x W x D 575 x 485 x 480 mm, uniform 77 mm, 750 W, 31 kg; "
                       "'split into two halves and hinged at the rear; pneumatic dampening struts at either end'",
                       "Carbolite TS1 12/60/150 + Thermtest STF-1000 (public data sheets): STF-1000 tube-furnace stage: "
                       "RT-750/1000 C, sample up to 40 x 40 x 14 mm, vacuum or gas backfill, insert, gas-inlet valves, vacuum "
                       "pump, 208-240 V 4.5 A, requires chilled water 10-20 C",
                       "scan (tools/scanview.py, scanmeasure.py): CARBOLITE a VERDER company, red/white body on a red control box, "
                       "seam with 2 black toggle latches and a black lift handle, grey end plates, STF end flange + grey handle at lab -y"])
    for k in ("case_red", "case_white", "end_grey", "box_black", "black_plastic", "display", "key_grey",
              "hose_blue", "hose_clear", "fused_quartz", "mica"):
        a.material(k)

    # ================================================================== body: control box + lower half
    body = a.link("body")
    x0, x1, y0, y1 = -BX / 2, BX / 2, -BY / 2, BY / 2
    bx(body, "cbox", (CB_X0, -CB_Y, 0.0), (CB_X1, CB_Y, CB_H), "case_red", hollow_wall=0.0012)
    bx(body, "cbox_side_cover", (CB_X0, -CB_Y - 0.05, 0.0), (CB_X1 - 0.02, -CB_Y, CB_H), "box_black",
       collision=False, mass=False)
    bx(body, "standoff", (x0 + 0.02, y0 + 0.02, CB_H), (x1 - 0.02, y1 - 0.02, CB_H + 0.012), "box_black", mass=False)
    zb = CB_H + 0.012
    # lower half: colliders leave a free square channel (2 CH) around the tube axis for the sample carrier
    C = dict(visual=False, mass=False)
    bx(body, "c_low_floor", (x0, y0, zb), (x1, y1, Z_SEAM - CH), "case_red", **C)
    bx(body, "c_low_front", (CH, y0, Z_SEAM - CH), (x1, y1, Z_SEAM), "case_red", **C)
    bx(body, "c_low_back", (x0, y0, Z_SEAM - CH), (-CH, y1, Z_SEAM), "case_red", **C)
    V = dict(collision=False, mass=False)
    bx(body, "v_low_red", (x0 + 0.06, y0 + 0.035, zb), (x1, y1 - 0.035, Z_SEAM), "case_red", **V)
    for s, nm in ((-1, "l"), (1, "r")):
        ya, yb = sorted((s * (BY / 2 - 0.035), s * BY / 2))
        bx(body, f"v_low_end_{nm}", (x0, ya, zb), (x1, yb, Z_SEAM), "case_white", **V)
        bx(body, f"v_low_endplate_{nm}", (x0, *sorted((s * BY / 2, s * (BY / 2 + 0.004)))[:1], zb),
           (x1, sorted((s * BY / 2, s * (BY / 2 + 0.004)))[1], Z_SEAM), "end_grey", **V)
    bx(body, "v_low_back", (x0, y0 + 0.035, zb), (x0 + 0.06, y1 - 0.035, Z_SEAM), "case_white", **V)
    # mass: furnace 31 kg (data sheet) split: lid 6.5 kg (half the heating chamber + upper case), body the rest
    M_LID = 6.5
    m_case = sum(p.mass for p in body.parts)       # control-box sheet steel so far
    m_tube = 2200 * math.pi * (TUBE_RO**2 - TUBE_RI**2) * (Y_FL0 + 0.215)
    body.mass_part("control_box_internals", 7.0 - M_CTRL, (0.0, 0.0, 0.10), size=(0.3, 0.3, 0.2))
    # lid = M_LID + 0.4 kg (hinges, handle, keepers); keys / rocker / latches ~0.05 kg
    body.mass_part("lower_chamber", M_FURNACE - (M_LID + 0.4) - 7.0 - m_case - m_tube - 0.05, (0.0, 0.0, 0.34),
                   size=(0.3, 0.3, 0.18))
    # work tube (visual), heated zone marker
    TUBE_L = Y_FL0 + 0.215                          # closed far end at -0.215 to the STF flange (estimate, 470 mm)
    body.cylinder("tube", TUBE_RO, TUBE_L, (0, (Y_FL0 - 0.215) / 2, Z_SEAM), "fused_quartz", axis="Y", collision=False,
                  mass=False)
    body.mass_part("work_tube", m_tube, (0, (Y_FL0 - 0.215) / 2, Z_SEAM), size=(0.05, 0.47, 0.05))
    # tube end flange at +Y (water-cooled STF flange, KF-type clamp): ring = 4 boxes around a 46 mm square hole
    H = 0.023
    for nm, lo, hi in (("bot", (-0.045, Y_FL0, Z_SEAM - 0.045), (0.045, Y_FL0 + FL_T, Z_SEAM - H)),
                       ("top", (-0.045, Y_FL0, Z_SEAM + H), (0.045, Y_FL0 + FL_T, Z_SEAM + 0.045)),
                       ("frt", (H, Y_FL0, Z_SEAM - H), (0.045, Y_FL0 + FL_T, Z_SEAM + H)),
                       ("bck", (-0.045, Y_FL0, Z_SEAM - H), (-H, Y_FL0 + FL_T, Z_SEAM + H))):
        bx(body, f"flange_{nm}", lo, hi, "stainless_304")
    body.cylinder("flange_v", 0.045, FL_T, (0, Y_FL0 + FL_T / 2, Z_SEAM), "stainless_304", axis="Y", collision=False, mass=False)
    body.cylinder("tube_end_l", 0.035, 0.012, (0, -0.215, Z_SEAM), "stainless_304", axis="Y", collision=False)
    # tube support (grey plate under the flange) + carrier rail (estimate) with the withdrawn-stop block
    bx(body, "tube_support", (-0.03, Y_FL0 - 0.04, zb), (0.03, Y_FL0 - 0.03, Z_SEAM - 0.045), "end_grey")
    RAIL_Z = (0.262, 0.270)
    bx(body, "rail", (-0.035, Y_FL0 - 0.03, RAIL_Z[0]), (-0.005, Y_FL0 + FL_T + CAP_T + STROKE_C + 0.07, RAIL_Z[1]),
       "stainless_304")
    bx(body, "rail_post", (-0.035, Y_FL0 - 0.03, zb), (-0.005, Y_FL0 - 0.015, RAIL_Z[0]), "stainless_304")
    Y_FOOT0 = Y_CAP0 + 0.004                       # carrier handle foot (inner face) at insertion
    FOOT_W = 0.012
    Y_STOP = Y_FOOT0 + FOOT_W + STROKE_C           # rail-end stop block inner face
    bx(body, "rail_stop", (-0.035, Y_STOP, RAIL_Z[1]), (-0.005, Y_STOP + 0.012, RAIL_Z[1] + 0.020), "stainless_304")
    # control panel: display bezel (visual), second readout (visual), keys + rocker below
    bx(body, "ctrl_bezel", (PANEL_X, DISP_C[1] - 0.026, DISP_C[2] - 0.011), (PANEL_X + 0.004, DISP_C[1] + 0.026, DISP_C[2] + 0.013),
       "black_plastic", mass=False)
    bx(body, "ctrl_display", (PANEL_X + 0.004, DISP_C[1] - 0.018, DISP_C[2] - 0.005), (PANEL_X + 0.0045, DISP_C[1] + 0.018, DISP_C[2] + 0.009),
       "display", **V)
    bx(body, "readout2", (PANEL_X, 0.075, 0.185), (PANEL_X + 0.003, 0.125, 0.203), "black_plastic", **V)

    # ================================================================== lid (upper half), hinge, gas struts, stops
    lid = a.link("lid", pos=(X_HINGE, 0, Z_SEAM))
    zl = Z_SEAM + 0.0005
    bx(lid, "c_top", (x0, y0, Z_SEAM + CH), (x1, y1, Z_TOP), "case_red", **C)
    bx(lid, "c_front", (CH, y0, zl), (x1, y1, Z_SEAM + CH), "case_red", **C)
    bx(lid, "c_back", (x0, y0, zl), (-CH, y1, Z_SEAM + CH), "case_red", **C)
    bx(lid, "v_red", (x0 + 0.06, y0 + 0.035, zl), (x1, y1 - 0.035, Z_TOP), "case_red", **V)
    bx(lid, "v_back", (x0, y0 + 0.035, zl), (x0 + 0.06, y1 - 0.035, Z_TOP), "case_white", **V)
    for s, nm in ((-1, "l"), (1, "r")):
        ya, yb = sorted((s * (BY / 2 - 0.035), s * BY / 2))
        bx(lid, f"v_end_{nm}", (x0, ya, zl), (x1, yb, Z_TOP), "case_white", **V)
        bx(lid, f"v_endplate_{nm}", (x0, *sorted((s * BY / 2, s * (BY / 2 + 0.004)))[:1], zl),
           (x1, sorted((s * BY / 2, s * (BY / 2 + 0.004)))[1], Z_TOP), "end_grey", **V)
    # vent grille panel 1.5 mm proud of the lid top (was 0.3 mm: z-fighting with v_red, review A011)
    lid.quad("vent", center=(0, 0, Z_TOP + 0.0015), size=(0.20, 0.20), normal=(0, 0, 1), mat="box_black", up=(1, 0, 0))
    lid.mass_part("upper_chamber", M_LID, (0.0, 0.0, Z_SEAM + 0.07), size=(0.3, 0.3, 0.14))
    # lift handle on the lid front (scan: black bar z 1.325..1.355, ~0.22 m long): bar 22 mm tall, 12 mm thick,
    # 30 mm finger clearance behind it (estimates)
    HZ0, HZ1, HCL, HT = 0.468, 0.490, 0.030, 0.012
    bx(lid, "handle_bar", (x1 + HCL, -0.105, HZ0), (x1 + HCL + HT, 0.105, HZ1), "black_plastic")
    for s in (-1, 1):
        bx(lid, f"handle_post_{'l' if s < 0 else 'r'}", (x1, s * 0.105 - 0.008, HZ0), (x1 + HCL, s * 0.105 + 0.008, HZ1),
           "black_plastic")
    # keepers for the latches (on the lid front at the seam)
    LAT_Y = 0.137
    for s, nm in ((-1, "l"), (1, "r")):
        bx(lid, f"keeper_{nm}", (x1, s * LAT_Y - 0.008, Z_SEAM + 0.012), (x1 + 0.008, s * LAT_Y + 0.008, Z_SEAM + 0.022),
           "steel_bare")
    # hinge tail + open-stop ledge (strut end): tail box behind the axis, ledge on the body's hinge bracket
    bx(lid, "hinge_tail", (X_HINGE - 0.030, -0.10, Z_SEAM + 0.0005), (X_HINGE - 0.012, 0.10, Z_SEAM + 0.020), "steel_bare", mass=False)
    bx(lid, "hinge_leaf", (X_HINGE - 0.012, -0.10, Z_SEAM + 0.0005), (x0, 0.10, Z_SEAM + 0.020), "steel_bare", mass=False)
    lid.mass_part("hinges", 0.30, (X_HINGE, 0, Z_SEAM + 0.01), size=(0.02, 0.2, 0.02))
    # lowest tail point (-0.030, 0) rel. axis drops by 0.030 sin(theta): ledge top there at theta = LID_OPEN
    led_top = Z_SEAM - 0.030 * math.sin(LID_OPEN)
    xc = X_HINGE - 0.030 * math.cos(LID_OPEN)
    bx(body, "open_stop_ledge", (xc - 0.006, -0.10, led_top - 0.010), (min(xc + 0.008, X_HINGE - 0.001), 0.10, led_top),
       "steel_bare", mass=False)
    bx(body, "hinge_bracket", (min(xc + 0.008, X_HINGE - 0.001), -0.10, led_top - 0.010), (x0, 0.10, Z_SEAM - 0.004),
       "steel_bare", mass=False)
    # gas struts: near-constant opening torque from a soft long spring + pneumatic damping (estimates)
    lid_m = M_LID + 0.15
    g_torque = lid_m * 9.81 * (BX / 2 + 0.010)
    # PhysX wraps an angular drive's position error into +-180 deg, so the strut spring is aimed 160 deg (2.8 rad)
    # past closed, not further (a 216 deg aim was read as -144 deg and pushed the lid CLOSED: Isaac 6.1, 2026-11-12)
    T_STRUT = 0.75 * g_torque                       # N m opening torque at closed
    K_STRUT = T_STRUT / 2.8                         # N m/rad
    a.revolute("lid_hinge", body, lid, anchor=(X_HINGE, 0, Z_SEAM), axis="Y", stop=(-LID_OPEN, 0.0),
               stiffness=K_STRUT, damping=4.0, target=-T_STRUT / K_STRUT,
               travel_preset=[["latch_l_pivot", latch_open_angle()], ["latch_r_pivot", latch_open_angle()]],
               notes=f"split body upper half hinged at the rear (data sheet). 0 = closed (lid on the lower half), "
                     f"{-math.degrees(LID_OPEN):.0f} deg = open (hinge tail on the bracket ledge = gas-strut end; angle estimate). "
                     f"Gas struts at both ends = angular drive k {K_STRUT:.2f} N m/rad aimed {math.degrees(T_STRUT / K_STRUT):.0f} deg "
                     f"beyond closed (kept < 180 deg: PhysX wraps the drive error): {T_STRUT:.1f} N m opening torque at closed vs "
                     f"lid gravity {g_torque:.1f} N m, so the lid stays shut by itself, needs ~8 N at the handle, and above "
                     "~63 deg rises to the open stop and stays (0.9 N m hold at 70 deg). "
                     "Damping 4 N m s/rad = pneumatic strut damping (estimate).",
               source="Carbolite TS data sheet (split, hinged at the rear, pneumatic dampening struts at either end); "
                      "numbers estimates")

    # ================================================================== toggle latches (hook over keeper)
    PIV_X, PIV_Z = x1 + 0.014, Z_SEAM - 0.060
    lat_open = {}
    for s, nm in ((-1, "l"), (1, "r")):
        y = s * LAT_Y
        bx(body, f"latch_base_{nm}", (x1, y - 0.009, PIV_Z + 0.006), (x1 + 0.0097, y + 0.009, Z_SEAM - 0.004), "steel_bare")
        la = a.link(f"latch_{nm}", pos=(PIV_X, y, PIV_Z))
        bx(la, "lever", (x1 + 0.010, y - 0.009, PIV_Z - 0.016), (x1 + 0.018, y + 0.009, Z_SEAM + 0.031), "black_plastic")
        bx(la, "hook", (x1 + 0.001, y - 0.007, Z_SEAM + 0.023), (x1 + 0.010, y + 0.007, Z_SEAM + 0.031), "steel_bare")
        p = latch_open_angle()
        if nm in HEEL_SIDES:
            # heel: a flat pad under the lever tail whose face lies flat on the case front at the open angle p
            # (a face-on-face patch instead of the tail's corner edge; same open angle, clear of the case at 0)
            c_open = np.array([HEEL_X[0] + HEEL_X[1], HEEL_Z[0] + HEEL_Z[1]]) / 2   # (x, z) rel. pivot at angle p
            cx_ = c_open[0] * math.cos(p) - c_open[1] * math.sin(p)
            cz_ = c_open[0] * math.sin(p) + c_open[1] * math.cos(p)
            la.box("heel", (HEEL_X[1] - HEEL_X[0], 0.018, HEEL_Z[1] - HEEL_Z[0]), (PIV_X + cx_, y, PIV_Z + cz_),
                   "black_plastic", rot_deg=(0, -math.degrees(p), 0))
        lat_open[nm] = p
        a.revolute(f"latch_{nm}_pivot", body, la, anchor=(PIV_X, y, PIV_Z), axis="Y", stop=(0.0, p),
                   stiffness=0.05, damping=0.002, target=-0.5,
                   notes=f"over-centre toggle latch: 0 = latched (lever on its base block, hook 1 mm over the lid keeper: "
                         f"the lid cannot lift), {math.degrees(p):.1f} deg = open (the flat heel under the lever tail lies flat on the case "
                         "front: a face-on-face stop, see README). Hook clears the "
                         "keeper beyond ~10 deg. Over-centre spring = angular drive k 0.05 N m/rad aimed 0.5 rad beyond the stop on "
                         "the lever's current side (behaviour flips it at mid travel; ~25 mN m hold). Geometry and spring: estimates",
                   source="scan (two black toggle latches at the seam, front corners); geometry estimate")
        lk = a.links[f"latch_{nm}"].prim
        lk.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(1e7)
        lk.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(64)
        a.affordance(la, "release", pos=(x1 + 0.018, y, Z_SEAM + 0.025), approach=(-1, 0, 0), close=(0, 1, 0),
                     type="lever", joint=f"latch_{nm}_pivot", action_dir=(1, 0, 0), grip_width_m=0.018, grip_depth_m=0.008,
                     notes="pull the top of the lever outward (+X) ~20 deg until it snaps open; push it back flat to latch "
                           "(lid closed first). Hook a fingertip behind the lever top (8 mm clearance from the case).")
    a.affordance(lid, "handle", pos=(x1 + HCL + HT / 2, 0.0, (HZ0 + HZ1) / 2), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="pull_handle", joint="lid_hinge", action_dir=(0, 0, 1), open_at=-math.radians(60.0),
                 grip_width_m=HZ1 - HZ0, grip_depth_m=HCL,
                 travel_preset=[["latch_l_pivot", lat_open["l"]], ["latch_r_pivot", lat_open["r"]]],
                 notes="lift handle on the upper half: open both latches first, then lift up (the front swings up and back "
                       "about the rear hinge, ~8 N to start); above ~63 deg the struts take it to the open stop. Close: push "
                       "the handle down, then flip both latches back.")

    # ================================================================== rocker (power switch)
    XBZ = PANEL_X + 0.003
    pp = 0.2
    for _ in range(50):
        pp -= (RK_PT / 2 * math.cos(pp) + RK_PH * math.sin(pp) - RK_G) / (-RK_PT / 2 * math.sin(pp) + RK_PH * math.cos(pp))
    phc = pp
    piv = SW_C + np.array([XBZ - PANEL_X + RK_G, 0, 0])
    body.cylinder("switch_bezel", 0.0115, 0.003, (PANEL_X + 0.0015, SW_C[1], SW_C[2]), "black_plastic", axis="X",
                  collision=False, mass=False)
    bx(body, "switch_bezel_l", (PANEL_X, SW_C[1] - 0.012, SW_C[2] - 0.0125), (XBZ, SW_C[1] - RK_W / 2 - 0.0005, SW_C[2] + 0.0125),
       "black_plastic", visual=False, mass=False)
    bx(body, "switch_bezel_r", (PANEL_X, SW_C[1] + RK_W / 2 + 0.0005, SW_C[2] - 0.0125), (XBZ, SW_C[1] + 0.012, SW_C[2] + 0.0125),
       "black_plastic", visual=False, mass=False)
    bx(body, "switch_body", (PANEL_X - 0.012, SW_C[1] - RK_W / 2 - 0.0005, SW_C[2] - 0.0125),
       (XBZ, SW_C[1] + RK_W / 2 + 0.0005, SW_C[2] + 0.0125), "black_plastic", visual=False, mass=False)
    rk = a.link("rocker", pos=piv)
    rk.box("paddle", (RK_PT, RK_W, 2 * RK_PH), piv, "black_plastic", rot_deg=(0, math.degrees(phc), 0))
    a.revolute("rocker_pivot", body, rk, anchor=piv, axis="Y", stop=(-2 * phc, 0.0), damping=0.02, stiffness=0.017,
               target=1.0,
               notes=f"round illuminated rocker (power), +-{math.degrees(phc):.1f} deg: 0 = OFF, {-2*math.degrees(phc):.1f} deg = ON; "
                     "both ends physical stops (paddle corner on the switch body). Over-centre snap spring = angular drive "
                     "k 0.017 N m/rad aimed 1 rad beyond the stop on the paddle's side (behaviour flips it); same mechanism as "
                     "furnace_carbolite (validated). maxAngularVelocity raised (PhysX default clamp freezes a 1 g paddle)",
               source="scan (round rocker at the lower left of the control panel); geometry estimate")
    rk.prim.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(1e7)
    rk.prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    Ry = lambda th: np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])  # noqa: E731
    a.affordance(rk, "on", pos=piv + Ry(phc) @ np.array([RK_PT / 2, 0, 0.007]), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="toggle", joint="rocker_pivot", action_dir=(-1, 0, 0), open_at=-2 * phc, grip_width_m=RK_W,
                 grip_depth_m=0.0, notes="press the TOP half ('I') inward: power ON (controller, then heating to setpoint)")
    a.affordance(rk, "off", pos=piv + Ry(phc) @ np.array([RK_PT / 2, 0, -0.007]), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="toggle", action_dir=(-1, 0, 0), grip_width_m=RK_W,
                 notes="press the BOTTOM half ('O') inward: OFF. No joint key (pull test starts OFF); exercised in validation_scenario")

    # ================================================================== controller keys (key recipe)
    XB = PANEL_X + 0.004                     # bezel front face
    xp0 = XB - 0.0015
    # the controller is a separate DIN module clipped into the panel: its own light body (key plate, dome bases, mass)
    # joined to the case by one FixedJoint, so the gram keys' drives and stop contacts sit on a body with few
    # constraints (CONVENTIONS GPU addendum, fix 2: GPU partition residual on the heavily constrained case)
    ctrl = a.link("controller", pos=(PANEL_X, KEY_Y["down"], KEY_Z))
    ctrl.mass_part("controller_module", M_CTRL, (PANEL_X - 0.04, KEY_Y["down"], KEY_Z + 0.01), size=(0.08, 0.048, 0.048))
    ky0, ky1 = min(KEY_Y.values()) - KEY_W / 2 - CLR, max(KEY_Y.values()) + KEY_W / 2 + CLR
    kz0, kz1 = KEY_Z - KEY_H / 2 - CLR, KEY_Z + KEY_H / 2 + CLR
    bx(ctrl, "keyplate_top", (xp0, ky0 - 0.003, kz1), (XB, ky1 + 0.003, kz1 + 0.003), "black_plastic", mass=False)
    bx(ctrl, "keyplate_bot", (xp0, ky0 - 0.003, kz0 - 0.003), (XB, ky1 + 0.003, kz0), "black_plastic", mass=False)
    ys = sorted(KEY_Y.values())
    cuts = [ky0 - 0.003] + sum([[y - KEY_W / 2 - CLR, y + KEY_W / 2 + CLR] for y in ys], []) + [ky1 + 0.003]
    for k in range(0, len(cuts), 2):
        if cuts[k + 1] - cuts[k] > 1e-4:
            bx(ctrl, f"keyplate_bar{k // 2}", (xp0, cuts[k], kz0), (XB, cuts[k + 1], kz1), "black_plastic", mass=False)
    FLT = 0.001
    KEY_NOTES = {"page": "Page: home (temperature) -> SP (setpoint) -> home", "down": "Down: -1 C on the shown setpoint",
                 "up": "Up: +1 C on the shown setpoint"}
    for nm, y in KEY_Y.items():
        x_fl0 = xp0 - FLT
        bx(ctrl, f"dome_base_{nm}", (x_fl0 - STROKE - 0.002, y - 0.0035, KEY_Z - 0.0035), (x_fl0 - STROKE, y + 0.0035, KEY_Z + 0.0035),
           "black_plastic", mass=False)
        kl = a.link(f"key_{nm}", pos=(xp0, y, KEY_Z))
        bx(kl, "cap", (xp0 - 0.0002, y - KEY_W / 2, KEY_Z - KEY_H / 2), (XB + 0.0015, y + KEY_W / 2, KEY_Z + KEY_H / 2), "key_grey")
        bx(kl, "flange", (x_fl0, y - KEY_W / 2 - 0.0012, KEY_Z - KEY_H / 2 - 0.0012), (xp0, y + KEY_W / 2 + 0.0012, KEY_Z + KEY_H / 2 + 0.0012),
           "key_grey", visual=False)
        kl.mass_part("plunger", 0.0008, (xp0 - 0.001, y, KEY_Z), size=(0.002, 0.004, 0.004))
        j = a.prismatic(f"key_{nm}", ctrl, kl, anchor=(xp0, y, KEY_Z), axis="X", stop=(-STROKE, 0.0),
                        stiffness=K_KEY, damping=C_KEY, target=PRE,
                        notes=f"controller key: tactile dome = linear drive k {K_KEY:g} N/m aimed {PRE*1000:.0f} mm out "
                              f"({K_KEY*PRE:.1f} N at rest on the outer stop, {K_KEY*(PRE+STROKE):.1f} N bottomed on the dome base); "
                              "CONVENTIONS short-stroke key recipe (k <= 3 m/dt^2). Tactile snap: the behaviour drops the "
                              "target to 4 mm once the key passes 0.08 mm (0.9 N bottomed) and restores it above 0.04 mm "
                              "(dome peak -> collapse -> return; snap ratio ~0.55, estimate)",
                        source="scan (3 keys under the display); stroke / force estimates (membrane key)")
        j.GetPrim().SetCustomDataByKey("exowatt:tol", 0.0002)
        a.links[f"key_{nm}"].prim.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(64)
        a.affordance(kl, nm, pos=(XB + 0.0015, y, KEY_Z), approach=(-1, 0, 0), close=(0, 0, 1), type="push_button",
                     joint=f"key_{nm}", action_dir=(-1, 0, 0), open_at=-STROKE * 0.6, grip_width_m=KEY_H, grip_depth_m=0.0,
                     notes=KEY_NOTES[nm] + f". {KEY_W*1000:.0f} x {KEY_H*1000:.0f} mm cap, 0.5 mm stroke, ~1.7 N")

    a.fixed("controller_mount", body, ctrl)
    # ================================================================== STF sample carrier
    car = a.link("carrier", pos=(0, Y_CAP0, Z_SEAM))
    cy0 = Y_CAP0 + 0.0005
    car.cylinder("cap", 0.042, CAP_T, (0, cy0 + CAP_T / 2, Z_SEAM), "stainless_304", axis="Y")
    # handle: grey plate hanging below the cap (scan: ~70 mm wide, down to ~z 0.28), with the rail foot
    bx(car, "handle", (-0.012, cy0 + 0.004, Z_SEAM - 0.160), (0.012, cy0 + 0.004 + FOOT_W, Z_SEAM - 0.030), "end_grey")
    bx(car, "foot", (-0.045, cy0 + 0.004, RAIL_Z[1] + 0.003), (-0.013, cy0 + 0.004 + FOOT_W, RAIL_Z[1] + 0.018), "end_grey")
    bx(car, "grip", (-0.012, cy0 + 0.004 + FOOT_W, Z_SEAM - 0.120), (0.012, cy0 + 0.004 + FOOT_W + 0.012, Z_SEAM - 0.050),
       "black_plastic")
    for nm, xo in (("in", 0.022), ("out", -0.022)):     # chilled-water barbs on the cap (visual)
        car.cylinder(f"barb_{nm}", 0.004, 0.025, (xo, cy0 + CAP_T + 0.0125, Z_SEAM + 0.025), "stainless_304", axis="Y",
                     collision=False, mass=False)
    car.cylinder("rod", 0.005, Y_CAP0 - 0.035, (0, (0.035 + Y_CAP0) / 2, Z_SEAM - 0.010), "stainless_304", axis="Y", collision=False)
    # sample stage at the heated-zone centre (y = 0): 40 x 70 mm plate, cradle for the lower hemisphere
    ST_Z1 = Z_SEAM - 0.015                     # stage top
    # stage plate with a 20 mm square cradle hole at the centre (4 collider boxes; visual plate is solid): a 25.4 mm
    # hemisphere, dome down, sits on the 4 hole edges with its flat face 7.8 mm above the plate (estimate of the holder)
    bx(car, "stage_v", (-0.020, -0.035, ST_Z1 - 0.004), (0.020, 0.035, ST_Z1), "alumina_99", collision=False, mass=False)
    HH = 0.010
    for nm, lo, hi in (("stage_n", (-0.020, HH, ST_Z1 - 0.004), (0.020, 0.035, ST_Z1)),
                       ("stage_s", (-0.020, -0.035, ST_Z1 - 0.004), (0.020, -HH, ST_Z1)),
                       ("stage_e", (HH, -HH, ST_Z1 - 0.004), (0.020, HH, ST_Z1)),
                       ("stage_w", (-0.020, -HH, ST_Z1 - 0.004), (-HH, HH, ST_Z1))):
        bx(car, nm, lo, hi, "alumina_99", visual=False)
    car.cylinder("cradle_ring", 0.0125, 0.004, (0, 0, ST_Z1 + 0.002), "alumina_99", collision=False, mass=False)
    # TPS mica sensor (6.6 mm radius disc) on its kapton/mica ribbon toward the rod (visual on the stage)
    Z_FLAT = ST_Z1 + math.sqrt(0.0127**2 - 0.010**2)    # lower hemisphere flat face (dome in a 20 mm cradle hole)
    car.cylinder("tps_sensor", 0.0066, 0.0002, (0, 0, Z_FLAT + 0.0001), "mica", collision=False, mass=False)
    bx(car, "tps_ribbon", (-0.004, 0.0066, Z_FLAT), (0.004, 0.035, Z_FLAT + 0.0002), "mica", collision=False, mass=False)
    for nm, lo, hi in (("wall_l", (-0.020, -0.035, ST_Z1), (-0.017, 0.035, ST_Z1 + 0.003)),
                       ("wall_r", (0.017, -0.035, ST_Z1), (0.020, 0.035, ST_Z1 + 0.003))):
        bx(car, nm, lo, hi, "alumina_99")
    car.prim.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(64)
    a.prismatic("carrier_slide", body, car, anchor=(0, Y_CAP0, Z_SEAM), axis="Y", stop=(0.0, STROKE_C),
                damping=0.0,
                notes=f"STF sample carrier: 0 = inserted (end cap on the tube flange; sample at the heated-zone centre), "
                      f"{STROKE_C*1000:.0f} mm = withdrawn (handle foot on the rail-end block; stage clear of the tube end). "
                      "No spring. O-ring and rail slide friction = Coulomb stick-slip on this drive, run by the "
                      "behaviour (exowatt:carrier_friction_n, estimate; was 20 N s/m damping, which GPU PhysX ignores). "
                      "Real STF insert construction "
                      "not documented: cap + handle seen in the scan, rod / rail / stop are estimates.",
                source="scan (end flange + grey handle at the insert end); Carbolite TS1 12/60/150 + Thermtest STF-1000 (public data sheets) (insert, vacuum, chilled water)")
    _jc = a.stage.GetPrimAtPath(f"/{a.id}/joints/carrier_slide")
    _cd = dict(_jc.GetCustomDataByKey("exowatt"))
    _cd["coulomb_friction"] = 3.0          # N, = exowatt:carrier_friction_n (validation pushes beat it)
    _jc.SetCustomDataByKey("exowatt", _cd)
    a.affordance(car, "handle", pos=(0, cy0 + 0.004 + FOOT_W + 0.006, Z_SEAM - 0.085), approach=(0, -1, 0), close=(1, 0, 0),
                 type="pull_handle", joint="carrier_slide", action_dir=(0, 1, 0), grip_width_m=0.024, grip_depth_m=0.020,
                 notes="pinch the black grip on the carrier handle (24 mm across X) and pull along +Y 300 mm to withdraw the "
                       "stage (vacuum off / vented first); push back until the cap seats on the flange to insert.")
    # sample place sites on the stage (frames move with the carrier; lab poses in the README are for 'withdrawn')
    a.affordance(car, "hemi_lower", pos=(0, 0, Z_FLAT), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes="densetone (variant shape=hemisphere) LOWER half: flat face UP (asset flipped 180 deg about X), dome into "
                       "the 20 mm cradle hole; this frame = flat-face centre. Then the TPS sensor lies on it (6.6 mm radius).")
    a.affordance(car, "hemi_upper", pos=(0, 0, Z_FLAT + 0.0002), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes="densetone hemisphere UPPER half: flat face DOWN on the TPS sensor (densetone origin = flat-face centre, "
                       "yaw free). Sandwich: hemi_lower / sensor (0.2 mm) / hemi_upper (Thermtest TPS method).")
    a.affordance(car, "slab_sample", pos=(0, 0, ST_Z1), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes="alternative: 40 x 40 x 14 mm slab sample (STF-1000 max) on the stage between the side walls "
                       "(34 mm free between walls: a 40 mm slab rests on the walls' tops, 3 mm above the stage).")

    # ================================================================== hoses (visual only) to chiller_cw5200
    # Smooth swept tubes (one mesh per hose). Route (lab frame, estimate; room-cleanup review A029/A033, 2026-11-12):
    # off the STF cap barbs toward lab -y, arc down and west north of the gas control unit (lab y > 3.76), lie on
    # the bench top in the 96 mm strip west of the control box, run north to the back of bench_mobile_1, drape over
    # its west edge behind the chiller (lab y ~4.38, wall 4.45) and come back south onto the chiller's rear barbs
    # (chiller_cw5200 at (-0.998, 3.992) yaw -90: outlet lab (-1.048, 4.282..4.312, 0.365), inlet (-1.088, ...)).
    # Supply (chiller outlet) -> STF 'in' (blue); STF 'out' (clear) -> chiller inlet. Clear of the bench top, the
    # chiller cabinet and the gas control unit by >= 2 mm (checked below). Replaces the straight cylinder segments
    # that cut through the bench top (A033) and the chiller cabinet (A029).
    POSE = (-0.494, 4.125, 0.858)                    # placement.json, yaw 180: asset = (x0 - lx, y0 - ly, lz - z0)
    HOSE_R = 0.006                                    # 12 mm OD PVC hose on the 10 mm barbs (estimate)
    def lab2a(p):
        return np.array([POSE[0] - p[0], POSE[1] - p[1], p[2] - POSE[2]], float)
    zb_top = 0.858 + HOSE_R + 0.0025                  # hose centre lying on the bench top (lab z), 1-2.5 mm gap
    cy_barb = Y_CAP0 + 0.0005 + CAP_T                 # cap outer face (asset y); the barbs run 25 mm beyond it
    Y_BARB_TIP = 4.3135                               # hose end 1.5 mm off the chiller barb tips (lab y 4.312; the
                                                      # sleeve over the barb sits in the 0.14 m gap to the wall)
    HOSES = {
        "in": ("hose_blue", 0.022, [(-0.516, 3.772, 1.300), (-0.530, 3.762, 1.268), (-0.570, 3.770, 1.200),
                                    (-0.640, 3.778, 1.080), (-0.705, 3.786, 0.950), (-0.742, 3.800, zb_top + 0.012),
                                    (-0.752, 3.840, zb_top), (-0.754, 3.950, zb_top), (-0.754, 4.250, zb_top),
                                    (-0.758, 4.355, zb_top), (-0.774, 4.372, zb_top + 0.001),
                                    (-0.788, 4.375, zb_top + 0.001), (-0.799, 4.375, 0.858),
                                    (-0.806, 4.375, 0.830), (-0.811, 4.375, 0.770), (-0.818, 4.374, 0.600),
                                    (-0.840, 4.372, 0.450), (-0.900, 4.370, 0.385), (-0.985, 4.368, 0.368),
                                    (-1.035, 4.360, 0.366), (-1.048, 4.338, 0.365)], (-1.048, Y_BARB_TIP, 0.365)),
        "out": ("hose_clear", -0.022, [(-0.472, 3.786, 1.300), (-0.482, 3.782, 1.270), (-0.520, 3.788, 1.210),
                                     (-0.580, 3.793, 1.130), (-0.650, 3.798, 1.010), (-0.712, 3.806, 0.900),
                                     (-0.730, 3.825, zb_top + 0.006), (-0.737, 3.860, zb_top), (-0.739, 3.950, zb_top),
                                     (-0.739, 4.250, zb_top), (-0.742, 4.368, zb_top), (-0.760, 4.387, zb_top + 0.001),
                                     (-0.788, 4.390, zb_top + 0.001), (-0.799, 4.390, 0.858),
                                     (-0.805, 4.390, 0.830), (-0.808, 4.390, 0.770), (-0.806, 4.389, 0.610),
                                     (-0.828, 4.387, 0.450), (-0.890, 4.386, 0.380), (-0.990, 4.385, 0.368),
                                     (-1.070, 4.380, 0.366), (-1.088, 4.350, 0.365)], (-1.088, Y_BARB_TIP, 0.365)),
    }

    def catmull(P, step=0.006):
        """centripetal Catmull-Rom through P (end tangents by reflection), resampled every ~step m"""
        P = np.asarray(P, float)
        P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        out = []
        for i in range(1, len(P) - 2):
            p0, p1, p2, p3 = P[i - 1:i + 3]
            t0 = 0.0
            t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5
            t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
            t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
            n = max(2, int(np.linalg.norm(p2 - p1) / step))
            for t in np.linspace(t1, t2, n, endpoint=False):
                a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
                a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
                a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
                b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
                b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
                out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        out.append(P[-2])
        return np.array(out)

    def tube(C, r, nseg=14):
        """closed swept tube along centreline C (parallel-transport frames), smooth vertex normals, end caps"""
        T = np.gradient(C, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        u = np.cross(T[0], (0, 0, 1) if abs(T[0][2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        V, N, F = [], [], []
        for i, (c, t) in enumerate(zip(C, T)):
            if i:
                u = u - np.dot(u, t) * t
                u /= np.linalg.norm(u)
            w = np.cross(t, u)
            for k in range(nseg):
                ang = 2 * math.pi * k / nseg
                d = math.cos(ang) * u + math.sin(ang) * w
                V.append(c + r * d)
                N.append(d)
        n = len(C)
        for i in range(n - 1):
            for k in range(nseg):
                a0, a1 = i * nseg + k, i * nseg + (k + 1) % nseg
                F += [(a0, a1, a1 + nseg), (a0, a1 + nseg, a0 + nseg)]
        c0, c1 = len(V), len(V) + 1
        V += [C[0], C[-1]]
        N += [-T[0], T[-1]]
        for k in range(nseg):
            k2 = (k + 1) % nseg
            F.append((c0, k2, k))
            F.append((c1, (n - 1) * nseg + k, (n - 1) * nseg + k2))
        V, N, F = np.array(V), np.array(N), np.array(F, int)
        import trimesh
        if trimesh.Trimesh(V, F, process=False).volume < 0:
            F = F[:, ::-1]
        return V, N, F

    def box_clear(P, lo, hi):
        """distance from points P to an axis-aligned box (0 inside)"""
        d = np.maximum(np.maximum(np.asarray(lo) - P, P - np.asarray(hi)), 0.0)
        return np.linalg.norm(d, axis=1)

    lines, verts = {}, {}
    for nm, (mat, xo, pts_lab, end_lab) in HOSES.items():
        start = [(xo, cy_barb + 0.012, Z_SEAM + 0.025), (xo, cy_barb + 0.030, Z_SEAM + 0.025)]   # over the cap barb
        C = catmull(start + [lab2a(p) for p in pts_lab] + [lab2a(end_lab)])
        # no spline sag into the bench top: lift points over the top's footprint to the resting height
        over = (POSE[0] - C[:, 0] > -0.785 - HOSE_R) & (POSE[1] - C[:, 1] > 3.642) & (POSE[1] - C[:, 1] < 4.408)
        C[over, 2] = np.maximum(C[over, 2], zb_top - POSE[2])
        lines[nm] = C
        V, N, F = tube(C, HOSE_R)
        verts[nm] = V
        body.mesh(f"hose_{nm}", V, F, mat, collision=False, mass=False, normals=N)
    # clearance checks (lab frame; neighbours from the composed stage, 2026-11-12)
    lab = {k: np.column_stack([POSE[0] - C[:, 0], POSE[1] - C[:, 1], C[:, 2] + POSE[2]]) for k, C in lines.items()}
    for nm, P in lab.items():
        for what, lo, hi, need in (("bench_mobile_1 top", (-0.785, 3.642, 0.833), (1.043, 4.408, 0.858), 0.001),
                                   ("chiller cabinet", (-1.143, 3.702, 0.012), (-0.853, 4.282, 0.405), 0.002),
                                   ("gas_control_unit_benchw", (-0.55, 3.64, 0.859), (-0.25, 3.76, 1.103), 0.002),
                                   ("furnace control box", (-0.689, 3.96, 0.858), (-0.304, 4.34, 1.083), 0.002),
                                   ("carrier rail", (-0.489, 3.445, 1.12), (-0.459, 3.90, 1.148), 0.002)):
            dc = box_clear(P, lo, hi)
            dmin = float(dc.min()) - HOSE_R
            assert dmin >= need, f"hose_{nm} clips {what} ({dmin * 1000:.1f} mm at lab {np.round(P[dc.argmin()], 3)})"
    for nm, V in verts.items():          # end-on at the barbs: test the tube surface itself (>= 0.5 mm off the barbs)
        Vl = np.column_stack([POSE[0] - V[:, 0], POSE[1] - V[:, 1], V[:, 2] + POSE[2]])
        dmin = float(box_clear(Vl, (-1.093, 4.282, 0.360), (-1.043, 4.312, 0.370)).min())
        assert dmin >= 0.0005, f"hose_{nm} clips the chiller barbs ({dmin * 1000:.1f} mm)"
    dd = np.linalg.norm(lab["in"][:, None, :] - lab["out"][None, :, :], axis=2).min() - 2 * HOSE_R
    assert dd >= 0.002, f"hoses touch ({dd * 1000:.1f} mm)"

    # ================================================================== machine state
    Bo, Fl, St = Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.String
    a.state_attr("carrier_friction_n", Fl, 3.0, "carrier slide Coulomb friction (N): O-ring in the tube end + rail "
                 "(estimate ~ 0.2 x 1.42 kg x g); behaviour law on carrier_slide's drive (assets/equipment/_lib/coulomb.py)")
    a.state_attr("carrier_presliding_m", Fl, 0.001, "carrier slide friction stick zone (m)")
    a.state_attr("power", Bo, False, "follows the rocker (read-only)")
    a.state_attr("setpoint_c", Fl, 25.0, "controller setpoint, RT-1000 C (STF-1000 limit; the TS1 itself is 1200 C); writable / keys")
    a.state_attr("tube_temp_c", Fl, 25.0, "work-tube / sample-zone temperature (C)")
    a.state_attr("sample_temp_c", Fl, 25.0, "sample temperature (lags the tube)")
    a.state_attr("heater_on", Bo, False, "element power enabled (power, lid closed + latched, coolant ok, no trip)")
    a.state_attr("element_power_w", Fl, 0.0, "element power (W), 750 W max (data sheet)")
    a.state_attr("output_pct", Fl, 0.0, "controller output %")
    a.state_attr("lid_open", Bo, False, "split body open (> 2 deg) (read-only)")
    a.state_attr("latched", Bo, True, "both toggle latches closed (read-only)")
    a.state_attr("carrier_inserted", Bo, True, "sample carrier seated on the flange (< 2 mm) (read-only)")
    a.state_attr("coolant_ok", Bo, True, "INPUT: chilled water flowing at 10-20 C (wire chiller_cw5200 exowatt:supply_ok here)")
    a.state_attr("coolant_trip", Bo, False, "latched trip after a coolant loss while heating; cleared by command 'reset'")
    a.state_attr("heat_to_coolant_w", Fl, 0.0, "heat carried away by the STF water-cooled flange (W): feed chiller heat_load_w")
    a.state_attr("vacuum_pump_on", Bo, False, "INPUT: STF vacuum pump on (writable)")
    a.state_attr("gas_valve_open", Bo, False, "INPUT: inert-gas backfill valve open (writable)")
    a.state_attr("vacuum_mbar", Fl, 1013.0, "tube pressure (mbar)")
    a.state_attr("state", St, "off", "off | idle | heating | holding | interlock | coolant_trip")
    a.state_attr("display", St, "", "controller display text")
    a.state_attr("command", St, "", "write 'reset' to clear a coolant trip")
    a.state_attr("ambient_c", Fl, 25.0, "room temperature (C); writable")
    a.state_attr("time_scale", Fl, 1.0, "thermal time per physics second (validation / fast-forward); writable")
    _scratch_overrides(a)
    r = a.save(dims_m=(CB_X1 - CB_X0 + 0.04, BY + 0.70, Z_TOP), extra=dict(
        rocker_stop_on_rad=-2 * phc, lid_open_rad=-LID_OPEN, latch_open_rad=lat_open["l"], carrier_stroke_m=STROKE_C,
        key_stroke_m=STROKE, max_power_w=750.0, heat_up_min_to_1100c=99.0, furnace_mass_kg=M_FURNACE))
    print(f"total {r['mass']:.2f} kg; lid strut torque {T_STRUT:.2f} N m vs gravity {g_torque:.2f}; latch open "
          f"{math.degrees(lat_open['l']):.1f} deg; rocker {math.degrees(phc):.1f} deg")


def build_with_sample():
    """Composition: the furnace + a densetone hemisphere pair (variant size=d25, shape=hemisphere) on the stage around
    the TPS sensor, carrier inserted (frame = furnace frame)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    here = Path(__file__).resolve().parent
    name = f"{ID}_with_sample"
    st = Usd.Stage.CreateNew(str(here / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    p = st.DefinePrim(f"/{name}/{ID}")
    p.GetReferences().AddReference(f"./{ID}.usda")
    z_flat = Z_SEAM - 0.015 + math.sqrt(0.0127**2 - 0.010**2)
    for nm, z, flip in (("densetone_lower", z_flat + 0.0003, True), ("densetone_upper", z_flat + 0.0006, False)):
        b = st.DefinePrim(f"/{name}/{nm}")
        b.GetReferences().AddReference("../densetone/densetone.usda")
        vs = b.GetVariantSets()
        vs.GetVariantSet("size").SetVariantSelection("d25")
        vs.GetVariantSet("shape").SetVariantSelection("hemisphere")
        x = UsdGeom.Xformable(b)
        x.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        if flip:
            x.AddOrientOp().Set(Gf.Quatf(0, 1, 0, 0))       # 180 deg about X: flat face up, dome in the cradle
    st.GetRootLayer().documentation = ("furnace_tube_carbolite + a d25 densetone hemisphere pair sandwiching the TPS sensor "
                                       "on the STF stage (carrier inserted). Generated by build_furnace_tube_carbolite.py.")
    st.GetRootLayer().Save()


if __name__ == "__main__":
    main()
    if not XP_VAR and ID == "furnace_tube_carbolite":
        build_with_sample()
