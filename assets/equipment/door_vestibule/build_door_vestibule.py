#!/usr/bin/env python3
"""Build door_vestibule.usda: the hinged hollow-metal door between the lab's vestibule and the tiled
corridor south of it (lab-world id door_vestibule).

ONLY THE FRAME WAS SCANNED. The leaf and all hardware (hinges, closer, lever lock, strike) are
ASSUMPTIONS agreed with lab-world (README "What is measured and what is assumed").

Asset frame (agreed with lab-world): origin = centre of the opening, on the local floor, AT THE DOOR
STOP FACE (the face the closed leaf rests on); +X = push / opening direction = lab -y (south, into the
corridor); +Y = lab +x (east, latch jamb); +Z up. lab-world places it at lab (-0.67, -2.941, -0.035),
yaw -90 deg.

Bodies (siblings, plain USD Physics joints, collisionEnabled, no limits):
  frame  16 ga double-rabbet HM frame + collision proxy of the corridor west wall (open stop), fixed to
         the world by joints/frame_to_wall (body0 = the non-rigid Xform /door_vestibule/wall_anchor,
         so the anchor follows lab-world's placement)
  leaf   1-3/4 in 18 ga honeycomb HM leaf, cavities for the 2-1/8 in cross bore + 1 in edge bore,
         stop blocks of the lock chassis, latch faceplate lips; carries the closer body
  lever  both levers + spindle + retractor cam + stop tab (cylindrical passage lock, one rigid body)
  latch  latch bolt (bevelled convex head) + collar + tail bar + tail plate
Joints:
  hinge  revolute, vertical pin axis (0,0,-1) (opening positive), closer = angular spring-damper drive
  lever  revolute about the through-door axis +X (lever down positive), return spring drive
  latch  prismatic along +Y (out of the leaf edge positive), latch spring drive
  lever -> latch by CONTACT (cam pushes the tail plate), latch -> strike by CONTACT (bevel, pocket)

  uv run python assets/equipment/door_vestibule/build_door_vestibule.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, _to_vt  # noqa: E402

ID = "door_vestibule"
IN = 0.0254
D2R = math.pi / 180.0

# ---------------------------------------------------------------------------------- local material
# Lubricated latch bolt / retractor (cast brass bolt, greased): density brass 8500 (ASM); friction
# "min" combine so a greased bolt on a plated strike / the cam on the tail plate uses 0.15
# (ETB: lubricated metal-on-metal 0.1-0.2; estimate inside that range).
M.MATERIALS["latch_brass_lubed"] = dict(
    density=8500.0, mu_s=0.15, mu_d=0.12, e=0.3, fcomb="min", rcomb="min",
    color=(0.75, 0.74, 0.70), rough=0.3, metal=1.0, src=["ASM", "ETB", "EST"],
    notes="greased brass latch bolt and tail (door_vestibule build script): ETB lubricated metals "
          "0.1-0.2, 0.15 used with combine=min so the bolt/strike and cam/tail pairs see it")

# Painted gypsum wall (proxy of lab-world's corridor_west wall): friction 0.5 (painted surface vs
# metal, ETB class 0.4-0.6), restitution 0.15 (a soft gypsum skin absorbs impacts; estimate, GOLD
# lists wood ~0.5 as the upper bound for building materials). Collision-only, no mass.
M.MATERIALS["drywall_paint"] = dict(
    density=700.0, mu_s=0.5, mu_d=0.45, e=0.15, fcomb="average", rcomb="min",
    color=(0.86, 0.86, 0.85), rough=0.9, metal=0.0, src=["ETB", "GOLD", "EST"],
    notes="painted gypsum board (wall proxy only): estimate")

# ---------------------------------------------------------------------------------- dimensions
# Opening (nominal): 42 x 88 in (README: width from the 1.04 m stop-to-stop measurement, height from
# the scanned head rebate / stop vs the local floor).
W_OPEN = 42 * IN                    # rebate to rebate (SDI opening width)
H_OPEN = 88 * IN                    # floor to head rebate
STOP_H = 0.625 * IN                 # 5/8 in stop height (SDI / ANSI A250.8 HM frames)
REB_DOOR = 1.9375 * IN              # door-side rabbet for a 1-3/4 in door (SDI)
REB_OPP = 2.0 * IN                  # opposite rabbet
THROAT = 6.75 * IN                  # 6-3/4 in double-rabbet throat = 0.17 m wall (shell: -2.82 / -2.99)
FACE = 2.0 * IN                     # frame face width
RETURN = 0.5 * IN                   # face return (backbend)
GA16 = 0.0598 * IN                  # 16 ga steel 1.519 mm (frame)
GA18 = 0.0478 * IN                  # 18 ga steel 1.214 mm (leaf skins)
GA7 = 0.1793 * IN                   # 7 ga hinge reinforcement
GA12 = 0.1046 * IN                  # 12 ga closer reinforcement (frame head)
GA14 = 0.0747 * IN                  # 14 ga closer reinforcement (leaf)
X_S = REB_DOOR                      # frame south (corridor) face plane, asset X
X_N = X_S - THROAT                  # frame north (vestibule) face plane
X_STOP_N = X_N + REB_OPP            # stop spans X [X_STOP_N, 0]
Y_REB = W_OPEN / 2                  # rebate (soffit) face |Y|
Y_STOP = Y_REB - STOP_H             # stop face |Y|
Y_OUT = Y_REB + FACE                # frame outer edge |Y|
Z_STOP = H_OPEN - STOP_H            # head stop underside
Z_TOP = H_OPEN + FACE               # frame top

T = 1.75 * IN                       # leaf thickness
CLR = 0.125 * IN                    # 1/8 in head / edge clearance
UNDERCUT = 0.75 * IN                # 3/4 in undercut
LY = Y_REB - CLR                    # leaf half width (latch edge at +LY, hinge edge at -LY)
LZ0, LZ1 = UNDERCUT, H_OPEN - CLR   # leaf bottom / top
LW, LH = 2 * LY, LZ1 - LZ0

PIN = np.array([T + 0.25 * IN, -Y_REB + 0.0016, 0.0])   # hinge pin axis (X, Y); knuckle on the swing face
HINGE_H = 4.5 * IN
HINGE_Z = [0.31115, None, H_OPEN - 5 * IN - HINGE_H / 2]  # SDI: bottom 10 in to hinge bottom, top 5 in below rebate
HINGE_Z[1] = (HINGE_Z[0] + HINGE_Z[2]) / 2

ZC = 38 * IN                        # lock centreline above the floor (SDI standard lock height)
BACKSET = 2.75 * IN
YC = LY - BACKSET                   # lock (spindle) axis Y
XC = T / 2                          # leaf mid-thickness
R_CROSS = 0.027                     # 2-1/8 in cross bore -> 54 mm square cavity (half 27 mm)
R_EDGE = 0.0127                     # 1 in edge bore -> 25.4 mm square cavity
EB_X0, EB_X1 = XC - R_EDGE, XC + R_EDGE

# latch (q = 0: fully out against the collar stop; q < 0 retracting)
THROW = 0.5 * IN
BOLT_X0, BOLT_X1 = XC - 0.3125 * IN, XC + 0.3125 * IN    # 5/8 in thick bolt
BOLT_HZ = 0.010                     # bolt half height (20 mm)
Y_TIP = LY + THROW
BEVEL_H, BEVEL_B = 0.012, 0.011     # bevel: retraction 12 mm over 11 mm of closing travel (on the -X face)
LIP_T = 0.003                       # faceplate lip thickness (Y)
COLLAR_T = 0.003
Y_COLLAR1 = LY - LIP_T              # collar front face (touches the lips at q = 0)
Y_COLLAR0 = Y_COLLAR1 - COLLAR_T
CAM_R, CAM_RAD, CAM_X = 0.018, 0.003, 0.007   # retractor cam: tip at 18 mm, 3 mm radius, at X 4..10 mm
CAM_GAP = 0.0005
PLATE_Y1 = YC - CAM_RAD - CAM_GAP   # tail plate face (+Y) at q = 0
PLATE_Y0 = PLATE_Y1 - 0.003
TAB_X0, TAB_X1 = 0.028, 0.038       # lever stop tab / chassis stop blocks (X band)
FULL_TURN = 45.0 * D2R

# strike pocket (latch jamb rebate face), from the agreed functional design
POCKET_X0, POCKET_X1 = 0.010, 0.034
POCKET_HZ = 0.0125
POCKET_D = 0.016

# corridor west wall (lab-world shell corridor_west: +x face x = -1.33, 0.12 thick, y -2.99..-4.44)
PLACE = dict(x=-0.67, y=-(2.99 - REB_DOOR), z=-0.035, yaw_deg=-90.0)   # lab placement of the origin
WALL_Y = -1.33 - PLACE["x"]                     # asset Y of the wall face (-0.66)
WALL_X1 = -(-4.44 - PLACE["y"])                 # corridor end wall face y -4.44 -> asset X

# drives
CLOSER_K = 7.00            # N*m/rad
CLOSER_TARGET = -1.20      # rad (past closed: preload 8.4 N*m at closed; D6 twist error must stay < pi)
CLOSER_C = 70.0            # N*m*s/rad sweep damping (closing); behaviour switches check valve / backcheck / latch speed
LEVER_K, LEVER_TARGET, LEVER_C = 0.80, -1.50, 0.03
LATCH_K, LATCH_TARGET, LATCH_C = 200.0, 0.040, 0.5

COL_FRAME = (0x59 / 255, 0x5D / 255, 0x60 / 255)    # #595d60 scan median of the frame head
# painted hollow-metal steel: physics of steel_powdercoat, colour of the scanned frame (leaf: same, assumed)
M.MATERIALS["steel_hm_paint"] = dict(M.MATERIALS["steel_powdercoat"], color=COL_FRAME, rough=0.5,
                                     notes="steel_powdercoat physics; colour #595d60 = scan median of the frame head")


def bx(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return dict(size=tuple(hi - lo), center=tuple((lo + hi) / 2))


def rot_about_pin(P, th):
    """rotate asset points (N,3) about the hinge pin by opening angle th (axis -Z)."""
    c, s = math.cos(th), math.sin(th)
    d = P[:, :2] - PIN[:2]
    x = d[:, 0] * c + d[:, 1] * s
    y = -d[:, 0] * s + d[:, 1] * c
    return np.c_[x + PIN[0], y + PIN[1], P[:, 2]]


# ---------------------------------------------------------------------------------- asset
SOURCES = [
    "lab-world shell survey docs/equipment/zones/shell.json door_vestibule + scenes/lab/data/shell.json "
    "(frame jambs x -1.19/-0.15, head z 2.174, wall faces -2.82/-2.99, corridor walls x -1.33/-0.16)",
    "scan re-measurement by this build's author (README: head rebate z 2.185, stop ~2.14, floor -0.082)",
    "2010 ADA Standards 404.2.7, 404.2.8.1, 404.2.9, 309.4 (sources/ada_2010_extract.txt)",
    "SDI / ANSI A250.8 hollow-metal conventions: 5/8 in stop, 1-15/16 in door rabbet, 2 in face, "
    "1/8 in clearances, 3/4 in undercut, 38 in lock height, hinge locations (inferred, not fetched)",
    "LCN 4040XP class surface closer, Schlage ND / Sargent 10-line class cylindrical lock (assumed, not fetched)",
]
a = Asset(ID, name="Vestibule-to-corridor hollow-metal door (frame scanned; leaf + hardware assumed)",
          make="generic hollow-metal door + frame (SDI / ANSI A250.8 class)",
          model="42 x 88 in, 1-3/4 in 18 ga honeycomb leaf, 6-3/4 in 16 ga double-rabbet frame, "
                "3 x 4.5 in butt hinges, LCN 4040XP-class closer, ND-class passage lever lock",
          identified="generic", sources=SOURCES, custom_or_off_the_shelf="off_the_shelf",
          notes="Frame measured from the scan; NO LEAF WAS SCANNED: leaf, hinge side, swing, hardware "
                "and closer are assumptions agreed with lab-world (see README).")
FRAME_M = "steel_hm_paint"

# root of the asset: the wall anchor (static frame for the fixed joint)
anchor = UsdGeom.Xform.Define(a.stage, f"/{ID}/wall_anchor")
anchor.GetPrim().SetDocumentation("Non-rigid anchor: body0 of joints/frame_to_wall. Follows the asset "
                                  "placement, so the frame is fixed to the world where lab-world puts it.")


def M_(link, name, key, **kw):
    """box helper binding the named look; physics material of `key`."""
    return link.box(name, mat=key, **kw)


# ---------------------------------------------------------------------------------- frame body
frame = a.link("frame")
FX = [(X_N, X_STOP_N, Y_REB), (X_STOP_N, 0.0, Y_STOP), (0.0, X_S, Y_REB)]    # (x0, x1, soffit |Y|)
for side, sgn in (("w", -1), ("e", 1)):
    for i, (x0, x1, ys) in enumerate(FX):
        ylo, yhi = sorted((sgn * ys, sgn * Y_OUT))
        if side == "e" and i == 2:   # door rebate of the latch jamb: strike pocket (real hole)
            z0, z1 = ZC - POCKET_HZ, ZC + POCKET_HZ
            frame.box("jamb_e_reb_lo", **bx((x0, ylo, 0), (x1, yhi, z0)), mat=FRAME_M, mass=False)
            frame.box("jamb_e_reb_hi", **bx((x0, ylo, z1), (x1, yhi, Z_TOP)), mat=FRAME_M, mass=False)
            frame.box("strike_back", **bx((x0, ylo, z0), (POCKET_X0, yhi, z1)), mat=FRAME_M, mass=False)
            frame.box("strike_lip", **bx((POCKET_X1, ylo, z0), (x1, yhi, z1)), mat=FRAME_M, mass=False)
            frame.box("strike_floor", **bx((POCKET_X0, Y_REB + POCKET_D, z0), (POCKET_X1, yhi, z1)),
                      mat=FRAME_M, mass=False)
        else:
            frame.box(f"jamb_{side}_{i}", **bx((x0, ylo, 0), (x1, yhi, Z_TOP)), mat=FRAME_M, mass=False)
for i, (x0, x1, ys) in enumerate(FX):
    zs = Z_STOP if i == 1 else H_OPEN
    frame.box(f"head_{i}", **bx((x0, -Y_OUT, zs), (x1, Y_OUT, Z_TOP)), mat=FRAME_M, mass=False)
# strike plate (visual) on the latch-jamb rebate face, ASA 4-7/8 x 1-1/4 in, with its opening
frame.box("strike_plate_lo", **bx((0.0015, Y_REB - 0.0012, ZC - 2.4375 * IN), (X_S - 0.0015, Y_REB, ZC - POCKET_HZ)),
          mat="stainless_304", collision=False, mass=False)
frame.box("strike_plate_hi", **bx((0.0015, Y_REB - 0.0012, ZC + POCKET_HZ), (X_S - 0.0015, Y_REB, ZC + 2.4375 * IN)),
          mat="stainless_304", collision=False, mass=False)
# corridor west wall proxy (lab-world shell corridor_west, collision only): the open stop
# under /door_vestibule/standalone_only (static, not part of the frame body): lab-world deactivates it in
# the lab, where its corridor_west wall is the real stop (CONVENTIONS 'standalone-only scaffolding')
a.standalone_box("proxy_corridor_west_wall", mat="drywall_paint",
                 notes="proxy of lab-world shell corridor_west (x = -1.33): the leaf's open stop",
                 **bx((X_S, WALL_Y - 0.12, 0.0), (WALL_X1, WALL_Y, 2.6)))
# frame hinge leaves + knuckles (visual; the pin is joints/hinge)
for k, zh in enumerate(HINGE_Z):
    frame.cylinder(f"knuckle_{k}", 0.0075, HINGE_H / 2, (PIN[0], PIN[1], zh + HINGE_H / 4), "stainless_304",
                   collision=False, mass=False)
    frame.box(f"hinge_leaf_f_{k}", **bx((PIN[0] - 0.0035, -Y_REB - 0.0015, zh - HINGE_H / 2),
                                         (PIN[0] - 0.0005, PIN[1], zh + HINGE_H / 2)),
              mat="stainless_304", collision=False, mass=False)
# frame mass: developed 16 ga profile x length + reinforcements (README table)
profile_len = 2 * FACE + 2 * RETURN + REB_DOOR + REB_OPP + 2 * STOP_H + (THROAT - REB_DOOR - REB_OPP)
jamb_len, head_len = Z_TOP, W_OPEN + 2 * FACE
rho = M.get("steel_powdercoat")["density"]
m_jamb = profile_len * jamb_len * GA16 * rho
m_head = profile_len * head_len * GA16 * rho
xmid = (X_N + X_S) / 2
frame.mass_part("jamb_w_16ga", m_jamb, (xmid, -(Y_REB + FACE / 2), Z_TOP / 2), size=(THROAT, FACE, Z_TOP))
frame.mass_part("jamb_e_16ga", m_jamb, (xmid, Y_REB + FACE / 2, Z_TOP / 2), size=(THROAT, FACE, Z_TOP))
frame.mass_part("head_16ga", m_head, (xmid, 0, H_OPEN + FACE / 2), size=(THROAT, 2 * Y_OUT, FACE))
m_hrf = 3 * (10 * IN) * (1.25 * IN) * GA7 * rho
frame.mass_part("hinge_reinf_7ga", m_hrf, (X_S / 2, -Y_REB - 0.01, 1.18), size=(0.03, 0.02, 1.8))
m_crf = (18 * IN) * (1.5 * IN) * GA12 * rho
frame.mass_part("closer_reinf_12ga", m_crf, (X_STOP_N / 2, -0.3, H_OPEN + 0.02), size=(0.04, 0.46, 0.02))
frame.mass_part("anchors_strike_reinf", 0.90, (xmid, 0, 1.0), size=(THROAT, 2 * Y_OUT, 2.0))  # estimate
frame.mass_part("hinge_leaves_frame", 3 * 0.20, (PIN[0], -Y_REB - 0.01, 1.18), size=(0.01, 0.03, 1.8))
frame.mass_part("strike_plate", 0.08, (X_S / 2, Y_REB, ZC), size=(0.03, 0.005, 0.12))

# ---------------------------------------------------------------------------------- leaf body
leaf = a.link("leaf", pos=(PIN[0], PIN[1], 1.12))
L = FRAME_M
cz0, cz1 = ZC - R_CROSS, ZC + R_CROSS
ez0, ez1 = ZC - R_EDGE, ZC + R_EDGE
cy0, cy1 = YC - R_CROSS, YC + R_CROSS
parts = [
    ("leaf_lower", (0, -LY, LZ0), (T, LY, cz0)),
    ("leaf_upper", (0, -LY, cz1), (T, LY, LZ1)),
    ("leaf_mid_hinge", (0, -LY, cz0), (T, cy0, cz1)),
    ("leaf_mid_latch_lo", (0, cy1, cz0), (T, LY, ez0)),
    ("leaf_mid_latch_hi", (0, cy1, ez1), (T, LY, cz1)),
    ("leaf_edgebore_n", (0, cy1, ez0), (EB_X0, LY, ez1)),
    ("leaf_edgebore_s", (EB_X1, cy1, ez0), (T, LY, ez1)),
]
for nm, lo, hi in parts:
    leaf.box(nm, **bx(lo, hi), mat=L, mass=False)
# lock chassis parts that are fixed to the leaf (collision, inside the bores)
leaf.box("faceplate_lip_hi", **bx((EB_X0, LY - LIP_T, ZC + BOLT_HZ + 0.0005), (EB_X1, LY, ez1)),
         mat="stainless_304", mass=False)
leaf.box("faceplate_lip_lo", **bx((EB_X0, LY - LIP_T, ez0), (EB_X1, LY, ZC - BOLT_HZ - 0.0005)),
         mat="stainless_304", mass=False)
leaf.box("latch_back_stop", **bx((EB_X0, Y_COLLAR0 - THROW - 0.004, ez0), (EB_X1, Y_COLLAR0 - THROW, ZC - 0.007)),
         mat="stainless_304", mass=False)
# lever stop blocks of the chassis (rest stop at 0, full-turn stop at 45 deg), X band [TAB_X0, TAB_X1]


def chassis_block(name, phi, ylo, yhi):
    loc = np.array([(ylo + yhi) / 2, -0.014])           # (Y, Z) in the tab frame, rotated by phi about +X
    c, s = math.cos(phi), math.sin(phi)
    yz = np.array([loc[0] * c - loc[1] * s, loc[0] * s + loc[1] * c])
    leaf.box(name, size=((TAB_X1 - TAB_X0), yhi - ylo, 0.012), center=((TAB_X0 + TAB_X1) / 2, YC + yz[0], ZC + yz[1]),
             rot_deg=(math.degrees(phi), 0, 0), mat="latch_brass_lubed", mass=False)


chassis_block("chassis_rest_stop", 0.0, -0.009, -0.003)
chassis_block("chassis_full_turn_stop", FULL_TURN, 0.003, 0.009)
# roses (visual), latch faceplate (visual), hinge leaves (visual), closer (visual + collision)
for nm, x0, x1 in (("rose_push", -0.008, 0.0), ("rose_pull", T, T + 0.008)):
    leaf.cylinder(nm, 0.0335, x1 - x0, ((x0 + x1) / 2, YC, ZC), "stainless_304", axis="X", collision=False, mass=False)
leaf.box("faceplate_hi", **bx((EB_X0 - 0.0005, LY - 0.0001, ez1), (EB_X1 + 0.0005, LY + 0.001, ZC + 1.125 * IN)),
         mat="stainless_304", collision=False, mass=False)
leaf.box("faceplate_lo", **bx((EB_X0 - 0.0005, LY - 0.0001, ZC - 1.125 * IN), (EB_X1 + 0.0005, LY + 0.001, ez0)),
         mat="stainless_304", collision=False, mass=False)
for k, zh in enumerate(HINGE_Z):
    leaf.cylinder(f"knuckle_{k}", 0.0075, HINGE_H / 2, (PIN[0], PIN[1], zh - HINGE_H / 4), "stainless_304",
                  collision=False, mass=False)
    leaf.box(f"hinge_leaf_d_{k}", **bx((T - 0.0001, -LY - 0.0002, zh - HINGE_H / 2), (T + 0.003, -LY + 0.050, zh + HINGE_H / 2)),
             mat="stainless_304", collision=False, mass=False)
CLOSER = dict(x0=-0.055, x1=0.0, y0=-0.48, y1=-0.18, z0=2.100, z1=2.165)   # LCN 4040XP-class PA body (estimate)
leaf.box("closer_body", **bx((CLOSER["x0"], CLOSER["y0"], CLOSER["z0"]), (CLOSER["x1"] - 0.0005, CLOSER["y1"], CLOSER["z1"])),
         mat="stainless_304", mass=False)
# leaf mass (README table): 18 ga skins + edge returns, 16 ga top/bottom channels, kraft honeycomb, glue,
# 7 ga hinge reinforcements, lock / closer reinforcement, hardware fixed to the leaf
lc = np.array([T / 2, 0.0, (LZ0 + LZ1) / 2])
m_skins = 2 * LW * LH * GA18 * rho
m_edges = 2 * LH * T * GA18 * rho
m_chan = 2 * LW * (T + 2 * 0.5 * IN) * GA16 * rho
m_core = (T - 2 * GA18) * LW * LH * 30.0          # kraft honeycomb ~30 kg/m3 (estimate, 24-40)
LEAF_PARTS = [
    ("skins_18ga", m_skins, lc, (T, LW, LH)),
    ("edge_returns_18ga", m_edges, lc, (T, LW, LH)),
    ("top_bottom_channels_16ga", m_chan, lc, (T, LW, LH)),
    ("honeycomb_core", m_core, lc, (T, LW, LH)),
    ("adhesive", 0.5, lc, (T, LW, LH)),
    ("hinge_reinf_7ga", 3 * (9 * IN) * (1.25 * IN) * GA7 * rho, (T / 2, -LY + 0.02, 1.18), (T, 0.03, 1.8)),
    ("lock_reinf_16ga", 0.25, (T / 2, YC, ZC), (T, 0.1, 0.25)),
    ("closer_reinf_14ga", (18 * IN) * (2.0 * IN) * GA14 * rho, (0.0, -0.33, 2.13), (0.005, 0.46, 0.05)),
    ("hinge_leaves_door", 3 * 0.20, (T, -LY + 0.025, 1.18), (0.003, 0.05, 1.8)),
    ("lock_chassis_roses_latch_case", 0.80, (T / 2, YC + 0.02, ZC), (0.09, 0.08, 0.07)),
    ("closer_body_4040xp", 4.5, ((CLOSER["x0"] + CLOSER["x1"]) / 2, -0.33, 2.13), (0.055, 0.30, 0.065)),
]
for nm, m, com, size in LEAF_PARTS:
    leaf.mass_part(nm, m, com, size=size)
leaf_bare = sum(m for nm, m, *_ in LEAF_PARTS[:8])

# ---------------------------------------------------------------------------------- lever body
lever = a.link("lever", pos=(XC, YC, ZC))
LV = "stainless_304"
lever.cylinder("spindle", 0.006, (T + 0.010) - (-0.010), (XC, YC, ZC), LV, axis="X")
for nm, x0, x1 in (("hub_push", -0.062, -0.010), ("hub_pull", T + 0.010, T + 0.062)):
    lever.cylinder(nm, 0.012, x1 - x0, ((x0 + x1) / 2, YC, ZC), LV, axis="X")
GRIP_X = {"push": -0.0575, "pull": T + 0.0575}
GRIP_R, GRIP_L = 0.0095, 0.115
for side, gx in GRIP_X.items():
    lever.cylinder(f"grip_{side}", GRIP_R, GRIP_L, (gx, YC - GRIP_L / 2, ZC), LV, axis="Y")
    lever.sphere(f"grip_{side}_end", GRIP_R, (gx, YC - GRIP_L, ZC), LV)
lever.capsule("cam", CAM_RAD, CAM_R - 0.004, (CAM_X, YC, ZC + (CAM_R + 0.004) / 2), LV, axis="Z")
lever.box("stop_tab", **bx((TAB_X0, YC - 0.003, ZC - 0.020), (TAB_X1, YC + 0.003, ZC - 0.007)), mat=LV)

# ---------------------------------------------------------------------------------- latch body
latch = a.link("latch", pos=(XC, LY, ZC))
LT = "latch_brass_lubed"
a.material(LT)
# bolt head: prism in (X,Y), bevel on the -X face (leads when the door closes onto the strike)
x0, x1, y0 = BOLT_X0, BOLT_X1, Y_COLLAR1
prof = [(x0, y0), (x1, y0), (x1, Y_TIP), (x0 + BEVEL_B, Y_TIP), (x0, Y_TIP - BEVEL_H)]
P = np.array([(x, y, z) for x, y in prof for z in (ZC - BOLT_HZ, ZC + BOLT_HZ)])
import trimesh  # noqa: E402
hull = trimesh.convex.convex_hull(P)
bc = hull.center_mass
latch.mesh("bolt_head", np.asarray(hull.vertices) - bc, np.asarray(hull.faces), LT, center=tuple(bc))
latch.box("collar", **bx((XC - 0.0107, Y_COLLAR0, ZC - 0.012), (XC + 0.0107, Y_COLLAR1, ZC + 0.012)), mat=LT)
latch.box("tail_bar", **bx((0.014, PLATE_Y0, ZC + 0.007), (0.022, Y_COLLAR0, ZC + 0.011)), mat=LT)
latch.box("tail_plate", **bx((0.003, PLATE_Y0, ZC + 0.007), (0.022, PLATE_Y1, ZC + 0.026)), mat=LT)

# ---------------------------------------------------------------------------------- open stop (geometry)
def leaf_points():
    pts = []
    for x in (0.0, T):
        for y in np.linspace(-LY, LY, 81):
            pts.append((x, y, 1.0))
    return np.array(pts)


def lever_points(phi=0.0):
    pts = []
    for side, gx in GRIP_X.items():
        for y in np.linspace(YC - GRIP_L, YC, 40):
            for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                pts.append((gx + GRIP_R * math.cos(ang), y, ZC + GRIP_R * math.sin(ang)))
        x_end = -0.062 if side == "push" else T + 0.062
        for ang in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            pts.append((x_end, YC + 0.012 * math.cos(ang), ZC + 0.012 * math.sin(ang)))
    P_ = np.array(pts)
    if phi:   # lever rotation about +X through (YC, ZC)
        c, s = math.cos(phi), math.sin(phi)
        dy, dz = P_[:, 1] - YC, P_[:, 2] - ZC
        P_[:, 1], P_[:, 2] = YC + dy * c - dz * s, ZC + dy * s + dz * c
    return P_


def open_stop(pts):
    for th in np.arange(80.0, 180.0, 0.01):
        if rot_about_pin(pts, th * D2R)[:, 1].min() <= WALL_Y:
            return th * D2R
    return math.pi


th_leaf = open_stop(leaf_points())
th_lever = open_stop(lever_points())
th_lever45 = open_stop(lever_points(FULL_TURN))
OPEN_STOP = min(th_leaf, th_lever)
print(f"[door] open stop: leaf corner {math.degrees(th_leaf):.2f} deg, pull lever (rest) "
      f"{math.degrees(th_lever):.2f} deg, pull lever (turned 45) {math.degrees(th_lever45):.2f} deg "
      f"-> stop {math.degrees(OPEN_STOP):.2f} deg")

# ---------------------------------------------------------------------------------- joints
fj = UsdPhysics.FixedJoint.Define(a.stage, f"/{ID}/joints/frame_to_wall")
fj.CreateBody0Rel().SetTargets([anchor.GetPath()])
fj.CreateBody1Rel().SetTargets([frame.path])
fj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
fj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0)); fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
fj.CreateCollisionEnabledAttr(False)
fj.GetPrim().SetCustomDataByKey("exowatt", _to_vt(dict(
    notes="frame anchored in the wall (HM frame wall anchors + base anchors): body0 = the non-rigid Xform "
          "wall_anchor at the asset origin, i.e. the world at the placed pose")))
a.joints.append("joints/frame_to_wall")

a.revolute("hinge", frame, leaf, anchor=(PIN[0], PIN[1], 1.12), axis=(0, 0, -1),
           stop=(0.0, round(OPEN_STOP, 4)), stiffness=CLOSER_K, damping=CLOSER_C, target=CLOSER_TARGET,
           travel_preset=[("lever", round(FULL_TURN, 4))],
           notes="3 x 4.5 in butt hinges, pin 1/4 in off the swing face. Closed stop: leaf push face on the "
                 "5/8 in frame stop (X=0). Open stop: the pull-side lever / leaf meets the corridor west wall "
                 "proxy (lab-world shell corridor_west, x=-1.33). Drive = surface closer: k(target - q) with "
                 f"target {CLOSER_TARGET} rad (8.4 N*m at closed, 19.4 N*m at 90 deg), damping = closing sweep "
                 "valve; behavior_door_vestibule.py switches check valve / backcheck / latch speed.",
           source="ADA 2010 404.2.8.1 / 404.2.9 targets; closer class LCN 4040XP (assumed); see README")
a.revolute("lever", leaf, lever, anchor=(XC, YC, ZC), axis="X", stop=(0.0, round(FULL_TURN, 4)),
           stiffness=LEVER_K, damping=LEVER_C, target=LEVER_TARGET,
           notes="cylindrical passage lock: both levers + spindle one body. Rest stop: stop tab on the "
                 "chassis rest block (0); full-turn stop: tab on the 45 deg block. Return spring "
                 f"k {LEVER_K} N*m/rad toward {LEVER_TARGET} rad (1.2 N*m at rest, 1.83 N*m at full turn).",
           source="estimate (lever return spring of a Grade 1 cylindrical lock; ADA 309.4 5 lbf target)")
a.prismatic("latch", leaf, latch, anchor=(XC, LY, ZC), axis="Y", stop=(-THROW, 0.0),
            stiffness=LATCH_K, damping=LATCH_C, target=LATCH_TARGET,
            notes="1/2 in throw latch bolt. Out stop: collar on the faceplate lips (0); in stop: collar on "
                  "the latch-case back stop (-12.7 mm). Spring 200 N/m toward +40 mm: 8.0 N preload, 10.5 N "
                  "retracted. Retracted by the lever cam (contact, one-directional) or by the strike lip "
                  "riding the bevel.",
            source="estimate (cylindrical latch spring 1.5-2.5 lbf class)")

# ---------------------------------------------------------------------------------- affordances
GRIP_AT = 0.085   # grasp point on the lever bar, from the spindle axis
PRESET = [("lever", round(FULL_TURN, 4))]
OPEN_AT = round(60.0 * D2R, 4)   # "open": 60 deg leaves ~0.9 m clear passage (full swing 93.9 deg)
a.affordance(lever, "lever_push", pos=(GRIP_X["push"], YC - GRIP_AT, ZC), approach=(1, 0, 0), close=(0, 0, 1),
             type="lever", joint="lever", action_dir=(0, 0, -1), grip_width_m=2 * GRIP_R, grip_depth_m=0.045,
             notes="push (vestibule, -X) side lever, points toward the hinge. Grasp the bar ~85 mm from the "
                   "spindle (fingers above/below, 19 mm round, 48 mm free behind it), rotate DOWN 45 deg to the "
                   "full-turn stop: the latch retracts 12.2 mm (clears the strike lip at 9.5 mm). Keep it down "
                   "and push +X to open; release once the door is ajar (> 3 deg).")
a.affordance(lever, "lever_pull", pos=(GRIP_X["pull"], YC - GRIP_AT, ZC), approach=(-1, 0, 0), close=(0, 0, 1),
             type="lever", joint="lever", action_dir=(0, 0, -1), grip_width_m=2 * GRIP_R, grip_depth_m=0.045,
             notes="pull (corridor, +X) side lever, same body as lever_push. Rotate down 45 deg, then pull +X "
                   "(toward the corridor) to open.")
a.affordance(leaf, "push_plate", pos=(0.0, YC, ZC + 0.15), approach=(1, 0, 0), close=(0, 0, 1),
             type="grasp", joint="hinge", action_dir=(1, 0, 0), grip_width_m=-1.0, grip_depth_m=0.0,
             open_at=OPEN_AT, travel_preset=PRESET,
             notes="push-side leaf face 150 mm above the lever rose (0.99 m from the pin), push +X with the closed gripper / palm "
                   "after the lever is turned (latched door: the bolt holds it within 0.2 deg). Opening "
                   "force here = closer torque / 0.99 m.")
a.affordance(leaf, "edge_pull", pos=(XC, LY, 1.20), approach=(0, -1, 0), close=(1, 0, 0),
             type="pull_handle", joint="hinge", action_dir=(1, 0, 0), grip_width_m=T, grip_depth_m=0.03,
             open_at=OPEN_AT, travel_preset=PRESET,
             notes="latch edge of the leaf (1-3/4 in thick), reachable only once the door is ajar (closed: "
                   "3 mm gap in the rebate). Grip across the thickness, pull/push along +X to open further, "
                   "or hold it.")

# ---------------------------------------------------------------------------------- state
a.state_attr("door_angle_deg", Sdf.ValueTypeNames.Double, 0.0, "hinge opening angle (deg), behaviour-updated")
a.state_attr("latched", Sdf.ValueTypeNames.Bool, True,
             "bolt in the strike pocket: door within 1 deg of closed and bolt > 4.7 mm out of the edge")
a.state_attr("door_closed", Sdf.ValueTypeNames.Bool, True, "door within 1 deg of the closed stop")

# ---------------------------------------------------------------------------------- contact offsets
for prim in a.stage.Traverse():
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        prim.AddAppliedSchema("PhysxCollisionAPI")
        big = "proxy" in prim.GetName()
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005 if big else 0.002)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)

dims = (X_S - X_N, 2 * Y_OUT, Z_TOP)
summary = dict(placement_lab=PLACE, stop_face_lab_y=round(PLACE["y"], 4),
               opening_in=[42, 88], leaf_m=[round(T, 4), round(LW, 4), round(LH, 4)],
               open_stop_deg=round(math.degrees(OPEN_STOP), 2),
               open_stop_detail_deg=dict(leaf_corner=round(math.degrees(th_leaf), 2),
                                         pull_lever_rest=round(math.degrees(th_lever), 2),
                                         pull_lever_turned=round(math.degrees(th_lever45), 2)),
               leaf_bare_kg=round(leaf_bare, 2), frame_profile_m=round(profile_len, 4),
               closer=dict(k=CLOSER_K, target=CLOSER_TARGET, c_sweep=CLOSER_C,
                           torque_closed=round(CLOSER_K * -CLOSER_TARGET, 2),
                           torque_90=round(CLOSER_K * (math.pi / 2 - CLOSER_TARGET), 2)))
res = a.save(dims_m=dims, extra=dict(placement=json.dumps(PLACE), assumptions="leaf + all hardware assumed (README)",
                                     build_summary=json.dumps(summary)))
print(json.dumps(summary, indent=1))
print("[door] per-link mass", res["per_link"])
