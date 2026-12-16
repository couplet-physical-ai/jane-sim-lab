#!/usr/bin/env python3
"""Build flammables_cabinet.usda: Uline H-1563M-Y flammable-liquid safety cabinet (30 gal, 2 manual
doors, 1 shelf, yellow) in the SE corner of the Physical AI R&D Lab.

    uv run python assets/equipment/flammables_cabinet/build_flammables_cabinet.py [--textures]

--textures re-crops the label texture from the scan (tools/scanview.py); otherwise the committed
textures/ are used.

Mechanism (all physical, see README):
  body      double-wall carcass (2 x 18 ga skins, 1.5 in air space), 2 in liquid-tight sill/sump,
            galvanised shelf on side tabs, 4 levelling feet, keepers for the top/bottom latch rods
  door_l    inactive leaf, piano hinge (revolute, +angle = open), carries the centre keeper
  door_r    active leaf, piano hinge, carries the astragal (overlaps door_l: close door_l first),
            the recessed paddle pocket with its rest ledges and open stop
  paddle    recessed paddle handle (revolute about the door's horizontal axis, spring return)
  rod_top   top latch rod + centre lug (prismatic, +pos = retract = down)
  rod_bot   bottom latch rod (prismatic, +pos = retract = up)
  joints/paddle_rod_top, joints/paddle_rod_bot: PhysX rack-and-pinion couplings paddle -> rods
  => 3-point latch: top rod in the top keeper, bottom rod in the sill keeper, centre lug in the
     keeper on door_l. Pull the paddle (0.6 rad) -> all three retract 20 mm -> door_r opens.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdPhysics

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, _to_vt  # noqa: E402

REPO = HERE.parents[2]
IN = 0.0254
GA18 = 0.0478 * IN          # 18 gauge sheet steel, 1.214 mm (Manufacturers' Standard Gauge)

# ---- local materials (registered before building, sources in README) --------------------------
M.MATERIALS["zinc_diecast"] = dict(
    density=6600.0, mu_s=0.45, mu_d=0.38, e=0.5, fcomb="average", rcomb="min",
    color=(0.02, 0.02, 0.02), rough=0.45, metal=0.0, src=["ASM", "ETB", "EST"],
    notes="Zamak 3 die-cast paddle handle, black powder coat; density 6.6 g/cc (ASM); friction as "
          "painted steel class")
M.MATERIALS["steel_galvanised"] = dict(
    density=7850.0, mu_s=0.55, mu_d=0.42, e=0.55, fcomb="average", rcomb="min",
    color=(0.60, 0.61, 0.62), rough=0.35, metal=1.0, src=["ASM", "ETB", "GOLD"],
    notes="galvanised sheet steel (shelf): zinc-coated mild steel, dry steel-steel kinetic 0.42 (ETB)")

YELLOW = (0.78, 0.52, 0.05)  # linear; scan sRGB (228,190,64) median of unshadowed door patches
M.MATERIALS["cabinet_yellow"] = dict(M.get("steel_powdercoat"), color=YELLOW, rough=0.45,
                                     notes="Uline safety-yellow powder-coated 18 ga cold-rolled steel; "
                                           "physics = steel_powdercoat")

# ---- catalogue geometry (Uline H-1563M-Y: 43 x 18 x 44 in outside, 39.8 x 14.8 x 40.1 in inside) --
W, D, H = 43 * IN, 18 * IN, 44 * IN
TW = (43 - 39.8) / 2 * IN          # side/back/door double-wall thickness 1.6 in
ZB = 1.0 * IN                      # carcass underside above floor (levelling feet), estimate
TB = TT = ((44 - 40.1) * IN - ZB) / 2   # top / bottom double-wall thickness (1.45 in)
XB = -D / 2                        # back outer face
XBI = XB + TW                      # back inner face
XF = XBI + 14.8 * IN               # frame front plane = door inner face plane (closed)
YO, YI = W / 2, 19.9 * IN          # outer / inner half width
ZFL = ZB + TB                      # inner floor (sump bottom)
ZTI = H - TT                       # inner top
SILL = 2.0 * IN                    # leak-proof sill height (sump: 39.8 x 14.8 x 2 in = 5.1 gal)
ZSILL = ZFL + SILL
GAP_FRAME = 0.0005                 # closed door inner face to frame
XDI = XF + GAP_FRAME               # door inner face (closed)
XDO = XDI + TW                     # door outer face (closed)
YGAP = 0.0015                      # half the gap between the doors
ZD0, ZD1 = 1.25 * IN, H - 0.25 * IN  # door bottom / top edge
PIN_OFF = 0.001                    # hinge pin 1 mm outside the side face
# open stop: the door's hinge-side outer corner folds back onto the side panel (pin in the door's inner
# face plane): pi + asin(PIN_OFF / TW) = 3.166 rad (182 deg); Isaac contact: 3.16..3.19
DOOR_OPEN_STOP = math.pi + math.asin(PIN_OFF / TW)

# latch rods (behind door_r, near its free edge)
ROD = 0.008
ROD_X = (XF - 0.013, XF - 0.005)    # 0.175 .. 0.183
ROD_Y = (0.036, 0.044)
RETRACT = 0.020                    # rod travel (paddle fully pulled)
ENGAGE = 0.015                     # rod engagement in its keeper when latched (5.8 mm short of the keeper bottom)
PADDLE_OPEN = 0.6                  # rad, paddle open stop
RATIO = RETRACT / PADDLE_OPEN      # m of rod per rad of paddle
# latch-rod guide friction: Coulomb stick-slip run by behavior_flammables_cabinet.py on each rod's own drive
# (_lib/coulomb.py; GPU PhysX ignores pure-damping drives, so no damping on the rods since 2026-11-13)
ROD_FRICTION = 0.5                 # N per rod: vertical 8 mm steel rod in punched guides, no side load (estimate; 1.5 N
                                   # left the paddle's 0.10 N*m reflected friction above validate_isaac's preset hold)
ROD_PRESLIDE = 0.001               # m, presliding (stick zone) -> friction spring 500 N/m
ROD_STICK_DAMP = 17.0              # N*s/m, presliding damping 0.7 x 2 sqrt(500 N/m x ~0.3 kg rod + paddle)
Z_TOPKEEP = (ZTI - 0.0208, ZTI)    # top keeper (20.8 mm deep cup) hangs under the top panel
Z_BOTKEEP = (ZSILL, ZSILL + 0.0208) # bottom keeper (20.8 mm deep cup) sits on the sill
ROD_TOP_Z = (0.600, Z_TOPKEEP[0] + ENGAGE)
ROD_BOT_Z = (Z_BOTKEEP[1] - ENGAGE, 0.550)  # 50 mm clear of rod_top (both retract towards the middle)
LUG_Z = (0.600, 0.622)             # centre lug at the bottom of rod_top
CKEEP_Z = (LUG_Z[1] - ENGAGE, LUG_Z[1] - ENGAGE + 0.053)
KEEP_FRONT_X = (XF - 0.0040, XF - 0.0005)
KEEP_BACK_X = (XF - 0.0220, XF - 0.0150)

# paddle pocket in door_r
PY, PZ = 0.115, 0.683              # pocket centre y, paddle pivot z (scan: housing centre z 0.66)
HOLE_Y, HOLE_Z = (PY - 0.062, PY + 0.062), (PZ - 0.072, PZ + 0.024)
PAD_T = 0.006
PIV_X = XDO - PAD_T / 2


def box_from(link, name, lo, hi, mat, **kw):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return link.box(name, size=hi - lo, center=(lo + hi) / 2, mat=mat, **kw)


def make_textures():
    """The door's product label: a generic drawn safety label (495 x 365 px, the size of the scan crop it replaces;
    the real label carries the cabinet maker's wordmark, which the public twin does not reproduce)."""
    from PIL import Image, ImageDraw, ImageFilter
    W, H = 495, 365
    im = Image.new("RGB", (W, H), (191, 163, 57))                       # label yellow (scan median)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, int(0.17 * H)), fill=(38, 34, 28))            # dark header band, no text
    rng = np.random.default_rng(11)
    for y in np.linspace(0.27, 0.62, 4) * H:                              # heading lines
        d.rectangle((int(0.08 * W), int(y), int(0.08 * W + rng.uniform(0.55, 0.8) * W), int(y + 0.055 * H)),
                    fill=(46, 40, 30))
    for y in np.linspace(0.74, 0.9, 3) * H:                               # small print
        d.rectangle((int(0.08 * W), int(y), int(0.08 * W + rng.uniform(0.3, 0.5) * W), int(y + 0.025 * H)),
                    fill=(70, 62, 44))
        d.rectangle((int(0.62 * W), int(y), int(0.62 * W + rng.uniform(0.15, 0.28) * W), int(y + 0.025 * H)),
                    fill=(70, 62, 44))
    im.filter(ImageFilter.GaussianBlur(2.2)).save(HERE / "textures" / "label_uline.jpg", quality=90)


def make_flammable_label():
    """FLAMMABLE KEEP FIRE AWAY door label: re-drawn (the scan texture has a seam through it).
    Review (cleanup east): every line is fitted to the label width (the old fixed 74/62 pt lines overflowed
    the 640 px canvas: "FLAMMABL", "INFLAMMABL"), and the background is the door paint itself (YELLOW in sRGB;
    the old (232,196,66) read as a lighter rectangle: the real legend is printed straight on the door)."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 640, 560
    bg = tuple(int(round(255 * (1.055 * c ** (1 / 2.4) - 0.055 if c > 0.0031308 else 12.92 * c))) for c in YELLOW)
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    fb = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    red, blk = (176, 36, 32), (30, 26, 20)
    x0, x1 = 150, w - 16

    def line(y, text, fill, size):
        while size > 8:
            font = ImageFont.truetype(fb, size)
            if d.textlength(text, font=font) <= x1 - x0:
                break
            size -= 1
        d.text((x0, y), text, fill=fill, font=font)

    line(20, "FLAMMABLE", red, 74)
    line(105, "KEEP FIRE AWAY", red, 50)
    line(190, "INFLAMMABLE", blk, 62)
    line(270, "TENIR LOIN DES FLAMMES", blk, 30)
    line(330, "INFLAMABLE", blk, 62)
    line(410, "MANTENGA LEJOS DEL FUEGO", blk, 28)
    d.polygon([(25, 130), (125, 130), (75, 40)], outline=blk, width=8)
    d.ellipse((25, 200, 125, 300), outline=blk, width=8)
    d.line((40, 215, 110, 285), fill=blk, width=8)
    im.save(HERE / "textures" / "label_flammable.jpg", quality=95)


def build():
    a = Asset(
        "flammables_cabinet", name="Flammable-liquid safety cabinet, 30 gal, 2 manual doors (yellow)",
        make="Uline", model="H-1563M-Y (Standard, Manual Doors, 30 Gallon, Yellow)", identified="confirmed",
        custom_or_off_the_shelf="off_the_shelf",
        sources=[
            "Catalogue part: 1 x Uline "
            "H-1563M-Y Flammable Storage Cabinet, 30 gal, yellow, manual doors",
            "Uline H-1563M-Y product page (2026-11-11): 43 x 18 x 44 in, 30 gal, 1 shelf, 216 lb table / "
            "205 lb unit weight, inside 39.8 x 14.8 x 40.1 in, shelf 39 3/8 x 14 in, sump 5.15 gal, "
            "double wall 18 ga, 350 lb shelf capacity, recessed paddle handle, piano hinge, levelling feet",
            "Uline BL_3911 Flammable Storage Cabinets table (manual vs self-closing models)",
            "Uline IH-3775 instructions (self-closing fusible link, grounding screw right side)",
            "Uline RH-1563 Safety Cabinet Guide (manual or self-closing allowed in some US states)",
            "NFPA 30 9.5.3: 18 ga double wall, 1.5 in air space, 3-point latch, 2 in liquid-tight sill",
            "Scaniverse scan 2026-11-11: front plane x=2.507, N side y~0.25, top z~1.136, label H-1563?-Y",
        ])
    st = a.stage
    mat = lambda key, **kw: a.material(key, **kw)  # noqa: E731
    mat("cabinet_yellow")
    mat("steel_galvanised")
    mat("zinc_diecast")
    mat("steel_bare")
    mat("abs_plastic", as_name="label_uline", texture="textures/label_uline.jpg")
    mat("abs_plastic", as_name="label_flammable", texture="textures/label_flammable.jpg", rough=0.45)  # = door paint
    Y = "cabinet_yellow"

    def ymat(link, name, lo, hi, **kw):
        """Yellow double-wall panel: geometry = the panel envelope, mass = closed 18 ga shell."""
        return box_from(link, name, lo, hi, Y, hollow_wall=kw.pop("hollow", GA18), **kw)

    # ================================================================ body (carcass)
    body = a.link("body")
    ymat(body, "back", (XB, -YO, ZB), (XBI, YO, H))
    ymat(body, "side_l", (XBI, -YO, ZB), (XF, -YI, H))
    ymat(body, "side_r", (XBI, YI, ZB), (XF, YO, H))
    ymat(body, "top", (XBI, -YI, ZTI), (XF, YI, H))
    ymat(body, "bottom", (XBI, -YI, ZB), (XF, YI, ZFL))
    # 2 in leak-proof sill: front lip of the sump, formed double wall like the frame
    ymat(body, "sill", (XF - TW, -YI, ZFL), (XF, YI, ZSILL))
    # levelling feet: 4 x (hex body + 1.5 in pad), 2 in in from the corners
    for i, (fx, fy) in enumerate([(XB + 2 * IN, -YO + 2 * IN), (XB + 2 * IN, YO - 2 * IN),
                                  (XF - 2 * IN, -YO + 2 * IN), (XF - 2 * IN, YO - 2 * IN)]):
        body.cylinder(f"foot_stud_{i}", 0.006, ZB - 0.008, (fx, fy, 0.008 + (ZB - 0.008) / 2), "steel_bare",
                      collision=False)
        body.cylinder(f"foot_pad_{i}", 0.019, 0.008, (fx, fy, 0.004), "steel_bare")
    # shelf: galvanised 18 ga, 39 3/8 x 14 in, 1.5 in down-turned flanges front/back, sloped to the back
    SH_Z = ZFL + 20.0 * IN                       # shelf top (adjusts in 3 in steps; mid position)
    SH_X0, SH_X1 = XBI + 0.002, XBI + 0.002 + 14 * IN
    SLOPE = math.degrees(math.atan2(0.25 * IN, 14 * IN))   # 1/4 in fall to the back (estimate)
    sh_c = ((SH_X0 + SH_X1) / 2, 0.0, SH_Z - GA18 / 2)
    body.box("shelf", size=(14 * IN, 39.375 * IN, GA18), center=sh_c, mat="steel_galvanised",
             rot_deg=(0, -SLOPE, 0), collision=False)
    body.box("shelf_col", size=(14 * IN, 39.375 * IN, 0.006), center=(sh_c[0], 0, SH_Z - 0.003),
             mat="steel_galvanised", rot_deg=(0, -SLOPE, 0), visual=False, mass=False)
    for nm, x in (("shelf_lip_f", SH_X1 - GA18 / 2), ("shelf_lip_b", SH_X0 + GA18 / 2)):
        box_from(body, nm, (x - GA18 / 2, -39.375 * IN / 2, SH_Z - 1.5 * IN), (x + GA18 / 2, 39.375 * IN / 2, SH_Z),
                 "steel_galvanised")
    # shelf support tabs (4) on the side walls
    for sy in (-1, 1):
        for x in (SH_X0 + 0.03, SH_X1 - 0.03):
            box_from(body, f"tab_{'l' if sy < 0 else 'r'}_{'b' if x < 0 else 'f'}",
                     (x - 0.015, sy * YI - (0.012 if sy > 0 else 0), SH_Z - 1.5 * IN - 0.010),
                     (x + 0.015, sy * YI + (0.012 if sy < 0 else 0), SH_Z - 1.5 * IN), Y)
    # flame-arrested 2 in vents (one per side, Uline: "built-in flame arresters"), visual + mass
    for sy, vz in ((-1, 0.22), (1, 0.92)):
        body.cylinder(f"vent_{'l' if sy < 0 else 'r'}", 0.036, 0.008, (0.0, sy * (YO + 0.004), vz), "steel_bare",
                      axis="Y", collision=False)
    # grounding screw (right side, IH-3775 fig. 3)
    body.cylinder("ground_screw", 0.005, 0.006, (0.05, YO + 0.003, 0.60), "steel_bare", axis="Y", collision=False)
    # keepers for the latch rods (formed steel cups): front + back wall around the rod tip
    ky = (ROD_Y[0] - 0.016, ROD_Y[1] + 0.016)
    for nm, zz in (("keeper_top", Z_TOPKEEP), ("keeper_bot", Z_BOTKEEP)):
        box_from(body, nm + "_f", (KEEP_FRONT_X[0], ky[0], zz[0]), (KEEP_FRONT_X[1], ky[1], zz[1]), "steel_bare")
        box_from(body, nm + "_b", (KEEP_BACK_X[0], ky[0], zz[0]), (KEEP_BACK_X[1], ky[1], zz[1]), "steel_bare")
        box_from(body, nm + "_s", (KEEP_BACK_X[0], ky[1], zz[0]), (KEEP_FRONT_X[1], ky[1] + 0.003, zz[1]),
                 "steel_bare")
    # piano-hinge frame leaves (mass) - visual strips on the side front edges
    for sy in (-1, 1):
        box_from(body, f"hinge_leaf_{'l' if sy < 0 else 'r'}", (XF - 0.0005, sy * YO - (0.0254 if sy > 0 else 0),
                                                                 ZD0 + 0.01),
                 (XF, sy * YO + (0.0254 if sy < 0 else 0), ZD1 - 0.01), "steel_bare", collision=False)

    # ================================================================ doors
    def door(side):
        sy = 1 if side == "r" else -1
        y_in, y_out = sy * YGAP, sy * YO
        ylo, yhi = min(y_in, y_out), max(y_in, y_out)
        hinge = np.array([XDI, sy * (YO + PIN_OFF), (ZD0 + ZD1) / 2])
        d = a.link(f"door_{side}", pos=hinge)
        if side == "l":
            ymat(d, "panel", (XDI, ylo, ZD0), (XDO, yhi, ZD1), collision=False)
            box_from(d, "panel_col", (XDI, ylo, ZD0), (XDO, yhi, ZD1), Y, visual=False, mass=False)
        else:
            ymat(d, "panel", (XDI, ylo, ZD0), (XDO, yhi, ZD1), visual=False, collision=False)  # mass: shell
            # visual + collision: back plate + 4 boxes around the paddle pocket hole
            bx = XDI + 0.006
            cols = [((XDI, ylo, ZD0), (bx, yhi, ZD1)),
                    ((bx, ylo, ZD0), (XDO, HOLE_Y[0], ZD1)),
                    ((bx, HOLE_Y[1], ZD0), (XDO, yhi, ZD1)),
                    ((bx, HOLE_Y[0], ZD0), (XDO, HOLE_Y[1], HOLE_Z[0])),
                    ((bx, HOLE_Y[0], HOLE_Z[1]), (XDO, HOLE_Y[1], ZD1))]
            for i, (lo, hi) in enumerate(cols):
                box_from(d, f"panel_{i}", lo, hi, Y, mass=False)
            # pocket housing (black): rest ledges at the paddle's lower corners + open stop for the tail
            for i, (y0, y1) in enumerate(((HOLE_Y[0], PY - 0.035), (PY + 0.035, HOLE_Y[1]))):
                box_from(d, f"ledge_{i}", (bx, y0, PZ - 0.050), (XDO - PAD_T, y1, PZ - 0.032),
                         "zinc_diecast")
            th = PADDLE_OPEN
            cx = -0.002 * math.cos(th) - 0.018 * math.sin(th)          # tail top-back corner at open stop
            box_from(d, "open_stop", (bx, PY - 0.022, PZ + 0.004), (PIV_X + cx, PY + 0.022, HOLE_Z[1]),
                     "zinc_diecast")
            # housing visuals: dark pocket back + bezel, key cylinder
            box_from(d, "pocket_back", (bx, HOLE_Y[0], HOLE_Z[0]), (bx + 0.0008, HOLE_Y[1], HOLE_Z[1]),
                     "zinc_diecast", collision=False, mass=False)
            for i, (lo, hi) in enumerate([((XDO, HOLE_Y[0] - 0.008, HOLE_Z[0] - 0.008), (XDO + 0.002, HOLE_Y[1] + 0.008, HOLE_Z[0])),
                                          ((XDO, HOLE_Y[0] - 0.008, HOLE_Z[1]), (XDO + 0.002, HOLE_Y[1] + 0.008, HOLE_Z[1] + 0.008)),
                                          ((XDO, HOLE_Y[0] - 0.008, HOLE_Z[0]), (XDO + 0.002, HOLE_Y[0], HOLE_Z[1])),
                                          ((XDO, HOLE_Y[1], HOLE_Z[0]), (XDO + 0.002, HOLE_Y[1] + 0.008, HOLE_Z[1]))]):
                box_from(d, f"bezel_{i}", lo, hi, "zinc_diecast", collision=False)
            d.cylinder("key_cyl", 0.009, 0.004, (XDO + 0.002, PY + 0.045, PZ - 0.012), "steel_bare", axis="X",
                       collision=False)
            # astragal: 3 mm strip on the free edge, overlapping door_l's front face
            box_from(d, "astragal", (XDO + 0.0005, -0.022, ZD0 + 0.010), (XDO + 0.0035, y_in + 0.010, ZD1 - 0.010),
                     Y)
            # rod guides (visual) and the latch crank housing
            for gz in (0.25, 0.45, 0.80, 1.00):
                box_from(d, f"rod_guide_{int(gz*100)}", (ROD_X[0] - 0.002, ROD_Y[0] - 0.004, gz - 0.006),
                         (XDI, ROD_Y[1] + 0.004, gz + 0.006), "steel_bare", collision=False)
            box_from(d, "crank_box", (ROD_X[1] + 0.001, 0.02, PZ - 0.07), (XDI, PY + 0.04, PZ + 0.03), "steel_bare",
                     collision=False)
        # piano hinge door leaf + knuckle (visual + mass)
        d.cylinder("knuckle", 0.0035, ZD1 - ZD0 - 0.02, (XDI, sy * (YO + PIN_OFF), (ZD0 + ZD1) / 2), "steel_bare",
                   collision=False)
        return d

    door_l = door("l")
    door_r = door("r")
    # label quads on the door fronts (scan-cropped Uline label; re-drawn flammable label). LABEL_OFF 1.5 mm off
    # the door face (review A008: 0.4 mm z-fought with the door panel at camera distance)
    LABEL_OFF = 0.0015
    door_r.quad("label_uline", center=(XDO + LABEL_OFF, 0.274, 1.050), size=(0.124, 0.091), normal=(1, 0, 0),
                mat="label_uline")
    door_l.quad("label_flammable", center=(XDO + LABEL_OFF, -0.245, 0.985), size=(0.24, 0.21), normal=(1, 0, 0),
                mat="label_flammable")
    # centre keeper on door_l: cup around the centre lug of rod_top
    cy = (-0.020, 0.030)                        # walls span the lug (y 0.010 .. 0.036); rod at 0.036
    box_from(door_l, "ckeep_f", (KEEP_FRONT_X[0], cy[0], CKEEP_Z[0]), (KEEP_FRONT_X[1], cy[1], CKEEP_Z[1]), "steel_bare")
    box_from(door_l, "ckeep_b", (KEEP_BACK_X[0], cy[0], CKEEP_Z[0]), (KEEP_BACK_X[1], cy[1], CKEEP_Z[1]), "steel_bare")
    box_from(door_l, "ckeep_web", (KEEP_BACK_X[0], -0.030, CKEEP_Z[0]), (XDI - 0.0002, cy[0], CKEEP_Z[1]), "steel_bare")

    # ================================================================ paddle
    piv = np.array([PIV_X, PY, PZ])
    pad = a.link("paddle", pos=piv)
    box_from(pad, "plate", (XDO - PAD_T, PY - 0.050, PZ - 0.050), (XDO, PY + 0.050, PZ - 0.002), "zinc_diecast")
    box_from(pad, "tail", (PIV_X - 0.002, PY - 0.020, PZ + 0.002), (PIV_X + 0.002, PY + 0.020, PZ + 0.018),
             "zinc_diecast")
    pad.cylinder("pivot", 0.003, 0.10, tuple(piv), "steel_bare", axis="Y", collision=False)

    # ================================================================ rods
    rod_t = a.link("rod_top", pos=(np.mean(ROD_X), np.mean(ROD_Y), ROD_TOP_Z[0]))
    box_from(rod_t, "rod", (ROD_X[0], ROD_Y[0], ROD_TOP_Z[0]), (ROD_X[1], ROD_Y[1], ROD_TOP_Z[1]), "steel_bare")
    box_from(rod_t, "lug", (ROD_X[0], 0.010, LUG_Z[0]), (ROD_X[1], ROD_Y[0], LUG_Z[1]), "steel_bare")
    rod_b = a.link("rod_bot", pos=(np.mean(ROD_X), np.mean(ROD_Y), ROD_BOT_Z[1]))
    box_from(rod_b, "rod", (ROD_X[0], ROD_Y[0], ROD_BOT_Z[0]), (ROD_X[1], ROD_Y[1], ROD_BOT_Z[1]), "steel_bare")

    # ================================================================ joints
    door_open = (math.radians(-0.05), DOOR_OPEN_STOP)
    hz = (ZD0 + ZD1) / 2
    a.revolute("door_l_hinge", body, door_l, anchor=(XDI, -(YO + PIN_OFF), hz), axis=(0, 0, -1),
               stop=(door_open[0], DOOR_OPEN_STOP), damping=0.5,
               notes="continuous piano hinge, +angle = open. Closed stop: door inner face on the frame "
                     "(0.5 mm gap at 0). Open stop: ~182 deg, the door's hinge-side edge folds back onto the "
                     "side panel (in the lab the wire shelf / south wall stop it near 95-100 deg). With door_r closed, the "
                     "astragal blocks door_l at ~0.08 rad open: close door_l FIRST.",
               source="hinge friction estimate 0.5 N*m*s/rad")
    a.revolute("door_r_hinge", body, door_r, anchor=(XDI, YO + PIN_OFF, hz), axis=(0, 0, 1),
               stop=(door_open[0], DOOR_OPEN_STOP), damping=0.5,
               notes="active leaf (paddle). Closed stop: frame; latched by the 3-point latch (rod tips in "
                     "keepers + centre lug in door_l's keeper) unless the paddle is pulled >= 0.5 rad.")
    # Return spring (estimate): torsion spring on the paddle, 0.4 N*m/rad with 0.6 rad preload:
    # 0.24 N*m at rest (~5 N at the paddle's lower edge), 0.48 N*m (~10 N) fully pulled; latch friction
    # mostly in the latch-rod guides: Coulomb 0.5 N per rod (= 0.017 N*m at the paddle via R, both rods 0.033 N*m <
    # the 0.24 N*m preload: the rods always spring back) + 0.005 N*m*s/rad at the paddle pivot (estimates).
    k_pad, preload = 0.4, 0.6
    a.revolute("paddle_pivot", door_r, pad, anchor=tuple(piv), axis=(0, -1, 0), stop=(0.0, PADDLE_OPEN),
               stiffness=k_pad, damping=0.005, target=-preload,
               notes="recessed paddle, +angle = pull out. Torsion return spring 0.4 N*m/rad, 0.6 rad preload "
                     "(~5 N at the paddle's lower edge at rest, ~10 N fully pulled) - estimate; the rods follow "
                     "through the rack-and-pinion couplings. Rest stop (0): paddle on the pocket ledges; open "
                     "stop (0.6 rad): tail on the pocket stop block.",
               source="estimate (typical recessed paddle latch actuation 15-30 N)")
    fric_note = (f"Guide friction: Coulomb {ROD_FRICTION} N (exowatt:rod_friction_n, estimate), stick zone "
                 f"{ROD_PRESLIDE * 1000:.0f} mm, run by the behaviour on this joint's drive (authored stiffness 0, "
                 "damping 0; was 40 N*s/m damping, which GPU PhysX ignores).")
    a.prismatic("rod_top_slide", door_r, rod_t, anchor=rod_t.pos, axis=(0, 0, -1),
                stop=(0.0, RETRACT), damping=0.0,
                notes="top latch rod + centre lug, +pos = retract (down). Driven by the paddle through "
                      "joints/paddle_rod_top (rack and pinion); its stops are the paddle's stops (0 = paddle on "
                      "the ledges, rod 15 mm into keeper_top; 20 mm = paddle open stop). " + fric_note)
    a.prismatic("rod_bot_slide", door_r, rod_b, anchor=rod_b.pos, axis=(0, 0, 1),
                stop=(0.0, RETRACT), damping=0.0,
                notes="bottom latch rod, +pos = retract (up). Driven via joints/paddle_rod_bot (rack and "
                      "pinion); stops = the paddle's stops. " + fric_note)
    for jn in ("rod_top_slide", "rod_bot_slide"):
        jp = st.GetPrimAtPath(f"/flammables_cabinet/joints/{jn}")
        # the friction drive is authored (stiffness 0, damping 0 = inert without the behaviour) so the behaviour only
        # writes its stiffness / target at runtime and never adds an API schema to a live joint
        d = UsdPhysics.DriveAPI.Apply(jp, "linear")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(0.0)
        d.CreateDampingAttr(0.0)
        d.CreateTargetPositionAttr(0.0)
        d.CreateTargetVelocityAttr(0.0)
        cd = dict(jp.GetCustomDataByKey("exowatt"))
        cd["coulomb_friction"] = ROD_FRICTION       # validate_isaac sizes its travel push with it
        # moved only through the paddle (rack and pinion): travel test = hold the paddle at its stops, check the rod
        # sits at its own (pushing the rod alone back-drives paddle spring + other rod: a speed-governed push on
        # the undamped chain limit-cycled on CPU, 2026-11-13)
        cd["travel_driven_by"] = "joints/paddle_pivot"
        jp.SetCustomDataByKey("exowatt", _to_vt(cd))
    T = Sdf.ValueTypeNames
    a.state_attr("rod_friction_n", T.Double, ROD_FRICTION,
                 "latch-rod guide Coulomb friction per rod (N), estimate; run by behavior_flammables_cabinet.py")
    a.state_attr("rod_presliding_m", T.Double, ROD_PRESLIDE, "latch-rod friction stick zone (m)")
    a.state_attr("rod_stick_damping_nsm", T.Double, ROD_STICK_DAMP,
                 "latch-rod presliding damping (N*s/m) while sticking (no ringing on the 500 N/m friction spring); "
                 "off while the rod is quiet")
    # sign of the USD ratio measured in Isaac 6.1 (probe): +ratio couples paddle+ to rod_top retract,
    # rod_bot (axis +Z) needs -ratio for the same (retract = up). Re-verified 2026-11-13 on CPU and GPU PhysX
    # (tools/isaac/diag/flam_rp_probe.py): one 20 N pull -> paddle 34.2 deg, both rods 19.9 mm; -ratio on rod_top
    # drives it UP into keeper_top (paddle jammed at 9.9 deg). omni.physx takes the coupling axes from the
    # hinge / prismatic joints: authoring localRot0/1 or localPos1 on these prims changes nothing (measured).
    for rod, jn, sgn in ((rod_t, "rod_top_slide", 1.0), (rod_b, "rod_bot_slide", -1.0)):
        rp = st.DefinePrim(f"/flammables_cabinet/joints/paddle_{rod.name}", "PhysxPhysicsRackAndPinionJoint")
        rp.CreateRelationship("physics:body0").SetTargets([pad.path])
        rp.CreateRelationship("physics:body1").SetTargets([rod.path])
        rp.CreateRelationship("physics:hinge").SetTargets([Sdf.Path("/flammables_cabinet/joints/paddle_pivot")])
        rp.CreateRelationship("physics:prismatic").SetTargets([Sdf.Path(f"/flammables_cabinet/joints/{jn}")])
        rp.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)  # paddle/rod never touch
        rp.CreateAttribute("physics:ratio", Sdf.ValueTypeNames.Float).Set(float(sgn * RATIO_USD))
        rp.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(0, 0, 0))
        rp.CreateAttribute("physics:localPos1", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(0, 0, 0))
        rp.SetCustomDataByKey("exowatt", _to_vt(dict(
            units="coupling", coupling_m_per_rad=RATIO, ratio_usd=sgn * RATIO_USD,
            notes="PhysX rack-and-pinion: paddle pinion drives the latch rod rack (crank in the lock box); "
                  "rod retract = RATIO * paddle angle")))

    # travel presets for the validation harness (an external fixture holding the paddle / door_r, not a limit)
    PRE_R = [["paddle_pivot", PADDLE_OPEN]]
    PRE_L = [["paddle_pivot", PADDLE_OPEN], ["door_r_hinge", 1.6]]
    st.GetPrimAtPath("/flammables_cabinet/joints/door_r_hinge").SetCustomDataByKey(
        "exowatt:travel_preset", json.dumps(PRE_R))
    st.GetPrimAtPath("/flammables_cabinet/joints/door_l_hinge").SetCustomDataByKey(
        "exowatt:travel_preset", json.dumps(PRE_L))

    # ================================================================ affordances
    lever = 0.047
    a.affordance(pad, "paddle", pos=(XDO - PAD_T / 2, PY, PZ - 0.045), approach=(0, 0, 1), close=(1, 0, 0),
                 type="lever", joint="paddle_pivot", action_dir=(1, 0, 0), open_at=0.5,
                 grip_width_m=PAD_T, grip_depth_m=0.020,
                 notes="recessed paddle (lower edge). Pinch the 6 mm paddle edge from below (one finger in "
                       "the 70 x 22 mm finger slot behind/below it) and pull +X: rotates up/out about its top "
                       "pivot; >= 0.5 rad retracts all 3 latch points (top rod, bottom rod, centre lug), "
                       "open stop 0.6 rad. Spring returns it. Hold it pulled and keep pulling +X to swing "
                       "door_r open (aff door_r/aff_pull).")
    a.affordance(door_r, "pull", pos=(XDO - PAD_T / 2, PY, PZ - 0.045), approach=(0, 0, 1), close=(1, 0, 0),
                 type="pull_handle", joint="door_r_hinge", action_dir=(1, 0, 0), open_at=1.57,
                 grip_width_m=PAD_T, grip_depth_m=0.020,
                 notes="door_r is pulled open BY THE PADDLE after unlatching (paddle at >= 0.5 rad). Arc: "
                       "radius 0.43 m about the hinge at +Y. To close: push the door to ~0.05 rad, pull the "
                       "paddle, push home, release (rods are not bevelled: no slam latching). door_l must "
                       "already be closed (astragal).")
    st.GetPrimAtPath(door_r.path.AppendChild("aff_pull")).SetCustomDataByKey("affordance:travel_preset",
                                                                              json.dumps(PRE_R))
    a.affordance(door_l, "edge", pos=(XDI + TW / 2, -0.025, 0.70), approach=(0, -1, 0), close=(1, 0, 0),
                 type="lid_edge", joint="door_l_hinge", action_dir=(1, 0, 0), open_at=1.57,
                 grip_width_m=TW, grip_depth_m=0.020,
                 notes="inactive leaf has no handle: open door_r first (astragal overlaps door_l), then pinch "
                       "door_l's free edge (40.6 mm double wall) from the +Y side and pull +X. Close door_l "
                       "BEFORE door_r.")
    st.GetPrimAtPath(door_l.path.AppendChild("aff_edge")).SetCustomDataByKey("affordance:travel_preset",
                                                                              json.dumps(PRE_L))
    a.affordance(body, "shelf", pos=(sh_c[0], 0.0, SH_Z), approach=(0, 0, -1), close=(0, 1, 0),
                 type="place_site", action_dir=(0, 0, 0), grip_width_m=-1, grip_depth_m=-1,
                 notes="galvanised shelf top, 1000 x 356 mm, 350 lb rated; slopes 1/4 in to the back (balls "
                       "roll to the back flange). Reach in from +X with both doors open.")
    a.affordance(body, "sump", pos=((XBI + XF - TW) / 2, 0.0, ZFL), approach=(0, 0, -1), close=(0, 1, 0),
                 type="place_site", action_dir=(0, 0, 0),
                 notes="cabinet floor = 2 in liquid-tight sump (5.15 gal) behind the sill; reach over the "
                       "2 in sill.")
    a.affordance(body, "top", pos=(0.0, 0.0, H), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 action_dir=(0, 0, 0), notes="cabinet top (in the lab: jugs + a clipped camera live here)")

    res = a.save(extra=dict(
        catalogue_dims_in="43 W x 18 D x 44 H (outside), 39.8 x 14.8 x 40.1 (inside)",
        catalogue_weight_kg=round(205 * 0.45359, 1),
        lab_placement="front -X in the lab => yaw 180; centre approx (2.736, -0.29), against the east wall",
        latch="3-point: rod_top tip in body keeper_top, rod_bot tip in keeper_bot, rod_top lug in door_l ckeep; "
              "all retract 20 mm when the paddle is pulled 0.6 rad (PhysX rack-and-pinion)",
        door_variant="manual (M). The S variant adds closer springs + fusible link; not modelled",
    ))
    return res


RATIO_USD = None  # set in main after deciding units (see README: degrees per metre)

if __name__ == "__main__":
    # PhysX rack-and-pinion ratio in omni.physx USD = hinge angle (deg) per unit rack travel (m)
    RATIO_USD = math.degrees(1.0) / RATIO
    if "--textures" in sys.argv:
        make_textures()
    make_flammable_label()   # drawn, deterministic: always regenerated with the asset
    build()
