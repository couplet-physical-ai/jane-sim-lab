"""Shared parametric builder for the lab's 2-door steel storage cabinets (Uline / Tennsco style).

Used by build_cabinet_tall_1.py, ../cabinet_tall_2/build_cabinet_tall_2.py and
../cabinet_short_1/build_cabinet_short_1.py (each id keeps its own build script, .usda, README and
validation; only the geometry/mechanism code is shared here).

Model (see README.md of each id for every number and its source):

  body      carcass: back, sides, top, bottom pan, sill (kick plate), top front band, front frame
            (side-panel front returns = jambs, header strip, bottom front flange) + the adjustable
            shelves resting on their lances (part of the body: the shelves are not tools), leveling
            feet. Sheet parts carry their real gauge mass (area x gauge x 7850 kg/m3); colliders are
            10-12 mm slabs inside the real outer envelope (thin 0.6-0.9 mm colliders tunnel).
  door_l    passive left door (hinge on the -y side), knuckle hinge with drop-in pins.
  door_r    active right door (hinge on the +y side) carrying the locking L-handle, the overlap lip
            that holds the left door shut, and the lock-bar slots.
  handle    L-handle (lever) on door_r, revolute about the door normal (+x): 0 = lever down
            (locked), +pi/2 = lever pointing to the hinge side (open). Physical stops: a lug on the
            handle hub strikes two stop blocks on the escutcheon at 0 and +90 deg.
  bar_top,  lock bars inside door_r, prismatic along z, coupled to the handle by two PhysX
  bar_bot   rack-and-pinion joints (the cam): handle 0 -> bars extended 12 mm into pockets in the top
            front band / sill (door cannot open: the bar tip strikes the pocket's front lip);
            handle >= ~72 deg -> bar tips clear -> door free.

Frame: asset origin = footprint centre on the floor, +X = front (door side), +Y = left->right as
seen from... the viewer facing the doors sees +Y on their right, so door_r is the +y door.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Vt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, _to_vt  # noqa: E402

IN = 0.0254
LB = 0.45359237
RHO_STEEL = 7850.0
# Manufacturers' Standard Gauge for sheet steel (AISI): 20 ga 0.0359 in, 22 ga 0.0299 in, 24 ga 0.0239 in
GA = {20: 0.0359 * IN, 22: 0.0299 * IN, 24: 0.0239 * IN}

# ------------------------------------------------------------------------------ local materials
# Registered here (not in _lib/materials.py) per the lab-equip brief; same fields + sources.
M.MATERIALS.setdefault("steel_sheet_panel", dict(
    density=7850.0, mu_s=0.50, mu_d=0.42, e=0.15, fcomb="average", rcomb="min",
    color=(0.42, 0.43, 0.44), rough=0.55, metal=0.0, src=["ETB", "GOLD", "EST"],
    notes="collider material of the thin (0.6-0.9 mm) powder-coated sheet panels and door pans: same friction as "
          "steel_powdercoat; restitution 0.15 because a slammed sheet-metal door / side panel absorbs the impact in "
          "plate bending (Zener 1941, Phys. Rev. 59:669, \"The intrinsic inelasticity of large plates\": thin plates "
          "give e << solid-body value); value an estimate (no bounce-back seen on real cabinet doors)"))
M.MATERIALS.setdefault("zinc_diecast_chrome", dict(
    density=6600.0, mu_s=0.50, mu_d=0.40, e=0.5, fcomb="average", rcomb="min",
    color=(0.75, 0.75, 0.76), rough=0.2, metal=1.0, src=["ASM", "ETB", "EST"],
    notes="chrome-plated zinc die-cast (ZAMAK 3, 6.6 g/cm3, ASM) cabinet L-handle / escutcheon; "
          "friction ~ hard metal on metal/polymer (ETB), estimate"))

# ------------------------------------------------------------------------------ catalogue kinds
KINDS = {
    "tall": dict(
        uline="H-2216ABL", tennsco="7224-class standard storage cabinet (inferred)",
        title="Uline H-2216ABL Industrial Storage Cabinet 36 x 24 x 72 in, Assembled, Black",
        record="2 x H-2216ABL",
        W=36 * IN, D=24 * IN, H=72 * IN,
        inside_in=(36, 22, 67), shelf_usable_in=(35.5, 22.5),
        n_adj_shelves=4, shelf_pos_in=(14, 28, 40, 54),     # above the bottom pan top (2-in grid)
        gauge=dict(bottom=20, shelf=22, top=22, header=22, sill=22, door=24, side=24, back=24),
        catalogue_mass_lb=124.0, ship_mass_lb=141.0, shelf_add_lb=9.0, shelf_add_model="H-1223ADD",
        shelf_cap_lb=150, total_cap_lb=1100, hinges_per_door=3, lock_bars=2,
        z_bot_top=0.105, door_z=(0.112, 1.800), hub_z=1.020,
        sources_extra=["Catalogue part: 2 x Uline H-2216ABL (assembled, black)",
                       "Uline H-2216ABL product page (2026-11-12): "
                       "36x24x72 in, 5 shelves, 150 lb/shelf, WT 124 lb, unit (shipping) weight 141 lb, ships "
                       "assembled, powder coated, welded construction (not riveted), colour Black",
                       "Uline H-2216BL product page (2026-11-11): 36x24x72 in, 5 shelves (4 adjustable "
                       "+ fixed bottom), 150 lb/shelf, 124 lb, unit weight 133 lb, inside 36x22x67 in, "
                       "gauges, leveling feet, keyed-different chrome handle",
                       "Uline IH-1105 assembly instructions (H-1105, H-2216): parts list, hinge pins 6, "
                       "lock bar set, locking cam, handle on right-hand door, latch/cam orientation",
                       "Uline PH-2216 parts diagram: MFG part nos 944LD/944RD doors, 944LH handle, "
                       "944LC cam, 944LB lock bars, 944HP hinge pin (Tennsco numbering/colour codes)"]),
    "short": dict(
        uline="H-1106BL", tennsco="1442-class counter-high storage cabinet (inferred)",
        title="Uline H-1106BL Counter High Storage Cabinet 36 x 18 x 42 in, Black",
        record="1 x H-1106BL",
        W=36 * IN, D=18 * IN, H=42 * IN,
        inside_in=(36, 16.5, 36.75), shelf_usable_in=(35.5, 16.0),
        n_adj_shelves=2, shelf_pos_in=(12, 24),
        gauge=dict(bottom=20, shelf=20, top=22, header=22, sill=22, door=24, side=24, back=24),
        catalogue_mass_lb=70.0, ship_mass_lb=69.0, shelf_add_lb=8.0, shelf_add_model="H-1105ADD",
        shelf_cap_lb=150, total_cap_lb=600, hinges_per_door=2, lock_bars=2,
        z_bot_top=0.108, door_z=(0.115, 1.040), hub_z=0.780,
        sources_extra=["Catalogue part: 1 x Uline H-1106BL (black)",
                       "Uline H-1106BL product page (2026-11-12): "
                       "WT 70 lb, unit (shipping) weight 69 lb, powder coated, colour Black",
                       "Uline H-1106BL product page (2026-11-11): 36x18x42 in, 3 shelves (2 adjustable "
                       "+ fixed bottom), 150 lb/shelf, 70 lb, unit weight 69 lb, inside 36x16.5x36.75 in, "
                       "gauges, leveling feet",
                       "Uline IH-1106 assembly instructions (H-1106, H-3618): parts list (4 hinge pins, "
                       "2 lock bars, locking cam), handle on right-hand door",
                       "Uline PH-1106 parts diagram: MFG part nos 978LD/978RD doors, 944LH handle, "
                       "944LC cam, 978LB lock bars, 944HP hinge pin (Tennsco numbering/colour codes)"]),
}

# common hardware geometry (estimates from the IH-1105 figures + typical Tennsco 944LH handle)
T_DOOR = 0.019            # door pan depth (3/4 in), estimate
H_FOOT = 0.008            # leveling glide height under the carcass
GAP_EDGE = 0.003          # door top/bottom edge to top band / sill
JAMB_W = 0.025            # side-panel front return (door stop) width
COL_T = 0.010             # carcass collider slab thickness (inside the real envelope)
BAR_W, BAR_T = 0.016, 0.003   # lock bar flat 16 x 3 mm
BAR_STROKE = 0.015        # bar travel for 90 deg of handle (cam radius 9.55 mm)
BAR_ENGAGE = 0.012        # extended bar tip depth into the pocket
LEADIN = 0.003            # keeper lead-in chamfer
POCKET_CLR = 0.0035       # pocket clearance around the bar
HUB_FROM_EDGE = 0.045     # handle axis from the right door's free edge
BAR_FROM_EDGE = 0.030     # lock bar centre-line from the free edge
LIP_W, LIP_T = 0.016, 0.0015   # right-door overlap lip over the left door
HINGE_OUT = 0.004         # hinge axis outboard of the side face (knuckle centre)
HINGE_BACK = 0.004        # hinge axis behind the door front plane (knuckle at the front-outer corner)
CENTER_GAP = 0.003        # gap between the two doors' free edges


def srgb_to_linear(c):
    c = np.asarray(c, float) / 255.0
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).round(4).tolist())


# ------------------------------------------------------------------------------ 2-D stop solver
def _poly_overlap(P, Q, eps=0.0):
    """Separating-axis test for two convex polygons (N,2). True if they overlap by more than eps."""
    for poly in (P, Q):
        n = len(poly)
        for i in range(n):
            e = poly[(i + 1) % n] - poly[i]
            ax = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-15)
            a, b = P @ ax, Q @ ax
            if a.max() <= b.min() + eps or b.max() <= a.min() + eps:
                return False
    return True


def _rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _rot(P, c, th):
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return (P - c) @ R.T + c


def first_contact(moving, pivot, obstacles, sign, max_deg=300.0, step_deg=0.05, eps=1e-5):
    """Rotate `moving` polygons about `pivot` by sign*theta; return the first theta (rad) at which any
    overlaps any obstacle (or None)."""
    th = 0.0
    while th <= math.radians(max_deg):
        for mp in moving:
            Pm = _rot(mp, pivot, sign * th)
            for ob in obstacles:
                if _poly_overlap(Pm, ob, eps):
                    return sign * th
        th += math.radians(step_deg)
    return None


# ------------------------------------------------------------------------------ builder
class Sheet:
    """Accumulates sheet-metal mass parts (real gauge) for the README mass table."""

    def __init__(self):
        self.rows = []

    def add(self, link, name, area, gauge, com, size_for_inertia, note=""):
        t = GA[gauge]
        m = area * t * RHO_STEEL
        link.mass_part(name, m, com, size=size_for_inertia)
        self.rows.append((link.name, name, area, gauge, m, note))
        return m


def build(asset_id, spec, out_dir=None):
    K = KINDS[spec["kind"]]
    W, D, H = K["W"], K["D"], K["H"]
    G = K["gauge"]
    zb_top = K["z_bot_top"]
    db, dt = K["door_z"]
    hub_z = K["hub_z"]
    xf = D / 2                      # door front plane
    xd = D / 2 - T_DOOR             # door inner face / front-frame face
    xb = D / 2 - T_DOOR / 2         # lock bar x (mid door thickness)
    paint_key = f"paint_{asset_id}"
    M.MATERIALS[paint_key] = dict(M.MATERIALS["steel_powdercoat"], color=spec["colour_lin"], rough=0.35,
                                  notes=M.MATERIALS["steel_powdercoat"]["notes"] + "; base colour " + spec["colour_note"])
    zinc = "zinc_diecast_chrome"
    sh = Sheet()

    a = Asset(asset_id, name=spec["name"], make="Uline (manufactured by Tennsco, inferred)",
              model=f"{K['uline']} ({K['title']}); Tennsco {K['tennsco']}",
              identified=spec.get("identified", "likely"), custom_or_off_the_shelf="off_the_shelf",
              sources=K["sources_extra"] + spec.get("sources", []),
              notes=spec.get("notes", ""), out_dir=out_dir)

    # ================================================================ body
    body = a.link("body")
    # --- mass (real gauge sheet areas incl. formed flanges) ---
    fl = 0.025                                                   # typical formed flange width
    sh.add(body, "side_l", D * (H - H_FOOT) + 2 * fl * H, G["side"], (0, -W / 2, H / 2), (D, 0.01, H),
           "side panel + front return (jamb) + rear flange")
    sh.add(body, "side_r", D * (H - H_FOOT) + 2 * fl * H, G["side"], (0, W / 2, H / 2), (D, 0.01, H))
    sh.add(body, "back", W * (H - H_FOOT) + 2 * fl * H, G["back"], (-D / 2, 0, H / 2), (0.01, W, H),
           "back panel + shelf-adjustment strips (lances)")
    sh.add(body, "top", W * D + 2 * fl * (W + D), G["top"], (0, 0, H - 0.01), (D, W, 0.02), "top + flanges")
    sh.add(body, "header", W * 0.06, G["header"], (xd, 0, dt + 0.01), (0.02, W, 0.04),
           "header channel behind/above the doors")
    sh.add(body, "bottom", W * (D - T_DOOR) + 2 * fl * (W + D), G["bottom"], (0, 0, zb_top - 0.01),
           (D, W, 0.02), "fixed bottom pan")
    sh.add(body, "sill", W * (db - H_FOOT + 0.04), G["sill"], (xd, 0, db / 2), (0.02, W, db), "sill / kick plate")
    shelf_d = K["shelf_usable_in"][1] * IN
    shelf_w = K["shelf_usable_in"][0] * IN
    shelf_x0 = -D / 2 + 0.012
    shelf_zs = [zb_top + p * IN for p in K["shelf_pos_in"]]
    for i, zs in enumerate(shelf_zs):
        area = shelf_w * shelf_d + 2 * 0.025 * (shelf_w + shelf_d) + 2 * 0.019 * shelf_w  # pan + flanges + front hem
        sh.add(body, f"shelf_{i + 1}", area, G["shelf"], (shelf_x0 + shelf_d / 2, 0, zs - 0.012),
               (shelf_d, shelf_w, 0.025), "adjustable shelf pan, 1 in flanges + front hem")
    body.mass_part("feet_hw", 4 * 0.035 + 0.30, (0, 0, 0.3), size=(D, W, 0.6))  # 4 glides + 44 bolts/nuts (est.)

    # --- visuals (real gauge, no mass: mass is in the parts above) ---
    P = paint_key

    def vbox(lk, nm, x0, x1, y0, y1, z0, z1, mat=P):
        lk.box(nm, (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), mat,
               collision=False, mass=False)

    def cbox(lk, nm, x0, x1, y0, y1, z0, z1, mat="steel_sheet_panel"):
        lk.box(nm, (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), mat,
               visual=False, mass=False)

    ts, tb, tt = GA[G["side"]], GA[G["back"]], GA[G["top"]]
    vbox(body, "v_side_l", -D / 2, xd, -W / 2, -W / 2 + ts, H_FOOT, H)
    vbox(body, "v_side_r", -D / 2, xd, W / 2 - ts, W / 2, H_FOOT, H)
    vbox(body, "v_jamb_l", xd - ts, xd, -W / 2, -W / 2 + JAMB_W, db, dt)
    vbox(body, "v_jamb_r", xd - ts, xd, W / 2 - JAMB_W, W / 2, db, dt)
    vbox(body, "v_back", -D / 2, -D / 2 + tb, -W / 2, W / 2, H_FOOT, H)
    vbox(body, "v_top", -D / 2, xf, -W / 2, W / 2, H - tt, H)
    vbox(body, "v_top_front", xf - tt, xf, -W / 2, W / 2, dt + GAP_EDGE, H)
    vbox(body, "v_header", xd - tt, xd, -W / 2, W / 2, dt - 0.030, dt + GAP_EDGE)
    vbox(body, "v_bottom", -D / 2, xd, -W / 2, W / 2, zb_top - GA[G["bottom"]], zb_top)
    vbox(body, "v_bot_flange", xd - GA[G["bottom"]], xd, -W / 2, W / 2, zb_top - 0.02, db + 0.030)
    vbox(body, "v_sill", xf - 0.002 - GA[G["sill"]], xf - 0.002, -W / 2, W / 2, H_FOOT, db - GAP_EDGE)
    for i, zs in enumerate(shelf_zs):
        tsh = GA[G["shelf"]]
        y0, y1 = -shelf_w / 2, shelf_w / 2
        vbox(body, f"v_shelf_{i + 1}", shelf_x0, shelf_x0 + shelf_d, y0, y1, zs - tsh, zs)
        vbox(body, f"v_shelf_{i + 1}_lip", shelf_x0 + shelf_d - tsh, shelf_x0 + shelf_d, y0, y1, zs - 0.025, zs)
        for sy in (-1, 1):  # shelf clips (lances) under each corner
            for xx in (shelf_x0 + 0.02, shelf_x0 + shelf_d - 0.03):
                vbox(body, f"v_clip_{i + 1}_{'lr'[sy > 0]}_{'bf'[xx > 0]}", xx, xx + 0.012,
                     sy * (W / 2 - ts) - (0.006 if sy > 0 else 0), sy * (W / 2 - ts) + (0.006 if sy < 0 else 0),
                     zs - 0.025, zs - 0.012)
    # leveling feet: visual cylinders + box colliders (steel glides)
    feet = [(sx * (D / 2 - 0.03), sy * (W / 2 - 0.03)) for sx in (-1, 1) for sy in (-1, 1)]
    for k, (fx, fy) in enumerate(feet):
        body.cylinder(f"foot_{k}", 0.0125, H_FOOT, (fx, fy, H_FOOT / 2), "steel_bare", collision=False, mass=False)
        cbox(body, f"c_foot_{k}", fx - 0.0125, fx + 0.0125, fy - 0.0125, fy + 0.0125, 0.0, H_FOOT, "steel_bare")
    # --- colliders (10 mm slabs inside the real envelope) ---
    cbox(body, "c_side_l", -D / 2, xd - 0.0005, -W / 2, -W / 2 + COL_T, H_FOOT, H)
    cbox(body, "c_side_r", -D / 2, xd - 0.0005, W / 2 - COL_T, W / 2, H_FOOT, H)
    cbox(body, "c_back", -D / 2, -D / 2 + COL_T, -W / 2 + COL_T, W / 2 - COL_T, H_FOOT, H)
    cbox(body, "c_top", -D / 2, xd - 0.0005, -W / 2, W / 2, H - COL_T, H)
    cbox(body, "c_bottom", -D / 2 + COL_T, xd - 0.0005, -W / 2 + COL_T, W / 2 - COL_T, zb_top - COL_T, zb_top)
    cbox(body, "c_jamb_l", xd - COL_T, xd - 0.0005, -W / 2, -W / 2 + JAMB_W, db, dt)
    cbox(body, "c_jamb_r", xd - COL_T, xd - 0.0005, W / 2 - JAMB_W, W / 2, db, dt)
    cbox(body, "c_header", xd - COL_T, xd - 0.0005, -W / 2 + JAMB_W, W / 2 - JAMB_W, dt - 0.030, dt)
    cbox(body, "c_bot_flange", xd - COL_T, xd - 0.0005, -W / 2 + JAMB_W, W / 2 - JAMB_W, db, db + 0.030)
    cbox(body, "c_sill_back", xd - COL_T, xd - 0.0005, -W / 2 + COL_T, W / 2 - COL_T, H_FOOT, db)
    for i, zs in enumerate(shelf_zs):
        cbox(body, f"c_shelf_{i + 1}", shelf_x0, shelf_x0 + shelf_d, -shelf_w / 2, shelf_w / 2, zs - 0.012, zs)

    # top front band (above the doors) and sill (below the doors), with the lock-bar pockets
    yb = CENTER_GAP / 2 + BAR_FROM_EDGE            # lock bar centre-line (door_r side)
    hw = BAR_W / 2 + POCKET_CLR
    hx = BAR_T / 2 + POCKET_CLR
    pd = BAR_ENGAGE + 0.004                        # pocket depth

    def band_with_pocket(nm, zA, zB, pocket_at_bottom):
        """Band over x [xd, xf] (front 2 mm recessed for the sill), z [zA, zB], with a pocket for the bar
        at its door-side face: pocket_at_bottom=True -> pocket opens downward (top band)."""
        x1 = xf
        if pocket_at_bottom:
            zp0, zp1 = zA, zA + pd
            cbox(body, f"c_{nm}_main", xd, x1, -W / 2, W / 2, zp1, zB)
        else:
            zp0, zp1 = zB - pd, zB
            cbox(body, f"c_{nm}_main", xd, x1, -W / 2, W / 2, zA, zp0)
        cbox(body, f"c_{nm}_l", xd, x1, -W / 2, yb - hw, zp0, zp1)
        cbox(body, f"c_{nm}_r", xd, x1, yb + hw, W / 2, zp0, zp1)
        # keeper lip with a 45 deg lead-in on its door-side edge (stamped/nylon-guide chamfer): a bar tip
        # that meets it with the door slightly ajar is cammed back (door pulled shut) instead of jamming
        c = LEADIN
        if pocket_at_bottom:
            cbox(body, f"c_{nm}_lip", xb + hx, x1, yb - hw, yb + hw, zp0 + c, zp1)
            cbox(body, f"c_{nm}_lip2", xb + hx + c, x1, yb - hw, yb + hw, zp0, zp0 + c)
            zc = zp0 + c
        else:
            cbox(body, f"c_{nm}_lip", xb + hx, x1, yb - hw, yb + hw, zp0, zp1 - c)
            cbox(body, f"c_{nm}_lip2", xb + hx + c, x1, yb - hw, yb + hw, zp1 - c, zp1)
            zc = zp1 - c
        s2 = c * math.sqrt(2)
        body.box(f"c_{nm}_leadin", (s2, 2 * hw, s2), (xb + hx + c, yb, zc), "steel_sheet_panel", rot_deg=(0, 45, 0),
                 visual=False, mass=False)
        cbox(body, f"c_{nm}_back", xd, xb - hx, yb - hw, yb + hw, zp0, zp1)
    band_with_pocket("top_front", dt + GAP_EDGE, H, True)
    band_with_pocket("sill", H_FOOT, db - GAP_EDGE, False)

    # ================================================================ doors
    y_hinge = W / 2 + HINGE_OUT
    x_hinge = xf - HINGE_BACK
    z_mid = (db + dt) / 2
    door_h = dt - db
    door_w = W / 2 - CENTER_GAP / 2
    td = GA[G["door"]]
    doors = {}
    for side, sgn in (("l", -1), ("r", 1)):
        lk = a.link(f"door_{side}", pos=(x_hinge, sgn * y_hinge, z_mid))
        doors[side] = lk
        y_in, y_out = sgn * CENTER_GAP / 2, sgn * W / 2
        ylo, yhi = min(y_in, y_out), max(y_in, y_out)
        yc = (ylo + yhi) / 2
        # mass: front skin + 4 returns + 2 full-height reinforcing hat channels (IH-1105 fig: door 8)
        area = door_w * door_h + 2 * T_DOOR * (door_w + door_h) + 2 * 0.08 * door_h
        sh.add(lk, f"door_{side}_pan", area, G["door"], (xb, yc, z_mid), (T_DOOR, door_w, door_h),
               "skin + returns + 2 hat-channel stiffeners")
        vbox(lk, f"v_skin", xf - td, xf, ylo, yhi, db, dt)
        vbox(lk, f"v_ret_top", xd, xf, ylo, yhi, dt - td, dt)
        vbox(lk, f"v_ret_bot", xd, xf, ylo, yhi, db, db + td)
        vbox(lk, f"v_ret_in", xd, xf, (y_in - td if sgn > 0 else y_in), (y_in if sgn > 0 else y_in + td), db, dt)
        vbox(lk, f"v_ret_out", xd, xf, (y_out - td if sgn > 0 else y_out), (y_out if sgn > 0 else y_out + td), db, dt)
        for k, fy in enumerate((0.33, 0.67)):     # stiffener channels (visual, inside)
            yy = ylo + fy * door_w
            vbox(lk, f"v_stiff_{k}", xd, xd + 0.012, yy - 0.015, yy + 0.015, db + 0.02, dt - 0.02)
        # colliders: main slab + top/bottom edge strips; door_r strips are slotted for the lock bars
        e = 0.030
        cbox(lk, "c_door", xd, xf, ylo, yhi, db + e, dt - e)
        for nm, z0, z1 in (("top", dt - e, dt), ("bot", db, db + e)):
            if side == "r":
                cbox(lk, f"c_{nm}_a", xd, xf, ylo, yb - hw, z0, z1)
                cbox(lk, f"c_{nm}_b", xd, xf, yb + hw, yhi, z0, z1)
            else:
                cbox(lk, f"c_{nm}", xd, xf, ylo, yhi, z0, z1)
        # hinge knuckles (visual; frame-side halves on the body)
        n_h = K["hinges_per_door"]
        zh = np.linspace(db + 0.10, dt - 0.10, n_h)
        for k, z in enumerate(zh):
            lk.cylinder(f"knuckle_{k}", 0.005, 0.045, (x_hinge, sgn * y_hinge, z + 0.0225), "steel_bare",
                        collision=False, mass=True)
            body.cylinder(f"knuckle_{side}_{k}", 0.005, 0.045, (x_hinge, sgn * y_hinge, z - 0.0225), "steel_bare",
                          collision=False, mass=True)
            body.cylinder(f"pin_{side}_{k}", 0.0025, 0.095, (x_hinge, sgn * y_hinge, z), "steel_bare",
                          collision=False, mass=True)
    door_l, door_r = doors["l"], doors["r"]
    # right door overlap lip over the left door's free edge (holds the passive door shut)
    lip_y0, lip_y1 = -CENTER_GAP / 2 - LIP_W, CENTER_GAP / 2 + 0.010
    door_r.box("lip", (LIP_T, lip_y1 - lip_y0, door_h - 0.02), (xf + 0.0005 + LIP_T / 2, (lip_y0 + lip_y1) / 2, z_mid),
               P, mass=True)

    # ================================================================ handle (L-handle with key)
    yh = CENTER_GAP / 2 + HUB_FROM_EDGE
    esc_x0, esc_x1 = xf, xf + 0.008
    door_r.box("escutcheon", (0.008, 0.036, 0.110), ((esc_x0 + esc_x1) / 2, yh, hub_z - 0.030), zinc, mass=False)
    door_r.mass_part("escutcheon_lock", 0.15, (xf + 0.004, yh, hub_z - 0.03), size=(0.03, 0.036, 0.11))
    handle = a.link("handle", pos=(xf, yh, hub_z))
    lug_x0, lug_x1 = esc_x1 + 0.0005, esc_x1 + 0.0065
    lev_x0, lev_x1 = xf + 0.020, xf + 0.031
    handle.cylinder("hub", 0.011, lev_x1 - lug_x0, ((lug_x0 + lev_x1) / 2, yh, hub_z), zinc, axis="X")
    lever_len = 0.110
    handle.box("lever", (lev_x1 - lev_x0, 0.016, lever_len), ((lev_x0 + lev_x1) / 2, yh, hub_z - lever_len / 2 - 0.004),
               zinc, mass=False)
    # die-cast levers are cored (open C-section back): ~half the solid volume (estimate)
    handle.mass_part("lever_cored", 0.5 * 6600.0 * (lev_x1 - lev_x0) * 0.016 * lever_len,
                     ((lev_x0 + lev_x1) / 2, yh, hub_z - lever_len / 2 - 0.004),
                     size=(lev_x1 - lev_x0, 0.016, lever_len))
    handle.cylinder("key_cyl", 0.0085, 0.004, (lev_x1 + 0.002, yh, hub_z), "steel_bare", axis="X", collision=False)
    # stop lug on the hub (points +z when the lever points down) and stop blocks on the escutcheon
    r0, r1, lw = 0.0125, 0.0215, 0.006
    lug2d = _rect(-lw / 2, lw / 2, r0, r1)                       # (y, z) relative to the hub axis
    handle.box("stop_lug", (lug_x1 - lug_x0, lw, r1 - r0), ((lug_x0 + lug_x1) / 2, yh, hub_z + (r0 + r1) / 2), zinc)

    def block_at(beta):  # block centred at angle beta (from +y towards +z) in the (y,z) plane
        B = _rect(r0, r1, -lw / 2, lw / 2)                      # radial along +y
        return _rot(B, np.zeros(2), beta)

    def contact_for(beta, sign):
        return first_contact([lug2d], np.zeros(2), [block_at(beta)], sign, max_deg=120, step_deg=0.02)

    def touching(beta, theta):
        return _poly_overlap(_rot(lug2d, np.zeros(2), theta), block_at(beta), 1e-6)

    def boundary(theta, lo, hi, overlap_below):
        """beta where the block starts/stops touching the lug held at theta (bisection)."""
        for _ in range(50):
            mid = (lo + hi) / 2
            if touching(mid, theta) == overlap_below:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    # lug at theta=0 points +z (90 deg). Closing (theta<0) turns it towards +y (decreasing angle):
    # closed-stop block = largest beta < 90 deg not touching the lug at theta=0 (minus 0.2 deg margin).
    margin = math.radians(0.2)
    beta_closed = boundary(0.0, math.radians(30), math.radians(90), False) - margin
    # open-stop block = smallest beta > 180 deg not touching the lug at theta=+90 deg (plus margin)
    beta_open = boundary(math.pi / 2, math.radians(180), math.radians(260), True) + margin
    c_closed = contact_for(beta_closed, -1)
    c_open = contact_for(beta_open, +1)
    for nm, beta in (("stop_closed", beta_closed), ("stop_open", beta_open)):
        cy, cz = (r0 + r1) / 2 * math.cos(beta), (r0 + r1) / 2 * math.sin(beta)
        door_r.box(nm, (lug_x1 - lug_x0, r1 - r0, lw), ((lug_x0 + lug_x1) / 2, yh + cy, hub_z + cz), zinc,
                   rot_deg=(math.degrees(beta), 0, 0), mass=True)
    handle_stops = (round(c_closed, 4), round(c_open, 4))

    # ================================================================ lock bars + cam
    bars = {}
    for nm, sgn in (("bar_top", 1), ("bar_bot", -1)):
        tip_end = (dt + GAP_EDGE + BAR_ENGAGE) if sgn > 0 else (db - GAP_EDGE - BAR_ENGAGE)
        cam_end = hub_z + sgn * 0.020
        z0, z1 = sorted((tip_end, cam_end))
        lk = a.link(nm, pos=(xb, yb, (z0 + z1) / 2))
        bars[nm] = lk
        lk.box("bar", (BAR_T, BAR_W, z1 - z0), (xb, yb, (z0 + z1) / 2), "steel_bare", collision=False)
        tz0, tz1 = (tip_end - 0.020, tip_end) if sgn > 0 else (tip_end, tip_end + 0.020)
        lk.box("tip", (BAR_T, BAR_W, tz1 - tz0), (xb, yb, (tz0 + tz1) / 2), "steel_bare", visual=False, mass=False)
        bars[nm + "_tipz"] = (tz0, tz1)
    door_r.cylinder("cam", 0.016, 0.003, (xd + 0.004, yh - 0.008, hub_z), "steel_bare", axis="X", collision=False)

    # ================================================================ joints
    # door stops from the 2-D (top view) geometry: door slab vs carcass/jambs/other door/lip
    def door_poly(side):
        sgn = -1 if side == "l" else 1
        y_in, y_out = sgn * CENTER_GAP / 2, sgn * W / 2
        return _rect(xd, xf, min(y_in, y_out), max(y_in, y_out))
    carcass = [_rect(-D / 2, xd - 0.0005, -W / 2, -W / 2 + COL_T), _rect(-D / 2, xd - 0.0005, W / 2 - COL_T, W / 2),
               _rect(xd - COL_T, xd - 0.0005, -W / 2, -W / 2 + JAMB_W), _rect(xd - COL_T, xd - 0.0005, W / 2 - JAMB_W, W / 2),
               _rect(xd - COL_T, xd - 0.0005, -W / 2 + JAMB_W, W / 2 - JAMB_W)]   # header / bottom flange
    esc2d = _rect(xf, xf + 0.031, yh - 0.018, yh + 0.018)        # escutcheon + handle envelope on door_r
    lip2d = _rect(xf + 0.0005, xf + 0.0005 + LIP_T, lip_y0, lip_y1)
    pr = np.array([x_hinge, y_hinge])
    pl = np.array([x_hinge, -y_hinge])
    r_open_lever_down = first_contact([door_poly("r"), lip2d, esc2d], pr, carcass, +1)
    lever2d = _rect(xf, xf + 0.031, yh - 0.018, yh + 0.004 + 0.110)   # lever turned to +90 deg (open)
    r_open = first_contact([door_poly("r"), lip2d, esc2d, lever2d], pr, carcass, +1)
    r_close = first_contact([door_poly("r"), lip2d], pr, carcass + [door_poly("l")], -1, max_deg=10)
    l_open = first_contact([door_poly("l")], pl, carcass, -1)
    l_close = first_contact([door_poly("l")], pl, carcass, +1, max_deg=10)
    l_open_blocked = first_contact([door_poly("l")], pl, [lip2d], -1, max_deg=10)
    door_stops = dict(r=(r_close or 0.0, r_open), l=(l_open, l_close or 0.0))

    hinge_damp = 0.2   # N m s/rad: steel pin in knuckles, light grease (estimate)
    a.revolute("door_l_hinge", body, door_l, anchor=(x_hinge, -y_hinge, z_mid), axis="Z",
               stop=(round(door_stops["l"][0], 4), round(door_stops["l"][1], 4)), damping=hinge_damp,
               travel_preset=[("handle_turn", round(math.pi / 2, 4)), ("door_r_hinge", round(math.pi / 2, 4))],
               notes="passive left door; closed stop = door inner face on the side-panel front return, header "
                     "strip and bottom flange; open stop = door hinge-side return on the side panel (~180 deg); "
                     "held shut by door_r's overlap lip while door_r is closed (open door_r first)",
               source="geometry: Uline IH-1105/IH-1106 figures; dims from catalogue + scan")
    a.revolute("door_r_hinge", body, door_r, anchor=(x_hinge, y_hinge, z_mid), axis="Z",
               stop=(round(door_stops["r"][0], 4), round(door_stops["r"][1], 4)), damping=hinge_damp,
               travel_preset=[("handle_turn", round(math.pi / 2, 4))],
               notes="active right door with the locking handle; closes onto the front frame (and its lip over "
                     "a closed left door); cannot open while the lock bars are extended (handle < ~72 deg)",
               source="Uline IH-1105/IH-1106: handle on the right-hand door, 3-point locking")
    preset_r = [("handle_turn", round(math.pi / 2, 4))]
    preset_l = [("handle_turn", round(math.pi / 2, 4)), ("door_r_hinge", round(math.pi / 2, 4))]
    hold_r = [("door_r_hinge", 0.0)]
    handle_damp = 0.03   # N m s/rad: lock body + cam + nylon guide friction as viscous damping (estimate: a
    #                      released lever sinks back from horizontal in ~2 s instead of slamming)
    a.revolute("handle_turn", door_r, handle, anchor=(xf, yh, hub_z), axis="X", stop=handle_stops,
               damping=handle_damp, travel_preset=hold_r,
               notes="L-handle: 0 = lever down (locked: bars extended), +pi/2 = lever toward the hinge side "
                     "(open: bars retracted). Stops = hub lug on escutcheon stop blocks. No return spring "
                     "(the lever's own weight takes it back towards 0).",
               source="Uline IH-1105 figs 10-14 (open = lever horizontal, closed = lever down)")
    ratio_m_per_rad = BAR_STROKE / (math.pi / 2)
    for nm, sgn in (("bar_top", 1), ("bar_bot", -1)):
        lk = bars[nm]
        jb = a.prismatic(f"{nm}_slide", door_r, lk, anchor=(xb, yb, lk.pos[2]), axis="Z",
                    stop=((-BAR_STROKE, 0.0) if sgn > 0 else (0.0, BAR_STROKE)), damping=2.0,
                    travel_preset=hold_r,
                    notes="lock bar in nylon guides; travel set by the cam (rack-and-pinion to handle_turn): "
                          "driven joint - push the handle, not the bar (a force on the bar alone must also lift "
                          "the lever's weight through the 9.55 mm cam: ~10 N); "
                          "0 = extended into the pocket", source="Uline IH-1105 fig 13/14; stroke estimate")
        cd = dict(jb.GetPrim().GetCustomDataByKey("exowatt"))
        cd["travel_driven_by"] = "joints/handle_turn"
        jb.GetPrim().SetCustomDataByKey("exowatt", _to_vt(cd))
    # cam = rack-and-pinion couplings (PhysX), handle_turn -> bar slides
    st = a.stage
    for nm, sgn in (("bar_top", 1), ("bar_bot", -1)):
        p = st.DefinePrim(f"/{asset_id}/joints/cam_{nm}", "PhysxPhysicsRackAndPinionJoint")
        p.CreateRelationship("physics:body0").SetTargets([handle.path])
        p.CreateRelationship("physics:body1").SetTargets([bars[nm].path])
        p.CreateRelationship("physics:hinge").SetTargets([Sdf.Path(f"/{asset_id}/joints/handle_turn")])
        p.CreateRelationship("physics:prismatic").SetTargets([Sdf.Path(f"/{asset_id}/joints/{nm}_slide")])
        # ratio: handle angle per bar travel. Units (deg per m, Kit parser) and sign set by spec["rp_unit"]
        r = sgn * (1.0 / ratio_m_per_rad)    # rad per m; sign verified in Isaac 6.1 (top bar retracts as theta grows)
        p.CreateAttribute("physics:ratio", Sdf.ValueTypeNames.Float).Set(float(r * spec.get("rp_scale", 180 / math.pi)))
        p.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        p.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        p.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(0, 0, 0))
        p.CreateAttribute("physics:localPos1", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(0, 0, 0))
        p.CreateAttribute("physics:localRot0", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(1, 0, 0, 0))
        p.CreateAttribute("physics:localRot1", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(1, 0, 0, 0))
        p.SetCustomDataByKey("exowatt", _to_vt(dict(
            kind="cam coupling (rack-and-pinion)", ratio_m_per_rad=ratio_m_per_rad * (-sgn), ratio_units="physics:ratio in deg per m (Kit parser; verified)",
            notes="bar travel = ratio x handle angle; 90 deg of handle = 15 mm of bar (cam radius 9.55 mm, estimate)")))

    # ================================================================ affordances
    r_grip = 0.085                                    # grasp point on the lever, from the axis
    lev_xc = (lev_x0 + lev_x1) / 2
    a.affordance(handle, "lever", pos=(lev_xc, yh, hub_z - r_grip), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="lever", joint="handle_turn", action_dir=(0, 1, 0), open_at=math.pi / 2, travel_preset=hold_r,
                 grip_width_m=0.016, grip_depth_m=lev_x1 - lev_x0 + 0.011,
                 notes=f"pinch the lever across its 16 mm width ~{r_grip * 1000:.0f} mm below the axis and move it "
                       "on the arc toward the hinge side (+y at the start); bars clear the keepers past ~72 deg. "
                       "The lever drops back to 0 (locked) under its own weight when released.")
    a.affordance(handle, "door_r_pull", pos=(lev_xc, yh, hub_z - r_grip), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="pull_handle", joint="door_r_hinge", action_dir=(1, 0, 0), open_at=math.radians(90),
                 travel_preset=preset_r,
                 grip_width_m=0.016, grip_depth_m=lev_x1 - lev_x0 + 0.011,
                 notes="after turning the lever to open (>= 72 deg, hold it there), pull the door outward (+x at "
                       "the start, then along the swing arc about the +y hinge)")
    edge_z = z_mid
    a.affordance(door_r, "door_r_edge", pos=(xb, CENTER_GAP / 2 + 0.010, edge_z), approach=(0, 1, 0), close=(1, 0, 0),
                 type="grasp", joint="door_r_hinge", action_dir=(1, 0, 0), open_at=math.radians(90),
                 travel_preset=preset_r,
                 grip_width_m=T_DOOR + LIP_T + 0.0005, grip_depth_m=0.010,
                 notes="pinch the right door's free edge across its 19 mm depth (door already unlatched and "
                       "ajar); approach from the opening side")
    a.affordance(door_l, "door_l_edge", pos=(xb, -CENTER_GAP / 2 - 0.010, edge_z), approach=(0, -1, 0),
                 close=(1, 0, 0), type="grasp", joint="door_l_hinge", action_dir=(1, 0, 0), open_at=-math.radians(90),
                 travel_preset=preset_l,
                 grip_width_m=T_DOOR, grip_depth_m=0.010,
                 notes="left (passive) door: no handle. Open door_r first, then reach into the gap and pinch the "
                       "left door's free edge (19 mm) and pull +x")
    a.state_attr("latched", Sdf.ValueTypeNames.Bool, True,
                 "True while the lock bars engage the keepers (handle_turn < ~72 deg); updated by behavior_<id>.py")
    sites = [("top", (0.0, 0.0, H))] + [(f"shelf_{i + 1}", (shelf_x0 + shelf_d / 2, 0.0, zs)) for i, zs in enumerate(shelf_zs)] \
        + [("bottom", (shelf_x0 + shelf_d / 2, 0.0, zb_top))]
    for nm, pos in sites:
        a.affordance(body, f"place_{nm}", pos=pos, approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                     notes=f"{nm} surface at z = {pos[2]:.3f} m (painted steel); usable "
                           f"{shelf_w * 1000:.0f} x {shelf_d * 1000:.0f} mm" + (" (inside: open both doors)" if nm != "top" else ""))

    # ================================================================ save
    total_geo = sum(lk.mass_props()[0] for lk in a.links.values())
    extra = dict(
        catalogue=dict(uline=K["uline"], dims_in=(K["W"] / IN, K["D"] / IN, K["H"] / IN),
                       catalogue_mass_kg=round(K["catalogue_mass_lb"] * LB, 2),
                       ship_mass_kg=round(K["ship_mass_lb"] * LB, 2), inside_in=K["inside_in"]),
        placement=spec["placement"], colour_scan_srgb=spec["colour_srgb"],
        mechanism="handle_turn -> cam (PhysX rack-and-pinion x2) -> bar_top/bar_bot slides; bar tips in "
                  "pockets of the top band / sill block door_r; door_r overlap lip blocks door_l",
        door_stop_rad=dict(door_l=list(door_stops["l"]), door_r=list(door_stops["r"]),
                           door_l_blocked_by_lip_at=l_open_blocked if l_open_blocked is not None else 0.0),
    )
    res = a.save(dims_m=(D, W, H), extra=extra)
    return dict(asset=a, mass=res["mass"], per_link=res["per_link"], sheet_rows=sh.rows, door_stops=door_stops,
                handle_stops=handle_stops, l_blocked=l_open_blocked, K=K, shelf_zs=shelf_zs,
                hub=(xf, yh, hub_z), bars=dict(top=bars["bar_top_tipz"], bot=bars["bar_bot_tipz"]),
                total_geo=total_geo)
