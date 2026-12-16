"""Shared builder for the Uline lab cabinet workbenches 72 x 30 in (bench_mobile_1/2/3).

Real product: Uline H-12026 "Mobile Lab Cabinet Workbench - 72 x 30"" for all three benches (bench_mobile_1/2/3),
the catalogue part the lab uses (3 x H-12026). mobile=False (H-12023 on leg pads) is kept for other benches only.

One asset = body (steel housing, posts, frame, shelves, 1" black phenolic top) + two piano-hinged
doors + the L-handle of the right (+Y) door with its lock cam + (mobile only) four Uline H-7003
5 x 1-1/4" polyurethane locking swivel casters, each = fork (swivel joint) + wheel (axle joint) +
brake pedal (over-centre lever whose engaged position is the shoe resting on the tread).

Item frame (CONVENTIONS.md): origin = footprint centre on the floor, +X = front (doors), +Z up,
+Y = the viewer's right when facing the doors.

Every number has a source tag; the table is in bench_mobile_1/README.md.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "_lib"
sys.path.insert(0, str(LIB))
from eqkit import Asset, _to_vt  # noqa: E402
from pxr import Gf, Sdf, UsdPhysics  # noqa: E402
import materials as M  # noqa: E402

# visual variants of library materials (same physics; eqkit looks the density up by this name)
for _alias, _key in (("steel_grey", "steel_powdercoat"), ("steel_dark", "steel_powdercoat"),
                     ("phenolic_black", "phenolic_top"), ("chrome", "steel_bare"), ("zinc", "steel_bare"),
                     ("pu_tread", "polyurethane_tread"), ("hub_grey", "polypropylene")):
    M.MATERIALS.setdefault(_alias, dict(M.MATERIALS[_key]))
# Local materials (registered before building, per the lab-equip brief):
M.MATERIALS.setdefault("steel_door_panel", dict(
    M.MATERIALS["steel_powdercoat"], e=0.05,
    notes="powder-coated 18 ga door pan: friction/density as steel_powdercoat; restitution 0.05 (estimate): a "
          "thin sheet panel striking a frame or post dissipates the impact in panel bending/vibration and the "
          "door does not rebound measurably (cabinet doors close dead)"))
M.MATERIALS.setdefault("zinc_diecast", dict(
    M.MATERIALS["steel_bare"], density=6600.0,
    notes="Zamak 3 zinc die-cast (cabinet L-handles): density 6.6 g/cm3 (ASM Handbook vol. 2, zinc alloys); "
          "friction as plated steel"))
for _alias, _key in (("door_grey", "steel_door_panel"), ("chrome_zinc", "zinc_diecast")):
    M.MATERIALS.setdefault(_alias, dict(M.MATERIALS[_key]))

IN = 0.0254
RHO_STEEL = 7850.0
GA = {14: 0.001897, 15: 0.001709, 18: 0.001214, 22: 0.000759}   # US standard sheet gauge (in -> m)

# --- catalogue (Uline H-12026 / H-12023 product pages, 2025 archive) ----------------------------
TOP_D, TOP_W, TOP_T = 30.125 * IN, 72.0 * IN, 1.0 * IN            # tabletop 72 x 30-1/8", 1" phenolic
HD, HW = 25.625 * IN, 69.0 * IN                                   # steel housing 69 x 25-5/8" (W x D)
IN_W, IN_D, IN_H = 67.5 * IN, 24.375 * IN, 23.375 * IN            # cabinet inside W x D x H
OPEN_W2 = 61.4 * IN / 2                                           # door opening (both doors open) 61.4"
SHELF_W, SHELF_D, SHELF_LIP = 67.5 * IN, 23.375 * IN, 0.75 * IN   # adjustable shelf, 3/4" lip
# --- estimates (stated in README) -------------------------------------------------------------
HH = 0.645            # housing height (posts/panels): fits catalogue min heights & the scan (estimate)
POST = 1.5 * IN       # corner post 1-1/2" square, 14 ga (gauge: catalogue; size: estimate)
FRAME_RET = 0.016     # front frame return depth (estimate)
DOOR_T = 0.019        # door pan + welded hat channel depth ~3/4" (estimate)
DOOR_OVL = 0.012      # door overlaps the frame by 12 mm all round (estimate)
GAP = 0.001           # door back face to frame face
SHELF_TOP_Z = 0.395   # centre shelf (scan: internal shelf ~0.41 m; one of 3 positions 4" apart)
FOOT_PLATE = (0.10, 0.10, 0.005)
# --- casters: Uline H-7003 (catalogue: 5 x 1-1/4" polyurethane, 1,200 lb/set, 12 lb/set) ----------
R_W, W_W = 2.5 * IN, 1.25 * IN
CH = 6.75 * IN        # overall caster height: H-12026 vs H-12023 height range difference (6-3/4")
LEAD = 0.041          # swivel lead (offset) of a 5" medium-duty plate caster, 1-5/8" (typical; estimate)
CASTER_KG = 12 * 0.45359237 / 4      # 1.361 kg per caster (catalogue set weight / 4)
WHEEL_KG = 0.48                      # 5x1-1/4 PU-on-polyolefin wheel (geometry x PU density, ~1 lb)
PLATE = (0.102, 0.114, 0.003)        # 4 x 4-1/2" top plate (typical size; estimate)
PEDAL_PIVOT = (0.112, 0.084)         # pedal pivot: (trail distance from swivel axis, height) (design)
PHI_E, PHI_R = math.radians(10.0), math.radians(-12.0)   # pedal lean: engaged (toward wheel) / released
# brake / rolling physics (estimates, README):
CRR = 0.010           # rolling resistance coefficient, PU tread on smooth concrete (~1 % of load)
# wheel lock while the brake is engaged = a FIXED joint fork -> wheel (joints/caster_<k>_lock, physics:jointEnabled
# = engaged; the behaviour re-frames it at the wheel's current angle on engagement). It replaced a stiff axle drive
# (1e6 N*m/rad, 2e5 N*m*s/rad): under GPU dynamics in the composed lab (338 bodies) that drive did not hold at all
# (20 N push: wheels rolled freely, bench coasted ~1 cm/s until it slept; tools/isaac/disturb_test.py, lab-world
# 2026-11-13), while CPU PhysX held it. A rigid lock is what a locked wheel is; no gain to tune.
C_BEARING = 0.002     # N*m*s/rad axle bearing viscous friction
TORSION_R = 0.008     # m, tread torsional patch radius: mean distance from the centre of a 32 mm long footprint (L/4; PU tread 1.25 in wide, estimate)
C_SWIVEL = 0.05       # N*m*s/rad swivel raceway friction (estimate)
K_DETENT = 1.2        # N*m/rad pedal over-centre detent (behaviour; ~25 N at the pad tip to flip)
DETENT_PRELOAD = 0.05 # rad beyond the rest stop the detent spring aims at
SOLVER_POS_IT, SOLVER_VEL_IT = 128, 4   # TGS: <= 4 velocity iterations (GPU TGS uses the scene-wide max: 64 here
                                       # gave nonphysical step-1 impulses to unrelated assets in the composed lab)
C_PEDAL = 0.03        # N*m*s/rad pedal pivot friction (riveted pivot; estimate)
SHOE_GAP = 0.0005     # shoe-to-tread clearance at the engaged stop (the wheel lock itself is the lock joint)
ARM_T = 0.010         # pedal arm collider thickness (real stamping ~3 mm; mass from the collider volume)

CORNERS = {  # name: (sign x, sign y)  f = front (+X), r = rear; l = -Y (viewer left), r = +Y
    "fl": (1, -1), "fr": (1, 1), "rl": (-1, -1), "rr": (-1, 1)}


def _sheet(area, ga):
    return area * GA[ga] * RHO_STEEL


class Geo:
    """Collect collider boxes per link in the asset frame for the stop sweep / overlap check."""

    def __init__(self):
        self.boxes = {}     # link -> [(center, size, R)]

    def add(self, link, center, size, R=np.eye(3)):
        self.boxes.setdefault(link, []).append((np.asarray(center, float), np.asarray(size, float), R))


def rot_y(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])


def rot_z(t):
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


def _pts_in_box(P, c, s, R, tol=0.0):
    L = (P - c) @ R
    return np.all(np.abs(L) < s / 2 - tol, axis=1)


def _box_surface_pts(c, s, R, step=0.004):
    pts = []
    n = [max(2, int(math.ceil(x / step)) + 1) for x in s]
    g = [np.linspace(-x / 2, x / 2, k) for x, k in zip(s, n)]
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        A, B = np.meshgrid(g[o[0]], g[o[1]], indexing="ij")
        for sgn in (-1, 1):
            Q = np.zeros((A.size, 3))
            Q[:, ax] = sgn * s[ax] / 2
            Q[:, o[0]] = A.ravel()
            Q[:, o[1]] = B.ravel()
            pts.append(Q)
    return np.vstack(pts) @ R.T + c


def door_open_stop(door_boxes, body_boxes, hinge, sign, max_deg=240):
    """First angle (rad, signed) at which the door (boxes about the hinge z axis) touches the body:
    1 deg scan, then 0.1 deg refinement."""
    body_pts = np.vstack([_box_surface_pts(c, s, R, 0.004) for c, s, R in body_boxes])
    door_pts = np.vstack([_box_surface_pts(c, s, R, 0.004) for c, s, R in door_boxes])
    h = np.array([hinge[0], hinge[1], 0.0])
    # only body geometry within reach of the swinging door matters
    reach = max(np.linalg.norm((door_pts - h)[:, :2], axis=1)) + 0.01
    keep = [(c, s, R) for c, s, R in body_boxes if np.linalg.norm((c - h)[:2]) - np.linalg.norm(s) / 2 < reach]
    body_pts = body_pts[np.linalg.norm((body_pts - h)[:, :2], axis=1) < reach]

    def hit_at(deg):
        Rz = rot_z(sign * math.radians(deg))
        dp = (door_pts - h) @ Rz.T + h
        if any(np.any(_pts_in_box(dp, c, s, R)) for c, s, R in keep):
            return True
        for c, s, R in door_boxes:
            if np.any(_pts_in_box(body_pts, Rz @ (c - h) + h, s, Rz @ R)):
                return True
        return False
    for k in range(1, max_deg + 1):
        if hit_at(k):
            d = k - 1.0
            while d < k and not hit_at(d + 0.1):
                d += 0.1
            return sign * math.radians(d + 0.1)
    return sign * math.radians(max_deg)


def overlap_check(geo: Geo, tol=0.0001):
    """Sampled interpenetration test between colliders of different links at the authored pose."""
    probs = []
    links = list(geo.boxes)
    pts = {lk: [_box_surface_pts(c, s, R, 0.004) for c, s, R in geo.boxes[lk]] for lk in links}
    for a in links:
        for b in links:
            if a == b:
                continue
            for i, P in enumerate(pts[a]):
                for j, (c, s, R) in enumerate(geo.boxes[b]):
                    m = _pts_in_box(P, c, s, R, tol)
                    if np.any(m):
                        probs.append(f"{a}[{i}] penetrates {b}[{j}] ({int(m.sum())} pts)")
    return probs


def srgb_to_linear(v: float) -> float:
    """sRGB-encoded 0..1 -> linear (IEC 61966-2-1); USD/MDL diffuseColor is linear."""
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


# Black phenolic top: PBR base colour linear 0.022 (sRGB ~#292929), satin (rough 0.45): estimate (black phenolic /
# black paint diffuse reflectance ~2-4 %); scan top reads sRGB 17-41 under the room lights. Was linear 0.045 at rough
# 0.35 (rendered ~75 sRGB vs the scan's 17-41: room-cleanup review 2026-11-12).
TOP_LIN = (0.022, 0.022, 0.024)


def build(asset_id: str, *, mobile: bool, top_z: float, name: str, model: str, catalogue_kg: float,
          colour=(0.47, 0.47, 0.46), top_colour=TOP_LIN, notes: str = "",
          sources=(), scan: dict | None = None, identified: str = "likely"):
    """colour = the scan median body colour as sRGB 0..1 (e.g. #7a7975 -> (0.478, 0.475, 0.459)); converted to
    linear here, once, for diffuseColor (room-cleanup review 2026-11-12: it used to go in as-is and rendered the
    doors ~171 sRGB against the scan's 84-138). top_colour is already linear."""
    colour = tuple(round(srgb_to_linear(float(v)), 4) for v in colour)
    a = Asset(asset_id, name=name, make="Uline", model=model, identified=identified, sources=list(sources),
              custom_or_off_the_shelf="off_the_shelf", notes=notes)
    a.material("steel_powdercoat", as_name="steel_grey", color=colour, rough=0.55, metal=0.2)
    a.material("phenolic_top", as_name="phenolic_black", color=top_colour, rough=0.45, metal=0.0)
    a.material("steel_bare", as_name="chrome", color=(0.78, 0.78, 0.8), rough=0.2, metal=1.0)
    a.material("steel_bare", as_name="zinc", color=(0.62, 0.63, 0.64), rough=0.35, metal=1.0)
    a.material("polyurethane_tread", as_name="pu_tread", color=(0.18, 0.18, 0.2), rough=0.6, metal=0.0)
    a.material("polypropylene", as_name="hub_grey", color=(0.4, 0.4, 0.42), rough=0.5, metal=0.0)
    a.material("steel_powdercoat", as_name="steel_dark", color=(0.2, 0.2, 0.21), rough=0.5, metal=0.2)
    geo = Geo()

    zt = top_z - TOP_T                 # housing top
    zb = zt - HH                       # housing bottom
    z_open = (zb + 0.050, zt - 0.055)  # door opening (frame rails 50 / 55 mm, estimate)
    dz = (z_open[0] - DOOR_OVL, z_open[1] + DOOR_OVL)
    zh = 0.5 * (dz[0] + dz[1])         # handle hub height = door centre (scan: grip ~0.45-0.5)
    xf = HD / 2                        # front face of the frame
    db, df = xf + GAP, xf + GAP + DOOR_T
    plate_z = CH if mobile else 0.0    # bottom of the foot plates
    foot_top = plate_z + FOOT_PLATE[2]
    if zb - foot_top < -1e-6:
        raise ValueError(f"top_z {top_z}: housing bottom {zb:.4f} below foot plate top {foot_top:.4f}")
    px, py = HD / 2 - POST / 2, HW / 2 - POST / 2

    # ------------------------------------------------------------------ body
    body = a.link("body")

    def bbox(nm, size, center, mat="steel_grey", mass=False, **kw):
        body.box(nm, size, center, mat, mass=mass, **kw)
        geo.add("body", center, size)

    bbox("top", (TOP_D, TOP_W, TOP_T), (0, 0, top_z - TOP_T / 2), mat="phenolic_black", mass=True)
    for k, (sx, sy) in CORNERS.items():
        c = (sx * px, sy * py, 0.5 * (zb + zt))
        body.box(f"post_{k}", (POST, POST, HH), c, "steel_grey", hollow_wall=GA[14])
        geo.add("body", c, (POST, POST, HH))
        # telescoping foot (1-1/4" sq tube, 14 ga) + plate; a caster bolts under the plate (mobile)
        fl = zb - foot_top + 0.15        # 150 mm stays inside the post (estimate)
        body.box(f"foot_{k}", (1.25 * IN, 1.25 * IN, fl), (sx * px, sy * py, foot_top + fl / 2), "zinc",
                 collision=False, hollow_wall=GA[14])
        c = (sx * px, sy * py, plate_z + FOOT_PLATE[2] / 2)
        bbox(f"foot_plate_{k}", FOOT_PLATE, c, mat="zinc", mass=True)
        if mobile:
            c = (sx * px, sy * py, CH - PLATE[2] / 2)
            # caster top plate is bolted to the foot plate: part of the body
            body.box(f"caster_plate_{k}", PLATE, c, "zinc", collision=False, mass=False)
    if mobile:
        body.mass_part("caster_plates", 4 * 0.27, (0, 0, CH - 0.0015), size=(2 * px, 2 * py, 0.003))
    # side panels 22 ga, back 18 ga (colliders 10 mm thick inward, mass from the sheet)
    for sy in (-1, 1):
        bbox(f"side_{'l' if sy < 0 else 'r'}", (HD - 2 * POST, 0.010, HH), (0, sy * (HW / 2 - 0.005), 0.5 * (zb + zt)))
    body.mass_part("side_panels", 2 * _sheet((HD - 2 * POST + 0.05) * HH * 1.15, 22), (0, 0, 0.5 * (zb + zt)),
                   size=(HD, HW, HH))
    bbox("back", (0.010, HW - 2 * POST, HH), (-HD / 2 + 0.005, 0, 0.5 * (zb + zt)))
    body.mass_part("back_panel", _sheet((HW - 2 * POST) * HH * 1.15, 18), (-HD / 2 + 0.005, 0, 0.5 * (zb + zt)),
                   size=(0.01, HW, HH))
    # front frame 15 ga: rails + stiles around the door opening (returns FRAME_RET deep)
    yi = HW / 2 - POST
    bbox("rail_top", (FRAME_RET, 2 * yi, zt - z_open[1]), (xf - FRAME_RET / 2, 0, 0.5 * (zt + z_open[1])))
    bbox("rail_bot", (FRAME_RET, 2 * yi, z_open[0] - zb), (xf - FRAME_RET / 2, 0, 0.5 * (zb + z_open[0])))
    for sy in (-1, 1):
        bbox(f"stile_{'l' if sy < 0 else 'r'}", (FRAME_RET, yi - OPEN_W2, z_open[1] - z_open[0]),
             (xf - FRAME_RET / 2, sy * 0.5 * (yi + OPEN_W2), 0.5 * (z_open[0] + z_open[1])))
    a_front = 2 * yi * HH - 2 * OPEN_W2 * (z_open[1] - z_open[0])
    a_ret = 2 * (2 * OPEN_W2 + (z_open[1] - z_open[0])) * FRAME_RET
    body.mass_part("front_frame", _sheet(a_front + a_ret, 15), (xf - 0.008, 0, 0.5 * (zb + zt)), size=(0.016, HW, HH))
    # top frame + side mounting plates and bottom frame (15 ga channels, estimate 50 mm wide)
    per = 2 * (HW + HD)
    body.mass_part("top_frame", _sheet(per * 0.05, 15), (0, 0, zt - 0.02), size=(HD, HW, 0.04))
    body.mass_part("bottom_frame", _sheet(per * 0.05, 15), (0, 0, zb + 0.02), size=(HD, HW, 0.04))
    # bottom shelf (2 panels on the lower shelf lip) and the adjustable centre shelf (18 ga)
    xs0, xs1 = -HD / 2 + 0.012, xf - FRAME_RET - 0.004
    z_bs = z_open[0] - 0.006
    bbox("shelf_bottom", (xs1 - xs0, IN_W, 0.008), (0.5 * (xs0 + xs1), 0, z_bs - 0.004))
    body.mass_part("shelf_bottom", _sheet(IN_W * IN_D + 2 * IN_W * SHELF_LIP, 18), (0.5 * (xs0 + xs1), 0, z_bs - 0.004),
                   size=(IN_D, IN_W, 0.02))
    x_sf = 0.294                      # shelf front edge (shelf 23-3/8" deep in the 24-3/8" cabinet)
    bbox("shelf_centre", (x_sf - xs0, SHELF_W, 0.008), (0.5 * (x_sf + xs0), 0, SHELF_TOP_Z - 0.004))
    bbox("shelf_centre_lip", (0.002, SHELF_W, SHELF_LIP), (x_sf - 0.001, 0, SHELF_TOP_Z - SHELF_LIP / 2))
    body.mass_part("shelf_centre", _sheet(SHELF_W * SHELF_D + 2 * SHELF_W * SHELF_LIP, 18),
                   (0.5 * (x_sf + xs0), 0, SHELF_TOP_Z - 0.006), size=(SHELF_D, SHELF_W, 0.02))
    # lock strike (stand-in for the lock-bar keepers; see README): a bracket standing on the shelf
    y_h = 0.0615                      # handle hub y on the right door (60 mm from its free edge)
    c = (0.3014, y_h, 0.5 * (SHELF_TOP_Z + zh - 0.035))
    bbox("lock_strike", (0.006, 0.011, zh - 0.035 - SHELF_TOP_Z), c, mat="zinc", mass=True)

    # ------------------------------------------------------------------ doors
    dw = OPEN_W2 + DOOR_OVL - 0.0015          # door width (both doors 3 mm apart at the seam)
    yo = OPEN_W2 + DOOR_OVL                   # hinge line y (outer door edge)
    door_area = dw * (dz[1] - dz[0]) + 2 * (dw + dz[1] - dz[0]) * DOOR_T + 2 * (dz[1] - dz[0]) * 0.08
    door_kg = _sheet(door_area, 18)
    doors = {}
    for side, sy in (("l", -1), ("r", 1)):
        yc = sy * (0.0015 + dw / 2)
        d = a.link(f"door_{side}", pos=(0.5 * (db + df), yc, zh))
        c, s = (0.5 * (db + df), yc, zh), (DOOR_T, dw, dz[1] - dz[0])
        a.material("steel_door_panel", as_name="door_grey", color=colour, rough=0.55, metal=0.2)
        d.box("pan", s, c, "door_grey", mass=False)
        geo.add(f"door_{side}", c, s)
        d.mass_part("door_sheet", door_kg, c, size=s)
        # piano hinge knuckle (visual)
        d.cylinder("hinge", 0.0045, dz[1] - dz[0] - 0.01, (df, sy * yo, zh), "zinc", collision=False, mass=False)
        doors[side] = d
    dr = doors["r"]
    # astragal on the active (right) door: covers the seam in front of the left door's edge
    c, s = (df + 0.0035, -0.004, zh), (0.003, 0.032, dz[1] - dz[0] - 0.02)
    dr.box("astragal", s, c, "door_grey", mass=True)
    geo.add("door_r", c, s)
    c, s = (df + 0.001, 0.007, zh), (0.002, 0.010, dz[1] - dz[0] - 0.02)
    dr.box("astragal_web", s, c, "door_grey", mass=True)
    geo.add("door_r", c, s)
    # escutcheon (visual) + handle stop blocks behind the door (cam strikes them at 0 and 90 deg)
    dr.cylinder("escutcheon", 0.019, 0.003, (df + 0.0015, y_h, zh), "chrome", axis="X", collision=False, mass=False)
    xc0, xc1 = 0.2864, 0.2964                  # cam slab (x)
    stopA = ((0.5 * (xc0 + xc1), y_h - 0.008 - 0.0002 - 0.010, zh - 0.07), (xc1 - xc0, 0.020, 0.04))
    stopB = ((0.5 * (xc0 + xc1), y_h + 0.075, zh + 0.008 + 0.0002 + 0.010), (xc1 - xc0, 0.030, 0.020))
    for nm, (c, s) in (("stop_a", stopA), ("stop_b", stopB)):
        dr.box(nm, s, c, "zinc", mass=True)
        geo.add("door_r", c, s)
        # bracket from the block to the door's inner skin (visual + mass only)
        bc = (0.5 * (xc1 + db), c[1], c[2])
        dr.box(nm + "_bracket", (db - xc1, 0.006, s[2]), bc, "zinc", collision=False, mass=True)

    # ------------------------------------------------------------------ handle (L-handle + lock cam)
    hd = a.link("handle", pos=(df, y_h, zh), angular_damping=0.0)
    a.material("zinc_diecast", as_name="chrome_zinc", color=(0.78, 0.78, 0.8), rough=0.2, metal=1.0)
    parts = [("lever", (0.010, 0.018, 0.090), (df + 0.040, y_h, zh - 0.060), "chrome_zinc", True),
             ("boss", (0.040, 0.022, 0.022), (df + 0.022, y_h, zh), "chrome_zinc", True),
             ("cam", (xc1 - xc0, 0.016, 0.103), (0.5 * (xc0 + xc1), y_h, zh - 0.0435), "zinc", False)]
    for nm, s, c, mat, m in parts:
        hd.box(nm, s, c, mat, mass=m)
        geo.add("handle", c, s)
    # real cam: 2.5 mm steel flat 16 x 100 mm (collider is 10 mm thick for robust contact)
    hd.mass_part("cam_steel", 0.0025 * 0.016 * 0.103 * RHO_STEEL, (0.5 * (xc0 + xc1), y_h, zh - 0.0435))
    hd.cylinder("shaft", 0.006, df + 0.002 - xc1, (0.5 * (xc1 + df + 0.002), y_h, zh), "zinc", axis="X",
                collision=False, mass=True)
    hd.mass_part("lock_cylinder", 0.06, (df + 0.01, y_h, zh))   # keyed brass cylinder (estimate)
    a.revolute("handle_turn", dr, hd, anchor=(df, y_h, zh), axis="X", stop=(0.0, math.pi / 2), damping=0.005,
               notes="L-handle: hangs down (locked) under gravity; quarter turn toward +Y unlocks. Stops = cam "
                     "against stop blocks on the door (0 and 90 deg).", source="Uline H-8068 handle; IH-6993 fig. 7")

    # ------------------------------------------------------------------ door joints + open stops
    body_boxes = [(c, s, R) for c, s, R in geo.boxes["body"]]
    stops = {}
    for side, sy in (("l", -1), ("r", 1)):
        dbx = list(geo.boxes[f"door_{side}"])          # (handle turned to 90 deg: its cam clears the strike)
        th = door_open_stop(dbx, body_boxes, (df, sy * yo), sign=sy)
        stops[side] = th
    a.revolute("door_r_hinge", body, dr, anchor=(df, yo, zh), axis="Z", stop=(0.0, stops["r"]), damping=0.05,
               travel_preset=[("handle_turn", math.pi / 2)],
               notes=f"continuous piano hinge at the outer front edge; closed: door strikes the frame; open stop "
                     f"{math.degrees(stops['r']):.1f} deg: door face meets the corner post", source="Uline H-12026 page")
    a.revolute("door_l_hinge", body, doors["l"], anchor=(df, -yo, zh), axis="Z", stop=(stops["l"], 0.0),
               damping=0.05, travel_preset=[("handle_turn", math.pi / 2), ("door_r_hinge", 2.0)],
               notes="inactive door: held closed by the right door's astragal; opens after the right door",
               source="Uline H-12026 page; astragal inferred")

    # ------------------------------------------------------------------ casters
    caster_info = {}
    if mobile:
        caster_info = _casters(a, body, geo, px, py)
        n_wheel = catalogue_kg * 9.81 / 4
        T = Sdf.ValueTypeNames
        a.state_attr("brakes_engaged", T.Bool, True, "all four caster brakes engaged (behaviour output)")
        a.state_attr("brakes_any_engaged", T.Bool, True, "at least one caster brake engaged (behaviour output)")
        for k, ci in caster_info.items():
            a.state_attr(f"brake_{k}", T.Bool, True, f"caster {k} brake engaged (behaviour output)")
            a.state_attr(f"brake_threshold_{k}_rad", T.Float, float(ci["brake_threshold_rad"]),
                         f"caster_{k}_brake over-centre point (joint coordinate); > = engaged")
        for nm, v, doc in (("brake_detent_nm_per_rad", K_DETENT, "pedal over-centre detent stiffness"),
                           ("brake_detent_preload_rad", DETENT_PRELOAD, "detent target beyond the rest stop"),
                           ("axle_bearing_damping_nms", C_BEARING, "axle bearing viscous friction"),
                           ("rolling_resistance_torque_nm", CRR * n_wheel * R_W,
                            f"Crr {CRR} x N {n_wheel:.0f} N x r {R_W} m per wheel (unladen bench)"),
                           ("rolling_resistance_force_n", CRR * n_wheel,
                            f"Crr {CRR} x N {n_wheel:.0f} N per wheel (unladen bench): the Coulomb force at the contact"),
                           ("rolling_resistance_crr", CRR, "rolling resistance coefficient: the behaviour's Coulomb "
                            "force per caster = Crr x (unladen_mass_kg + payload_kg) x g / 4 (overrides the force attr)"),
                           ("unladen_mass_kg", catalogue_kg, "the bench's own mass (catalogue)"),
                           ("payload_kg", 0.0, "mass standing on the bench top (the lab writes it from the inventory's "
                            "sits_on: e.g. the 165 kg furnace on bench_mobile_3); loads the rolling resistance"),
                           ("rolling_resistance_stick_speed_mps", 0.002, "pre-sliding damping acts only below this "
                            "contact speed (0.1 s window), so its force stays far below the Coulomb force"),
                           ("rolling_resistance_presliding_m", 0.001, "Coulomb stick-slip: the contact sticks "
                            "elastically within this displacement (spring F/x), beyond it slides at F (anchor dragged)"),
                           ("rolling_resistance_w0_rps", 0.05, "(legacy, unused) old axle-damping law threshold"),
                           ("brake_hold_mu", 0.7, "braked hold: static friction of the locked PU tread on concrete "
                            "(estimate; material mu_s 0.75)"),
                           ("brake_hold_patch_r_m", TORSION_R, "braked hold: tread torsional patch radius"),
                           ("brake_hold_lead_m", LEAD, "braked hold: swivel lead the scrub torque acts over"),
                           ("brake_hold_presliding_m", 0.001, "braked hold: the bench sticks elastically within this "
                            "displacement and springs back; per caster F_hold = mu N r / lead (N = laden weight / 4)")):
            a.state_attr(nm, T.Float, float(v), doc)

    # ------------------------------------------------------------------ affordances
    a.affordance(hd, "turn", pos=(df + 0.040, y_h, zh - 0.07), approach=(-1, 0, 0), close=(0, 1, 0), type="lever",
                 joint="handle_turn", action_dir=(0, 1, 0), grip_width_m=0.020, grip_depth_m=0.035,
                 notes="L-handle lever (hanging down = locked). Grip across its 20 mm width, turn a quarter turn "
                       "toward +Y (lever ends horizontal pointing away from the seam) to unlock; it falls back "
                       "down under gravity when released (re-locks when the door is closed).")
    a.affordance(dr, "pull", pos=(df + 0.040, y_h + 0.07, zh), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="pull_handle", joint="door_r_hinge", action_dir=(1, 0, 0), open_at=math.pi / 2,
                 grip_width_m=0.020,
                 grip_depth_m=0.035, travel_preset=[("handle_turn", math.pi / 2)],
                 notes="pull the turned (horizontal) lever outward; right door swings open about its outer "
                       "piano hinge. Keep the lever turned until the cam has cleared the strike.")
    a.affordance(doors["l"], "edge", pos=(0.5 * (db + df), -0.012, zh), approach=(0, -1, 0), close=(1, 0, 0),
                 type="pull_handle", joint="door_l_hinge", action_dir=(1, 0, 0), open_at=-math.pi / 2,
                 grip_width_m=DOOR_T,
                 grip_depth_m=0.02, travel_preset=[("handle_turn", math.pi / 2), ("door_r_hinge", 2.0)],
                 notes="left door has no handle: open the right door first, then pinch the left door's free "
                       "edge (19 mm thick) from the seam side and pull it outward.")
    a.affordance(body, "push_edge", pos=(TOP_D / 2, 0, top_z - TOP_T / 2), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="grasp", grip_width_m=TOP_T, grip_depth_m=0.03,
                 notes=("front edge of the 1\" top: push/pull here to roll the bench (brakes off). Measured "
                        "breakaway force: see README / validation scenario." if mobile else
                        "front edge of the 1\" top (bench is static on feet)."))
    a.affordance(body, "top", pos=(0.05, 0, top_z), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes=f"black phenolic top, z = {top_z:.3f} m, usable {TOP_D:.3f} x {TOP_W:.3f} m (minus "
                       "instruments placed by lab-world).")

    # catalogue weight minus the parts modelled above = hat channels, brackets, hinges, lock bar,
    # fasteners, powder coat (spread over the housing)
    modelled = sum(lk.mass_props()[0] for lk in a.links.values())
    hardware = catalogue_kg - modelled
    if hardware > 0:
        body.mass_part("hardware_unmodelled", hardware, (0, 0, 0.5 * (zb + zt)), size=(HD, HW, HH))
    # light caster links (0.1-0.5 kg) carry a 130 kg body through two joints and a floor contact: more solver
    # POSITION iterations so the wheel lock and the swivel chain converge (PhysX uses the max of an island; GPU TGS
    # the scene-wide max). Velocity iterations stay at 4: TGS does its work in the position iterations, and more
    # than 4 velocity iterations under GPU TGS blew up other assets in the composed stage (bench_scale_ne README)
    if mobile:
        for lk in a.links.values():
            lk.prim.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(SOLVER_POS_IT)
            lk.prim.GetAttribute("physxRigidBody:solverVelocityIterationCount").Set(SOLVER_VEL_IT)
    probs = overlap_check(geo)
    if probs:
        raise RuntimeError("authored interpenetration:\n  " + "\n  ".join(probs[:20]))

    extra = dict(top_z=top_z, catalogue_mass_kg=catalogue_kg, modelled_parts_kg=round(modelled, 3),
                 hardware_unmodelled_kg=round(max(hardware, 0.0), 3), door_open_stop_rad=[stops["l"], stops["r"]],
                 mobile=mobile, foot_exposed_m=round(zb - foot_top, 4), housing_bottom_z=round(zb, 4))
    if scan:
        extra["scan"] = json.dumps(scan)
    if mobile:
        extra["casters"] = json.dumps(caster_info)
    return a, extra, geo


def _casters(a: Asset, body, geo: Geo, px, py):
    """Four H-7003 casters. Authored: wheels trailing toward +X (front), brakes ENGAGED."""
    info = {}
    d = np.array([1.0, 0, 0])                       # trail direction (wheel centre offset from swivel axis)
    piv_u, piv_z = PEDAL_PIVOT
    leg_y = 0.0159 + 0.002 + 0.0024                 # fork side plate centre |y| from the wheel plane
    for k, (sx, sy) in CORNERS.items():
        cx, cy = sx * px, sy * py
        z_sw = CH - PLATE[2] - 0.001                # swivel joint anchor (bottom of the plate - 1 mm)
        fork = a.link(f"fork_{k}", pos=(cx, cy, 0.11))
        wheel = a.link(f"wheel_{k}", pos=(cx + LEAD, cy, R_W))
        pedal = a.link(f"pedal_{k}", pos=(cx + piv_u, cy, piv_z))
        fn = f"fork_{k}"
        # raceway / swivel head (collider: box), fork side plates, rear extension carrying the pedal pivot
        c, s = (cx, cy, 0.5 * (0.1545 + z_sw)), (0.075, 0.075, z_sw - 0.1545)
        fork.box("head", s, c, "zinc", mass=False)
        geo.add(fn, c, s)
        for side in (-1, 1):
            c = (cx + 0.5 * (-0.016 + LEAD + 0.016), cy + side * leg_y, 0.5 * (R_W - 0.012 + 0.1545))
            s = (LEAD + 0.032, 0.0048, 0.1545 - (R_W - 0.012))
            fork.box(f"leg_{'a' if side < 0 else 'b'}", s, c, "zinc", mass=False)
            geo.add(fn, c, s)
            c, s = (cx + 0.5 * (LEAD + 0.016 + 0.150), cy + side * leg_y, 0.5 * (0.068 + 0.128)), \
                   (0.150 - LEAD - 0.016, 0.0048, 0.128 - 0.068)
            fork.box(f"ext_{'a' if side < 0 else 'b'}", s, c, "zinc", mass=False)
            geo.add(fn, c, s)
        fork.cylinder("axle", 0.006, 2 * leg_y + 0.006, (cx + LEAD, cy, R_W), "zinc", axis="Y",
                      collision=False, mass=False)
        fork.cylinder("pivot_pin", 0.003, 2 * leg_y + 0.006, (cx + piv_u, cy, piv_z), "zinc", axis="Y",
                      collision=False, mass=False)
        # released-position stop bar between the side plates (pedal arm rear face rests on it)
        ph = pedal_geometry()
        Rr = rot_y(-math.degrees(PHI_R))
        bar_local = np.array([ARM_T / 2 + 0.0002 + 0.008, 0.0, 0.036])  # (a, y, h) in arm-local
        bc = np.array([cx + piv_u, cy, piv_z]) + Rr @ bar_local
        bs = (0.016, 2 * (leg_y + 0.0024), 0.012)
        fork.box("stop_bar", bs, tuple(bc), "zinc", rot_deg=(0, -math.degrees(PHI_R), 0), mass=False)
        geo.add(fn, bc, bs, Rr)
        # engaged-position stop bar (the pedal cam's over-centre stop): the arm's wheel-side face rests on it at
        # the engaged lean, above the shoe and below the pad, so the engaged pose does not depend on the shoe
        # touching the (separately jointed) wheel
        Re = rot_y(-math.degrees(PHI_E))
        bar_e = np.array([-(ARM_T / 2 + 0.0001 + 0.008), 0.0, 0.040])
        bce = np.array([cx + piv_u, cy, piv_z]) + Re @ bar_e
        fork.box("stop_bar_engaged", bs, tuple(bce), "zinc", rot_deg=(0, -math.degrees(PHI_E), 0), mass=False)
        geo.add(fn, bce, bs, Re)
        fork_kg = CASTER_KG - WHEEL_KG - 0.27 - ph["mass_est"]
        fork.mass_part("fork_steel", fork_kg, (cx + 0.03, cy, 0.11), size=(0.08, 0.06, 0.10))
        # wheel: PU tread on a polyolefin core with roller bearing (collider: exact cylinder)
        wheel.cylinder("tread", R_W, W_W, (cx + LEAD, cy, R_W), "pu_tread", axis="Y", mass=False, rolling=True)
        # torsional (patch) friction of the PU footprint (~1.25 in x 0.3 in): a braked wheel cannot pivot freely about
        # its contact point. Without it a braked bench with half-swivelled casters crept on at ~4 mm/s under 200 N
        # (the forks swing about frictionless contact points); patch radius ~ footprint half-width (estimate)
        _tc = wheel.prim.GetStage().GetPrimAtPath(f"{wheel.prim.GetPath()}/collision/tread")
        if _tc:
            _tc.AddAppliedSchema("PhysxCollisionAPI")
            _tc.CreateAttribute("physxCollision:torsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(TORSION_R)
            _tc.CreateAttribute("physxCollision:minTorsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(TORSION_R / 2)
        wheel.cylinder("hub", 0.028, W_W + 0.002, (cx + LEAD, cy, R_W), "hub_grey", axis="Y", collision=False,
                       mass=False)
        wheel.mass_part("wheel", WHEEL_KG, (cx + LEAD, cy, R_W),
                        inertia=np.diag([WHEEL_KG * (3 * R_W ** 2 + W_W ** 2) / 12, WHEEL_KG * R_W ** 2 / 2 * 0.8,
                                         WHEEL_KG * (3 * R_W ** 2 + W_W ** 2) / 12]))
        # brake pedal at the ENGAGED lean (authored pose)
        Re = rot_y(-math.degrees(PHI_E))
        piv = np.array([cx + piv_u, cy, piv_z])
        for nm, (al, hl, sz) in ph["boxes"].items():
            c = piv + Re @ np.array([al, 0.0, hl])
            pedal.box(nm, sz, tuple(c), "steel_dark" if nm != "shoe" else "pu_tread",
                      rot_deg=(0, -math.degrees(PHI_E), 0), mass=(nm != "shoe"))
            geo.add(f"pedal_{k}", c, sz, Re)
        pedal.mass_part("shoe", 0.008, tuple(piv + Re @ np.array([ph["shoe_a"], 0, 0.02])))
        # the shoe's braking action is the behaviour's axle lock (see README), so its contact with the tread is
        # filtered out: it only added contact jitter between two light links (start-up kicks up to 0.95 m/s)
        UsdPhysics.FilteredPairsAPI.Apply(pedal.prim).CreateFilteredPairsRel().AddTarget(wheel.prim.GetPath())
        # joints
        a.revolute(f"caster_{k}_swivel", body, fork, anchor=(cx, cy, z_sw), axis="Z", damping=C_SWIVEL,
                   rest_free=True, notes="caster swivel (raceway), free 360 deg; no stop", source="Uline H-7003")
        a.revolute(f"caster_{k}_axle", fork, wheel, anchor=(cx + LEAD, cy, R_W), axis="Y", damping=C_BEARING,
                   notes="wheel axle, continuous. Drive = bearing viscous friction only. Rolling resistance is the "
                         f"Coulomb force of joints/caster_{k}_rolling; the engaged brake's wheel lock is joints/"
                         f"caster_{k}_lock (fixed joint), not this drive.",
                   source="Uline H-7003 (5 x 1-1/4 PU)")
        # rolling resistance (tread hysteresis + bearing, Coulomb stick-slip): a planar spring from the floor (world)
        # to the bench body at this caster's floor contact (transX / transY drives, stiffness only). Its target is an
        # anchor the behaviour drags along whenever the contact point is more than the presliding distance from it,
        # so the force never exceeds F_rr and opposes the sliding (elastoplastic friction, position-based: immune to
        # GPU velocity jitter). Authored inactive (stiffness 0): without the behaviour it does nothing. Not a joint
        # drive damping: GPU PhysX does not apply drive damping faithfully (lab-world 2026-11-13: an axle damping of
        # 4-40 N m s/rad let a pushed bench creep on at 7-10 mm/s); stiffness drives match CPU
        rr = UsdPhysics.Joint.Define(a.stage, f"/{a.id}/joints/caster_{k}_rolling")
        rr.CreateBody1Rel().SetTargets([body.prim.GetPath()])
        p_floor = np.array([cx, cy, 0.0])
        rr.CreateLocalPos0Attr(Gf.Vec3f(*p_floor.tolist()))
        rr.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        rr.CreateLocalPos1Attr(Gf.Vec3f(*(p_floor - np.asarray(body.pos, float)).tolist()))
        rr.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        rr.CreateCollisionEnabledAttr(True)
        for ax in ("transX", "transY"):
            dr = UsdPhysics.DriveAPI.Apply(rr.GetPrim(), ax)
            dr.CreateTypeAttr("force")
            dr.CreateStiffnessAttr(0.0)
            dr.CreateDampingAttr(0.0)
            dr.CreateTargetPositionAttr(0.0)
        rr.GetPrim().SetCustomDataByKey("exowatt", _to_vt({
            "notes": f"caster {k} rolling resistance (Coulomb, behaviour-aimed constant-force spring from the floor at "
                     "the caster's contact; free in every other direction). localPos0 is in WORLD coordinates "
                     "(body0 = world): the behaviour aims the target from the live pose, so the asset placement "
                     "does not matter. Active only while this caster's brake is released.",
            "source": "Crr estimate (PU tread on smooth concrete ~1 %)"}))
        lock = a.fixed(f"caster_{k}_lock", fork, wheel, anchor=(cx + LEAD, cy, R_W))
        lock.GetCollisionEnabledAttr().Set(True)     # fork/wheel contact pairs as with the axle joint alone
        lock.CreateJointEnabledAttr(True)            # authored state: brake engaged = wheel locked
        lock.GetPrim().SetCustomDataByKey("exowatt", _to_vt({
            "notes": "brake wheel lock (the shoe pressing the tread, modelled rigid): enabled while the pedal is "
                     "engaged. The behaviour sets physics:localRot1 to the wheel's current axle angle, then "
                     "physics:jointEnabled; released = disabled (the wheel rolls on caster_" + k + "_axle).",
            "source": "Uline H-7003 total-lock caster: pedal brake locks the wheel"}))
        thr = ph["phi_star"] - PHI_E            # over-centre point in joint coordinates (0 = engaged)
        a.revolute(f"caster_{k}_brake", fork, pedal, anchor=tuple(piv), axis=(0, -1, 0),
                   stop=(PHI_R - PHI_E, 0.0), stiffness=K_DETENT, damping=C_PEDAL, target=DETENT_PRELOAD,
                   notes="brake pedal, over-centre lever. 0 = engaged (shoe on the tread, wheel locked), "
                         f"{math.degrees(PHI_R - PHI_E):.0f} deg = released (arm on the stop bar). Over-centre "
                         f"point {math.degrees(thr):.1f} deg: behaviour flips the detent spring target there.",
                   source="Uline H-7003 locking caster (pedal brake); geometry estimate")
        # pedal affordances: press the rear end of the pad down = release, front end down = engage
        pad_c = lambda al: piv + Re @ np.array([al, 0.0, ph["pad_h"] + 0.002])  # noqa: E731
        a.affordance(pedal, f"brake_off_{k}", pos=tuple(pad_c(+0.018)), approach=(0, 0, -1), close=(1, 0, 0),
                     type="lever", joint=f"caster_{k}_brake", action_dir=(0, 0, -1), grip_width_m=-1,
                     notes="press the REAR end of the brake pedal pad down (push, no grasp) to release this "
                           "caster's brake; the pedal snaps over centre onto its stop.")
        a.affordance(pedal, f"brake_on_{k}", pos=tuple(pad_c(-0.018)), approach=(0, 0, -1), close=(1, 0, 0),
                     type="push_button", joint="", action_dir=(0, 0, -1), grip_width_m=-1,
                     notes=f"press the FRONT end of the pad down to engage the brake (joint caster_{k}_brake "
                           "-> 0, shoe on the tread). Not harness-tested as an affordance (authored state is "
                           "already engaged); exercised by the validation scenario.")
        info[k] = dict(swivel=[cx, cy], wheel_center=[cx + LEAD, cy, R_W], pivot=piv.tolist(),
                       brake_threshold_rad=thr, released_rad=PHI_R - PHI_E)
    return info


def pedal_geometry():
    """Pedal (arm-local a = rear/away from the wheel, h = up from the pivot) boxes; shoe sized so that
    at the engaged lean it sits SHOE_GAP off the tread (the engaged stop is the fork's engaged stop bar). Returns boxes, mass and over-centre angle."""
    piv_u, piv_z = PEDAL_PIVOT
    arm = (0.0, 0.022, (ARM_T, 0.024, 0.056))          # (a, h centre, size) arm from h -0.006 .. 0.050
    pad_h = 0.052
    pad = (0.0, pad_h, (0.044, 0.030, 0.004))
    # shoe on the wheel side of the arm, h 0.010 .. 0.030; find its thickness for a 0.2 mm gap engaged
    Re = rot_y(-math.degrees(PHI_E))
    wc = np.array([LEAD - piv_u, R_W - piv_z])          # wheel centre rel. pivot (x, z)
    best = None
    for ts in np.arange(0.001, 0.030, 0.00001):
        a0 = -ARM_T / 2 - ts
        hs = np.linspace(0.010, 0.030, 41)
        P = np.array([Re @ np.array([a0, 0, h]) for h in hs])[:, [0, 2]]
        gap = np.min(np.linalg.norm(P - wc, axis=1)) - R_W
        if gap <= SHOE_GAP:
            best = ts
            break
    if best is None:
        raise RuntimeError("shoe cannot reach the tread")
    shoe = (-ARM_T / 2 - best / 2, 0.020, (best, 0.020, 0.020))
    boxes = {"arm": arm, "pad": pad, "shoe": shoe}
    rho = 7850.0
    m_arm = rho * np.prod(arm[2]); m_pad = rho * np.prod(pad[2]); m_shoe = 0.008
    com = (m_arm * np.array([arm[0], arm[1]]) + m_pad * np.array([pad[0], pad[1]]) +
           m_shoe * np.array([shoe[0], shoe[1]])) / (m_arm + m_pad + m_shoe)
    # gravity torque vanishes when the COM is straight above the pivot: lean phi* with a*cos - h*sin = 0
    phi_star = math.atan2(com[0], com[1])
    if not (PHI_R + math.radians(4) < phi_star < PHI_E - math.radians(4)):
        raise RuntimeError(f"pedal not bistable: phi* {math.degrees(phi_star):.1f} deg")
    return dict(boxes={k: (v[0], v[1], v[2]) for k, v in boxes.items()}, shoe_a=shoe[0], pad_h=pad_h,
                mass_est=m_arm + m_pad + m_shoe, phi_star=phi_star, shoe_t=best)


def finish(a: Asset, extra: dict, dims, placement: dict, behavior_src: Path | None = None):
    if behavior_src is not None:
        dst = a.dir / f"behavior_{a.id}.py"
        if behavior_src.resolve() != dst.resolve():
            shutil.copyfile(behavior_src, dst)
    a.save(dims_m=dims, extra=extra)
    total = sum(lk.mass_props()[0] for lk in a.links.values())
    pl = dict(placement)
    pl["mass_kg"] = round(total, 3)
    (a.dir / "placement.json").write_text(json.dumps(pl, indent=1) + "\n")
    return a.path, total
