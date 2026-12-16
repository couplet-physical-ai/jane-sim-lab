#!/usr/bin/env python3
"""denstone_carton_open: the open corrugated carton of 1 in Denstone 57 balls standing on denstone_carton_closed
(north of the centre table): the robots' pick-from densetone station (lab-world anchor 'robot_bay_cartons').

Measured (scan, lab frame): outer 0.45 (x) x 0.36 (y), stands on the closed carton's top (z 0.345), walls to
z 0.645 (H 0.30), 4 RSC top flaps open, leaning ~60 deg outward (tips to z ~0.72-0.75). The ball texture seen
in the opening sits on a mesh CAP at the rim height (z 0.63-0.65, no side walls under it: LiDAR closed the
opening); the real up-facing surfaces inside the walls are at z 0.35-0.40 over the whole interior (55 faces,
x -0.28..-0.01, y 2.15..2.41) = the inner bottom (0.359) under ~2 layers of 1 in balls: a nearly emptied carton.

Links (plain USD joints, collision end stops):
  carton          walls + double bottom + the bottom ball layer as ONE rigid clump (solid spheres in a square
                  grid on the inner bottom, whose pockets hold the top layer)
  flap_yp/yn/xp/xn  RSC top flaps, revolute about their crease (+ = fold outward), crease spring holding the
                  as-scanned 60 deg outward lean; physical stops = folded outward against the outside of its
                  wall (hi) / folded inward until the crease end of the plate meets the inner face of its wall (lo;
                  the balls, 0.24 m below the wall top, are out of reach)
  balls/b_###     top layer: individual densetone references (the asset's default size = 1 in, measured 28 mm)
                  nested in the clump's square pockets
                  (each rests on 4 clump spheres) = pickable balls

  uv run python assets/equipment/denstone_carton_open/build_denstone_carton_open.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
from eqkit import Asset, _to_vt  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

ID = "denstone_carton_open"
L, W, H = 0.45, 0.36, 0.30          # outer x, y; wall height (scan: base z 0.345, wall top 0.645)
T = 0.007                           # double-wall corrugated board
KRAFT_LIN = (0.40, 0.245, 0.122)    # brown kraft board, linear RGB (sRGB ~172, 136, 99; scan + closed carton print)
BOARD_KG_M2 = 0.84
FLAP = W / 2                        # RSC: every flap = half the width
LF = 3.0 * T + FLAP                 # crease pivot -> free edge of the flap (the as-built flap length, unchanged)
# crease zone: the stiff collision plate starts PG above the crease pivot (the crease zone is visual-only, no mass of
# its own: the flap board mass is the whole RSC flap). Probe override CARTON_PG_MM="yp=21,yn=28,..." (scratch runs)
import os as _os
PG_DEFAULT = 3.0 * T
PG_SIDE = {s: PG_DEFAULT for s in ("yp", "yn", "xp", "xn")}
for _kv in filter(None, _os.environ.get("CARTON_PG_MM", "").split(",")):
    _k, _v = _kv.split("=")
    PG_SIDE[_k.strip()] = float(_v) / 1000
FILTER_B = _os.environ.get("CARTON_FILTER_B", "0") == "1"
LEAN = math.radians(60.0)           # as-scanned outward lean of the flaps
# ball size (variantSet 'ball_size', default d25): the carton could hold any of the three sizes on site (measured)
SIZES = ("d19", "d25", "d32")
DEFAULT_SIZE = "d25"
GAP = 0.0003                        # authored clearance (no t=0 contact)
RHO = 2400.0                        # Denstone 57 SG 2.4 (NorPro)
BULK = 1320.0                       # Denstone 57 bulk density, mid of NorPro 1250-1394 kg/m3 (cross-check only)
M_CLUMP = 0.0260                    # kg per 28 mm ball (measured: 26.0 g at the geometric density 2264 kg/m3)
# crease stiffness: derived per flap from the lean balance (free angle (lo + hi) / 2), see build_one
OPEN_AT = 0.35                      # rad past the lean: flap ~80 deg from vertical = folded out of the way
CREASE_C = 0.01                     # N m s/rad, board bending loss (estimate; ~0.7 x critical with the centred spring)



def densetone_size(sel):
    """diameter (m), mass (kg), collider circumradius (m), flat rest height (m) of densetone size variant `sel`
    (read from densetone.usda, so the carton follows the densetone asset)."""
    st = Usd.Stage.Open(str(HERE.parent / "densetone" / "densetone.usda"))
    pr = st.GetDefaultPrim()
    pr.GetVariantSets().GetVariantSet("size").SetVariantSelection(sel)
    pr.GetVariantSets().GetVariantSet("shape").SetVariantSelection("sphere")
    d = float(pr.GetAttribute("exowatt:diameter_m").Get())
    m = None
    for c in Usd.PrimRange(pr):
        if c.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(c).GetMassAttr().HasAuthoredValue():
            m = float(UsdPhysics.MassAPI(c).GetMassAttr().Get())
            break
    rest = float(pr.GetAttribute("exowatt:rest_height_m").Get())
    meta = dict(pr.GetCustomDataByKey("exowatt") or {})
    import json as _j
    fac = meta.get("facets")
    ratio = float(_j.loads(fac)["circumradius_per_mean_width_radius"]) if fac else 1.0
    return d, m, d / 2 * ratio, rest


def set_size(sel):
    """Set the module globals for ball size `sel`: free top layer = densetone refs of that size, clump layer =
    solid spheres of the same diameter and mass; pitch >= 2 x collider circumradius + 2.5 mm (the faceted
    densetone collider is not a sphere: its circumradius is 2.4 % over the mean-width radius)."""
    global D, M_BALL, R, R_CIRC, REST_H, D_CLUMP, RC, M_CLUMP, P, NX, NY, Z_CL_C, NEST, Z_TOP_C, TOP_Z, XS, YS, SIZE_SEL
    SIZE_SEL = sel
    D, M_BALL, R_CIRC, REST_H = densetone_size(sel)
    R = D / 2
    D_CLUMP, RC, M_CLUMP = D, D / 2, M_BALL
    # pitch, rounded up to 0.5 mm: free-ball hulls 2.5 mm apart (> 2 x their 1 mm contactOffset), so no two free
    # balls form a contact pair at t=0. At 1 mm apart (speculative hull-hull pairs between 130 neighbours) GPU PhysX
    # kicked them out of their pockets (34 m in 3 s; a single ball / CPU: stable), fix-4 2026-11-12
    P = math.ceil((2 * R_CIRC + 0.0025) * 2000) / 2000
    NX = int((LI - 0.002) // P)
    NY = int((WI - 0.002) // P)
    Z_CL_C = 2 * T + GAP + RC                                    # clump sphere centres (on the inner bottom)
    # nested free ball on 4 clump spheres; its faceted collider reaches R_CIRC, so nest on R_CIRC (no t=0 overlap,
    # it settles <= ~0.7 mm into the pocket)
    NEST = math.sqrt((RC + R_CIRC + GAP) ** 2 - 2 * (P / 2) ** 2)
    Z_TOP_C = Z_CL_C + NEST
    TOP_Z = Z_TOP_C + R
    XS = (np.arange(NX) - (NX - 1) / 2) * P
    YS = (np.arange(NY) - (NY - 1) / 2) * P


LI, WI = L - 2 * T, W - 2 * T       # interior
set_size(DEFAULT_SIZE)


def flap_frame(side):
    """-> (pivot (asset), outward unit (horizontal), hinge axis vector with + = outward, width)"""
    if side == "yp":
        return np.array([0, W / 2, H + T / 2]), np.array([0, 1.0, 0]), (-1.0, 0, 0), L - 2 * T - 0.004
    if side == "yn":
        return np.array([0, -W / 2, H + T / 2]), np.array([0, -1.0, 0]), (1.0, 0, 0), L - 2 * T - 0.004
    if side == "xp":
        return np.array([L / 2, 0, H + T / 2]), np.array([1.0, 0, 0]), (0, 1.0, 0), W - 2 * T - 0.004
    return np.array([-L / 2, 0, H + T / 2]), np.array([-1.0, 0, 0]), (0, -1.0, 0), W - 2 * T - 0.004


def rot(axis, ang):
    k = np.asarray(axis, float)
    k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def top_layer_xy():
    return [((XS[i] + XS[i + 1]) / 2, (YS[j] + YS[j + 1]) / 2) for i in range(NX - 1) for j in range(NY - 1)]


def flap_stops(side):
    """physical stops of a flap (rad, relative to the authored LEAN): collision plate (full width, thickness T,
    from PG to LF above the pivot) vs its own wall: folded outward flat against the outside of the wall (hi), folded
    inward until the crease end of the plate (its inner edge) meets the inner face of the wall (lo). The balls (0.24 m
    below the wall top) are out of reach for every ball size; they are checked anyway."""
    piv, out, ax, wid = flap_frame(side)
    pg = PG_SIDE[side]
    along = np.cross(out, [0, 0, 1.0])
    pts = []
    for s in np.linspace(-T, 0, 4):
        for h in np.linspace(pg, LF, 90):
            for u in np.linspace(-wid / 2, wid / 2, 41):
                pts.append(out * s + np.array([0, 0, h]) + along * u)
    pts = np.array(pts)
    balls = np.array([[x, y, Z_TOP_C] for x, y in top_layer_xy()]) - piv

    def hits_wall(p):
        o = p @ out
        return np.any((o >= -T - 1e-9) & (o <= 1e-9) & (p[:, 2] + piv[2] <= H + 1e-9))

    def hits_balls(p):
        d = np.linalg.norm(p[:, None, :] - balls[None, :, :], axis=2)
        return np.any(d <= R)

    def first(sign):
        def hit(q):
            p = pts @ rot(ax, sign * q).T
            return hits_wall(p) or (sign < 0 and hits_balls(p))
        q0 = next(q for q in np.arange(0, 3.3, 0.01) if hit(q))      # coarse, then refine to 0.5 mrad
        return sign * next(q for q in np.arange(max(q0 - 0.01, 0), q0 + 0.0005, 0.0005) if hit(q))

    return first(-1) - LEAN, first(1) - LEAN


def label_textures():
    """PIL-drawn label art (deterministic), ~1 px/mm (the labels are 0.15 x 0.06 / 0.05 m): a purple parcel label
    with white text blocks and a white barcode label, as on the scanned carton (textures/parcel_label.png,
    textures/barcode_label.png). Drawn 4x and downsampled, so the bars and text lines stay crisp."""
    import random
    from PIL import Image, ImageDraw
    (HERE / "textures").mkdir(exist_ok=True)
    rnd = random.Random(57)
    k = 4
    im = Image.new("RGB", (150 * k, 60 * k), (96, 72, 184))
    d = ImageDraw.Draw(im)
    d.rectangle((75 * k, 5 * k, 145 * k, 55 * k), fill=(240, 239, 236))
    for y in range(10, 52, 6):
        d.rectangle((79 * k, y * k, (79 + rnd.randint(30, 60)) * k, (y + 2) * k), fill=(40, 40, 46))
    for y in (8, 17, 26, 37, 46):
        d.rectangle((6 * k, y * k, (6 + rnd.randint(35, 62)) * k, (y + 3) * k), fill=(236, 232, 250))
    im.resize((150, 60), Image.LANCZOS).save(HERE / "textures" / "parcel_label.png")
    im = Image.new("RGB", (150 * k, 50 * k), (241, 241, 238))
    d = ImageDraw.Draw(im)
    x = 10 * k
    while x < 110 * k:
        w = rnd.choice((2, 2, 3, 5, 7))
        d.rectangle((x, 8 * k, x + w - 1, 35 * k), fill=(18, 18, 20))
        x += w + rnd.choice((2, 3, 5, 7))
    for y in (39, 44):
        d.rectangle((10 * k, y * k, (10 + rnd.randint(50, 100)) * k, (y + 2) * k), fill=(50, 50, 55))
    for y in (9, 15, 21, 27):
        d.rectangle((117 * k, y * k, (117 + rnd.randint(15, 25)) * k, (y + 2) * k), fill=(50, 50, 55))
    im.resize((150, 50), Image.LANCZOS).save(HERE / "textures" / "barcode_label.png")


def build_one():
    a = Asset(ID, name="Open carton of 1 in Denstone 57 balls (pick-from densetone station)",
              make="Saint-Gobain NorPro (media); carton generic double-wall RSC",
              model="Denstone(R) 57 support media, open carton, 2 layers left; ball size per variantSet ball_size "
                    "(d19 3/4 in | d25 1 in, default | d32 1-1/4 in)",
              identified="likely", custom_or_off_the_shelf="custom",
              sources=["Scaniverse scan 2026-11-11: open RSC carton with a purple shipping label + barcode on the "
                       "closed NorPro DENSTONE carton; outer 0.45 x 0.36, base z 0.345, walls to z 0.645, flaps "
                       "leaning out to z ~0.72-0.75; up-facing surfaces inside the walls at z 0.35-0.40 (inner bottom "
                       "+ ~2 ball layers); ball texture on a mesh cap at the rim (README)",
                       "catalogue parts: 1 in, 3/4 in and 1-1/4 in Denstone 57 "
                       "all on site in the same 1 CF cartons; the open carton's size is not recorded",
                       "Denstone 57 SG 2.4, bulk density 1250-1394 kg/m3 (NorPro brochure, densetone README)"],
              notes="nearly emptied carton: 2 layers of balls on the bottom (scan); which size is in it is not "
                    "recorded (all three are on site): variantSet ball_size, default d25 (matches the loose 27-29 mm "
                    "balls); board, flap crease stiffness estimated")
    # kraft board colour (linear) = the closed NorPro carton's print ground, sRGB ~(172, 136, 99), as scanned (the
    # library default (0.62, 0.48, 0.32) is a LINEAR value and rendered as pale cream, review C-denstone_carton_open-*)
    a.material("cardboard", color=KRAFT_LIN)
    a.material("denstone57")
    car = a.link("carton")
    for nm, size, c in (("wall_xp", (T, W, H), (L / 2 - T / 2, 0, H / 2)), ("wall_xn", (T, W, H), (-L / 2 + T / 2, 0, H / 2)),
                        ("wall_yp", (L - 2 * T, T, H), (0, W / 2 - T / 2, H / 2)),
                        ("wall_yn", (L - 2 * T, T, H), (0, -W / 2 + T / 2, H / 2)),
                        ("bottom", (LI, WI, 2 * T), (0, 0, T))):
        car.box(nm, size, c, "cardboard", mass=False)
    blank = (2 * L + 2 * W + 0.035) * (H + W)
    m_board = blank * BOARD_KG_M2
    m_walls = m_board * (2 * L + 2 * W) * H / blank + (L * W) * 2 * BOARD_KG_M2
    car.mass_part("board_walls_bottom", m_walls, (0, 0, H * 0.4), size=(L, W, H))
    # purple parcel label + white barcode label: on the INNER face of the north (+y) flap, where the scan shows them
    # (seen from above / the south-east, the flap leaning outward; they were quads on the outside of the +y wall,
    # facing the cabinets, and coplanar with each other: z-fight, review A039). Printed look from label_textures().
    label_textures()
    a.material("cardboard", as_name="parcel_label", texture="textures/parcel_label.png", rough=0.5)
    a.material("cardboard", as_name="label_white", texture="textures/barcode_label.png", rough=0.5)

    # media: the bottom layer as solid spheres in rigid bodies of half a grid column each (clump_##a/b: NY/2 balls
    # along y), fixed to the carton (FixedJoint, no collision between them); mass = measured ball mass x count.
    # Why per column and not in the carton body: GPU PhysX partitions the solver's constraints per body
    # (PhysxSceneAPI gpuMaxNumPartitions, default 8). With the whole clump in the carton body, its ~430 contacts with
    # the 108 nested free balls overflowed that and the GPU solver kicked the balls out of their pockets (Isaac 6.1:
    # 0.4-1.7 m in 3 s; 20 balls: stable; gpuMaxNumPartitions 32: stable).
    m_ball = M_CLUMP
    m_clump = NX * NY * m_ball
    # Each column is split in two half-columns (a: -y half, b: +y half), b fixed to a and a to the carton, so no
    # body carries more than ~10 free-ball neighbours + 2 joints (whole columns, ~18 + 1: one ball still kicked 66 mm).
    half = NY // 2
    for i, x in enumerate(XS):
        prev = car
        for hs, js in (("a", range(0, half)), ("b", range(half, NY))):
            ys = [float(YS[j]) for j in js]
            yc = sum(ys) / len(ys)
            cl = a.link(f"clump_{i:02d}{hs}", pos=(float(x), yc, Z_CL_C))
            for j in js:
                cl.sphere(f"s_{i:02d}_{j:02d}", RC, (x, YS[j], Z_CL_C), "denstone57", mass=False)
            cl.mass_part("media_clump_half_column", len(ys) * m_ball, (float(x), yc, Z_CL_C),
                         size=(D_CLUMP, len(ys) * P, D_CLUMP))
            a.fixed(f"clump_{i:02d}{hs}_fix", prev, cl)
            prev = cl

    flap_m = {}
    for side in ("yp", "yn", "xp", "xn"):
        piv, out, ax, wid = flap_frame(side)
        pg = PG_SIDE[side]
        lp = LF - pg                       # stiff collision plate length
        Rm = rot(ax, LEAN)
        c = piv + Rm @ (np.array([0, 0, pg + lp / 2]) - out * T / 2)
        lk = a.link(f"flap_{side}", pos=tuple(piv))
        size = (wid, T, lp) if side in ("yp", "yn") else (T, wid, lp)
        deg = math.degrees(LEAN)
        rd = {"yp": (-deg, 0, 0), "yn": (deg, 0, 0), "xp": (0, deg, 0), "xn": (0, -deg, 0)}[side]
        lk.box("panel", size, tuple(c), "cardboard", rot_deg=rd, mass=False)
        cz = piv + Rm @ (np.array([0, 0, pg / 2]) - out * T / 2)
        csz = (wid, T, pg + 0.002) if side in ("yp", "yn") else (T, wid, pg + 0.002)
        lk.box("crease_visual", csz, tuple(cz), "cardboard", rot_deg=rd, collision=False, mass=False)
        if side == "yp":                 # labels on the flap's inner face (visual only): purple near the free edge
            nrm, upv = Rm @ (-out), Rm @ np.array([0, 0, 1.0])
            for nm, s_, hgt, mat in (("label_parcel", 0.135, 0.06, "parcel_label"),
                                     ("label_barcode", 0.068, 0.05, "label_white")):
                cq = piv + Rm @ (np.array([0.05, 0, s_]) - out * (T + 0.0008))
                lk.quad(nm, tuple(cq), (0.15, hgt), tuple(nrm), mat, up=tuple(upv))
        mf = wid * FLAP * BOARD_KG_M2
        lk.mass_part("board", mf, tuple(c), size=(max(size[0], 0.01), max(size[1], 0.01), lp))
        flap_m[side] = round(mf, 4)
        lo, hi = flap_stops(side)
        axn = np.asarray(ax, float)
        gtor = float(np.cross(c - piv, np.array([0, 0, -mf * 9.81])) @ axn)   # gravity torque toward + (outward)
        # Crease spring: free (unstressed) angle = the middle of the travel, (lo + hi) / 2 (-41.6 deg from the lean,
        # the opened crease's set ~18 deg out of vertical), k such that spring + gravity balance at the scanned lean.
        # Why the middle: the PhysX joint drive pulls along the SHORTEST rotation to its target, so a target closer
        # than 180 deg to a stop flips the spring past it. With the old target (-14 deg, k 0.25) the 203 deg inward
        # fold crossed that point at -194 deg: the 'memory' then pushed the flap INTO its inward stop (~0.75 N m) on
        # top of the test torque, instead of pulling it back to the lean. Centred, the spring is <= 162 deg from its
        # target over the whole travel and restores toward the lean everywhere, as a real crease does.
        # PhysX measures an angular drive's error from the error quaternion, as 2 sin(d/2) (d = target - angle), not
        # d: with k = -gtor / tgt the flaps sagged 2.5 deg outward at rest (Isaac 6.1, 3.5 % short at d = 41.6 deg),
        # so k is set for the drive's own error measure: k * 2 sin(|tgt| / 2) = gravity torque at the lean.
        # A further +1.0 % is measured, not derived: with 2 sin(d/2) alone the flaps still rested 0.77 deg outward
        # (Isaac 6.1 CPU), a drive 1.00 % short of the gravity torque in both builds (k 0.0834 and 0.0852).
        tgt = 0.5 * (lo + hi)
        k = 1.010 * gtor / (2.0 * math.sin(abs(tgt) / 2.0))
        a.revolute(f"crease_{side}", car, lk, anchor=tuple(piv), axis=ax, stop=(round(lo, 4), round(hi, 4)),
                   stiffness=round(k, 4), damping=CREASE_C, target=round(tgt, 5), rest_free=True,
                   notes="RSC top-flap crease (+ = fold outward). Physical stops: flap folded inward until the crease "
                         f"end of its stiff plate (inner edge, {pg*1000:.0f} mm from the pivot) meets the inner face of "
                         f"its own wall ({lo:+.3f}; the balls are out of reach) / folded outward flat against the "
                         f"outside of its wall ({hi:+.3f}), "
                         "relative to the as-scanned 60 deg outward lean. Crease spring (memory of the bent board) "
                         f"holds the lean against gravity: free angle {math.degrees(tgt):+.1f} deg = the middle of the "
                         f"travel (the drive pulls along the shortest rotation, so its target stays < 180 deg from "
                         f"both stops and it restores toward the lean over the whole travel), k {k:.3f} N m/rad "
                         f"(~{k * math.pi / 2 / (LF - 0.01):.1f} N at the edge folds it 90 deg); damping 0.01 N m s/rad "
                         "= board bending loss (estimates)",
                   source="scan (flap lean); RSC geometry; crease stiffness estimated from the flap weight")
        tip = piv + Rm @ (np.array([0, 0, LF - 0.01]) - out * T / 2)
        a.affordance(lk, f"edge_{side}", pos=tuple(tip), approach=tuple(-(Rm @ np.array([0, 0, 1.0]))),
                     close=tuple(Rm @ out), type="lid_edge", joint=f"crease_{side}", action_dir=tuple(Rm @ out),
                     open_at=OPEN_AT, grip_width_m=T, grip_depth_m=0.02,
                     notes="pinch the flap edge (7 mm double-wall board) and push it outward (action_dir = the "
                           "plate normal, i.e. the motion of the edge) to fold it further out of the way: "
                           f"'open' = +{OPEN_AT:.2f} rad past the scanned 60 deg lean (flap ~80 deg from vertical, "
                           "almost horizontal). Folded flat against the outside of the wall (+2.095 rad stop) it "
                           "springs back to the lean when released (crease memory), as a real opened flap does. "
                           f"Inward it folds down into the carton until its crease end meets the inner face of "
                           f"its wall ({lo:+.2f} rad stop; it never reaches the balls)")
    a.affordance(car, "pick_area", pos=(0, 0, TOP_Z), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 grip_width_m=D, grip_depth_m=R,
                 notes=f"top layer of individual Denstone 57 balls ({SIZE_SEL}, {D*1000:.2f} mm) (balls/b_###, {NX-1} x {NY-1} grid, pitch "
                       f"{P*1000:.1f} mm, centres at asset z {Z_TOP_C:.4f}) on the carton bottom; pick one "
                       f"top-down, fingers in the diagonal gaps. Wall top {H - TOP_Z:.3f} m above the ball tops: "
                       "reach down through the 0.44 x 0.35 m opening")
    xy = top_layer_xy()
    m_top = len(xy) * M_BALL
    res = a.save(extra=dict(contents=dict(
        media=f"Denstone 57 {SIZE_SEL} (clump {D_CLUMP*1000:.2f} mm, free top layer = densetone {SIZE_SEL} {D*1000:.2f} mm)",
        ball_size=SIZE_SEL, ball_circumradius_m=round(R_CIRC, 5),
        fill_top_z_asset=round(TOP_Z, 4), clump_layer_balls=NX * NY, clump_layer_mass_kg=round(m_clump, 3),
        top_layer_balls=len(xy), top_ball_mass_kg=round(M_BALL, 5), top_layer_centre_z=round(Z_TOP_C, 5), pitch_m=P,
        media_mass_kg=round(m_clump + m_top, 3)), board_mass_kg=round(m_board, 3)))

    st = Usd.Stage.Open(str(a.path))
    for pr in st.Traverse():     # thin-board contacts (7 mm board): tight contact offsets
        pth = str(pr.GetPath())
        if "/collision/" in pth and ("/flap_" in pth or "/carton/collision/wall" in pth or
                                     "/carton/collision/bottom" in pth) and pr.HasAPI(UsdPhysics.CollisionAPI):
            pr.AddAppliedSchema("PhysxCollisionAPI")
            pr.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.002)
            pr.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
        if "/clump_" in pth and "/collision/" in pth and pr.HasAPI(UsdPhysics.CollisionAPI):
            # clump spheres: the free densetone hulls' offsets (1 mm / 0), not PhysX's automatic default
            pr.AddAppliedSchema("PhysxCollisionAPI")
            pr.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
            pr.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    if FILTER_B:
        # the b half-columns are rigidly fixed to the carton (through a): their spheres' contacts with the carton
        # bottom (0.3 mm below them) are redundant pairs on the carton body (GPU partition load); filter them
        for pr in st.GetPrimAtPath(f"/{ID}").GetChildren():
            if pr.GetName().startswith("clump_") and pr.GetName().endswith("b"):
                UsdPhysics.FilteredPairsAPI.Apply(pr).CreateFilteredPairsRel().SetTargets([Sdf.Path(f"/{ID}/carton")])
    UsdGeom.Scope.Define(st, f"/{ID}/balls")
    poses = []
    for n, (x, y) in enumerate(xy):
        p = st.DefinePrim(f"/{ID}/balls/b_{n:03d}")
        p.GetReferences().AddReference("../densetone/densetone.usda")
        p.GetVariantSets().GetVariantSet("size").SetVariantSelection(SIZE_SEL)
        p.GetVariantSets().GetVariantSet("shape").SetVariantSelection("sphere")
        UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), float(Z_TOP_C)))
        poses.append([round(float(x), 5), round(float(y), 5), round(float(Z_TOP_C), 5)])
    root = st.GetPrimAtPath(f"/{ID}")
    meta = dict(root.GetCustomDataByKey("exowatt"))
    total = res["mass"] + m_top
    meta["mass_kg"] = round(total, 4)
    lm = json.loads(meta["link_mass_kg"])
    lm["balls (densetone refs)"] = round(m_top, 4)
    meta["link_mass_kg"] = json.dumps(lm)
    meta["top_layer_xyz"] = json.dumps(poses)
    root.SetCustomDataByKey("exowatt", meta)
    st.GetRootLayer().Save()
    print(f"[{ID}] {SIZE_SEL}: grid {NX}x{NY} pitch {P*1000:.1f} mm clump ({m_clump:.2f} kg), {len(xy)} densetone refs "
          f"(d {D*1000:.2f} mm, {M_BALL*1000:.2f} g, {m_top:.2f} kg) -> total {total:.3f} kg; flaps {flap_m}; "
          f"z: clump c {Z_CL_C:.4f}, top c {Z_TOP_C:.4f}, tops {TOP_Z:.4f}")
    return dict(size=SIZE_SEL, diameter_m=D, mass_kg=round(M_BALL, 5), pitch_m=P, centre_z=round(Z_TOP_C, 5),
                total_kg=round(total, 4), balls={f"balls/b_{i:03d}": q for i, q in enumerate(poses)})


VAR_ROOT_KEYS = ("mass_kg", "link_mass_kg", "top_layer_xyz", "contents", "joints")
VAR_CARTON_ATTRS = ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes")


def main():
    """Build each ball size with eqkit, then assemble one .usda: the size-independent asset (carton walls, flaps,
    joints) authored directly, everything that depends on the ball size (clump spheres + carton mass props, pick
    affordance, flap inward stops, the densetone references, root customData contents/mass) inside
    variantSet 'ball_size' (variant opinions are weaker than direct ones, so those are removed from the base)."""
    import shutil
    infos = {}
    for sel in SIZES:
        set_size(sel)
        infos[sel] = build_one()
        shutil.copy(HERE / f"{ID}.usda", HERE / f".tmp_{sel}.usda")
    out = HERE / f"{ID}.usda"
    shutil.copy(HERE / f".tmp_{DEFAULT_SIZE}.usda", out)
    lay = Sdf.Layer.FindOrOpen(str(out))
    lay.Reload(True)
    root = Sdf.Path(f"/{ID}")
    car = root.AppendChild("carton")
    joints = [c.path for c in lay.GetPrimAtPath(root.AppendChild("joints")).nameChildren if c.name.startswith("crease_")]

    def var_paths(L):
        """size-dependent prim specs (whole) of a built layer"""
        ps = [root.AppendChild("balls"), car.AppendChild("aff_pick_area")]
        ps += [c.path for c in L.GetPrimAtPath(root).nameChildren if c.name.startswith("clump_")]
        ps += [c.path for c in L.GetPrimAtPath(root.AppendChild("joints")).nameChildren if c.name.startswith("clump_")]
        return ps
    # strip the base
    for pth in var_paths(lay):
        parent = lay.GetPrimAtPath(pth.GetParentPath())
        del parent.nameChildren[pth.name]
    cs = lay.GetPrimAtPath(car)
    for an in VAR_CARTON_ATTRS:
        if an in cs.properties:
            cs.RemoveProperty(cs.properties[an])
    rs = lay.GetPrimAtPath(root)
    cd = dict(rs.customData)
    ex = dict(cd["exowatt"])
    for k in VAR_ROOT_KEYS:
        ex.pop(k, None)
    ex["variants"] = "ball_size: d19 | d25 | d32 (default d25): which size is in the open carton is not recorded"
    cd["exowatt"] = ex
    rs.customData = cd
    for jp in joints:
        js = lay.GetPrimAtPath(jp)
        jcd = dict(js.customData)
        je = dict(jcd["exowatt"])
        je.pop("stop", None)
        je.pop("notes", None)
        jcd["exowatt"] = je
        js.customData = jcd
    # the variants
    vset = rs.variantSets.get("ball_size") or Sdf.VariantSetSpec(rs, "ball_size")
    for sel in SIZES:
        src = Sdf.Layer.FindOrOpen(str(HERE / f".tmp_{sel}.usda"))
        src.Reload(True)
        Sdf.VariantSpec(vset, sel)
        vroot = root.AppendVariantSelection("ball_size", sel)

        def vp(p):
            return p.ReplacePrefix(root, vroot)
        for pth in var_paths(src):
            Sdf.CreatePrimInLayer(lay, vp(pth.GetParentPath()))
            assert Sdf.CopySpec(src, pth, lay, vp(pth)), pth
        vcar = Sdf.CreatePrimInLayer(lay, vp(car))
        for an in VAR_CARTON_ATTRS:
            sp = src.GetPrimAtPath(car).properties.get(an)
            if sp is not None:
                assert Sdf.CopySpec(src, sp.path, lay, vp(car).AppendProperty(an)), an
        sex = dict(src.GetPrimAtPath(root).customData["exowatt"])
        vr = lay.GetPrimAtPath(vroot)
        vr.customData = {"exowatt": {k: sex[k] for k in VAR_ROOT_KEYS if k in sex}}
        for jp in joints:
            sje = dict(src.GetPrimAtPath(jp).customData["exowatt"])
            vj = Sdf.CreatePrimInLayer(lay, vp(jp))
            vj.customData = {"exowatt": {"stop": sje["stop"], "notes": sje["notes"]}}
        (HERE / f".tmp_{sel}.usda").unlink()
        _ = vcar
    rs.variantSelections["ball_size"] = DEFAULT_SIZE
    rs.SetInfo("variantSetNames", Sdf.StringListOp.CreateExplicit(["ball_size"]))
    lay.Save()
    d = infos[DEFAULT_SIZE]
    (HERE / "top_layer_balls.json").write_text(json.dumps(dict(
        note="asset-frame centres of the individual top-layer densetone prims /denstone_carton_open/balls/b_### for "
             f"the DEFAULT ball_size {DEFAULT_SIZE} (top-level keys); 'variants' has every ball_size (the stage's "
             "variant selection decides which exists); lab = placement.json pose + these (yaw 0)",
        ball_size=DEFAULT_SIZE, diameter_m=d["diameter_m"], mass_kg=d["mass_kg"], pitch_m=d["pitch_m"],
        centre_z=d["centre_z"], balls=d["balls"],
        variants={k: v for k, v in infos.items()}), indent=1))
    for sel, v in infos.items():
        print(f"[{ID}] variant {sel}: {len(v['balls'])} balls, d {v['diameter_m']*1000:.2f} mm, pitch "
              f"{v['pitch_m']*1000:.1f} mm, centre z {v['centre_z']:.4f}, total {v['total_kg']:.3f} kg")


if __name__ == "__main__":
    main()
