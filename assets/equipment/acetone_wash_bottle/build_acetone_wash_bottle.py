#!/usr/bin/env python3
"""Build acetone_wash_bottle.usda: Uline S-25280 safety wash bottle, acetone, 500 mL (LDPE, red PP cap).

Single rigid body at the root (a prop, like densetone / sample_dish). Z-up, metres, origin = centre of the
bottle's bottom face (z = 0 is the bench), +X = the way the angled nozzle points. The liquid is a stated
fill fraction of acetone, modelled as a rigid mass at the bottom (no sloshing).

  uv run python assets/equipment/acetone_wash_bottle/build_acetone_wash_bottle.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, Link, cyl_inertia, tube_inertia  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

ID = "acetone_wash_bottle"
HERE = Path(__file__).resolve().parent
# Uline S-25280 (official): 500 mL, LDPE bottle/tube, polypropylene cap, 53 mm cap, intake tube 5 3/4 in,
# red cap, 6 per pack, unit weight 0.92 lb per pack
CAP_D = 0.053 + 0.006          # 53 mm closure -> cap OD ~59 mm (estimate: 3 mm skirt wall)
INTAKE = 5.75 * 0.0254          # 146 mm intake (dip) tube, official
EMPTY_KG = 0.92 * 0.45359237 / 6  # 69.6 g per bottle incl. cap/nozzle (pack weight / 6; may include packaging share)
# body size: estimate, wide-mouth 500 mL wash bottles (Nalgene 2425-0500 / Bel-Art class) ~75 mm OD x ~175 mm
R_BODY, H_BODY = 0.0375, 0.165
WALL = 0.0010                   # LDPE blow-moulded wall (estimate)
H_SHOULDER = 0.012              # shoulder from body radius to the 53 mm neck
H_CAP = 0.022
FILL_FRACTION = 0.5             # stated assumption: half full (250 mL of the 500 mL nominal)
NOMINAL_ML = 500.0
RHO_ACETONE = 784.5             # kg/m3 at 20 C (CRC Handbook: 0.7845 g/mL)


def lathe(profile, n=72):
    V, F, idx = [], [], []
    for r, z in profile:
        if r == 0:
            idx.append([len(V)] * n)
            V.append((0.0, 0.0, z))
        else:
            row = []
            for k in range(n):
                a = 2 * math.pi * k / n
                row.append(len(V))
                V.append((r * math.cos(a), r * math.sin(a), z))
            idx.append(row)
    for i in range(len(profile) - 1):
        A, B = idx[i], idx[i + 1]
        for k in range(n):
            k2 = (k + 1) % n
            a0, a1, b0, b1 = A[k], A[k2], B[k], B[k2]
            if a0 != a1:
                F.append((a0, a1, b1) if b0 == b1 else (a0, a1, b0))
            if b0 != b1:
                F.append((a1, b1, b0))
    return np.array(V), np.array(F)


def label_texture(path):
    from PIL import Image, ImageDraw, ImageFont
    W, H = 768, 384
    im = Image.new("RGB", (W, H), (245, 245, 242))
    d = ImageDraw.Draw(im)
    fb = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    fr = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        big, mid, small = ImageFont.truetype(fb, 92), ImageFont.truetype(fb, 34), ImageFont.truetype(fr, 24)
    except OSError:
        big = mid = small = ImageFont.load_default()
    d.rectangle((0, 0, W, 130), fill=(200, 24, 30))
    d.text((W / 2, 66), "ACETONE", fill=(255, 255, 255), font=big, anchor="mm")
    d.text((W / 2, 168), "DANGER", fill=(20, 20, 20), font=mid, anchor="mm")
    # GHS flame + exclamation pictograms (as on the Uline GHS label)
    for cx in (W / 2 - 70, W / 2 + 70):
        pts = [(cx, 200), (cx + 46, 246), (cx, 292), (cx - 46, 246)]
        d.polygon(pts, fill=(255, 255, 255), outline=(200, 24, 30))
        d.line(pts + [pts[0]], fill=(200, 24, 30), width=6)
    d.text((W / 2 - 70, 250), "\u25b2", fill=(20, 20, 20), font=mid, anchor="mm")
    d.text((W / 2 + 70, 248), "!", fill=(20, 20, 20), font=mid, anchor="mm")
    d.text((W / 2, 322), "(CH3)2CO   CAS 67-64-1", fill=(30, 30, 30), font=small, anchor="mm")
    d.text((W / 2, 354), "Highly flammable liquid and vapour", fill=(30, 30, 30), font=small, anchor="mm")
    im.save(path, quality=88)


def label_band(r, z0, z1, a0, a1, n=24):
    V, F, UV = [], [], []
    for i in range(n + 1):
        t = i / n
        a = a0 + (a1 - a0) * t
        for zz, v in ((z0, 0.0), (z1, 1.0)):
            V.append((r * math.cos(a), r * math.sin(a), zz))
            UV.append((t, v))           # +Y is to the right seen from +X
    for i in range(n):
        p = 2 * i
        F += [(p, p + 2, p + 3), (p, p + 3, p + 1)]
    N = [(x / r, y / r, 0.0) for x, y, _ in V]
    return np.array(V), np.array(F), np.array(UV), np.array(N)


def main():
    (HERE / "textures").mkdir(exist_ok=True)
    label_texture(HERE / "textures" / "label_acetone.jpg")
    a = Asset(ID, name="Safety wash bottle, acetone, 500 mL (LDPE, red cap)",
              make="Uline", model="S-25280 Safety Wash Bottle - Acetone, 500 mL", identified="confirmed",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Uline S-25280 product page (uline.com/Product/Detail/S-25280, fetched 2026-11-12): Acetone, "
                       "red cap, 500 mL, 6/pack, bottle/tube LDPE, cap polypropylene, 53 mm cap, intake tube 5 3/4 in, "
                       "GHS label, angled nozzle, unit weight 0.92 lb (per pack of 6)",
                       "catalogue part S-25280",
                       "body 75 mm OD x 165 mm, 1 mm wall: estimate (wide-mouth 500 mL wash bottle class)",
                       "acetone 784.5 kg/m3 at 20 C (CRC Handbook)", "LDPE 920 kg/m3, PP 905 kg/m3 (materials.py)"],
              notes=f"liquid: {FILL_FRACTION:.0%} of 500 mL acetone, rigid (no slosh). Not seen in the 2026-11-11 "
                    "scan: ships without placement.json")
    M.MATERIALS["ldpe_bottle"] = dict(M.MATERIALS["ldpe_bag"], e=0.3,
                                      notes="blow-moulded LDPE bottle (density ASM 920); friction as ldpe_bag (EST); "
                                            "restitution 0.3 (EST, a half-full squeeze bottle is a dead mass)")
    a.material("ldpe_bottle", as_name="ldpe", color=(0.90, 0.90, 0.86), rough=0.45, opacity=0.85)
    a.material("polypropylene", as_name="cap_red", color=(0.72, 0.06, 0.06), rough=0.45)
    a.material("ldpe_bottle", as_name="label", texture="textures/label_acetone.jpg", rough=0.6)
    root = a.root
    lk = Link(a, ID, np.zeros(3), root)
    for nm in ("visual", "collision"):
        a.stage.DefinePrim(f"/{ID}/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.05)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    a.links[ID] = lk

    z_sh = H_BODY + H_SHOULDER
    rn = 0.0265
    prof = [(0.0, 0.0), (R_BODY - 0.004, 0.0), (R_BODY, 0.004), (R_BODY, H_BODY), (rn + 0.002, z_sh), (rn, z_sh + 0.004),
            (0.0, z_sh + 0.004)]
    V, F = lathe(prof)
    lk.mesh("body", V, F, "ldpe", collision=False, mass=False)
    lk.cylinder("body", R_BODY, H_BODY + 0.004, (0, 0, (H_BODY + 0.004) / 2), "ldpe", visual=False, mass=False)
    z_cap = z_sh + 0.002
    lk.cylinder("cap", CAP_D / 2, H_CAP, (0, 0, z_cap + H_CAP / 2), "cap_red", mass=False)
    # delivery tube: up from the cap, then the angled nozzle toward +X, slightly down
    t0 = np.array([0.0, 0.0, z_cap + H_CAP])
    t1 = t0 + np.array([0.0, 0.0, 0.040])
    t2 = t1 + np.array([0.060, 0.0, -0.012])
    for nm, p, q, r in (("tube_up", t0, t1, 0.0035), ("nozzle", t1, t2, 0.0030)):
        d = q - p
        L = float(np.linalg.norm(d))
        ang = math.degrees(math.atan2(d[0], d[2]))           # tilt from +Z toward +X about +Y
        lk.capsule(nm, r, L, (p + q) / 2, "ldpe", axis="Z", rot_deg=(0, ang, 0), mass=False)
    # dip tube inside (visual), label band
    lk.cylinder("dip_tube", 0.0025, INTAKE, (0.0, 0.0, z_cap - INTAKE / 2 + 0.01), "ldpe", collision=False, mass=False)
    LV, LF, LUV, LN = label_band(R_BODY + 0.0004, 0.035, 0.125, -math.radians(75), math.radians(75))
    lk.mesh("label", LV, LF, "label", collision=False, mass=False, uv=LUV, normals=LN)
    # mass: empty bottle (catalogue) split shell / cap+tube; liquid fill
    m_cap = 0.012 + 0.004                                   # cap + delivery/dip tube (estimate within the 69.6 g)
    m_shell = EMPTY_KG - m_cap
    lk.mass_part("bottle_shell", m_shell, (0, 0, H_BODY / 2 + 0.005),
                 inertia=tube_inertia(m_shell, R_BODY, R_BODY - WALL, H_BODY + 0.012))
    lk.mass_part("cap_tubes", m_cap, (0.01, 0, z_cap + H_CAP), inertia=cyl_inertia(m_cap, CAP_D / 2, H_CAP))
    vol = FILL_FRACTION * NOMINAL_ML * 1e-6
    ri = R_BODY - WALL
    h_liq = vol / (math.pi * ri * ri)
    m_liq = vol * RHO_ACETONE
    lk.mass_part("acetone", m_liq, (0, 0, WALL + h_liq / 2), inertia=cyl_inertia(m_liq, ri, h_liq))

    top = float(t1[2] + 0.0035)
    a.affordance(lk, "body", pos=(0, 0, 0.09), approach=(-1, 0, 0), close=(0, 1, 0), type="grasp",
                 grip_width_m=2 * R_BODY, grip_depth_m=R_BODY,
                 notes="grasp the 75 mm LDPE body from the side (fingers across Y, below the shoulder); squeezing "
                       "the body dispenses acetone from the nozzle in reality (not modelled). Keep upright")
    a.affordance(lk, "cap", pos=(0, 0, z_cap + H_CAP / 2), approach=(-1, 0, 0), close=(0, 1, 0), type="grasp",
                 grip_width_m=CAP_D, grip_depth_m=CAP_D / 2,
                 notes="59 mm red PP cap: alternative grasp for a quick lift; the delivery tube rises above it")
    T = Sdf.ValueTypeNames
    a.state_attr("fill_fraction", T.Double, FILL_FRACTION, "fraction of the 500 mL nominal filled with acetone (mass is "
                 "authored for this value)")
    res = a.save(dims_m=(R_BODY + float(t2[0]) + 0.003, 2 * R_BODY, top),
                 extra=dict(geometry=dict(fill_fraction=FILL_FRACTION, liquid_kg=round(m_liq, 4),
                                          empty_kg=round(EMPTY_KG, 4), liquid_height_m=round(h_liq, 4))))
    print(f"[{ID}] mass {res['mass']*1000:.1f} g (empty {EMPTY_KG*1000:.1f} g + acetone {m_liq*1000:.1f} g, "
          f"liquid {h_liq*1000:.0f} mm deep)")


if __name__ == "__main__":
    main()
