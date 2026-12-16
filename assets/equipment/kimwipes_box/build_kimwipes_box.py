#!/usr/bin/env python3
"""Build kimwipes_box.usda: Kimtech Kimwipes low-lint wipers, 1-ply 12 x 12 in, 198/box (Uline S-12814).

Single rigid body at the root (a prop). Z-up, metres, origin = centre of the box's bottom face, long side
along X, +X = the box end the dispensing slot is nearest to is NOT distinguished (symmetric); +Y = the printed
front. Collider = the carton (the wipe stack fills it); the popped-up wipe is visual only.

  uv run python assets/equipment/kimwipes_box/build_kimwipes_box.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset, Link, box_inertia  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

ID = "kimwipes_box"
HERE = Path(__file__).resolve().parent
IN = 0.0254
L, W, H = 12.25 * IN, 4.75 * IN, 3.5625 * IN     # Uline S-12814 "Box: 12 1/4 x 4 3/4 x 3 9/16 in" (official)
SHEET = 11.75 * IN                                 # sheet 11 3/4 x 11 3/4 in (official)
N_SHEETS = 198                                     # qty/box (official)
GSM_WIPE = 18.0                                    # g/m2, estimate (light 1-ply crepe tissue wiper)
GSM_BOARD = 300.0                                  # g/m2 folding carton board, estimate
CASE_LB, BOXES_PER_CASE = 15.0, 15                 # Uline unit weight 15 lb per case of 15 boxes (official)


def side_texture(path):
    from PIL import Image, ImageDraw, ImageFont
    Wpx, Hpx = 1024, 300
    im = Image.new("RGB", (Wpx, Hpx), (246, 246, 244))
    d = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except OSError:
        fb = fs = ImageFont.load_default()
    d.rectangle((0, Hpx - 70, Wpx, Hpx), fill=(0, 132, 61))
    d.text((60, 120), "Wipers", fill=(0, 132, 61), font=fb, anchor="lm")     # generic print: no third-party marks
    d.text((62, 40), "LAB", fill=(30, 30, 30), font=fs, anchor="lm")
    d.text((Wpx - 40, Hpx - 35), "198 WIPERS  1-PLY  11.8 x 11.8 in", fill=(255, 255, 255), font=fs, anchor="rm")
    im.save(path, quality=88)


def main():
    (HERE / "textures").mkdir(exist_ok=True)
    side_texture(HERE / "textures" / "side.jpg")
    m_wipes = N_SHEETS * SHEET * SHEET * GSM_WIPE / 1000.0
    area = 2 * (L * W + L * H + W * H)
    m_board = area * GSM_BOARD / 1000.0
    mass = m_wipes + m_board
    a = Asset(ID, name="Kimtech Kimwipes low-lint wipers, 1-ply 12 x 12 in, box of 198",
              make="Kimberly-Clark (Kimtech), sold by Uline", model="Uline S-12814 (Kimberly-Clark 34133)",
              identified="confirmed", custom_or_off_the_shelf="off_the_shelf",
              sources=["Uline S-12814 product page (uline.com/Product/Detail/S-12814, fetched 2026-11-12): Kimwipes "
                       "1-ply 12 x 12 in, 198/box, 15 boxes/case, sheet 11 3/4 x 11 3/4 in, box 12 1/4 x 4 3/4 x 3 9/16 in "
                       "(L x W x H), Kimberly-Clark 34133, unit weight 15 lb per case",
                       "catalogue part S-12814",
                       f"wiper basis weight {GSM_WIPE:.0f} g/m2 and carton board {GSM_BOARD:.0f} g/m2: estimates"],
              notes="not seen in the 2026-11-11 scan: ships without placement.json")
    a.material("cardboard", as_name="carton", color=(0.95, 0.95, 0.94), rough=0.8)
    a.material("cardboard", as_name="carton_side", texture="textures/side.jpg", rough=0.8)
    a.material("cardboard", as_name="slot", color=(0.75, 0.75, 0.74), rough=0.9)
    a.material("cardboard", as_name="tissue", color=(0.97, 0.97, 0.97), rough=0.95, opacity=0.95)
    root = a.root
    lk = Link(a, ID, np.zeros(3), root)
    for nm in ("visual", "collision"):
        a.stage.DefinePrim(f"/{ID}/{nm}", "Scope")
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.05)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    a.links[ID] = lk
    lk.box("carton", (L, W, H), (0, 0, H / 2), "carton", mass=False)
    for nm, s in (("side_front", 1), ("side_back", -1)):
        lk.quad(nm, (0, s * (W / 2 + 0.0003), H / 2), (L - 0.004, H - 0.004), (0, s, 0), "carton_side")
    # perforated oval dispensing opening on the top, a wipe popped up through it (visual)
    lk.cylinder("slot", 0.035, 0.0006, (0, 0, H + 0.0003), "slot", rot_deg=None, collision=False, mass=False)
    th = np.linspace(-1, 1, 9)
    V, F = [], []
    for i, t in enumerate(th):                       # a folded sheet standing ~50 mm out of the slot, gently curved
        x = 0.05 * t
        y = 0.008 * math.sin(math.pi * t)
        V += [(x * 0.9, y, H), (x, y + 0.004, H + 0.05 - 0.012 * t * t)]
    for i in range(len(th) - 1):
        p = 2 * i
        F += [(p, p + 2, p + 3), (p, p + 3, p + 1)]
    lk.mesh("wipe", np.array(V), np.array(F), "tissue", collision=False, mass=False)
    # mass: the stack fills the carton uniformly; carton shell on the outside
    lk.mass_part("wipes", m_wipes, (0, 0, H / 2), inertia=box_inertia(m_wipes, L, W, H))
    lk.mass_part("carton_board", m_board, (0, 0, H / 2),
                 inertia=box_inertia(m_board, L, W, H) * 1.6)   # thin shell: ~1.6x the solid-box inertia
    a.affordance(lk, "wipe", pos=(0, 0.002, H + 0.035), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                 grip_width_m=0.001, grip_depth_m=0.02,
                 notes="pinch the popped-up wipe (single 1-ply sheet) and pull up (+Z) to dispense; the next sheet "
                       "pops up. Tearing/dispensing is not simulated (the wipe is visual)")
    a.affordance(lk, "box_height", pos=(L / 2 - 0.04, 0, H / 2), approach=(0, -1, 0), close=(0, 0, 1), type="grasp",
                 grip_width_m=H, grip_depth_m=0.03,
                 notes=f"the box is {W*1000:.0f} mm wide (> 110 mm OpenYAM stroke): grasp across its {H*1000:.1f} mm "
                       "height from the side where it overhangs a bench edge, or stand it on its long side and "
                       "grasp across the 90 mm from above; otherwise push/slide it")
    res = a.save(dims_m=(L, W, H + 0.05),
                 extra=dict(geometry=dict(box_m=[L, W, H], wipes_kg=round(m_wipes, 4), carton_kg=round(m_board, 4),
                                          case_share_kg=round(CASE_LB * 0.45359237 / BOXES_PER_CASE, 4))))
    print(f"[{ID}] mass {res['mass']*1000:.0f} g (wipes {m_wipes*1000:.0f} + carton {m_board*1000:.0f}); "
          f"catalogue case share {CASE_LB*453.59/BOXES_PER_CASE:.0f} g/box incl. shipping case")


if __name__ == "__main__":
    main()
