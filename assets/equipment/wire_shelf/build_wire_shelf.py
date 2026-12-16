#!/usr/bin/env python3
"""Build wire_shelf.usda: 48 x 18 x 86 in chrome wire shelving unit (Uline H-2941-86 class: 4-shelf
starter unit + 1 additional H-3182C shelf = 5 shelves) on the east wall of the Physical AI R&D Lab.

    uv run python assets/equipment/wire_shelf/build_wire_shelf.py

Static furniture, but a free rigid body (no joint to the world): it stands on 4 levelling feet, can be
pushed, and tips realistically. One link `body`. Mass from Uline catalogue weights (posts 4 lb each,
shelves 13 lb each); every shelf collides as a thin plate at its wire-deck top so items rest on it.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset  # noqa: E402

IN, LB = 0.0254, 0.45359237

M.MATERIALS["chrome_wire"] = dict(
    M.get("steel_bare"), color=(0.70, 0.71, 0.72), rough=0.22, metal=1.0,
    notes="chrome-plated carbon steel wire / tube (Uline H-2941-86: 'Chrome-plated carbon steel'); physics "
          "= steel_bare (plated steel)")
M.MATERIALS["pp_foot"] = dict(
    M.get("polypropylene"), color=(0.12, 0.12, 0.12), rough=0.6,
    notes="levelling foot (black plastic insert, screw-adjust): physics = polypropylene; on concrete "
          "pair avg mu_s 0.47 (estimate)")

# ---- catalogue geometry (Uline H-2941-86 spec, 2026-11-11) ---------------------------------------
W = 48 * IN - 0.25 * IN        # 'subtract 1/4 in from chart width' -> 47.75 in actual outside width (Y)
D = 18 * IN                    # depth (X)
H_POST = 86 * IN               # unit height incl. levelling feet (chart height)
R_POST = 0.5 * IN              # 1 in diameter posts
POST_IN = (2.75 * IN) / 2      # usable area = outside - 2 3/4 in -> post centre ~1.375 in in from the edge
SHELF_T = 1.25 * IN            # shelf thickness (truss depth)
WIRE_R = 0.0021                # deck wire ~4.2 mm (estimate from photos/typical 8-10 ga deck wires)
DECK_PITCH = 1.0 * IN          # deck wire pitch along Y (typical; estimate)
FOOT_H = 0.75 * IN             # levelling foot visible height (estimate)
M_POST = 4.0 * LB              # H-6798C 86 in posts: 2 per box (pricing table) ; starter 68 lb - 4 x 13 lb
M_SHELF = 13.0 * LB            # H-3182C 48 x 18 shelves: 26 lb per 2-shelf box
# shelf top heights (deck top, m) measured on the scan (front/back truss texture rows + mesh z-histogram)
SHELF_Z = [0.262, 0.728, 1.360, 1.760, 2.150]

PY = W / 2 - POST_IN           # post centre |y|
PX = D / 2 - POST_IN           # post centre |x|


def build():
    a = Asset("wire_shelf", name="Chrome wire shelving unit, 48 x 18 x 86 in, 5 shelves",
              make="Uline (catalogue match; no brand mark readable in the scan)",
              model="H-2941-86 chrome wire shelving starter unit 48x18x86 (4 shelves) + 1 x H-3182C shelf",
              identified="likely", custom_or_off_the_shelf="off_the_shelf",
              sources=[
                  "Uline H-2941-86 product page (2026-11-11): 48 x 18 x 86 in, 4 shelves, 800 lb/shelf, unit "
                  "weight 68 lb, posts 1 in diameter single piece, shelf thickness 1 1/4 in, actual width = chart "
                  "- 1/4 in, usable = outside - 2 3/4 in, shelves adjust in 1 in steps, NSF, chrome-plated steel",
                  "Uline BL_4029 additional shelves: H-3182C 48 x 18 in, 2 per box, 26 lb",
                  "Uline BL_4217 posts: H-6798C 86 in chrome post (incl. levelling foot + cap)",
                  "Scaniverse scan 2026-11-11: footprint x 2.55..3.005, y 0.336..~1.55 (north end behind the "
                  "lab coat), shelf decks at z 0.26 / 0.73 / 1.36 / 1.76 / 2.15, top ~2.16-2.18",
                  "docs/equipment.md (lab-world inventory): wire_shelf, east wall, front -x"])
    mat = a.material
    mat("chrome_wire")
    mat("pp_foot")
    body = a.link("body")

    posts = [(sx * PX, sy * PY) for sx in (-1, 1) for sy in (-1, 1)]
    r_in = math.sqrt(R_POST ** 2 - M_POST / (7850.0 * math.pi * (H_POST - FOOT_H)))  # wall from the 4 lb post
    for i, (x, y) in enumerate(posts):
        L = H_POST - FOOT_H
        body.cylinder(f"post_{i}", R_POST, L, (x, y, FOOT_H + L / 2), "chrome_wire", inner_radius=r_in)
        body.cylinder(f"foot_{i}", 0.0115, FOOT_H, (x, y, FOOT_H / 2), "pp_foot")
        # cap top 1.5 mm proud of the post top (review A042-A045: the cap top and the post's end disc were
        # coplanar at H_POST and z-fought); visual only
        body.cylinder(f"cap_{i}", R_POST + 0.0005, 0.004, (x, y, H_POST - 0.0005), "pp_foot", collision=False,
                      mass=False)
    # shelves
    for k, zt in enumerate(SHELF_Z):
        n = f"s{k}"
        zc = zt - SHELF_T / 2
        # mass: catalogue shelf weight as a 1.25 in thick plate-equivalent
        body.mass_part(f"{n}_mass", M_SHELF, (0, 0, zc), size=(D, W, SHELF_T))
        # collision: deck plate (3 mm) whose top is the wire deck top, full outside footprint minus posts
        body.box(f"{n}_deck", size=(D - 0.004, W - 0.004, 0.003), center=(0, 0, zt - 0.0015), mat="chrome_wire",
                 visual=False, mass=False)
        # visual: deck wires front-to-back, truss chords + zig-zag on the 4 sides, corner collars
        ny = int((W - 2 * POST_IN) // DECK_PITCH)
        for j in range(ny + 1):
            y = -ny * DECK_PITCH / 2 + j * DECK_PITCH
            body.cylinder(f"{n}_w{j}", WIRE_R, D - 0.012, (0, y, zt - WIRE_R), "chrome_wire", axis="X",
                          collision=False, mass=False)
        for sx in (-1, 1):                       # front / back truss (along Y)
            x = sx * (D / 2 - 0.003)
            for zz in (zt - 0.003, zt - SHELF_T + 0.003):
                # outer frame chord runs corner to corner (review: it stopped 15 mm short and its cut ends stuck out
                # past the corner posts, 12 mm off the end chords); the corners are closed with a ball joint below
                body.cylinder(f"{n}_ch{'fb'[sx > 0]}{int(zz > zc)}", 0.003, W - 0.006, (x, 0, zz), "chrome_wire",
                              axis="Y", collision=False, mass=False)
            nz = 24
            for j in range(nz):
                y0 = -W / 2 + 0.015 + j * (W - 0.03) / nz
                ang = math.degrees(math.atan2(SHELF_T, (W - 0.03) / nz)) * (1 if j % 2 else -1)
                body.cylinder(f"{n}_z{'fb'[sx > 0]}{j}", 0.0017, math.hypot(SHELF_T, (W - 0.03) / nz),
                              (x, y0 + (W - 0.03) / nz / 2, zc), "chrome_wire", axis="Y", rot_deg=(ang, 0, 0),
                              collision=False, mass=False)
        for sy in (-1, 1):                       # end truss (along X)
            y = sy * (W / 2 - 0.003)
            for zz in (zt - 0.003, zt - SHELF_T + 0.003):
                body.cylinder(f"{n}_ce{'lr'[sy > 0]}{int(zz > zc)}", 0.003, D - 0.006, (0, y, zz), "chrome_wire",
                              axis="X", collision=False, mass=False)
                for sx in (-1, 1):               # rounded frame corner where the side and end chords meet
                    body.sphere(f"{n}_cc{'fb'[sx > 0]}{'lr'[sy > 0]}{int(zz > zc)}", 0.003,
                                (sx * (D / 2 - 0.003), y, zz), "chrome_wire", collision=False, mass=False)
        for i, (x, y) in enumerate(posts):       # tapered collars (split sleeves) at the corners
            body.cylinder(f"{n}_col{i}", R_POST + 0.004, SHELF_T + 0.01, (x, y, zc), "chrome_wire",
                          collision=False, mass=False)
        a.affordance(body, f"shelf_{k + 1}", pos=(0.0, 0.0, zt), approach=(0, 0, -1), close=(0, 1, 0),
                     type="place_site", action_dir=(0, 0, 0),
                     notes=f"wire deck top of shelf {k + 1} (z {zt:.3f} m), usable {W - 2.75 * IN:.3f} x "
                           f"{D - 2.75 * IN:.3f} m; open wire deck (~22 mm gaps between ~4 mm wires): collision is "
                           f"a flat plate, a 25 mm ball would really sit in a wire gap - use a tray/dish. Reach in "
                           f"from +X (front).")
    res = a.save(extra=dict(
        catalogue_dims_in="48 x 18 x 86 (W x D x H; actual width 47 3/4)",
        catalogue_weight_kg=round((68 + 13) * LB, 2),
        lab_placement="front -X in the lab => yaw 180; footprint centre approx (2.778, 0.945), back posts "
                      "~17 mm off the east wall",
        static_note="free-standing rigid body (no world joint): rests on 4 levelling feet, can tip",
    ))
    return res


if __name__ == "__main__":
    build()
