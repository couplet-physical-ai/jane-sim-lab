#!/usr/bin/env python3
"""denstone_carton_closed: closed, taped Saint-Gobain NorPro Denstone 57 carton on the floor (bottom of the
2-carton stack north of the centre table). One rigid body: the corrugated shell (one box collider: the flaps
are taped shut, contents not reachable) + the media inside as a mass part at the bottom.

Measured (scan, lab frame): outer 0.50 (x) x 0.38 (y) x 0.345 m, footprint centre (-0.115, 2.315), floor.
Contents: NorPro sells Denstone 57 in "1 CF Carton"s (catalogue part, README) -> 1 ft3 of balls (bulk
density 1250-1394 kg/m3, NorPro table) = 37.4 kg (35.4-39.5) filling the bottom 0.16 m of the 2.05 ft3
interior. A full 2 CF would be ~76 kg: not a one-person carton (README).

  uv run python assets/equipment/denstone_carton_closed/build_denstone_carton_closed.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
from eqkit import Asset  # noqa: E402
from carton_art import make_faces  # noqa: E402

ID = "denstone_carton_closed"
L, W, H = 0.50, 0.38, 0.345         # outer (scan: top face at z 0.345-0.346) (x = front = lab +x, y, z)
T = 0.007                           # double-wall corrugated board (BC flute ~6.5-7 mm)
BOARD_KG_M2 = 0.84                  # double-wall board basis weight (= materials.py cardboard 120 kg/m3 x 7 mm)
CF = 0.0283168                      # m3 per ft3
BULK = 1320.0                       # Denstone 57 bulk density, mid of NorPro 1250-1394 kg/m3


def main():
    a = Asset(ID, name="Saint-Gobain NorPro Denstone 57 carton (closed, ~1 CF of balls)",
              make="Saint-Gobain NorPro", model="Denstone(R) 57 Support Media, 1 CF Carton",
              identified="confirmed", custom_or_off_the_shelf="custom",
              sources=["Scaniverse scan 2026-11-11: 'NorPro' + 'DENSTONE' printed on the +x (east) face; outer "
                       "0.50 x 0.38 x 0.345 m (lab-world inventory + tools/scanmeasure z-slices, README)",
                       "catalogue part: Saint-Gobain NorPro Denstone 57 Media 3/4\" (19 mm) and "
                       "1-1/4\" (32 mm), 1 CF carton",
                       "NorPro Denstone brochure: bulk "
                       "density 1250-1394 kg/m3 (densetone README)"],
              notes="contents (1 CF) inferred from the NorPro carton size (catalogue part), not seen (carton closed)")
    # board colour is LINEAR: the print ground's sRGB (167, 131, 94) -> (0.386, 0.227, 0.112); the old (0.66, 0.52,
    # 0.37) rendered pale cream on the top rim / edges next to the brown printed faces
    a.material("cardboard", color=(0.386, 0.227, 0.112))
    # NorPro print art (PIL-drawn from the catalogue part facts): long faces (+-y) carry the
    # print + lot label, short faces (+-x) the print. The scan shows the print on the +x (east) face.
    make_faces(HERE / "textures", L, W, H)
    a.material("cardboard", as_name="print_long", texture="textures/side_long.png")
    a.material("cardboard", as_name="print_short", texture="textures/side_short.png")
    body = a.link("body")
    # shell: one collider (taped closed) + visual faces
    body.box("shell", (L, W, H), (0, 0, H / 2), "cardboard", visual=False, mass=False)
    for nm, size, c in (("wall_xp", (T, W, H), (L / 2 - T / 2, 0, H / 2)), ("wall_xn", (T, W, H), (-L / 2 + T / 2, 0, H / 2)),
                        ("wall_yp", (L, T, H), (0, W / 2 - T / 2, H / 2)), ("wall_yn", (L, T, H), (0, -W / 2 + T / 2, H / 2)),
                        ("top", (L, W, 2 * T), (0, 0, H - T)), ("bottom", (L, W, 2 * T), (0, 0, T))):
        body.box(nm, size, c, "cardboard", collision=False, mass=False)
    e = 0.0006
    body.quad("art_xp", (L / 2 + e, 0, H / 2), (W, H), (1, 0, 0), "print_short")
    body.quad("art_xn", (-L / 2 - e, 0, H / 2), (W, H), (-1, 0, 0), "print_short")
    body.quad("art_yp", (0, W / 2 + e, H / 2), (L, H), (0, 1, 0), "print_long")
    body.quad("art_yn", (0, -W / 2 - e, H / 2), (L, H), (0, -1, 0), "print_long")
    # tape strip along the top seam (visual)
    body.box("tape_top", (L + 0.002, 0.048, 0.0004), (0, 0, H + 0.0002), "ldpe_bag", collision=False, mass=False)
    # masses: board (RSC blank area) + media
    blank = (2 * L + 2 * W + 0.035) * (H + W)
    m_board = blank * BOARD_KG_M2
    body.mass_part("board", m_board, (0, 0, H / 2), size=(L, W, H))
    li, wi = L - 2 * T, W - 2 * T
    vol = 1.0 * CF
    fill_h = vol / (li * wi)
    m_media = vol * BULK
    body.mass_part("media_1cf", m_media, (0, 0, 2 * T + fill_h / 2), size=(li, wi, fill_h))
    a.affordance(body, "top", pos=(0, 0, H), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 notes="flat taped top: denstone_carton_open stands on it (stack as scanned)")
    a.affordance(body, "lift_xp", pos=(L / 2, 0, H * 0.4), approach=(-1, 0, 0), close=(0, 0, 1), type="grasp",
                 force_n=float((m_board + m_media) * 9.81),
                 notes=f"heavy ({m_board + m_media:.1f} kg): two-handed / two-arm lift from the side faces only")
    a.save(extra=dict(contents=dict(media="Denstone 57 balls (size not visible: NorPro cartons were 3/4\" or "
                                          "1-1/4\")", volume_m3=vol, fill_height_m=round(fill_h, 4),
                                    bulk_density_kg_m3=BULK, mass_kg=round(m_media, 3),
                                    interior_m3=round(li * wi * (H - 4 * T), 4)),
                      board_mass_kg=round(m_board, 3)))


if __name__ == "__main__":
    main()
