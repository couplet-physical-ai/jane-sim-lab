"""PIL-drawn print art of a ceramic support-media carton (used by denstone_carton_closed / _open builds).

Layout after photos of the real cartons (not published): brown corrugated, flexo print header and
'SUPPORT MEDIA', a tick-box list (2000 Balls / 57 Balls / 57 Pellets / deltaP Media), 'SIZE (IN./MM)' and
'PRODUCTION DATE' fields, 'MADE IN USA', and a white lot label (Lot, Product, Skid, Shift, Gross Wt). Layout and
typefaces are a re-drawing; the manufacturer's names and logo are left off (public twin: no third-party marks). Kraft colour (168, 132, 94) from the lit side of the open carton in the scan.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

KRAFT = (168, 132, 94)
INK = (40, 52, 92)              # dark blue flexo ink
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PX_M = 1800                     # texture px per metre (<= 1024 px per side for these faces)


def _f(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, int(sz))


def _kraft(w, h):
    im = Image.new("RGB", (w, h), KRAFT)
    d = ImageDraw.Draw(im)
    for x in range(0, w, 9):            # faint flute shadow lines (corrugation telegraphing)
        d.line([(x, 0), (x, h)], fill=(162, 127, 90), width=1)
    return im, d


def _print_block(d, x0, y0, s, size_txt):
    """Header / product block, scale s = px per mm-ish unit."""
    d.text((x0, y0), "CERAMIC", font=_f(42 * s, True), fill=INK)
    d.text((x0, y0 + 52 * s), "SUPPORT MEDIA", font=_f(17 * s, True), fill=INK)
    items = ["2000 Balls", "57 Balls", "57 Pellets", "deltaP Media"]
    y = y0 + 84 * s
    for it in items:
        d.rectangle([x0, y, x0 + 12 * s, y + 12 * s], outline=INK, width=max(1, int(2 * s)))
        if "57 Balls" in it:
            d.line([(x0 + 2 * s, y + 6 * s), (x0 + 5 * s, y + 10 * s), (x0 + 11 * s, y + 1 * s)], fill=(20, 20, 20),
                   width=max(2, int(3 * s)))
        d.text((x0 + 18 * s, y - 1 * s), it, font=_f(12 * s), fill=INK)
        y += 18 * s
    y += 6 * s
    d.text((x0, y), "SIZE (IN./MM):", font=_f(12 * s, True), fill=INK)
    d.text((x0 + 112 * s, y - 4 * s), size_txt, font=_f(18 * s, True), fill=(25, 25, 25))
    y += 22 * s
    d.text((x0, y), "PRODUCTION DATE: ________", font=_f(12 * s, True), fill=INK)
    return y + 20 * s


def _sg_logo(d, x0, y0, s):
    """Where the manufacturer's logo sits on the real carton: a plain content line instead."""
    d.text((x0, y0 + 4 * s), "1 CF CARTON", font=_f(13 * s, True), fill=INK)


def _lot_label(im, x0, y0, s, size_txt):
    d = ImageDraw.Draw(im)
    w, h = int(200 * s), int(100 * s)
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(244, 243, 238))
    d.text((x0 + 6 * s, y0 + 4 * s), "LOT LABEL", font=_f(10 * s, True), fill=(30, 30, 30))
    rows = ["Lot #: ________", f"Product: {size_txt} 57 Balls", "Skid #: ____   Shift: __",
            "Gross Wt: ______"]
    for i, r in enumerate(rows):
        d.text((x0 + 6 * s, y0 + (20 + 15 * i) * s), r, font=_f(9 * s), fill=(30, 30, 30))
    for i in range(40):                  # barcode stub (bottom right)
        if (i * 7) % 3:
            d.rectangle([x0 + (130 + 1.4 * i) * s, y0 + 70 * s, x0 + (130 + 1.4 * i + 0.8) * s, y0 + 92 * s], fill=(20, 20, 20))


def make_faces(out_dir: Path, length_m: float, width_m: float, height_m: float, size_txt: str = '1" (25 mm)',
               label: bool = True) -> dict:
    """Write side_long.png (length x height) and side_short.png (width x height) into out_dir; return paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for nm, wm in (("side_long", length_m), ("side_short", width_m)):
        w, h = int(wm * PX_M), int(height_m * PX_M)
        im, d = _kraft(w, h)
        s = h / 340.0
        y_end = _print_block(d, int(0.06 * w), int(0.07 * h), s, size_txt)
        _sg_logo(d, int(0.06 * w), int(min(y_end + 8 * s, h - 60 * s)), s)
        d.text((int(0.06 * w), int(h - 26 * s)), "MADE IN USA", font=_f(11 * s, True), fill=INK)
        if nm == "side_long" and label:
            _lot_label(im, int(w - 215 * s), int(h - 120 * s), s, size_txt)
        p = out_dir / f"{nm}.png"
        im.save(p, optimize=True)
        res[nm] = p
    return res


if __name__ == "__main__":
    import sys
    print(make_faces(Path(sys.argv[1]), 0.50, 0.38, 0.345))
