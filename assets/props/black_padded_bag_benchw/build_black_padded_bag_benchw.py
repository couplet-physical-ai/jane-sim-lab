#!/usr/bin/env python3
"""Black padded nylon bag lying folded on bench_mobile_1 (soft, static)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403


class SoftBake(Prop):
    """Local bake post-filter (room-cleanup review 2026-11-12): the scan texture of this black padded nylon carries
    the room lighting (white specular streaks, dark creases), so the nearest-match bake came out blotchy. Keep the
    scan's per-channel median colour and pull every texel's deviation from it to CONTRAST, highlights capped at +HI (plus a 3 px median filter
    against speckle): the scan colour stays, the baked-in highlights and patchy fill go."""
    CONTRAST = 0.35
    HI = 22.0

    def _bake(self, *args, **kw):
        r = super()._bake(*args, **kw)
        if r is None:
            return r
        from PIL import Image as _I, ImageFilter as _F
        img, stats = r
        img = np.asarray(_I.fromarray(img).filter(_F.MedianFilter(3)), dtype=np.float32)
        med = np.median(img.reshape(-1, 3), axis=0)
        # deviations: x CONTRAST, highlights capped at +HI levels (white cables / reflections baked onto black nylon)
        dev = np.minimum(self.CONTRAST * (img - med), self.HI)
        img = np.clip(med + dev, 0, 255).astype(np.uint8)
        return img, dict(stats, post_filter=f"median3 + contrast {self.CONTRAST} toward the median, highlights <= "
                                            f"+{self.HI} (build script)")


p = SoftBake("black_padded_bag_benchw")
d, w, h = p.size
body = rounded_box((d - 0.02, w - 0.01, h - 0.03), 0.035, z0=0.0)
flap = rounded_box((d - 0.06, w - 0.02, 0.03), 0.012, centre=(0.02, 0, 0), z0=h - 0.05)
p.add("bag", combine(body, flap), "fabric", bake=True)
p.add("strap", torus_arc(0.04, 0.006, 180, centre=(0, 0, h - 0.05), plane="xz"), "fabric", color="#151515")
p.collide_box((d - 0.02, w - 0.01, h - 0.02))
p.write(px_per_m=500, notes="Soft padded bag, colours baked from the scan.")
