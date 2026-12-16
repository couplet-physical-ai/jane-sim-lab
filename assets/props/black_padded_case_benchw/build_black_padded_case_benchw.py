#!/usr/bin/env python3
"""Black padded fabric case with buckle strap on bench_mobile_1 (soft, static)."""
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


p = SoftBake("black_padded_case_benchw")
d, w, h = p.size
body = rounded_box((d, w, h - 0.01), 0.03, z0=0.0)
p.add("case", body, "fabric", bake=True)
p.add("strap", box((0.004, 0.03, h * 0.7), (d / 2 + 0.0, 0.0, 0), z0=h * 0.25), "fabric", color="#111111")
p.add("buckle", box((0.006, 0.04, 0.025), (d / 2 + 0.002, 0.0, 0), z0=h * 0.45), "plastic", color="#2c2c2c")
p.collide_box((d, w, h - 0.01))
p.write(px_per_m=500, notes="Soft padded case, colours baked from the scan.")
