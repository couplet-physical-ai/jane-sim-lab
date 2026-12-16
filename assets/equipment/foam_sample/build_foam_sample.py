"""build_foam_sample.py - ceramic foam sample, 2 in dia x 2 in (50.8 x 50.8 mm): a small black open-cell foam cylinder
that rests on the test cart's deck. Single rigid body, origin = centre of the bottom face.

    uv run python assets/equipment/foam_sample/build_foam_sample.py

Sources: catalogue part (open-cell ceramic foam, 2 x 2 in cylinder, 10/20/30 ppi; public data sheet: 10-12 %
relative density on a carbon core) and the scan (black foam cylinder on the cart deck).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset  # noqa: E402

IN = 0.0254
R, L = 1.0 * IN, 2.0 * IN
REL_CER, RHO_CER = 0.11, 3210.0        # data sheet: 10-12 % relative density (mid), ceramic 3.21 g/cm3 (ASM)
REL_C, RHO_C = 0.03, 1500.0            # carbon core: ~3 % relative density of glassy carbon 1.5 g/cm3 (estimate)
RHO_BULK = REL_CER * RHO_CER + REL_C * RHO_C     # 398 kg/m3

M.MATERIALS["ceramic_foam"] = dict(
    density=RHO_BULK, mu_s=0.8, mu_d=0.7, e=0.1, fcomb="average", rcomb="min",
    color=(0.16, 0.17, 0.18), rough=0.95, metal=0.0,
    src=["public data sheet: open-cell ceramic foam, 10-12 % relative density on a carbon core",
         "ASM (ceramic 3.21 g/cm3)", "EST (friction: open-cell ceramic on metal, rough; restitution low, the struts crush)"],
    notes=f"bulk density = 0.11 x 3210 + 0.03 x 1500 = {RHO_BULK:.0f} kg/m3 (ceramic struts on a carbon core); "
          "black/dark grey (scan colour of the foam cylinder on the cart deck)")

a = Asset("foam_sample", name="Ceramic foam sample 2 in dia x 2 in (50.8 x 50.8 mm)",
          make="", model="", identified="generic", custom_or_off_the_shelf="off_the_shelf",
          sources=["catalogue part: open-cell ceramic foam, 2 x 2 in cylinder, 10/20/30 ppi; 10-12 % relative density "
                   "(public data sheet)",
                   "scan: black foam cylinder on the test_rig deck at lab (1.53, 0.74) (top view, z 1.21)"],
          notes="One rigid body: a black open-cell ceramic foam cylinder, a small lab object. The pore density is an "
                "attribute (exowatt:ppi); it does not change the model.")
body = a.link("body", angular_damping=0.05)
body.cylinder("foam", R, L, (0, 0, L / 2), "ceramic_foam")
a.affordance(body, "grasp", pos=(0, 0, L - 0.010), approach=(0, 0, -1), close=(0, 1, 0), type="grasp",
             grip_width_m=2 * R, grip_depth_m=0.015,
             notes="2 in (50.8 mm) cylinder, 41 g. Grip from above, fingers across the diameter on the top 15 mm. "
                   "Gentle force: open-cell ceramic with thin struts at the edges.")
from pxr import Sdf  # noqa: E402
a.root.CreateAttribute("exowatt:ppi", Sdf.ValueTypeNames.Int).Set(20)
a.root.GetAttribute("exowatt:ppi").SetDocumentation("pore density of this sample: 10, 20 or 30 ppi")
a.save(extra=dict(bulk_density_kg_m3=round(RHO_BULK, 1), porosity=round(1 - REL_CER - REL_C, 3),
                  dims_note="2 in dia x 2 in"))
