#!/usr/bin/env python3
"""Build handheld_tc_probe.usda: handheld type-K thermocouple reader + pen-style surface probe (Omega class).

The scan shows a handheld multi-channel thermocouple meter standing upright in front of the Thermtest MP-1
(lab-world's static placeholder `handheld_thermometer_meter`, bbox 86 x 43 x 211 mm). This asset is the functional
stand-in at the same spot: the reader (body) with a probe clip on its right side, and a pen-style surface probe
(free rigid body) standing in the clip, handle up, so a robot can pick it by the handle, touch the tip to a sample
and put it back. The reading (exowatt:reading_c) comes from behavior_handheld_tc_probe.py: the temperature of the
body the probe tip touches (PhysX contact report on the tip), through the probe's first-order lag.

Two links, no joints:
  body   reader housing (rubber boot), display window, keypad, the probe clip (a short tube with a 12 mm bore on the
         reader's +Y side: the 3.2 mm shaft drops through it, the 15 mm handle rests on its rim)
  probe  pen-style surface probe: handle (15 mm), stainless shaft (3.2 mm, 90 mm), flat surface tip (6 mm)
The probe cable (coiled, reader socket to handle end) is omitted: no visual, no collider (README).

Frame: origin = centre of the reader's footprint on the bench (z = 0), +X = front (display), +Z up.

  uv run python assets/equipment/handheld_tc_probe/build_handheld_tc_probe.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

ID = "handheld_tc_probe"
# reader: matched to the scanned meter (lab-world placeholder bbox 86 W x 43 D x 211 H mm incl. boot)
RD, RW, RH = 0.043, 0.086, 0.205
READER_KG = 0.36         # ESTIMATE: handheld 1-2 channel TC thermometers with boot + 3 AA cells are 0.3-0.4 kg
# clip on the +Y side: a tube 30 mm tall, bore 12 mm, outer 20 mm, axis 10 mm off the housing side
CLIP_R_IN, CLIP_R_OUT = 0.006, 0.010
CLIP_Z = (0.130, 0.160)
CLIP_Y = RW / 2 + 0.002 + CLIP_R_OUT
# probe (pen-style surface probe, Omega 88000-series class: inferred dimensions)
H_R, H_LEN = 0.0075, 0.100      # handle 15 mm x 100 mm (ABS)
S_R, S_LEN = 0.0016, 0.090      # shaft 3.2 mm x 90 mm (stainless)
T_R, T_H = 0.003, 0.003         # flat surface tip 6 mm (spring-band junction under a stainless cap)
COLLAR_R = 0.0085               # strain-relief collar at the shaft end of the handle: rests on the clip rim
PROBE_KG = 0.045                # ESTIMATE: handle 30 g + shaft 6 g + cable stub/collar 9 g
TAU_S = 3.0                     # ESTIMATE: surface-probe response time constant on a ceramic surface (63 %)


def main():
    a = Asset(ID, name="Handheld type-K thermocouple reader + pen-style surface probe",
              make="Omega Engineering (class)", model="HH800-series class reader + 88000-series class surface probe",
              identified="generic", custom_or_off_the_shelf="off_the_shelf",
              sources=["scan 2026-11-11: handheld multi-channel thermocouple meter standing in front of the MP-1 "
                       "(lab-world handheld_thermometer_meter, docs/equipment.md: 'Omega/Extech style', bbox 86 x 43 x 211 mm)",
                       "Omega HH800 / 88000 series: make/model NOT confirmed from a catalogue part; dimensions inferred "
                       "(reader matched to the scan bbox, probe = common pen-style surface probe geometry)",
                       "masses: estimates (README)",
                       "ABS 1050, stainless 304 7900 kg/m3 (materials.py)"],
              notes="functional stand-in for the scanned meter: the reading follows the touched body's temperature "
                    "with a first-order probe lag; the probe cable is omitted")
    a.material("abs_plastic", as_name="boot", color=(0.80, 0.33, 0.10), rough=0.8, metal=0.0)        # orange rubber boot
    a.material("abs_plastic", as_name="face", color=(0.12, 0.12, 0.13), rough=0.6, metal=0.0)
    a.material("glass", as_name="lcd", color=(0.55, 0.60, 0.52), rough=0.15, metal=0.0)
    a.material("abs_plastic", as_name="handle", color=(0.05, 0.05, 0.06), rough=0.7, metal=0.0)
    a.material("stainless_304", color=(0.72, 0.73, 0.74), rough=0.3, metal=1.0)

    body = a.link("body", pos=(0, 0, 0))
    body.box("housing", (RD, RW, RH), (0, 0, RH / 2), "boot", mass=False)
    body.mass_part("housing_mass", READER_KG, (0.0, 0.0, 0.07), size=(RD, RW, RH))   # 3 AA cells low in the housing
    body.box("face", (0.002, RW - 0.012, RH - 0.02), (RD / 2 + 0.001, 0, RH / 2), "face", collision=False, mass=False)
    body.box("lcd", (0.0015, 0.060, 0.040), (RD / 2 + 0.0025, 0, RH - 0.045), "lcd", collision=False, mass=False)
    for i, (dy, dz) in enumerate([(-0.02, 0.10), (0.0, 0.10), (0.02, 0.10), (-0.02, 0.075), (0.0, 0.075), (0.02, 0.075)]):
        body.box(f"key_{i}", (0.003, 0.014, 0.010), (RD / 2 + 0.003, dy, dz), "handle", collision=False, mass=False)
    # probe clip: 8 staves around the bore (convex boxes), bridged to the housing side
    n = 8
    rm = (CLIP_R_IN + CLIP_R_OUT) / 2
    w = 2 * CLIP_R_OUT * math.tan(math.pi / n) + 0.001
    zc, hc = (CLIP_Z[0] + CLIP_Z[1]) / 2, CLIP_Z[1] - CLIP_Z[0]
    for k in range(n):
        ang = 2 * math.pi * k / n
        body.box(f"clip_{k}", (CLIP_R_OUT - CLIP_R_IN, w, hc), (rm * math.cos(ang), CLIP_Y + rm * math.sin(ang), zc), "handle",
                 rot_deg=(0, 0, math.degrees(ang)), mass=False)
    body.box("clip_bridge", (0.010, 0.004, hc), (0, RW / 2 + 0.002, zc), "handle", mass=False)

    # probe standing in the clip: collar on the rim
    z_hb = CLIP_Z[1]                         # handle bottom (collar) on the clip top
    z_tip = z_hb - S_LEN - T_H
    probe = a.link("probe", pos=(0, CLIP_Y, z_hb))
    probe.cylinder("collar", COLLAR_R, 0.006, (0, CLIP_Y, z_hb + 0.003), "handle", mass=False)
    probe.cylinder("handle", H_R, H_LEN, (0, CLIP_Y, z_hb + 0.006 + H_LEN / 2), "handle", mass=False)
    probe.cylinder("shaft", S_R, S_LEN, (0, CLIP_Y, z_hb - S_LEN / 2), "stainless_304", mass=False)
    probe.cylinder("tip", T_R, T_H, (0, CLIP_Y, z_tip + T_H / 2), "stainless_304", mass=False)
    probe.mass_part("probe_mass", PROBE_KG, (0, CLIP_Y, z_hb + 0.04), size=(0.015, 0.015, 0.12))
    tip_prim = a.stage.GetPrimAtPath(f"/{ID}/probe/collision")
    # contact report on the probe (the behaviour reads which body the tip touches)
    pp = probe.prim
    pp.AddAppliedSchema("PhysxContactReportAPI")
    pp.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    pp.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(False)

    # affordances
    z_grip = z_hb + 0.006 + H_LEN - 0.035
    a.affordance(probe, "handle", pos=(0, CLIP_Y, z_grip), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                 grip_width_m=2 * H_R, grip_depth_m=0.035, force_n=PROBE_KG * 9.81,
                 notes="pinch the handle from above, pads 35 mm below its top; lift >= 100 mm straight up to draw the "
                       "shaft out of the clip; touch the tip (aff_tip) to the sample; return shaft-down into the clip")
    a.affordance(probe, "tip", pos=(0, CLIP_Y, z_tip), approach=(0, 0, -1), close=(1, 0, 0), type="grasp",
                 notes="the measuring junction: flat 6 mm tip at the shaft end (the contact surface)")
    a.affordance(body, "clip", pos=(0, CLIP_Y, CLIP_Z[1]), approach=(0, 0, -1), close=(1, 0, 0), type="place_site",
                 action_dir=(0, 0, -1), grip_width_m=2 * CLIP_R_IN,
                 notes="probe parking clip: lower the shaft into the 12 mm bore until the collar rests on the rim")
    a.affordance(body, "display", pos=(RD / 2 + 0.003, 0, RH - 0.045), approach=(-1, 0, 0), close=(0, 1, 0), type="place_site",
                 notes="LCD (60 x 40 mm): exowatt:reading_c is what it shows (0.1 C resolution)")

    # machine state
    a.state_attr("power", Sdf.ValueTypeNames.Bool, True, "reader on (auto power on for the twin)")
    a.state_attr("reading_c", Sdf.ValueTypeNames.Double, 23.0, "displayed temperature, C (0.1 C resolution)")
    a.state_attr("ambient_c", Sdf.ValueTypeNames.Double, 23.0, "lab air temperature, C (input)")
    a.state_attr("tau_s", Sdf.ValueTypeNames.Double, TAU_S, "probe first-order time constant, s (input, estimate)")
    a.state_attr("tip_contact", Sdf.ValueTypeNames.String, "", "path of the body the probe tip touches ('' = in air)")
    a.state_attr("object_temp_c", Sdf.ValueTypeNames.Double, 23.0, "true temperature of the touched body (or air), C")
    a.state_attr("time_s", Sdf.ValueTypeNames.Double, 0.0, "behaviour clock, s (sim time)")
    a.state_attr("probe_in_clip", Sdf.ValueTypeNames.Bool, True, "probe parked in its clip")
    geom = dict(clip_y=CLIP_Y, clip_top_z=CLIP_Z[1], clip_bore_r=CLIP_R_IN, tip_z_parked=z_tip, tip_r=T_R,
                handle_r=H_R, handle_top_z=z_hb + 0.006 + H_LEN, shaft_len=S_LEN, tip_below_grip=z_grip - z_tip)
    a.save(extra={"geometry": geom,
                  "process": "reading_c -> touched body's temperature (exowatt:temperature_c / temperature_t0 on that "
                             "prim, lumped-capacitance cooling of a densetone) through a first-order lag tau_s"})


if __name__ == "__main__":
    main()
