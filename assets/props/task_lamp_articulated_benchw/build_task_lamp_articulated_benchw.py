#!/usr/bin/env python3
"""Black articulated LED task lamp on a vertical post clamped to the back of bench_mobile_1: post to ~1.9 m,
an elbow arm up-left and a horizontal arm with a flat LED bar head angled up to the right (from the scan views)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("task_lamp_articulated_benchw")
px = -0.10                       # post at lab x ~ -0.05
yb = -0.005
clamp = combine(box((0.07, 0.05, 0.03), (px, yb, 0), z0=0.0), box((0.03, 0.05, 0.06), (px, yb, 0), z0=0.0))
p.add("clamp", clamp, "steel_painted", color="#1f1f1f")
post = cylinder(0.016, 1.04, z0=0.03, centre_xy=(px, yb))
p.add("post", post, "aluminium", color="#2b2b2b", metal=0.4, rough=0.5)
top = np.array([px, yb, 1.07])
hub = cylinder(0.024, 0.05, z0=1.04, centre_xy=(px, yb))
p.add("hub", hub, "plastic", color="#1a1a1a")
# horizontal arm to the right: it leaves the hub knuckle on its front (-y = room) side, 19 mm in front of the post
# axis, so it passes in front of the wall junction box Detail/Boxes/north_loop_west_end (front face lab y 4.405,
# lab x 0.03..0.09 at the arm's height): was on the post axis and ran 16 mm into the box (review A028, 2026-11-12).
# Item pose unchanged; arm stays inside the inventory envelope (y >= -0.035).
ARM_DY = -0.019
arm_a = top + [0.0, ARM_DY, 0.0]
arm1 = tube_path([arm_a, arm_a + [0.30, 0, 0.0]], 0.011)
head_a = arm_a + [0.30, 0, 0.0]
head = tube_path([head_a, head_a + [0.21, 0, 0.11]], 0.011)                # angled LED bar head
p.add("arms", combine(arm1, tube_path([top, top + [-0.27, 0, 0.25]], 0.011)), "aluminium", color="#2b2b2b",
      metal=0.4, rough=0.5)
p.add("head", rounded_box((0.24, 0.035, 0.018), 0.006, centre=(0, 0, 0)), "plastic", color="#202020")
hd = p.parts[-1]["mesh"]
hd.apply_transform(trimesh.transformations.rotation_matrix(-np.arctan2(0.11, 0.21), [0, 1, 0]))
hd.apply_translation(head_a + [0.105, 0.0125, 0.055])
p.parts[-1]["mesh"] = hd
diff = box((0.22, 0.026, 0.002), (0, 0, 0))
diff.apply_transform(trimesh.transformations.rotation_matrix(-np.arctan2(0.11, 0.21), [0, 1, 0]))
diff.apply_translation(head_a + [0.105, 0.0125, 0.044])
p.add("led_diffuser", diff, "led", color="#f2f2ee")
p.add("cable", tube_path([[px + 0.02, yb + 0.02, 1.0], [px + 0.02, yb + 0.022, 0.5], [px + 0.06, yb + 0.022, 0.01]],
                         0.0025), "rubber", color="#151515")
p.collide_cylinder(0.02, 1.07, z0=0.0, centre_xy=(px, yb))
p.write(notes="Generic black articulated LED task lamp/boom; thin parts barely in the scan so fixed colours.")
