#!/usr/bin/env python3
"""Black open-frame gas/vacuum control unit in front of the tube furnace on bench_mobile_1 (frame, PCB with green LEDs, gauge, valves, coiled lines)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: F401,F403

p = Prop("gas_control_unit_benchw")
d, w, h = p.size
posts = [box((0.012, 0.012, h - 0.02), (sx * (d / 2 - 0.008), sy * (w / 2 - 0.008), 0), z0=0.0)
         for sx in (-1, 1) for sy in (-1, 1)]
rails = [box((d, 0.012, 0.012), (0, sy * (w / 2 - 0.008), 0), z0=z) for sy in (-1, 1) for z in (0.0, h - 0.032)]
rails += [box((0.012, w, 0.012), (sx * (d / 2 - 0.008), 0, 0), z0=z) for sx in (-1, 1) for z in (0.0, h - 0.032)]
p.add("frame", combine(*posts, *rails), "steel_painted", color="#1e1e1e")
# back panel: black painted sheet (inventory #2b2a2a). Was baked, but the scan has no surface of its own here (76 % of
# the baked area > 6 cm from the scan: furnace / cable colours smeared onto it, review A017, 2026-11-12)
p.add("back_panel", box((0.004, w - 0.02, h - 0.05), (-d / 2 + 0.01, 0, 0), z0=0.012), "steel_painted", color="#2a2a2a")
p.add("pcb", box((0.002, 0.16, 0.10), (-d / 2 + 0.016, -0.04, 0), z0=0.12), "phenolic", color="#2f6b3a")
p.add("leds", combine(*[box((0.004, 0.006, 0.004), (-d / 2 + 0.019, -0.09 + 0.02 * k, 0), z0=0.19) for k in range(5)]),
      "led", color="#3cff5a", emissive=("#3cff5a", 20.0))
p.add("gauge", combine(cylinder(0.03, 0.02, z0=0.0, centre_xy=(0, 0))), "steel_bare", color="#c9c9c6")
g = p.parts[-1]["mesh"]
g.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
g.apply_translation([d / 2 - 0.03, 0.08, 0.17])
p.add("valves", combine(*[cylinder(0.012, 0.05, z0=0.03, centre_xy=(0.0, -0.10 + 0.05 * k)) for k in range(3)]),
      "brass", color="#b08d4a")
p.add("lines", combine(tube_path([[0.0, -0.10, 0.08], [0.02, -0.06, 0.20], [-0.02, 0.05, 0.24], [0.0, 0.12, 0.10]], 0.004),
                       tube_path([[0.0, -0.05, 0.08], [0.03, 0.0, 0.15], [0.0, 0.10, 0.22]], 0.004)), "rubber", color="#262626")
p.collide_box((d, w, h - 0.01))
p.write(px_per_m=500, notes="Generic open-frame gas/vacuum controller (scan blob only partly resolved); fixed colours.")
