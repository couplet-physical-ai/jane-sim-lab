"""BAKEOFF A20: the arm's revolute joints are UNWRAPPED in PhysX (no hidden +-2pi boundary).

openyam-bench's IsaacBackend._prepare_arms sets every arm joint's limits to +-inf (CONTRACT: no joint limits). omni.physx
maps a revolute joint WITHOUT explicit limits to PxArticulationJointType::eREVOLUTE, whose position is wrapped to
[-360, 360] deg ("Physics USD: Drive position target ... will be wrapped in [-360, 360] range. Consider setting explicit
limits to enable use of unwrapped joints", libomni.physx.plugin.so): a joint driven past 2pi pins at 6.28 rad, then its
reading wraps by 4pi and the drive whips it round at capacity (cosmos dev #2 P4b 900032 left j6; every dev row that
commanded |q| > 2pi). That is a hidden limit. Here every arm revolute joint gets explicit limits so far out that no
motion reaches them (+-LIMIT_DEG = 1e6 deg = 2,778 turns), which makes omni.physx use eREVOLUTE_UNWRAPPED: a continuous
joint. The +-1e6 deg bound only selects the unwrapped joint type: it can never bind (17,453 rad), so it is not a
joint limit under the no-limits rule (BRIEF; CLAUDE/AGENTS hard rule) - it removes one. The fingers (prismatic) keep +-inf. Applied by every sim server (learning/eval/serve_eval.py and
learning/data/serve_rec.py) before play. The scripted teacher never exceeds |q| 5.10 rad (163 reference episodes), so
it never reached the boundary.

VLA_SIM_JOINTS=wrapped leaves the old behaviour (A/B validation only; never for scored rows).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger("sim_joints")
LIMIT_DEG = 1.0e6
_installed = False


def mode() -> str:
    return "wrapped" if os.environ.get("VLA_SIM_JOINTS") == "wrapped" else "unwrapped"


def _port() -> int | None:
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--port" and i + 1 < len(a):
            return int(a[i + 1])
        if x.startswith("--port="):
            return int(x.split("=", 1)[1])
    return None


def _record(d: dict) -> None:
    """/tmp/labrobots_simjoints_<port>.json: read by learning/eval/episode.py into every result ("sim_joints")."""
    port = _port()
    if port is not None:
        Path(f"/tmp/labrobots_simjoints_{port}.json").write_text(json.dumps(d))


def install() -> None:
    global _installed
    if _installed:
        return
    _record({"mode": mode(), "applied": False})
    if mode() == "wrapped":
        _installed = True
        return
    from openyam_bench.server import isaac as I

    orig = I.IsaacBackend._prepare_arms

    def _prepare_arms(self) -> None:
        orig(self)
        n = 0
        for side in I.ARM_SIDES:
            arm = self.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
            for p in self._Usd.PrimRange(arm):
                j = self._UsdPhysics.RevoluteJoint(p)
                if j:
                    j.CreateLowerLimitAttr().Set(-LIMIT_DEG)
                    j.CreateUpperLimitAttr().Set(LIMIT_DEG)
                    n += 1
        self.a20_unwrapped_joints = n
        _record({"mode": "unwrapped", "applied": True, "revolute_joints": n, "limit_deg": LIMIT_DEG})
        log.info("BAKEOFF A20: %d arm revolute joints unwrapped (explicit +-%g deg limits -> eREVOLUTE_UNWRAPPED)", n, LIMIT_DEG)

    I.IsaacBackend._prepare_arms = _prepare_arms
    _installed = True
