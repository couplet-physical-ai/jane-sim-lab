"""robots/tools/give_lab/fit_real.py recovers known figures from synthetic load-deflection readings (era2-sag)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "robots" / "tools" / "give_lab"))
sys.path.insert(0, str(ROOT / "robots"))

from fit_real import ARM_URDF  # noqa: E402

pytestmark = pytest.mark.skipif(not ARM_URDF.exists(), reason="openyam-bench submodule not checked out")

KP = np.array([40.0, 65.0, 65.0, 25.0, 12.0, 12.0])
POSES = {"near@0.17": [0.0, 0.7606, 0.5597, -0.5845, 0.0, 0.0], "middle@0.17": [0.0, 1.4512, 0.929, -0.2631, 0.0, 0.0],
         "far@0.17": [0.0, 2.0128, 1.5862, -0.3589, 0.0, 0.0], "middle@0.30": [0.0, 1.441, 1.4415, -0.7859, 0.0, 0.0]}


def synth(extra=(0.0, 0.002, 0.003, 0.0, 0.0, 0.0), loop=(0.0, 0.004, 0.004, 0.0, 0.003, 0.0)):
    import fit_real as F

    model = F.arm_model(None, None)
    c = np.asarray(extra)
    rows = []
    for name, q_cmd in POSES.items():
        q_cmd = np.asarray(q_cmd)
        J = F.jac_point(model, q_cmd, [0.0, 0.0, 0.0])
        x0 = F.tcp(model, q_cmd)[2, 3]
        rows.append({"pose": name, "step": "start", "kg": 0.0, "q_cmd": q_cmd.tolist(), "q": q_cmd.tolist(), "gauge_mm": 0.0})
        for step, kgs in (("load", (0.25, 0.5, 1.0)), ("unload", (0.5, 0.25, 0.0))):
            for kg in kgs:
                tau = J.T @ np.array([0.0, 0.0, -9.81 * kg])
                # the loop: loading sits half a loop width short, unloading half a width past (0 kg: the residual)
                sgn = -0.5 if step == "load" else 0.5
                q = q_cmd + tau / KP + sgn * np.asarray(loop)
                x = F.tcp(model, q)[2, 3] + float(J[2] @ (c * tau))
                rows.append({"pose": name, "step": step, "kg": kg, "q_cmd": q_cmd.tolist(), "q": q.tolist(),
                             "gauge_mm": round(1e3 * (x - x0), 4)})
    return {"schema": "arm_give_readings/1", "arm": "left", "date": "synthetic", "who": "test",
            "gauge": {"kind": "dial", "axis_bench": [0, 0, 1]}, "load_point_in_tcp_m": [0, 0, 0], "readings": rows}


def test_fit_recovers_servo_stiffness_and_extra_compliance():
    import fit_real as F

    out = F.fit(synth())
    js = out["joints"]
    for j, name in ((1, "joint2"), (2, "joint3")):
        k = js[name]["servo_stiffness_Nm_per_rad"]["value"]
        assert k == pytest.approx(KP[j], rel=0.02)
    assert js["joint2"]["extra_compliance_rad_per_Nm"]["value"] == pytest.approx(0.002, abs=4e-4)
    assert js["joint3"]["extra_compliance_rad_per_Nm"]["value"] == pytest.approx(0.003, abs=4e-4)
    assert js["joint2"]["loop_width_rad"]["value"] > 0
    assert out["status"] == "measured" and out["schema"] == "arm_give/1"


def test_unloaded_joint_gets_null_not_a_guess():
    import fit_real as F

    out = F.fit(synth())
    # J1 carries no torque from a weight hanging in the arm's own vertical plane: no figure
    assert out["joints"]["joint1"]["servo_stiffness_Nm_per_rad"]["value"] is None
