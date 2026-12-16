"""Turn the real arm's load-deflection readings into per-joint figures (era2-sag, jane-hegemon D99 note 16).

The test that produces the readings is robots/docs/arm-give-measurement.md. This script reads its readings file
(schema ``arm_give_readings/1``) and writes the figures file the twin reads (schema ``arm_give/1``, default path
robots/config/arm_give.json). Nothing here runs in a lane or touches the model.

    python robots/tools/give_lab/fit_real.py readings.json [--out robots/config/arm_give.json]

What is computed (per joint j; q = measured joint readings, q_cmd = the commands, m = the hanging weight):
- tau_j: the weight's torque on joint j, J(q)^T [0, 0, -m g] at the load point (the URDF's kinematics);
- servo_stiffness_Nm_per_rad: the slope tau_j / (q_j - q_j at no load) over the loads (the mean of the loading and
  the unloading reading at each weight, so the friction/backlash loop drops out). What the encoders see: on the real
  controller this should come out near the recorded kp if the joint reading is the servo's own sensor;
- extra_compliance_rad_per_Nm: the give the encoders do not see (gear twist after the encoder, link bending), from the
  tool gauge minus the tool motion the joint readings explain, least squares over poses and loads on the joints the
  weight loads (J2, J3, J5 for a vertical weight in front of the arm);
- loop_width (backlash plus friction): at each weight, unloading minus loading; at 0 kg after the cycle it is the
  residual the arm keeps. Reported at the tool (mm, from the gauge) and per joint from the readings (rad);
- static_friction_Nm: half the joint-reading loop width times the servo stiffness (a Coulomb estimate);
- deadband_mm: the empty pose approached from above minus from below (gauge).
Every figure carries n and the fit residual. A joint with too little load variation gets null, never a guess.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robots"))

ARM_URDF = ROOT / "robots" / "vendor" / "openyam-bench" / "assets" / "openyam" / "urdf" / "openyam.urdf"  # = transfer.ARM_URDF
G = 9.81
JOINTS = [f"joint{i}" for i in range(1, 7)]
MIN_DTAU = 0.05     # N*m of load variation a joint needs before its stiffness is fitted


def arm_model(urdf: str | None, base_pose):
    from openyam_bench.geometry import Pose

    from lab_autonomy.robot_model import ArmModel

    return ArmModel(str(urdf or ARM_URDF), Pose.from_list(base_pose) if base_pose else None, "arm")


def tcp(model, q) -> np.ndarray:
    return np.asarray(model.tcp_pose(np.asarray(q, float)).matrix, float)


def jac_point(model, q, p_tcp, eps: float = 1e-6) -> np.ndarray:
    """3x6 position Jacobian of a point fixed in the TCP frame (p_tcp, m)."""
    q = np.asarray(q, float)
    ph = np.array([*p_tcp, 1.0])
    J = np.zeros((3, 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        J[:, i] = ((tcp(model, q + d) @ ph)[:3] - (tcp(model, q - d) @ ph)[:3]) / (2 * eps)
    return J


def _fig(value, n, resid=None, unit="") -> dict:
    return {"value": None if value is None else round(float(value), 6), "n": int(n),
            "resid": None if resid is None else round(float(resid), 6), "unit": unit}


def fit(readings: dict, urdf: str | None = None) -> dict:
    model = arm_model(urdf, readings.get("base_pose"))
    p_load = np.asarray(readings.get("load_point_in_tcp_m") or [0.0, 0.0, 0.0], float)
    axis = np.asarray((readings.get("gauge") or {}).get("axis_bench") or [0.0, 0.0, 1.0], float)
    axis = axis / np.linalg.norm(axis)
    rows = readings["readings"]
    poses = sorted({r["pose"] for r in rows})
    # per pose: the reference (first empty reading), per kg the mean of load / unload readings and the loop
    T_rows, Q_rows, X_rows, loops_q, loops_x, dead = [], [], [], [], [], []
    for pz in poses:
        pr = [r for r in rows if r["pose"] == pz]
        ref = next((r for r in pr if r["step"] == "start"), None)
        if ref is None:
            continue
        q0 = np.asarray(ref["q"], float)
        x0 = float(ref.get("gauge_mm", 0.0)) * 1e-3
        J = jac_point(model, q0, p_load)
        kgs = sorted({float(r["kg"]) for r in pr if r["step"] in ("load", "unload") and float(r["kg"]) > 0})
        br = {kg: ([r for r in pr if r["step"] == "load" and float(r["kg"]) == kg],
                   [r for r in pr if r["step"] == "unload" and float(r["kg"]) == kg]) for kg in kgs}
        # this pose's loop (unloading minus loading), from the weights read on both branches; a weight read on one
        # branch only (the heaviest: the turning point) is moved half a loop toward the midline
        lq = [np.mean([r["q"] for r in u], axis=0) - np.mean([r["q"] for r in ld], axis=0) for ld, u in br.values() if ld and u]
        lx = [np.mean([r.get("gauge_mm", 0.0) for r in u]) - np.mean([r.get("gauge_mm", 0.0) for r in ld])
              for ld, u in br.values() if ld and u]
        wq = np.mean(lq, axis=0) if lq else np.zeros(6)
        wx = float(np.mean(lx)) if lx else 0.0
        loops_q += lq
        loops_x += lx
        for kg in kgs:
            ld, ul = br[kg]
            if ld and ul:
                q = 0.5 * (np.mean([r["q"] for r in ld], axis=0) + np.mean([r["q"] for r in ul], axis=0))
                xm = 0.5 * (np.mean([r.get("gauge_mm", 0.0) for r in ld]) + np.mean([r.get("gauge_mm", 0.0) for r in ul]))
            else:
                sgn = 0.5 if ld else -0.5
                one = ld or ul
                q = np.mean([r["q"] for r in one], axis=0) + sgn * wq
                xm = np.mean([r.get("gauge_mm", 0.0) for r in one]) + sgn * wx
            x = xm * 1e-3
            tau = J.T @ np.array([0.0, 0.0, -G * kg])
            T_rows.append(tau)
            Q_rows.append(q - q0)
            dx_fk = float(axis @ (tcp(model, q)[:3, 3] - tcp(model, q0)[:3, 3]))
            X_rows.append((x - x0, dx_fk, J, tau))
        end = [r for r in pr if r["step"] == "unload" and float(r["kg"]) == 0.0]
        if end:
            loops_q.append(np.mean([r["q"] for r in end], axis=0) - q0)
            loops_x.append(np.mean([r.get("gauge_mm", 0.0) for r in end]) - float(ref.get("gauge_mm", 0.0)))
        ab = next((r for r in pr if r["step"] == "empty_above"), None)
        be = next((r for r in pr if r["step"] == "empty_below"), None)
        if ab and be:
            dead.append(float(ab.get("gauge_mm", 0.0)) - float(be.get("gauge_mm", 0.0)))
    T = np.asarray(T_rows)
    Q = np.asarray(Q_rows)
    out_j: dict = {}
    k_fit = np.full(6, np.nan)
    for j, name in enumerate(JOINTS):
        t, dq = (T[:, j], Q[:, j]) if len(T) else (np.zeros(0), np.zeros(0))
        if len(t) >= 2 and np.ptp(np.r_[0.0, t]) >= MIN_DTAU and float(dq @ dq) > 0:
            # tau = k dq through the origin: k = (t.dq)/(dq.dq); residual in N*m
            k = float(t @ dq) / float(dq @ dq)
            k_fit[j] = k
            stiff = _fig(k, len(t), float(np.std(t - k * dq)), "N*m/rad")
        else:
            stiff = _fig(None, len(t), None, "N*m/rad")
        lw = [abs(float(v[j])) for v in loops_q]
        loop = _fig(np.mean(lw) if lw else None, len(lw), np.std(lw) if lw else None, "rad")
        fr = _fig(0.5 * np.mean(lw) * k_fit[j] if lw and np.isfinite(k_fit[j]) else None, len(lw), None, "N*m")
        out_j[name] = {"servo_stiffness_Nm_per_rad": stiff, "loop_width_rad": loop, "static_friction_Nm": fr,
                       "extra_compliance_rad_per_Nm": _fig(None, 0, None, "rad/(N*m)")}
    # the extra give the encoders do not see: r = gauge - fk(readings) = axis . J (c * tau), least squares in c
    if X_rows:
        r = np.array([g - f for g, f, _, _ in X_rows])
        A = np.array([[float(axis @ Jx[:, j]) * tau[j] for j in range(6)] for _, _, Jx, tau in X_rows])
        cols = [j for j in range(6) if np.ptp(np.r_[0.0, A[:, j]]) > 1e-6 and np.ptp(np.r_[0.0, T[:, j]]) >= MIN_DTAU]
        if cols and len(r) > len(cols):
            c, *_ = np.linalg.lstsq(A[:, cols], r, rcond=None)
            res = float(np.std(r - A[:, cols] @ c))
            for j, cj in zip(cols, c):
                out_j[JOINTS[j]]["extra_compliance_rad_per_Nm"] = _fig(cj, len(r), res, "rad/(N*m)")
    return {
        "schema": "arm_give/1",
        "status": "measured",
        "source": {k: readings.get(k) for k in ("arm", "date", "who", "controller", "gauge", "notes")},
        "joints": out_j,
        "tool": {"loop_width_mm": _fig(np.mean(np.abs(loops_x)) if loops_x else None, len(loops_x),
                                       np.std(np.abs(loops_x)) if loops_x else None, "mm"),
                 "deadband_mm": _fig(np.mean(np.abs(dead)) if dead else None, len(dead),
                                     np.std(np.abs(dead)) if dead else None, "mm")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("readings")
    ap.add_argument("--out", default=str(ROOT / "robots" / "config" / "arm_give.json"))
    ap.add_argument("--urdf", default=None)
    a = ap.parse_args()
    out = fit(json.loads(Path(a.readings).read_text()), a.urdf)
    out["source"]["readings_file"] = str(a.readings)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for j, v in out["joints"].items():
        print(j, {k: v[k]["value"] for k in v})
    print("tool", {k: v["value"] for k, v in out["tool"].items()})


if __name__ == "__main__":
    main()
