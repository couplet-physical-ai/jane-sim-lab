"""R1 arm stop, L13 definition (train9): measure the arm's LEVEL workspace at the stop height with the action interface's
IK (the controls layer's height weighting DYN_ARM_IK_WZ on), per target on a grid of the table plane.

Per target (station xy; the blocker centre commanded at TABLE_Z + 0.020 + clear [+ lift]) the LM IK of the action
interface (dyntrain.armenv.ik_blocker, kind "lm", orientation weight w, the env's DYN_ARM_IK_WZ / _WE) is iterated from
the ready pose to convergence (--calls x 3 iterations; static, the best the interface can reach) and the forward
kinematics of the result gives: tilt (deg, blocker z from vertical), yaw error (deg, blocker x from +x), height error
(mm, achieved - commanded), horizontal error (mm), the lowest blocker corner above the table (mm), and the joint-range
excess (deg; reference ranges, judged only). Nothing is bounded: a measurement for the task definition (D103).

  DYN_ARM_IK_WZ=5 DYN_ARM_IK_WE=10 python tools/arm_band.py <r1 run dir> --out band.json [--step 0.01]
"""
import argparse, json, os, sys
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.eval_policy import load_policy, make_env
from dyntrain import armenv as A

BLK_HALF = np.array([0.012, 0.05, 0.02])


def corners(R, c):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * BLK_HALF
    return c[None, :] + s @ R.T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="band.json")
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--x", default="0.10,0.66")
    ap.add_argument("--y", default="-0.40,0.40")
    ap.add_argument("--clear", type=float, default=0.005)
    ap.add_argument("--lift", type=float, default=0.0)
    ap.add_argument("--calls", type=int, default=60)
    ap.add_argument("--w", type=float, default=0.3)
    a = ap.parse_args()
    spec, net, norm, man = load_policy(a.run_dir)
    ev = make_env(spec, 1, 0, 1, "arm")
    m, kd, site = ev.m0, ev.kd, ev.site
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = d.xpos[int(m.jnt_bodyid[0])][:2].copy()
    blk_body = m.site_bodyid[site]
    x0, x1 = (float(v) for v in a.x.split(",")); y0, y1 = (float(v) for v in a.y.split(","))
    xs = np.round(np.arange(x0, x1 + 1e-9, a.step), 4); ys = np.round(np.arange(y0, y1 + 1e-9, a.step), 4)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, A.TABLE_Z + 0.020 + a.clear + a.lift)], 1)
    q = np.tile(ev.q_ready, (len(P), 1))
    for _ in range(a.calls):
        q = A.ik_blocker(m, kd, site, q, P, iters=3, w=a.w, kind="lm")
    rows = []
    for i in range(len(P)):
        d.qpos[:6] = q[i]
        mujoco.mj_kinematics(m, d)
        R = d.site_xmat[site].reshape(3, 3)
        c = d.site_xpos[site].copy()
        tilt = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))
        yaw = float(np.degrees(np.arccos(np.clip(R[0, 0] / max(np.hypot(R[0, 0], R[1, 0]), 1e-12), -1, 1))))
        low = float((corners(R, c)[:, 2].min() - A.TABLE_Z) * 1000)
        qd = np.degrees(q[i])
        exc = np.maximum(np.maximum(A.QRANGE_DEG[:, 0] - qd, qd - A.QRANGE_DEG[:, 1]), 0.0)
        rows.append([float(P[i, 0]), float(P[i, 1]), round(float(np.hypot(*(P[i, :2] - base))), 4), round(tilt, 3),
                     round(yaw, 3), round(float((c[2] - P[i, 2]) * 1000), 2),
                     round(float(np.linalg.norm(c[:2] - P[i, :2]) * 1000), 2), round(low, 2), round(float(exc.max()), 2)])
    out = dict(run=os.path.basename(os.path.abspath(a.run_dir)), base_xy=base.round(4).tolist(), home=ev.home.tolist(),
               clear_m=a.clear, lift_m=a.lift, calls=a.calls, w=a.w,
               env={k: v for k, v in os.environ.items() if k.startswith("DYN_")},
               cols=["x", "y", "reach_m", "tilt_deg", "yaw_err_deg", "height_err_mm", "xy_err_mm", "lowest_corner_mm",
                     "joint_excess_deg"], rows=rows)
    json.dump(out, open(a.out, "w"))
    R_ = np.array(rows)
    for r in (0.30, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60):
        s = np.abs(R_[:, 2] - r) < a.step / 1.5
        if s.any():
            print(f"reach {r:.2f}: n {s.sum()} tilt med/max {np.median(R_[s,3]):.2f}/{R_[s,3].max():.2f} "
                  f"dz med/min {np.median(R_[s,5]):.1f}/{R_[s,5].min():.1f} dxy med/max {np.median(R_[s,6]):.1f}/{R_[s,6].max():.1f} "
                  f"low corner min {R_[s,7].min():.1f} jexc max {R_[s,8].max():.1f}", flush=True)
