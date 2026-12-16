"""3-D second-engine sample cross-check for the paddle rungs (prereg Amendment 15), carrying SIDESPIN: a sample of the
ball-paddle impacts an eval produced (judged by the event law) is re-simulated with MuJoCo's NATIVE contact at full rate
(15,360 Hz, the rubber pair at 7.8.6's best constant fit: mu 0.6, friction time constant b 2,000, condim 3, 1 ms normal
contact for e(v_n), elliptic cone) with the FULL incoming velocity and the FULL spin vector in the face frame (the 2-D
tool, paddle_xcheck.py, keeps only the spin about the axis normal to the plane of incidence). Four contact phases each.
Compares per impact: the outgoing direction (3-D angle between the event-law and the native outgoing velocity), the
outgoing angle to the face, the speed ratio, and the outgoing spin vector (|dw| within max(15 % |w|, 30 rad/s)).

  python tools/paddle_xcheck3d.py runs/keepup-s0/impacts_trained.npy --n 64
"""
import argparse, json, math, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib.friction_fit import xml, R                            # noqa: E402
from dyntrain.paddleenv import E0, E_SLOPE                       # noqa: E402


def frame(n, vin):
    vt = vin - (vin @ n) * n
    if np.linalg.norm(vt) < 1e-6:
        vt = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    t1 = vt / np.linalg.norm(vt)
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n])            # rows: world -> face frame (x along the slip direction, z = normal)


def native(vf, wf, rate, mu, b, e, phases=4):
    m = mujoco.MjModel.from_xml_string(xml(rate, mu, b, 3, e))
    d = mujoco.MjData(m)
    outs = []
    for ph in range(phases):
        mujoco.mj_resetData(m, d)
        gap = 0.002 + (ph / phases) * (-vf[2]) / rate
        d.qpos[:3] = [0, 0, R + gap]
        d.qvel[:3] = vf
        d.qvel[3:6] = wf                     # free-joint angular velocity is in the body frame = world at identity
        for _ in range(int(0.02 * rate)):
            mujoco.mj_step(m, d)
            if d.qpos[2] > R + 0.004 and d.qvel[2] > 0:
                break
        outs.append(np.concatenate([d.qvel[:3].copy(), d.xmat[1].reshape(3, 3) @ d.qvel[3:6]]))   # body-frame spin -> world
    o = np.array(outs)
    return o.mean(0), o.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impacts")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rate", type=float, default=15360.0)
    ap.add_argument("--mu", type=float, default=0.6)
    ap.add_argument("--b", type=float, default=2000.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    I = np.load(a.impacts)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(I), size=min(a.n, len(I)), replace=False)
    rows = []
    for i in idx:
        vin, win, n, vout, wout = I[i, 0:3], I[i, 3:6], I[i, 6:9], I[i, 9:12], I[i, 12:15]
        Rm = frame(n, vin)
        vf, wf, vo_ev, wo_ev = Rm @ vin, Rm @ win, Rm @ vout, Rm @ wout
        e = E0 - E_SLOPE * (-vf[2])
        nat, sd = native(vf, wf, a.rate, a.mu, a.b, e)
        vo_n, wo_n = nat[:3], nat[3:]
        cosang = float(vo_ev @ vo_n / max(np.linalg.norm(vo_ev) * np.linalg.norm(vo_n), 1e-12))
        dir_diff = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        ang_ev = math.degrees(math.atan2(vo_ev[2], math.hypot(vo_ev[0], vo_ev[1])))
        ang_nat = math.degrees(math.atan2(vo_n[2], math.hypot(vo_n[0], vo_n[1])))
        spd_ratio = float(np.linalg.norm(vo_n) / max(np.linalg.norm(vo_ev), 1e-12))
        dw = float(np.linalg.norm(wo_ev - wo_n))
        wperp = wf - (wf @ np.array([0, 1.0, 0])) * np.array([0, 1.0, 0])     # all but the top / back component
        side = float(np.linalg.norm(wperp)) / max(float(np.linalg.norm(wf)), 1e-9)
        rows.append(dict(speed=round(float(np.linalg.norm(vin)), 2),
                         angle_in=round(math.degrees(math.atan2(-vf[2], vf[0])), 1),
                         spin_in=round(float(np.linalg.norm(wf)), 1), side_share=round(side, 2),
                         dir_diff_deg=round(dir_diff, 3), angle_out_event=round(ang_ev, 2), angle_out_native=round(ang_nat, 2),
                         speed_ratio=round(spd_ratio, 4), spin_out_event=[round(float(x), 1) for x in wo_ev],
                         spin_out_native=[round(float(x), 1) for x in wo_n], spin_diff=round(dw, 1),
                         spin_band=round(max(0.15 * float(np.linalg.norm(wo_ev)), 30.0), 1),
                         native_phase_sd_v=round(float(sd[:3].max()), 4)))
    R_ = rows
    dd = np.array([r["dir_diff_deg"] for r in R_])
    da = np.array([abs(r["angle_out_event"] - r["angle_out_native"]) for r in R_])
    sr = np.array([r["speed_ratio"] for r in R_])
    inb = np.array([r["spin_diff"] <= r["spin_band"] for r in R_])
    sid = np.array([r["side_share"] for r in R_])
    out = dict(tool="paddle_xcheck3d (3-D, full spin vector)", impacts_logged=int(len(I)), sampled=len(R_), rate_hz=a.rate,
               native_pair=dict(mu=a.mu, b=a.b, condim=3, t_c_ms=1.0, cone="elliptic"),
               incidence_speed_range=[min(r["speed"] for r in R_), max(r["speed"] for r in R_)],
               incidence_angle_range=[min(r["angle_in"] for r in R_), max(r["angle_in"] for r in R_)],
               spin_in_range=[min(r["spin_in"] for r in R_), max(r["spin_in"] for r in R_)],
               sidespin_share_mean=round(float(sid.mean()), 2), impacts_with_sidespin_over_half=int((sid > 0.5).sum()),
               dir_diff_mean_deg=round(float(dd.mean()), 3), dir_diff_p90_deg=round(float(np.percentile(dd, 90)), 3),
               dir_diff_max_deg=round(float(dd.max()), 3), share_dir_within_1deg=round(float((dd <= 1).mean()), 3),
               angle_to_face_diff_mean_deg=round(float(da.mean()), 3), angle_to_face_diff_max_deg=round(float(da.max()), 3),
               speed_ratio_mean=round(float(sr.mean()), 4), speed_ratio_range=[round(float(sr.min()), 4), round(float(sr.max()), 4)],
               share_spin_in_band=round(float(inb.mean()), 3),
               sidespin_rows_dir_diff_mean=round(float(dd[sid > 0.5].mean()), 3) if (sid > 0.5).any() else None,
               rows=R_)
    p = a.out or os.path.join(os.path.dirname(a.impacts), "xcheck3d_" + os.path.basename(a.impacts).replace(".npy", ".json"))
    json.dump(out, open(p, "w"), indent=1)
    print("XCHECK3D", json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    main()
