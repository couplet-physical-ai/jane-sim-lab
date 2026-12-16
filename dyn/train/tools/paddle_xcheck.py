"""Second-engine sample cross-check for the paddle rung (prereg Amendment 15): a sample of the ball-paddle impacts an eval
actually produced (judged by the event law) is re-simulated with MuJoCo's NATIVE contact at full rate (15,360 Hz, the
rubber pair at its best constant fit from 7.8.6: mu 0.6, friction time constant b 2,000, condim 3, 1 ms normal contact for
e(v_n)), using calib/friction_fit.sim (an isolated ball on a face plane, 4 contact phases). Each impact is put in the
face frame: incidence speed, angle to the face, and the spin about the axis normal to the plane of incidence (topspin /
backspin; the sidespin share is reported, the 2-D native probe does not carry it). Reports agreement of the outgoing
angle, speed ratio and spin.

  python tools/paddle_xcheck.py runs/paddle-s0/impacts_trained.npy --n 64
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib.friction_fit import sim                               # noqa: E402
from dyntrain.paddleenv import E0, E_SLOPE                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impacts")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rate", type=float, default=15360.0)
    ap.add_argument("--mu", type=float, default=0.6)
    ap.add_argument("--b", type=float, default=2000.0)
    a = ap.parse_args()
    I = np.load(a.impacts)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(I), size=min(a.n, len(I)), replace=False)
    rows = []
    for i in idx:
        vin, win, n, vout, wout = I[i, 0:3], I[i, 3:6], I[i, 6:9], I[i, 9:12], I[i, 12:15]
        vn = float(vin @ n)
        vt = vin - vn * n
        t1 = vt / max(np.linalg.norm(vt), 1e-9)
        y = np.cross(n, t1)
        sp = float(np.linalg.norm(vin))
        ang = math.degrees(math.atan2(-vn, float(vt @ t1)))
        wy = float(win @ y)
        side = float(np.linalg.norm(win - wy * y)) / max(float(np.linalg.norm(win)), 1e-9)
        e = E0 - E_SLOPE * (-vn)
        nat_ang, nat_w, nat_sd, nat_eratio = sim((sp, ang, wy), a.rate, a.mu, a.b, 3, e)
        ev_ang = math.degrees(math.atan2(float(vout @ n), float(vout @ t1)))
        ev_w = float(wout @ y)
        ev_sp = float(np.linalg.norm(vout))
        rows.append(dict(speed=round(sp, 2), angle_in=round(ang, 1), spin_in=round(wy, 1), side_share=round(side, 2),
                         angle_out_event=round(ev_ang, 2), angle_out_native=round(nat_ang, 2),
                         spin_out_event=round(ev_w, 1), spin_out_native=round(nat_w, 1), native_phase_sd=round(nat_sd, 2),
                         e_ratio_native=round(nat_eratio, 3)))
    R = rows
    da = np.array([abs(r["angle_out_event"] - r["angle_out_native"]) for r in R])
    dw = np.array([abs(r["spin_out_event"] - r["spin_out_native"]) for r in R])
    wb = np.array([max(0.15 * abs(r["spin_out_event"]), 30.0) for r in R])
    out = dict(impacts_logged=int(len(I)), sampled=len(R), rate_hz=a.rate, native_pair=dict(mu=a.mu, b=a.b, condim=3, t_c_ms=1.0),
               incidence_speed_range=[min(r["speed"] for r in R), max(r["speed"] for r in R)],
               incidence_angle_range=[min(r["angle_in"] for r in R), max(r["angle_in"] for r in R)],
               angle_diff_mean_deg=round(float(da.mean()), 2), angle_diff_p90_deg=round(float(np.percentile(da, 90)), 2),
               angle_diff_max_deg=round(float(da.max()), 2), share_within_1deg=round(float((da <= 1).mean()), 3),
               spin_diff_mean=round(float(dw.mean()), 1), share_spin_in_band=round(float((dw <= wb).mean()), 3),
               sidespin_share_mean=round(float(np.mean([r["side_share"] for r in R])), 2), rows=R)
    p = os.path.join(os.path.dirname(a.impacts), "xcheck_" + os.path.basename(a.impacts).replace(".npy", ".json"))
    json.dump(out, open(p, "w"), indent=1)
    print("XCHECK", json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    main()
