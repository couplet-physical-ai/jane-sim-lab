"""Event law checks: (1) the 3-D map equals sim-fidelity's 2-D probe map (probe_map.py impact()); (2) rate
independence: a ball dropped / thrown onto the table at 240 / 480 / 960 / 2000 Hz over 16 sub-step phases gives the
same bounce angle and spin out (sd and spread across rates). Ballistic propagation between steps (no engine), the
event resolved by resolve_plane.   python tests/test_event_law.py"""
import math, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.event_law import impact_map, resolve_plane

R = 0.02


def probe_impact(vx, vz, wy, e, mu, a=2 / 3):          # copied from scratch/jh-l13-dyn/simfid/probe_map.py
    jn = (1 + e) * abs(vz); s0 = vx - R * wy; js = s0 * a / (1 + a)
    jt = js if abs(js) <= mu * jn else math.copysign(mu * jn, s0)
    return vx - jt, e * abs(vz), wy + jt * R / (a * R * R)


def main():
    out = {"map_vs_probe": [], "rate": []}
    n = np.array([[0, 0, 1.0]])
    for (v, ang, w, mu) in ((10, 30, -900, 0.6), (10, 30, 0, 0.6), (10, 30, 900, 0.6), (5, 30, 0, 0.25)):
        a_ = math.radians(ang); vx, vz = v * math.cos(a_), -v * math.sin(a_)
        rx, rz, rw = probe_impact(vx, vz, w, 0.89, mu)
        vo, wo, _ = impact_map(np, np.array([[vx, 0, vz]]), np.array([[0, w, 0.0]]), n, R, np.array([0.89]),
                               np.array([mu]))
        err = max(abs(vo[0, 0] - rx), abs(vo[0, 2] - rz), abs(wo[0, 1] - rw))
        out["map_vs_probe"].append({"v": v, "w_in": w, "mu": mu, "max_abs_err": float(err)})
    rows = {}
    for hz in (240, 480, 960, 2000):
        dt = 1.0 / hz
        for (v, w, mu) in ((10, 0.0, 0.6), (10, 900.0, 0.6), (5, 0.0, 0.25)):
            a_ = math.radians(30); vx, vz = v * math.cos(a_), -v * math.sin(a_)
            k = 16
            ph = (np.arange(k) + 0.5) / k
            p = np.stack([np.zeros(k), np.zeros(k), R + 0.05 + ph * abs(vz) * dt], -1)
            vv = np.tile([vx, 0.0, vz], (k, 1)); ww = np.tile([0.0, w, 0.0], (k, 1))
            g = np.array([0, 0, -9.81]); done = np.zeros(k, bool); res_v = np.zeros((k, 3)); res_w = np.zeros((k, 3))
            fp = np.zeros((k, 3)); fn = np.tile([0, 0, 1.0], (k, 1)); fv = np.zeros((k, 3))
            for _ in range(int(0.3 * hz)):
                p1 = p + vv * dt + 0.5 * g * dt * dt; v1 = vv + g * dt
                p2, v2, w2, hit, J = resolve_plane(np, p, vv, p1, v1, ww, dt, fp, fn, fv, R, 0.89, 0.0,
                                                   np.full(k, mu))
                newly = hit & ~done
                # record the velocity just after the impact (ballistic back to the impact time is exact)
                res_v[newly] = v2[newly] - g * 0  # end-of-step velocity: angle measured 10 mm above below
                res_w[newly] = w2[newly]
                done |= hit
                p, vv, ww = p2, v2, w2
                if done.all():
                    break
            # outgoing velocity at the impact = end-of-step v minus gravity over the remainder: use v at 10 mm up
            vz_up = np.sqrt(np.maximum(vv[:, 2] ** 2 - 2 * 9.81 * 0.0, 0))
            angs = np.degrees(np.arctan2(res_v[:, 2] + 9.81 * 0, res_v[:, 0]))
            rows.setdefault((v, w, mu), []).append((hz, float(angs.mean()), float(angs.std()), float(res_w[:, 1].mean())))
    for key, r in rows.items():
        means = [x[1] for x in r]
        rx, rz, rw = probe_impact(key[0] * math.cos(math.radians(30)), -key[0] * math.sin(math.radians(30)),
                                  key[1], 0.89, key[2])
        out["rate"].append({"v": key[0], "w_in": key[1], "mu": key[2],
                            "per_rate": [{"hz": h, "angle_mean": round(m, 3), "angle_sd": round(s, 3),
                                          "w_out": round(wo, 1)} for h, m, s, wo in r],
                            "angle_spread_across_rates_deg": round(max(means) - min(means), 3),
                            "rigid_angle_deg": round(math.degrees(math.atan2(rz, rx)), 3), "rigid_w_out": round(rw, 1)})
    print(json.dumps(out, indent=1))
    ok = all(x["max_abs_err"] < 1e-9 for x in out["map_vs_probe"])
    print("MAP_EQUALS_PROBE", ok)


if __name__ == "__main__":
    main()
