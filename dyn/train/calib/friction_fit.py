"""Judge friction calibration, first fit (training-loop.md 4.2; sim-fidelity.md 4.1.5, gate G3; overseer P-1 / P-10).

The 7,680 Hz / 1 ms MuJoCo judge contact must give the bounce angle and spin out of real table-tennis impacts. Target
(P-10: literature now, measured data later): the rigid Coulomb impact map (dyntrain/event_law.impact_map: e(v_n),
slide-or-roll, hollow-shell inertia a = 2/3) with the literature parameters below. Fitted: the pair's sliding friction
mu_sim and its friction time constant (solreffriction "-0 -b", pure damping); held fixed: the normal contact (1 ms,
direct solref for e(v_n) at the drop speed of each condition, as the judge builds it), condim 3 / 4 / 6 compared.

Split: TRAIN conditions vs HELD-OUT conditions (different speeds and angles); the gate is on the held-out set
(angle within 1 deg, spin within +-15 % or +-30 rad/s, G3). CPU only, small.

  python calib/friction_fit.py --surface table --rate 7680
"""
import argparse, itertools, json, math, os, sys, time
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.event_law import impact_map
from dyntrain.scene import solref_direct

R, M = 0.020, 0.0027
# literature targets (P-10, "calibration pending"): mu and e(v_n) per surface. e lines: Inaba et al. 2017 as carried by
# sim-fidelity.md 1.1 (e = e0 - slope * v_n); mu: sim-fidelity 4.1.5's values (table 0.25, rubber 0.6). Unverified here
# beyond those files; measured bounce data replaces them when it exists.
SURF = {"table": {"mu": 0.25, "e0": 0.99, "slope": 0.0306}, "rubber": {"mu": 0.60, "e0": 0.99, "slope": 0.0306}}
TRAIN = {"speed": [3.0, 5.0, 10.0], "angle": [20.0, 30.0, 60.0], "spin": [-600.0, 0.0, 600.0]}
HELD = {"speed": [4.0, 8.0, 12.0], "angle": [25.0, 45.0], "spin": [-900.0, -300.0, 300.0, 900.0]}


def xml(rate, mu, b, condim, e, tc=0.001):
    k, d = solref_direct(tc, e)
    sf = f'solreffriction="-0 -{b}"' if b > 0 else ""
    roll = "0.0001 0.0001"
    return f"""<mujoco><option timestep="{1.0 / rate}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" density="0"/>
<worldbody><geom name="face" type="plane" size="5 5 0.1" contype="0" conaffinity="0"/>
<body name="ball" pos="0 0 0.05"><freejoint/><inertial pos="0 0 0" mass="{M}" diaginertia="{2/3*M*R*R:.4e} {2/3*M*R*R:.4e} {2/3*M*R*R:.4e}"/>
<geom name="ball" type="sphere" size="{R}" contype="0" conaffinity="0"/></body></worldbody>
<contact><pair geom1="ball" geom2="face" condim="{condim}" friction="{mu} {mu} 0.005 {roll}" solref="{k:.5e} {d:.5e}" {sf} solimp="0.999 0.999 0.001 0.5 2"/></contact></mujoco>"""


def conds(split):
    return list(itertools.product(split["speed"], split["angle"], split["spin"]))


def target(c, s):
    v, ang, w = c
    a = math.radians(ang)
    vin = np.array([[v * math.cos(a), 0.0, -v * math.sin(a)]])
    win = np.array([[0.0, w, 0.0]])                # +y spin = topspin for a ball moving +x
    e = np.array([s["e0"] - s["slope"] * v * math.sin(a)])
    vo, wo, _ = impact_map(np, vin, win, np.array([[0.0, 0.0, 1.0]]), R, e, np.array([s["mu"]]))
    return math.degrees(math.atan2(vo[0, 2], vo[0, 0])), float(wo[0, 1]), float(e[0])


def sim(c, rate, mu, b, condim, e, phases=4):
    v, ang, w = c
    a = math.radians(ang)
    m = mujoco.MjModel.from_xml_string(xml(rate, mu, b, condim, e))
    d = mujoco.MjData(m)
    out = []
    for ph in range(phases):                       # contact phase within the step (sd over phases, as 4.1.5)
        mujoco.mj_resetData(m, d)
        gap = 0.002 + (ph / phases) * v * math.sin(a) / rate
        d.qpos[:3] = [0, 0, R + gap]
        d.qvel[:3] = [v * math.cos(a), 0, -v * math.sin(a)]
        d.qvel[3:6] = [0, w, 0]
        for _ in range(int(0.02 * rate)):
            mujoco.mj_step(m, d)
            if d.qpos[2] > R + 0.004 and d.qvel[2] > 0:
                break
        out.append((math.degrees(math.atan2(d.qvel[2], d.qvel[0])), d.qvel[4], d.qvel[2] / (v * math.sin(a))))
    o = np.array(out)
    if not np.all(np.isfinite(o)):
        return float("nan"), float("nan"), float("nan"), float("nan")
    return float(o[:, 0].mean()), float(o[:, 1].mean()), float(o[:, 0].std()), float(o[:, 2].mean())


def score(params, split, s, rate, condim):
    mu, b = params
    errs = []
    for c in conds(split):
        ang_t, w_t, e = target(c, s)
        ang, w, sd, e_out = sim(c, rate, mu, b, condim, e)
        dw = abs(w - w_t)
        errs.append((abs(ang - ang_t), dw, max(0.15 * abs(w_t), 30.0), sd, e_out, e, ang, ang_t, w, w_t))
    E = np.array([x[:6] for x in errs])
    if not np.all(np.isfinite(E)):
        return {"mu": mu, "b": b, "bad": True}
    return {"mu": mu, "b": b, "angle_err_mean": round(float(E[:, 0].mean()), 3),
            "angle_err_max": round(float(E[:, 0].max()), 3), "spin_err_mean": round(float(E[:, 1].mean()), 1),
            "spin_pass": round(float((E[:, 1] <= E[:, 2]).mean()), 3), "angle_pass_1deg": round(float((E[:, 0] <= 1.0).mean()), 3),
            "phase_sd_max": round(float(E[:, 3].max()), 3), "e_ratio_mean": round(float((E[:, 4] / E[:, 5]).mean()), 3),
            "loss": float(E[:, 0].mean() + (E[:, 1] / E[:, 2]).mean()), "rows": [[round(float(x), 2) for x in r[6:]] for r in errs]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="table")
    ap.add_argument("--rate", type=float, default=7680.0)
    ap.add_argument("--condim", type=int, default=3)
    ap.add_argument("--mus", default="0.15,0.25,0.35,0.5,0.7,1.0")
    ap.add_argument("--bs", default="0,100,200,350,500,750,1000")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = SURF[a.surface]
    t0 = time.time()
    grid = []
    for mu in map(float, a.mus.split(",")):
        for b in map(float, a.bs.split(",")):
            r = score((mu, b), TRAIN, s, a.rate, a.condim)
            grid.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)
    good = [g for g in grid if not g.get("bad")]
    best = min(good, key=lambda g: g["loss"])
    default = next((g for g in good if g["b"] == 0 and abs(g["mu"] - s["mu"]) < 1e-9), None)
    held_best = score((best["mu"], best["b"]), HELD, s, a.rate, a.condim)
    held_default = score((s["mu"], 0.0), HELD, s, a.rate, a.condim)
    res = {"surface": a.surface, "target": s, "rate_hz": a.rate, "contact_ms": 1.0, "condim": a.condim,
           "train_conditions": TRAIN, "held_out_conditions": HELD, "grid": [{k: v for k, v in g.items() if k != "rows"} for g in grid],
           "best_train": {k: v for k, v in best.items() if k != "rows"}, "held_out_best": held_best,
           "held_out_default_friction": held_default, "wall_s": round(time.time() - t0, 1),
           "gate_G3": {"angle_within_1deg_all": held_best.get("angle_pass_1deg") == 1.0,
                       "spin_within_band_all": held_best.get("spin_pass") == 1.0}}
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"fit_{a.surface}_{int(a.rate)}_c{a.condim}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("BEST", json.dumps(res["best_train"]), "\nHELD", json.dumps({k: v for k, v in held_best.items() if k != "rows"}),
          "\nHELD_DEFAULT", json.dumps({k: v for k, v in held_default.items() if k != "rows"}))
