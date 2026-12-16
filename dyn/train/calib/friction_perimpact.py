"""Judge friction calibration, step 2: a PER-IMPACT friction time constant (training-loop.md 7.9.5).

No constant (mu, b) of the 1 ms judge contact passes G3 (7.8.6). Here the judge sets the ball pair's pure-damping
friction time constant b per impact from the INCOMING state (the judge reads the world: incoming normal speed v_n,
tangential slip speed s = |v_t - w x r n| and the slip ratio), a named judge-side law: b = exp(poly(features)) fitted
on the TRAIN conditions' per-condition best b, applied to the HELD-OUT conditions. mu stays the surface target.
Gate G3 on held-out: angle within 1 deg, spin within +-15 % or +-30 rad/s, every condition.

  python calib/friction_perimpact.py --surface table --rate 7680
"""
import argparse, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib.friction_fit import SURF, TRAIN, HELD, R, conds, target, sim

BS = [0, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 9000, 14000]
MUS = [float(x) for x in os.environ.get("JH_FF_MUS", "").split(",") if x]   # empty: mu fixed at the target


def feats(c):
    v, ang, w = c
    a = math.radians(ang)
    vn, vt = v * math.sin(a), v * math.cos(a)
    slip = vt + w * R            # contact-point tangential speed (+y spin = topspin for a ball moving +x: w x r n)
    return np.array([1.0, math.log(vn), slip / vn, (slip / vn) ** 2, abs(slip) / vn])


def per_condition(c, s, rate, condim, mu):
    ang_t, w_t, e = target(c, s)
    best = None
    rows = []
    for m_ in (MUS or [mu]):
        for b in BS:
            ang, w, sd, _ = sim(c, rate, m_, b, condim, e)
            if not np.isfinite(ang):
                continue
            err = abs(ang - ang_t) + abs(w - w_t) / max(0.15 * abs(w_t), 30.0)
            rows.append((m_, b, ang, w, sd, err))
            if best is None or err < best[5]:
                best = (m_, b, ang, w, sd, err)
    return dict(c=c, ang_t=ang_t, w_t=w_t, best_mu=best[0], best_b=best[1], best_err=best[5], rows=rows)


def evaluate(cs, s, rate, condim, mu, bfun, mufun=None):
    out = []
    for c in cs:
        ang_t, w_t, e = target(c, s)
        b = float(bfun(c))
        m_ = float(mufun(c)) if mufun else mu
        ang, w, sd, _ = sim(c, rate, m_, b, condim, e)
        out.append(dict(c=c, b=round(b, 1), ang_err=abs(ang - ang_t), spin_err=abs(w - w_t),
                        spin_band=max(0.15 * abs(w_t), 30.0), phase_sd=sd))
    A = np.array([o["ang_err"] for o in out])
    S = np.array([o["spin_err"] <= o["spin_band"] for o in out])
    return dict(angle_err_mean=round(float(A.mean()), 3), angle_err_max=round(float(A.max()), 3),
                angle_pass_1deg=round(float((A <= 1.0).mean()), 3), spin_pass=round(float(S.mean()), 3),
                phase_sd_max=round(float(max(o["phase_sd"] for o in out)), 3),
                G3=bool((A <= 1.0).all() and S.all()), rows=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="table")
    ap.add_argument("--rate", type=float, default=7680.0)
    ap.add_argument("--condim", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = SURF[a.surface]
    mu = s["mu"]
    t0 = time.time()
    pc = [per_condition(c, s, a.rate, a.condim, mu) for c in conds(TRAIN)]
    oracle_train = evaluate(conds(TRAIN), s, a.rate, a.condim, mu,
                            lambda c: next(p["best_b"] for p in pc if p["c"] == c),
                            lambda c: next(p["best_mu"] for p in pc if p["c"] == c))
    Fm = np.array([feats(p["c"]) for p in pc])
    yb = np.log(np.array([p["best_b"] for p in pc]) + 50.0)
    coef, *_ = np.linalg.lstsq(Fm, yb, rcond=None)
    law = lambda c: max(0.0, math.exp(float(feats(c) @ coef)) - 50.0)
    train_law = evaluate(conds(TRAIN), s, a.rate, a.condim, mu, law)
    held_law = evaluate(conds(HELD), s, a.rate, a.condim, mu, law)
    # held-out oracle: the best single b per held-out condition (what any per-impact b law could reach at this rate)
    pch = [per_condition(c, s, a.rate, a.condim, mu) for c in conds(HELD)]
    held_oracle = evaluate(conds(HELD), s, a.rate, a.condim, mu, lambda c: next(p["best_b"] for p in pch if p["c"] == c),
                           lambda c: next(p["best_mu"] for p in pch if p["c"] == c))
    res = dict(surface=a.surface, rate_hz=a.rate, condim=a.condim, mu=mu, b_grid=BS, law_coef=coef.round(4).tolist(),
               law="b = exp([1, ln v_n, slip/v_n, (slip/v_n)^2, |slip|/v_n] . coef) - 50",
               per_condition_train=[dict(c=p["c"], best_mu=p["best_mu"], best_b=p["best_b"], best_err=round(p["best_err"], 3)) for p in pc],
               mus=MUS or [mu],
               train_oracle={k: v for k, v in oracle_train.items() if k != "rows"},
               train_law={k: v for k, v in train_law.items() if k != "rows"},
               held_law=held_law, held_oracle={k: v for k, v in held_oracle.items() if k != "rows"},
               held_oracle_rows=held_oracle["rows"], wall_s=round(time.time() - t0, 1))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"perimpact_{a.surface}_{int(a.rate)}_c{a.condim}{'_mu' if MUS else ''}.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    for k in ("train_oracle", "train_law", "held_oracle"):
        print(k, json.dumps(res[k]))
    print("held_law", json.dumps({k: v for k, v in held_law.items() if k != "rows"}))


# ------------------------------------------------------------------ step 3: a fitted per-impact (mu, b) law
def law_fns(p, mu0):
    def z(c):
        v, ang, w = c
        a = math.radians(ang)
        vn, vt = v * math.sin(a), v * math.cos(a)
        slip = vt + w * R
        return math.log(vn), slip / vn, abs(slip) / vn
    mf = lambda c: mu0 * math.exp(p[0] + p[1] * z(c)[0] + p[2] * z(c)[2])
    bf = lambda c: math.exp(min(12.0, p[3] + p[4] * z(c)[0] + p[5] * z(c)[2] + p[6] * z(c)[1]))
    return mf, bf


def fit_law(s, rate, condim, iters=400):
    from scipy.optimize import minimize
    mu0 = s["mu"]

    def loss(p):
        mf, bf = law_fns(p, mu0)
        r = evaluate(conds(TRAIN), s, rate, condim, mu0, bf, mf)
        A = np.array([o["ang_err"] for o in r["rows"]])
        S = np.array([o["spin_err"] / o["spin_band"] for o in r["rows"]])
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(S))):
            return 1e3
        return float(A.mean() + S.mean() + 3.0 * np.maximum(A - 0.8, 0).mean() + 3.0 * np.maximum(S - 0.9, 0).mean())
    p0 = np.array([0.0, 0.0, 0.0, math.log(1500.0), 0.0, 0.0, 0.0])
    sim0 = np.vstack([p0] + [p0 + np.eye(7)[i] * (0.8 if i in (3,) else 0.5) for i in range(7)])
    r = minimize(loss, p0, method="Nelder-Mead", options=dict(maxfev=iters, xatol=1e-3, fatol=1e-4, initial_simplex=sim0))
    return r.x, float(r.fun)


if __name__ == "__main__" and os.environ.get("JH_FF_FITLAW"):
    s = SURF[a.surface]
    t1 = time.time()
    p, f = fit_law(s, a.rate, a.condim, int(os.environ.get("JH_FF_FITLAW")))
    mf, bf = law_fns(p, s["mu"])
    tr = evaluate(conds(TRAIN), s, a.rate, a.condim, s["mu"], bf, mf)
    he = evaluate(conds(HELD), s, a.rate, a.condim, s["mu"], bf, mf)
    res2 = dict(surface=a.surface, rate_hz=a.rate, condim=a.condim, law_params=np.round(p, 4).tolist(), train_loss=f,
                law="mu = mu_t exp(p0 + p1 ln v_n + p2 |slip|/v_n); b = exp(p3 + p4 ln v_n + p5 |slip|/v_n + p6 slip/v_n)",
                train={k: v for k, v in tr.items() if k != "rows"}, held={k: v for k, v in he.items() if k != "rows"},
                held_rows=he["rows"], wall_s=round(time.time() - t1, 1))
    json.dump(res2, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      f"perimpact_law_{a.surface}_{int(a.rate)}_c{a.condim}.json"), "w"), indent=1, default=float)
    print("LAW train", json.dumps(res2["train"]), "\nLAW held", json.dumps(res2["held"]), "\nparams", res2["law_params"])


# ------------------------------------------------------------------ step 4: a lookup law (k-NN over train oracles)
if __name__ == "__main__" and os.environ.get("JH_FF_KNN"):
    s = SURF[a.surface]
    k = int(os.environ["JH_FF_KNN"])
    def z(c):
        v, ang, w = c
        an = math.radians(ang)
        vn, vt = v * math.sin(an), v * math.cos(an)
        return np.array([math.log(vn) / 0.8, (vt + w * R) / vn / 1.5])
    Z = np.array([z(p["c"]) for p in pc])
    LM = np.array([math.log(p["best_mu"]) for p in pc]); LB = np.array([math.log(p["best_b"] + 50.0) for p in pc])
    def wts(c):
        dd = np.linalg.norm(Z - z(c), axis=1); i = np.argsort(dd)[:k]; w = 1.0 / (dd[i] + 1e-3); return i, w / w.sum()
    mf = lambda c: math.exp(float((LM[wts(c)[0]] * wts(c)[1]).sum()))
    bf = lambda c: max(0.0, math.exp(float((LB[wts(c)[0]] * wts(c)[1]).sum())) - 50.0)
    he = evaluate(conds(HELD), s, a.rate, a.condim, s["mu"], bf, mf)
    print("KNN", k, "held", json.dumps({kk: v for kk, v in he.items() if kk != "rows"}))
    json.dump(dict(k=k, held={kk: v for kk, v in he.items() if kk != "rows"}, rows=he["rows"]),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"perimpact_knn{k}_{a.surface}_{int(a.rate)}.json"), "w"), indent=1, default=float)
