"""Contact audit + frames for the recorded-arm R2 catch (prereg Amendment 16), CPU MuJoCo.

Per attempt, through its end, every 4th physics step (2 ms at 2 kHz): (a) the trainer's cup (octagon floor + 16 staves,
which carry no table / floor pair in this world) against the table top (inside the table's x / y) and the floor: the
deepest point of any cup box below the plane; (b) every native contact with negative distance between an arm / hand
geom and the table top or floor (mj_fwdPosition on a kinematic copy), deepest penetration; (c) the ball against the
table / floor (native pairs). Then contact sheets of >= 3 successes and >= 2 failures (MUJOCO_GL=egl).

  MUJOCO_GL=egl python tools/arm_audit.py runs/r2arm-catch-s1 --who trained --attempts 128 --out DIR
"""
import argparse, json, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain.armr2env import ArmR2Env                            # noqa: E402
from dyntrain.vecenv import expert_r2                            # noqa: E402
from dyntrain import armenv as A                                 # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from eval_policy import load_policy                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--who", default="trained")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--attempts", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", action="store_true", help="also run dyn/audit/contact_audit.Audit (every body pair, enabled or not)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    spec, net, norm, man = load_policy(a.run_dir)
    spec.act_delay = (0.0, 0.0)
    if spec.family.startswith("r1"):
        from dyntrain.armenv import ArmR1Env as _E
    else:
        _E = ArmR2Env
    env = _E(spec, a.n, 90_000 + int(man.get("train_seed", 10_000)) - 10_000, 0.0, nthread=2)
    m = env.m0
    kd = mujoco.MjData(m)
    gid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(m.ngeom)}
    table, floor, ball = gid["tabletop"], gid["floor"], gid["ball"]
    cup_ids = [i for n, i in gid.items() if n and (n.startswith("wall") or n in ("tool", "tool2", "blocker"))]
    tz = float(kd.geom_xpos[table][2]) if False else None
    mujoco.mj_forward(m, kd)
    tz = float(kd.geom_xpos[table][2] + m.geom_size[table][2])
    tx = (kd.geom_xpos[table][0] - m.geom_size[table][0], kd.geom_xpos[table][0] + m.geom_size[table][0])
    ty = m.geom_size[table][1]
    fz = float(kd.geom_xpos[floor][2])
    cur = np.zeros((a.n, 4))           # cup-table, cup-floor, arm-table/floor (native), ball-table/floor (native), m
    traj = [[] for _ in range(a.n)]
    log, frames = [], []
    nq = m.nq

    auds = None
    if a.lib:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "audit"))
        import contact_audit as CA
        grp = [("arm", r"left_arm/(?!follower_l_(left|right)_finger)"), ("fingers", r"_(left|right)_finger"),
               ("right_arm", r"right_arm/"), ("cup", r"^cup$"), ("blocker", r"^blocker$"), ("table", r"^table$")]
        auds = [CA.Audit(m, groups=grp, strip="bench/") for _ in range(a.n)]
        for x in auds:
            x.begin(0)

    def audit(st):
        for i in range(a.n):
            for k in range(3, st.shape[1], 4):
                q = st[i, k, 1:1 + nq]
                kd.qpos[:] = q
                mujoco.mj_fwdPosition(m, kd)
                if auds is not None:
                    auds[i].sample(kd, float(st[i, k, 0]))
                for g in cup_ids:
                    R = kd.geom_xmat[g].reshape(3, 3)
                    low = kd.geom_xpos[g][2] - float(np.abs(R[2]) @ m.geom_size[g])
                    p = kd.geom_xpos[g]
                    if tx[0] < p[0] < tx[1] and abs(p[1]) < ty:
                        cur[i, 0] = max(cur[i, 0], tz - low)
                    cur[i, 1] = max(cur[i, 1], fz - low)
                for c in kd.contact[:kd.ncon]:
                    g1, g2 = c.geom
                    if c.dist >= 0:
                        continue
                    other = g2 if g1 in (table, floor) else (g1 if g2 in (table, floor) else None)
                    if other is None:
                        continue
                    j = 3 if other == ball else 2
                    cur[i, j] = max(cur[i, j], -c.dist)
            if len(traj[i]) < 4000:
                traj[i].extend(st[i, ::8, 1:1 + nq].tolist())
    env.audit_fn = audit

    from eval_policy import policy_fn, expert_fn                  # noqa: E402  (DYN_POLICY_EXACT / DYN_EXPERT_EXACT)
    from dyntrain.vecenv import expert_r1
    pol = policy_fn(net, norm)
    exf = expert_fn(expert_r1 if spec.family.startswith("r1") else expert_r2, env)

    def act(o):
        if a.who == "expert":
            return exf(o)
        if a.who == "zero":
            return np.zeros((a.n, env.nu))
        return pol(o)
    o = env.observe()
    while len(log) < a.attempts:
        o, r, d, info = env.step(act(o))
        for i, c in zip(np.nonzero(d)[0], info["credits"]):
            log.append(dict(credit=c, cup_table_mm=round(cur[i, 0] * 1000, 2), cup_floor_mm=round(cur[i, 1] * 1000, 2),
                            arm_table_floor_mm=round(cur[i, 2] * 1000, 2), ball_table_floor_mm=round(cur[i, 3] * 1000, 2)))
            frames.append((c, np.array(traj[i])))
            if auds is not None:
                auds[i].end(success=c > 0)
                auds[i].begin(len(log))
            cur[i] = 0.0
            traj[i] = []
    L = log[:a.attempts]
    out = {"run": os.path.basename(os.path.abspath(a.run_dir)), "who": a.who, "attempts": len(L),
           "mean_credit": round(float(np.mean([x["credit"] for x in L])), 4), "sampled_every": "2 ms (every 4th 2 kHz step)"}
    for key in ("cup_table_mm", "cup_floor_mm", "arm_table_floor_mm", "ball_table_floor_mm"):
        x = np.array([v[key] for v in L])
        out[key] = dict(deepest=round(float(x.max()), 2), attempts_over_1mm=int((x > 1.0).sum()))
    # frames: 3 successes + 2 failures, 4 instants each (start, 1/3, 2/3, end of the attempt), camera "close"
    sel = [f for f in frames if f[0] > 0][:3] + [f for f in frames if f[0] == 0][:2]
    if sel:
        Rn = mujoco.Renderer(m, 270, 360)
        rows = []
        for c, T in sel:
            row = []
            for f in (0.0, 0.4, 0.7, 1.0):
                kd.qpos[:] = T[min(int(f * (len(T) - 1)), len(T) - 1)]
                mujoco.mj_forward(m, kd)
                Rn.update_scene(kd, "close")
                row.append(Rn.render())
            rows.append(np.concatenate(row, 1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(os.path.join(a.out, f"frames_{a.who}.png"), np.concatenate(rows, 0))
        out["frames"] = f"frames_{a.who}.png: rows = {[float(c) for c, _ in sel]} (credit), columns = 0 / 40 / 70 / 100 % of the attempt"
    if auds is not None:
        M = auds[0]
        M.attempts = [x for au in auds for x in au.attempts][:a.attempts]
        M.no_force = True
        out["contact_audit_line"] = M.card_line()
        json.dump(M.summary(), open(os.path.join(a.out, f"contact_audit_{a.who}.json"), "w"), indent=1, default=str)
    json.dump(dict(out, rows=L), open(os.path.join(a.out, f"audit_{a.who}.json"), "w"), indent=1)
    print("AUDIT", json.dumps(out))


if __name__ == "__main__":
    main()
