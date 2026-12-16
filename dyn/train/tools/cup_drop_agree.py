"""Isolated cup contact: CPU MuJoCo vs MJX on the R2 scene (air off), cup servoed at home, ball dropped into the cup
from a set of entry states (speed, angle, spin). Reports per drop: settled-and-held (the judge's rule: inside, rel
speed < 0.05 m/s for 1 s) and the ball's rel speed after 0.3 / 0.6 / 1.0 s, both engines.
  python tools/cup_drop_agree.py [--condim 6] [--mod none|...]"""
import argparse, dataclasses, json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
from dyntrain.spec import make_spec
from dyntrain.scene import build_mjcf, STAGE_HOME
from dyntrain.task import CUP_R_IN, CUP_H

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=16); ap.add_argument("--T", type=float, default=2.0)
ap.add_argument("--xml_sub", default="", help="a=>b replacements, ; separated, on the xml"); ap.add_argument("--engines", default="cpu,mjx"); ap.add_argument("--lat", type=float, default=1.0)
a = ap.parse_args()
spec = dataclasses.replace(make_spec("r2-catch"), air=False)
xml = build_mjcf(spec)
for sub in [s for s in a.xml_sub.split(";") if s]:
    x, y = sub.split("=>", 1); xml = xml.replace(x, y)
m = mujoco.MjModel.from_xml_string(xml)
home = np.array(STAGE_HOME["r2"])
rng = np.random.default_rng(0)
N = a.n
# entry states: ball 5-15 cm above the cup floor, inside radius, descending 1-3 m/s, lateral 0-1 m/s, spin 0-10 rev/s
p = np.stack([rng.uniform(-0.03, 0.03, N), rng.uniform(-0.03, 0.03, N), rng.uniform(0.10, 0.16, N)], -1) + home
v = np.stack([-rng.uniform(0.3, 1.0, N) * a.lat, rng.uniform(-0.3, 0.3, N) * a.lat, -rng.uniform(1.0, 3.0, N)], -1)
p[:, 0] += 0.03 * a.lat   # enter on the +x side moving -x (the launcher throws from x 1.8-2.5)
ax = rng.standard_normal((N, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
w = ax * (2 * math.pi * rng.uniform(0, 10, N))[:, None]
steps = int(a.T / spec.phys_dt)
res = {}


def judge(bp, bv, tq, tv):
    tp = tq + home
    rel = bp - tp
    rad = np.sqrt((rel[..., :2] ** 2).sum(-1))
    inside = (rad < CUP_R_IN) & (rel[..., 2] > 0) & (rel[..., 2] < CUP_H)
    rs = np.linalg.norm(bv - tv, axis=-1)
    hd = inside & (rs < spec.held_rel_speed)
    held = np.zeros(bp.shape[0]); win = np.full(bp.shape[0], -1.0)
    for k in range(bp.shape[1]):
        held = np.where(hd[:, k], held + spec.phys_dt, 0)
        win = np.where((win < 0) & (held >= spec.held_time), k * spec.phys_dt, win)
    idx = [int(t / spec.phys_dt) - 1 for t in (0.3, 0.6, 1.0)]
    return {"win_t": win.round(3).tolist(), "rel_speed": rs[:, idx].round(3).tolist(),
            "inside_end": inside[:, -1].tolist(), "relz_end": rel[:, -1, 2].round(4).tolist()}


if "cpu" in a.engines:
    BP, BV, TQ, TV = [], [], [], []
    for i in range(N):
        d = mujoco.MjData(m)
        d.qpos[0:3] = p[i]; d.qpos[3:7] = [1, 0, 0, 0]; d.qvel[0:3] = v[i]; d.qvel[3:6] = w[i]
        bp, bv, tq, tv = [], [], [], []
        for k in range(steps):
            mujoco.mj_step(m, d)
            bp.append(d.qpos[0:3].copy()); bv.append(d.qvel[0:3].copy()); tq.append(d.qpos[7:10].copy()); tv.append(d.qvel[6:9].copy())
        BP.append(bp); BV.append(bv); TQ.append(tq); TV.append(tv)
    res["cpu"] = judge(*[np.array(x) for x in (BP, BV, TQ, TV)])
if "mjx" in a.engines:
    import jax, jax.numpy as jnp
    from mujoco import mjx
    mx = mjx.put_model(m)
    d0 = mjx.make_data(mx)

    def one(p_, v_, w_):
        d = d0.replace(qpos=d0.qpos.at[0:3].set(p_).at[3:7].set(jnp.array([1., 0, 0, 0])),
                       qvel=d0.qvel.at[0:3].set(v_).at[3:6].set(w_))

        def body(d, _):
            d = mjx.step(mx, d)
            return d, (d.qpos[0:3], d.qvel[0:3], d.qpos[7:10], d.qvel[6:9])
        _, out = jax.lax.scan(body, d, None, length=steps)
        return out
    out = jax.jit(jax.vmap(one))(jnp.asarray(p), jnp.asarray(v), jnp.asarray(w))
    res["mjx"] = judge(*[np.asarray(x, dtype=float) for x in out])
for e in res:
    wt = np.array(res[e]["win_t"])
    res[e]["held_count"] = int((wt >= 0).sum())
print(json.dumps({"n": N, "xml_sub": a.xml_sub, **{e: {"held": res[e]["held_count"], "win_t": res[e]["win_t"],
      "rel_speed_0.3_0.6_1.0": res[e]["rel_speed"][:6], "relz_end": res[e]["relz_end"]} for e in res}}))
