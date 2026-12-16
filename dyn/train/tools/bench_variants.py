"""Which part of the R2 scene costs MJX throughput: raw mjx.step rate of scene variants (air on/off, cup walls
16 / 8 / none). Diagnostic only.  python tools/bench_variants.py --n 8192"""
import argparse, re, time, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, mujoco
from mujoco import mjx
from dyntrain.spec import make_spec
from dyntrain.scene import build_mjcf

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8192); ap.add_argument("--k", type=int, default=40)
a = ap.parse_args()
base = build_mjcf(make_spec("r2-catch"))

def no_air(x):
    x = x.replace('density="1.225" viscosity="1.8e-5"', 'density="0" viscosity="0"').replace('integrator="Euler"', 'integrator="implicitfast"')
    return re.sub(r'fluidshape="ellipsoid" fluidcoef="[^"]*"', '', x)

def drop_pairs(x, keep_every):
    # drop every other cup wall box and its pair (diagnostic)
    names = re.findall(r'<geom name="(wall\d+)"', x)
    for i, nm in enumerate(names):
        if i % keep_every:
            x = re.sub(rf'<geom name="{nm}"[^>]*/>', '', x)
            x = re.sub(rf'<pair[^>]*geom2="{nm}"[^>]*/>', '', x)
    return x

variants = {"as_built": base, "no_air": no_air(base), "no_air_8walls": drop_pairs(no_air(base), 2), "no_air_0walls": drop_pairs(no_air(base), 1000)}
names = re.findall(r'<geom name="(\w+)"', base)
print("geoms", names, flush=True)
for nm, x in variants.items():
    m = mujoco.MjModel.from_xml_string(x)
    mx = mjx.put_model(m); d = mjx.put_data(m, mujoco.MjData(m))
    batch = jax.vmap(lambda _: d)(jnp.arange(a.n))
    def chunk(dd):
        return jax.lax.fori_loop(0, a.k, lambda i, s: jax.vmap(mjx.step, in_axes=(None, 0))(mx, s), dd)
    f = jax.jit(chunk); r = f(batch); jax.block_until_ready(r)
    t = time.time(); r = f(r); jax.block_until_ready(r); dt = time.time() - t
    print(json.dumps({"variant": nm, "ngeom": m.ngeom, "npair": m.npair, "n": a.n,
                      "physics_steps_per_s": round(a.n * a.k / dt)}), flush=True)
