"""Plates source for the R4-floor paddle rung: run a trained paddle policy (or the expert) for one attempt per env and
record, every 4 physics steps (2 ms), the ball position, the paddle centre and attitude, the target, the hit count; write
one npz per attempt plus a VISUAL-ONLY MJCF (table, floor, target rings, ball and paddle as mocap bodies: the event law
and the numpy integrator are the physics, MuJoCo only draws). Render: load world.xml, per frame set
data.mocap_pos / mocap_quat from the npz (ball = mocap 0, paddle = mocap 1), mj_forward, render.

  python tools/paddle_record.py ../ckpt/actuator-1/paddle-s2 --who trained --n 32 --out DIR
"""
import argparse, json, math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain import paddleenv as P                              # noqa: E402
from dyntrain.ppo import ActorCritic, RunningNorm               # noqa: E402
from dyntrain.spec import Z_T, FLOOR_Z                           # noqa: E402


def quat_from_normal(n):
    """Quaternion (w, x, y, z) rotating +z onto n (the paddle disc's axis is its local z)."""
    z = np.array([0, 0, 1.0])
    v = np.cross(z, n)
    c = float(z @ n)
    if np.linalg.norm(v) < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0, 1.0, 0, 0])
    q = np.r_[1 + c, v]
    return q / np.linalg.norm(q)


def world_xml():
    return f"""<mujoco model="r4-floor-plates">
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset><texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" height="32"/>
    <material name="tab" rgba=".80 .78 .74 1"/><material name="flo" rgba=".78 .79 .80 1"/></asset>
  <worldbody>
    <light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>
    <geom name="floor" type="plane" size="6 6 0.1" pos="0 0 {FLOOR_Z}" material="flo" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="0.65 0.8 0.02" pos="0.35 0 {Z_T - 0.02}" material="tab" contype="0" conaffinity="0"/>
    <body name="ball" mocap="true" pos="2 0 0.4"><geom type="sphere" size="{P.R_B}" rgba=".98 .98 .95 1" contype="0" conaffinity="0"/></body>
    <body name="paddle" mocap="true" pos="{P.HOME[0]} 0 {P.HOME[2]}"><geom type="cylinder" size="{P.FACE_R} 0.004" rgba=".75 .12 .12 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 -0.004 0 -0.12 -0.004" size="0.012" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/></body>
    <body name="target" mocap="true" pos="1.75 0 {FLOOR_Z + 0.001}">
      <geom type="cylinder" size="0.30 0.0005" rgba=".85 .85 .85 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.15 0.001" rgba=".2 .5 .8 1" contype="0" conaffinity="0"/></body>
    <camera name="side" pos="1.0 -3.2 0.6" xyaxes="1 0 0 0 0.15 1" fovy="50"/>
  </worldbody>
</mujoco>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--who", default="trained")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = P.PaddleEnv(a.n, 95_000 + a.seed)
    if a.who == "trained":
        ck = torch.load(os.path.join(a.run_dir, "policy.pt"), map_location="cpu", weights_only=False)
        net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
        norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
        sha = json.load(open(os.path.join(a.run_dir, "manifest.json")))["sha256"]

        def fn(o):
            with torch.no_grad():
                return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
    else:
        sha = "scripted-expert"

        def fn(o):
            return P.expert_paddle(env)
    st = env.st
    tgt0 = st["tgt"].copy()
    rec = [[] for _ in range(a.n)]
    fin = np.zeros(a.n, bool)
    cred = np.zeros(a.n)
    orig = env.reset_envs

    def no_reset(mask):          # record the first attempt only: freeze finished envs instead of drawing a new one
        pass
    env.reset_envs = no_reset
    stopped = np.zeros(a.n, bool)

    def grab(e, k, bp_prev):
        for i in range(a.n):
            if stopped[i]:
                continue
            ended = bool(st["done"][i])
            if not ended and k % 4 != 3:
                continue
            bp = st["bp"][i].copy()
            if ended:
                # the last frame is the judged landing: put the ball exactly at the crossing of the landing plane
                # (between this step's start and end positions) so it never sinks into the floor / table
                zc = (P.FLOOR_Z if bp[2] - P.R_B <= P.FLOOR_Z + 1e-9 else Z_T) + P.R_B
                z0 = bp_prev[i, 2]
                if z0 > zc >= bp[2] and z0 != bp[2]:
                    f = (z0 - zc) / (z0 - bp[2])
                    bp = bp_prev[i] + f * (bp - bp_prev[i])
                stopped[i] = True
            nrm = P.normal_of(st["ang"][i, 0], st["ang"][i, 1])
            rec[i].append(np.r_[st["t"][i], bp, st["pp"][i], quat_from_normal(nrm), st["hits"][i],
                                st["pp"][i] - P.HOME])
    env.rec_fn = grab
    o = env.observe()
    for k in range(400):
        o, r, d, info = env.step(fn(o))
        for i, c in zip(np.nonzero(d)[0], info["credits"]):
            if not fin[i]:
                fin[i], cred[i] = True, c
        if fin.all():
            break
    env.reset_envs = orig
    for i in range(a.n):
        np.savez_compressed(os.path.join(a.out, f"attempt{i:03d}.npz"), t_ball_paddle_quat_hits_stage=np.array(rec[i]), paddle_table_touch=bool(st['ptouch'][i]),
                            target_xy=tgt0[i], credit=cred[i])
    open(os.path.join(a.out, "world.xml"), "w").write(world_xml())
    json.dump(dict(who=a.who, run=os.path.basename(os.path.abspath(a.run_dir)), policy_sha256=sha, attempts=a.n,
                   credits=cred.tolist(), mean_credit=float(cred.mean()), frame_rate_hz=500.0,
                   columns="t, ball xyz, paddle centre xyz, paddle quat wxyz (disc axis = face normal), hits, stage x / y / z offsets from its home (the paddle centre = stage home + offset: the paddle is mounted at the stage origin)", stage_home=P.HOME.tolist(), target_z=FLOOR_Z, last_frame="the judged end (landing at the crossing, a table touch, or a second hit)",
                   contact_mode="event law for ball-paddle impacts (labelled)"),
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("RECORDED", a.out, cred.mean())


if __name__ == "__main__":
    main()
