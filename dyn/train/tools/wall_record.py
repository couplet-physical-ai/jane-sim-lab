"""Plates source + frames for the R6a-volley WALL RALLY (dyntrain/wallenv.py, slow tier): run a trained wall policy (or the
expert / do-nothing) for ONE attempt per env and record, every 4 physics steps (2 ms) and at the judged end, the ball,
the paddle centre and attitude, hits, wall contacts, legal returns L, the stage offsets; one npz per attempt + a
VISUAL-ONLY MJCF per attempt set (table, floor, the WALL at its drawn distance with the legal area drawn as a painted
rectangle on it, ball and paddle as mocap bodies: the event law and the numpy integrator are the physics, MuJoCo only
draws). The wall distance differs per attempt: each npz carries wall_x; world.xml draws the wall body as a mocap so a
renderer sets mocap_pos[2] = (wall_x, 0, 0) per attempt.
With --sheet: contact sheet of the chosen attempts (side view) at 4 instants: release, the 2nd hit, the 3rd wall
contact (or the middle), the judged end, plus per-attempt notes.

  python tools/wall_record.py runs/wall-s0 --who trained --n 32 --out DIR
  MUJOCO_GL=egl python tools/wall_record.py --sheet DIR --attempts 0,1,2,7,9 --out sheet.png
Render: load DIR/world.xml; per attempt mocap_pos[2] = (wall_x, 0, 0); per frame mocap_pos[0] = ball,
mocap_pos[1] / mocap_quat[1] = paddle, mj_forward.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain import wallenv as K                              # noqa: E402
from dyntrain.spec import Z_T, FLOOR_Z                           # noqa: E402

FAULTS = K.FAULTS


def quat_from_normal(n):
    z = np.array([0, 0, 1.0])
    v = np.cross(z, n)
    c = float(z @ n)
    if np.linalg.norm(v) < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0, 1.0, 0, 0])
    q = np.r_[1 + c, v]
    return q / np.linalg.norm(q)


def world_xml():
    ly, lz0, lz1 = K.LEGAL_Y, K.LEGAL_Z[0], K.LEGAL_Z[1]
    wz = 0.5 * (K.WALL_ZTOP + FLOOR_Z)
    return f"""<mujoco model="r6a-wall-plates">
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset><texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" height="32"/>
    <material name="tab" rgba=".80 .78 .74 1"/><material name="flo" rgba=".78 .79 .80 1"/></asset>
  <worldbody>
    <light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>
    <light directional="true" pos="0 -1 2" dir=".6 .3 -.4" diffuse=".5 .5 .5"/>
    <geom name="floor" type="plane" size="6 6 0.1" pos="0 0 {FLOOR_Z}" material="flo" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="0.65 0.8 0.02" pos="0.35 0 {Z_T - 0.02}" material="tab" contype="0" conaffinity="0"/>
    <body name="ball" mocap="true" pos="{K.HOME[0]} 0 {K.HOME[2] + 0.4}"><geom type="sphere" size="{K.R_B}" rgba=".98 .98 .95 1" contype="0" conaffinity="0"/></body>
    <body name="paddle" mocap="true" pos="{K.HOME[0]} 0 {K.HOME[2]}"><geom type="cylinder" size="{K.FACE_R} 0.004" rgba=".75 .12 .12 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 -0.004 0 -0.12 -0.004" size="0.012" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/></body>
    <body name="wall" mocap="true" pos="2.05 0 0"><geom type="box" size="0.02 {K.WALL_Y} {0.5 * (K.WALL_ZTOP - FLOOR_Z)}" pos="0.02 0 {wz}" rgba=".86 .85 .82 1" contype="0" conaffinity="0"/>
      <geom type="box" size="0.002 {ly} {0.5 * (lz1 - lz0)}" pos="-0.0015 0 {0.5 * (lz0 + lz1)}" rgba=".70 .74 .80 1" contype="0" conaffinity="0"/></body>
    <camera name="side" pos="1.15 -3.4 0.75" xyaxes="1 0 0 0 0.05 1" fovy="38"/>
  </worldbody>
</mujoco>"""


def record(a):
    import torch
    from dyntrain.ppo import ActorCritic, RunningNorm
    os.makedirs(a.out, exist_ok=True)
    env = K.WallEnv(a.n, 96_000 + a.seed, (a.lat, a.lat))   # train7: --lat s of action latency (default 0 = as before)
    if a.who == "trained":
        ck = torch.load(os.path.join(a.run_dir, "policy.pt"), map_location="cpu", weights_only=False)
        net = ActorCritic(env.obs_dim, env.nu); net.load_state_dict(ck["state_dict"])
        norm = RunningNorm(env.obs_dim); norm.mean, norm.var, norm.count = ck["norm"]
        import hashlib
        sha = hashlib.sha256(open(os.path.join(a.run_dir, "policy.pt"), "rb").read()).hexdigest()

        def fn(o):
            with torch.no_grad():
                return net.pi(torch.as_tensor(norm(o).astype(np.float32))).numpy()
    elif a.who == "expert":
        sha = "scripted-expert"
        fn = lambda o: K.expert_wall(env)
    else:
        sha = "do-nothing"
        fn = lambda o: np.zeros((env.n, 5))
    st = env.st
    wall_x = st["xw"].copy()
    rec = [[] for _ in range(a.n)]
    rec_var = [[] for _ in range(a.n)]     # train8: per frame the current legal box (y lo, y hi, z lo, z hi) + bad balls so far
    fin = np.zeros(a.n, bool)
    cred, Ls, flt = np.zeros(a.n), np.zeros(a.n, int), np.zeros(a.n, int)
    orig = env.reset_envs
    env.reset_envs = lambda mask: None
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
                stopped[i] = True
            nrm = K.normal_of(st["ang"][i:i + 1, 0], st["ang"][i:i + 1, 1])[0]
            rec[i].append(np.r_[st["t"][i], bp, st["pp"][i], quat_from_normal(nrm), st["hits"][i], st["L"][i],
                                st["pp"][i] - K.HOME, st["walls"][i]])
            rec_var[i].append(np.r_[st["leg"][i], st["nbad"][i]] if "leg" in st else np.zeros(5))
    env.rec_fn = grab
    o = env.observe()
    for _ in range(int(env.T_LIM * 50) + 60):
        o, r, d, info = env.step(fn(o))
        for j, i in enumerate(np.nonzero(d)[0]):
            if not fin[i]:
                fin[i], cred[i], Ls[i], flt[i] = True, info["credits"][j], info["L"][j], info["fault"][j]
        if fin.all():
            break
    env.reset_envs = orig
    for i in range(a.n):
        np.savez_compressed(os.path.join(a.out, f"attempt{i:03d}.npz"), t_ball_paddle_quat_hits_L_stage=np.array(rec[i]),
                            paddle_touch=bool(st["ptouch"][i]), credit=cred[i], L=Ls[i], fault=flt[i],
                            wall_x=wall_x[i], paddle_force_peak_N=float(st["fpk"][i]),
                            legal_box_ylo_yhi_zlo_zhi_and_bad_balls=np.array(rec_var[i]), pace=env.pace)
    open(os.path.join(a.out, "world.xml"), "w").write(world_xml())
    json.dump(dict(who=a.who, run=os.path.basename(os.path.abspath(a.run_dir)) if a.run_dir else None, policy_sha256=sha,
                   attempts=a.n, credits=cred.tolist(), L=Ls.tolist(), faults=[FAULTS[int(f)] for f in flt],
                   mean_credit=float(cred.mean()), frame_rate_hz=500.0, seed_stream=96_000 + a.seed,
                   columns="t, ball xyz, paddle centre xyz, paddle quat wxyz (disc axis = face normal), paddle hits, legal returns L, stage x / y / z offsets from its home, wall contacts",
                   stage_home=K.HOME.tolist(), wall_x=wall_x.tolist(), legal_area=dict(y_abs_max=K.LEGAL_Y, z=list(K.LEGAL_Z)),
                   wall_extent=dict(y_abs_max=K.WALL_Y, z_top=K.WALL_ZTOP), N=env.N, pace=env.pace if env.pace != "slow" else "slow tier (serves 3.0-4.5 m/s, returns >= 3.0 m/s)",
                   variation=getattr(env, "var", None),
                   last_frame="the judged end (fault or L = N)", contact_mode="event law for ball-paddle impacts (labelled); wall bounce by the same law, WORKING wall coefficients (G-WALL open)"),
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("RECORDED", a.out, "mean credit", cred.mean(), "L", Ls.tolist())


def sheet(a):
    import mujoco
    m = mujoco.MjModel.from_xml_path(os.path.join(a.sheet, "world.xml"))
    d = mujoco.MjData(m)
    R = mujoco.Renderer(m, 300, 480)
    ids = [int(x) for x in a.attempts.split(",")]
    rows, notes = [], []
    for i in ids:
        z = np.load(os.path.join(a.sheet, f"attempt{i:03d}.npz"))
        A = z["t_ball_paddle_quat_hits_L_stage"]
        hits = A[:, 11]
        moving = np.nonzero(np.linalg.norm(np.diff(A[:, 1:4], axis=0), axis=1) > 1e-6)[0]
        rel = int(moving[0]) if len(moving) else 0
        h2 = int(np.argmax(hits >= 2)) if (hits >= 2).any() else len(A) // 2
        wl = A[:, 16]
        low = int(np.argmax(wl >= 3)) if (wl >= 3).any() else len(A) // 2
        d.mocap_pos[2] = [float(z["wall_x"]), 0, 0]
        frames = []
        for k in (rel, h2, low, len(A) - 1):
            d.mocap_pos[0] = A[k, 1:4]
            d.mocap_pos[1] = A[k, 4:7]
            d.mocap_quat[1] = A[k, 7:11]
            mujoco.mj_forward(m, d)
            R.update_scene(d, "side")
            frames.append(R.render())
        rows.append(np.concatenate(frames, 1))
        notes.append(dict(attempt=i, L=int(z["L"]), credit=round(float(z["credit"]), 3), fault=FAULTS[int(z["fault"])],
                          paddle_touch=bool(z["paddle_touch"]), wall_x=round(float(z["wall_x"]), 3), wall_contacts=int(A[-1, 16]),
                          paddle_centre_min_z_above_table_m=round(float(A[:, 6].min() - Z_T), 3),
                          ball_min_z_above_table_m=round(float(A[:, 3].min() - Z_T), 3), frames=[rel, h2, low, len(A) - 1],
                          t_end=round(float(A[-1, 0]), 2)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(a.out, np.concatenate(rows, 0))
    json.dump(dict(rec=a.sheet, notes=notes), open(a.out.replace(".png", ".json"), "w"), indent=1)
    print(json.dumps(notes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="")
    ap.add_argument("--who", default="trained")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lat", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--attempts", default="0,1,2,3,4")
    a = ap.parse_args()
    sheet(a) if a.sheet else record(a)


if __name__ == "__main__":
    main()
