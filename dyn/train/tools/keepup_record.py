"""Plates source + frames for the R5 keep-up rung (dyntrain/keepupenv.py): run a trained keep-up policy (or the expert /
do-nothing) for ONE attempt per env and record, every 4 physics steps (2 ms) and at the judged end, the ball, the
paddle centre and attitude, hits, legal bounces L, the stage offsets; one npz per attempt + a VISUAL-ONLY MJCF (table,
floor, ball and paddle as mocap bodies: the event law and the numpy integrator are the physics, MuJoCo only draws).
With --sheet: contact sheet of the chosen attempts (side view) at 4 instants: release, the 2nd hit, the paddle's
lowest point, the judged end, plus per-attempt notes (L, fault, paddle lowest point vs the table, ball lowest point).

  python tools/keepup_record.py runs/keepup-s0 --who trained --n 32 --out DIR
  MUJOCO_GL=egl python tools/keepup_record.py --sheet DIR --attempts 0,1,2,7,9 --out sheet.png
Render: load DIR/world.xml, per frame set mocap_pos[0] = ball, mocap_pos[1] / mocap_quat[1] = paddle, mj_forward.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyntrain import keepupenv as K                              # noqa: E402
from dyntrain.spec import Z_T, FLOOR_Z                           # noqa: E402

FAULTS = {0: "none", 1: "apex out of band / zone", 2: "double touch", 3: "ball on table / floor", 4: "time limit",
          5: "paddle-table touch", 6: "rim crossing", 9: "reached N"}


def quat_from_normal(n):
    z = np.array([0, 0, 1.0])
    v = np.cross(z, n)
    c = float(z @ n)
    if np.linalg.norm(v) < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0, 1.0, 0, 0])
    q = np.r_[1 + c, v]
    return q / np.linalg.norm(q)


def world_xml():
    return f"""<mujoco model="r5-keepup-plates">
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset><texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" height="32"/>
    <material name="tab" rgba=".80 .78 .74 1"/><material name="flo" rgba=".78 .79 .80 1"/></asset>
  <worldbody>
    <light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>
    <geom name="floor" type="plane" size="6 6 0.1" pos="0 0 {FLOOR_Z}" material="flo" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="0.65 0.8 0.02" pos="0.35 0 {Z_T - 0.02}" material="tab" contype="0" conaffinity="0"/>
    <body name="ball" mocap="true" pos="{K.HOME[0]} 0 {K.HOME[2] + 0.4}"><geom type="sphere" size="{K.R_B}" rgba=".98 .98 .95 1" contype="0" conaffinity="0"/></body>
    <body name="paddle" mocap="true" pos="{K.HOME[0]} 0 {K.HOME[2]}"><geom type="cylinder" size="{K.FACE_R} 0.004" rgba=".75 .12 .12 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 -0.004 0 -0.12 -0.004" size="0.012" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/></body>
    <camera name="side" pos="{K.HOME[0]} -1.6 {K.HOME[2] + 0.25}" xyaxes="1 0 0 0 0.05 1" fovy="32"/>
  </worldbody>
</mujoco>"""


def record(a):
    import torch
    from dyntrain.ppo import ActorCritic, RunningNorm
    os.makedirs(a.out, exist_ok=True)
    env = K.KeepUpEnv(a.n, 96_000 + a.seed)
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
        fn = lambda o: K.expert_keepup(env)
    else:
        sha = "do-nothing"
        fn = lambda o: np.zeros((env.n, 5))
    st = env.st
    rec = [[] for _ in range(a.n)]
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
            nrm = K.normal_k(st["ang"][i, 0], st["ang"][i, 1])
            rec[i].append(np.r_[st["t"][i], bp, st["pp"][i], quat_from_normal(nrm), st["hits"][i], st["L"][i],
                                st["pp"][i] - K.HOME])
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
                            paddle_table_touch=bool(st["ptouch"][i]), credit=cred[i], L=Ls[i], fault=flt[i])
    open(os.path.join(a.out, "world.xml"), "w").write(world_xml())
    json.dump(dict(who=a.who, run=os.path.basename(os.path.abspath(a.run_dir)) if a.run_dir else None, policy_sha256=sha,
                   attempts=a.n, credits=cred.tolist(), L=Ls.tolist(), faults=[FAULTS[int(f)] for f in flt],
                   mean_credit=float(cred.mean()), frame_rate_hz=500.0, seed_stream=96_000 + a.seed,
                   columns="t, ball xyz, paddle centre xyz, paddle quat wxyz (disc axis = face normal), hits, legal bounces L, stage x / y / z offsets from its home",
                   stage_home=K.HOME.tolist(), band_above_home=list(K.BAND), zone_radius=K.ZONE_R, N=env.N,
                   last_frame="the judged end (fault or L = N)", contact_mode="event law for ball-paddle impacts (labelled)"),
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("RECORDED", a.out, "mean credit", cred.mean(), "L", Ls.tolist())


def sheet(a):
    import mujoco
    m = mujoco.MjModel.from_xml_path(os.path.join(a.sheet, "world.xml"))
    d = mujoco.MjData(m)
    R = mujoco.Renderer(m, 320, 300)
    ids = [int(x) for x in a.attempts.split(",")]
    rows, notes = [], []
    for i in ids:
        z = np.load(os.path.join(a.sheet, f"attempt{i:03d}.npz"))
        A = z["t_ball_paddle_quat_hits_L_stage"]
        hits = A[:, 11]
        moving = np.nonzero(np.linalg.norm(np.diff(A[:, 1:4], axis=0), axis=1) > 1e-6)[0]
        rel = int(moving[0]) if len(moving) else 0
        h2 = int(np.argmax(hits >= 2)) if (hits >= 2).any() else len(A) // 2
        low = int(np.argmin(A[:, 6]))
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
                          paddle_table_touch=bool(z["paddle_table_touch"]),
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--attempts", default="0,1,2,3,4")
    a = ap.parse_args()
    sheet(a) if a.sheet else record(a)


if __name__ == "__main__":
    main()
