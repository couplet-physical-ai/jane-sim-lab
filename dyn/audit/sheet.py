"""Contact sheet of recorded states: python sheet.py WORLD NPZ OUT.png T1,T2,... [--look body] [--cols 1:] [--az a] [--el e] [--dist m]
Each tile: the state nearest to t, a free camera aimed at a body (default: the ball), labelled with t. Replays qpos
only (mj_kinematics); nothing is simulated."""
import argparse, os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("world"); ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("times")
ap.add_argument("--look", default="ball"); ap.add_argument("--cols", default="1:")
ap.add_argument("--az", type=float, default=135); ap.add_argument("--el", type=float, default=-20)
ap.add_argument("--dist", type=float, default=0.9); ap.add_argument("--w", type=int, default=480); ap.add_argument("--h", type=int, default=360)
ap.add_argument("--label", default=""); ap.add_argument("--camera", default=""); ap.add_argument("--hide-group", type=int, action="append", default=[3])
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(a.world); d = mujoco.MjData(m)
m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.w); m.vis.global_.offheight = max(m.vis.global_.offheight, a.h)
X = np.load(a.npz)["t_qpos"]
c0 = int(a.cols.split(":")[0] or 0)
R = mujoco.Renderer(m, a.h, a.w)
opt = mujoco.MjvOption()
for g in a.hide_group:
    opt.geomgroup[g] = 0
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.azimuth, cam.elevation, cam.distance = a.az, a.el, a.dist
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.look)
tiles = []
for ts in a.times.split(","):
    t = float(ts); i = int(np.argmin(np.abs(X[:, 0] - t)))
    d.qpos[:] = X[i, c0:c0 + m.nq]; mujoco.mj_kinematics(m, d)
    cam.lookat[:] = d.xpos[bid]
    R.update_scene(d, camera=a.camera if a.camera else cam, scene_option=opt)
    im = Image.fromarray(R.render()); dr = ImageDraw.Draw(im)
    dr.text((8, 8), f"{a.label} t={X[i,0]:.3f}s", fill=(0, 0, 0))
    tiles.append(im)
n = len(tiles); cols = min(4, n); rows = (n + cols - 1) // cols
S = Image.new("RGB", (cols * a.w, rows * a.h), (255, 255, 255))
for k, im in enumerate(tiles):
    S.paste(im, ((k % cols) * a.w, (k // cols) * a.h))
S.save(a.out); print(a.out, S.size)
