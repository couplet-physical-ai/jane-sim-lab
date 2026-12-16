"""Contact sheet for a result: one row per attempt (seed), columns at fractions of the attempt (default 0 / 25 / 45 /
65 / 100 %) or at given times; free camera aimed at a body. Recorded qpos only (mj_kinematics), nothing simulated.
  python sheets.py WORLD 'DIR/seed{:04d}.npz' OUT.png 0,14,3:s,7:f [--look body] [--az --el --dist] [--at 0.3,0.4]"""
import argparse, os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser()
ap.add_argument("world"); ap.add_argument("pattern"); ap.add_argument("out"); ap.add_argument("seeds")
ap.add_argument("--look", default="ball"); ap.add_argument("--az", type=float, default=90); ap.add_argument("--el", type=float, default=-10)
ap.add_argument("--dist", type=float, default=1.0); ap.add_argument("--fr", default="0,0.25,0.45,0.65,1.0"); ap.add_argument("--at", default="")
ap.add_argument("--w", type=int, default=400); ap.add_argument("--h", type=int, default=300); ap.add_argument("--cols", type=int, default=1)
ap.add_argument("--hide", type=int, action="append", default=[3]); ap.add_argument("--title", default=""); ap.add_argument("--ghost", default="", help="body name drawn 35 % opaque")
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(a.world); d = mujoco.MjData(m)
m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.w); m.vis.global_.offheight = max(m.vis.global_.offheight, a.h)
m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = 0.6
for i in range(m.nmat):
    if m.mat_rgba[i][:3].max() < 0.15: m.mat_rgba[i][:3] = 0.35   # near-black materials drawn mid grey so overlaps read
if a.ghost:
    gb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.ghost)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == gb:
            m.geom_rgba[g] = [0.9, 0.3, 0.3, 0.35]; m.geom_matid[g] = -1
R = mujoco.Renderer(m, a.h, a.w); opt = mujoco.MjvOption()
for g in a.hide: opt.geomgroup[g] = 0
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.azimuth, cam.elevation, cam.distance = a.az, a.el, a.dist
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.look)
rows = []
for item in a.seeds.split(","):
    s = int(item.split(":")[0]); X = np.load(a.pattern.format(s))
    T = X["t_qpos"]; succ = bool(X["success"]) if "success" in X.files else (float(X["credit"]) >= 1 if "credit" in X.files else None)
    times = [float(x) for x in a.at.split(",")] if a.at else [T[0, 0] + f * (T[-1, 0] - T[0, 0]) for f in map(float, a.fr.split(","))]
    row = []
    for t in times:
        i = int(np.argmin(np.abs(T[:, 0] - t))); d.qpos[:] = T[i, a.cols:a.cols + m.nq]; mujoco.mj_kinematics(m, d)
        cam.lookat[:] = d.xpos[bid]; R.update_scene(d, camera=cam, scene_option=opt)
        im = Image.fromarray(R.render()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, a.w, 16], fill=(255, 255, 255)); dr.text((4, 2), f"{a.title} seed {s} {'SUCCESS' if succ else 'fail'} t={T[i,0]:.2f}s", fill=(0, 0, 0))
        row.append(im)
    rows.append(row)
W = max(len(r) for r in rows)
S = Image.new("RGB", (W * a.w, len(rows) * a.h), (255, 255, 255))
for j, r in enumerate(rows):
    for k, im in enumerate(r): S.paste(im, (k * a.w, j * a.h))
S.save(a.out); print(a.out, S.size)
