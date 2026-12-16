"""Render one attempt of the recorded LEARNED / expert R2 cup-catch batches (export/r2_runtime.py --record: deadline
480 Hz, action latency 10 ms, nominal tracker) to a single-clip H.264 plate (1920x1080, 60 fps, yuv420p).
Replays the RECORDED per-tick states (t, qpos[13]) in the batch's own runtime MJCF (world.xml); nothing is
re-simulated (mj_forward on each recorded state, no time step). No text, no trails, no added graphics, no cuts.

    python render_learned.py WHO SEED CAM MODE OUT.mp4 [FITWHO]
        WHO: trained | expert    CAM: wide | close    MODE: rt | slow (0.25x around the event) | still (QA sheet, png)
        FITWHO: fit the wide camera on the union of WHO's and FITWHO's recorded paths (same-seed pairs: one camera)

Render-only look (no physics meaning): a sky gradient, a grid floor material, one directional light with shadows,
the ball emissive orange. Geometry, positions and sizes are exactly the runtime world's. The stand-in stage has no
visual geometry in that world (massless bodies + slide joints), so the cup is seen moving on its own.
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import math
import os
import subprocess
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco   # noqa: E402

REC = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/train4/rec")
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo3/parts")
W_, H_ = 1920, 1080
HOME = np.array([0.40, 0.0, 0.22])
HZ = 480

LOOK = """
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35"
   specular="0.05 0.05 0.05"/><map znear="0.01" shadowclip="3"/></visual>
  <asset><texture name="sky" type="skybox" builtin="gradient" rgb1="0.80 0.84 0.88" rgb2="0.36 0.40 0.46" width="512"
   height="512"/><texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.31 0.33" rgb2="0.28 0.29 0.31"
   width="512" height="512"/><material name="floormat" texture="grid" texrepeat="40 40" reflectance="0"/></asset>
"""


def load():
    x = open(os.path.join(REC, "trained-lat10", "world.xml")).read()
    x2 = open(os.path.join(REC, "expert-lat10", "world.xml")).read()
    assert x == x2, "trained / expert worlds differ"
    x = x.replace('<mujoco model="r2-catch">', '<mujoco model="r2-catch">' + LOOK, 1)
    # floor: drawn 40 m wide (a plane collides as infinite in MuJoCo; render-only: no far edge in frame)
    x = x.replace('<geom name="floor" type="plane" size="6 6 0.1"', '<geom name="floor" type="plane" size="40 40 0.1" '
                  'material="floormat"', 1)
    x = x.replace("<worldbody>", '<worldbody><light name="sun" directional="true" castshadow="true" '
                  'pos="0.5 1.5 4" dir="-0.15 -0.35 -1" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>', 1)
    m = mujoco.MjModel.from_xml_string(x)
    b = m.geom("ball").id
    m.geom_rgba[b] = [1.0, 0.36, 0.04, 1]
    m.geom_matid[b] = -1
    return m


def read(who, seed):
    Z = np.load(os.path.join(REC, f"{who}-lat10", f"seed{seed:04d}.npz"))
    A = Z["t_qpos"]
    return A[:, 0], A[:, 1:], float(Z["credit"]), float(Z["t_rel"])


def _free(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def _basis(az, el):
    a, e = math.radians(az), math.radians(el)
    F = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    R = np.cross(F, [0, 0, 1.0])
    R /= np.linalg.norm(R)
    return F, R, np.cross(R, F)


def fit(points, az, el, fovy, fx=0.88, fy=0.86, min_dist=0.6):
    """Distance + aim so every point projects inside fx of the half width and fy of the half height (render_rt.fit)."""
    P = np.asarray(points, float)
    F, R, U = _basis(az, el)
    ty = math.tan(math.radians(fovy) / 2)
    tx = ty * W_ / H_
    look = 0.5 * (P.min(0) + P.max(0))
    for _ in range(6):
        q = P - look
        r, u, f = q @ R, q @ U, q @ F
        dist = max(min_dist, float(np.max(np.abs(r) / (tx * fx) - f)), float(np.max(np.abs(u) / (ty * fy) - f)))
        z = dist + f
        xr, yu = r / z, u / z
        cx, cy = 0.5 * (xr.max() + xr.min()), 0.5 * (yu.max() + yu.min())
        zc = float(np.median(z))
        look = look + R * cx * zc + U * cy * zc
    q = P - look
    r, u, f = q @ R, q @ U, q @ F
    dist = max(min_dist, float(np.max(np.abs(r) / (tx * fx) - f)), float(np.max(np.abs(u) / (ty * fy) - f)))
    return look, dist


def extent(points, c, fovy):
    F, R, U = _basis(c.azimuth, c.elevation)
    q = np.asarray(points, float) - (np.array(c.lookat) - F * c.distance)
    z = q @ F
    ty = math.tan(math.radians(fovy) / 2)
    tx = ty * W_ / H_
    return float(np.max(np.abs(q @ R) / z) / tx), float(np.max(np.abs(q @ U) / z) / ty)


def event_t(t, q, t_rel):
    """First tick the ball is inside the cup (judge geometry), else its first touch of the cup or table."""
    bp, tp = q[:, 6:9], q[:, 0:3] + HOME
    rel = bp - tp
    rad = np.hypot(rel[:, 0], rel[:, 1])
    inside = (rad < 0.075) & (rel[:, 2] > 0) & (rel[:, 2] < 0.095)
    near = (rad < 0.075 + 0.004 + 0.035 + 0.003) & (rel[:, 2] > -0.038) & (rel[:, 2] < 0.13)
    table = (bp[:, 2] - 0.035 < 0.002) & (bp[:, 0] > -0.3) & (bp[:, 0] < 1.0)
    for mask in (inside, near | table):
        k = np.flatnonzero(mask)
        if len(k):
            return float(t[k[0]])
    return t_rel + 0.8


def paths(who, seed):
    t, q, credit, t_rel = read(who, seed)
    bp, tp = q[:, 6:9], q[:, 0:3] + HOME
    keep = bp[:, 2] > -0.10
    return bp[keep], tp, bp[0]


def main(who, seed, cam, mode, out, fitwho=None, pre=0.4, post=0.8):
    seed = int(seed)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    m = load()
    d = mujoco.MjData(m)
    t, q, credit, t_rel = read(who, seed)
    te = event_t(t, q, t_rel)
    fovy = float(m.vis.global_.fovy)
    if cam == "wide":
        bp, tp, p0 = paths(who, seed)
        pts = [bp, tp, tp + [0, 0, 0.10], tp * [1, 1, 0], [p0 + [0.06, 0, 0.05]]]   # + the table under the cup
        if fitwho:
            bp2, tp2, _ = paths(fitwho, seed)
            pts += [bp2, tp2, tp2 + [0, 0, 0.10], tp2 * [1, 1, 0]]
        pts = np.vstack(pts)
        # 3/4 side view: camera on the -y side, a little toward the cup, ~11 deg above, so the toss crosses the
        # frame from right to left and the cup is the nearer end
        fwd = np.array([0.30, 1.0, -0.20])
        az = math.degrees(math.atan2(fwd[1], fwd[0]))
        el = math.degrees(math.asin(fwd[2] / np.linalg.norm(fwd)))
        look, dist = fit(pts, az, el, fovy)
        camobj = _free(look, dist, az, el)
        ext = extent(bp if not fitwho else np.vstack([bp, bp2]), camobj, fovy)
        print("ball extent in frame (1.0 = frame edge): x %.3f y %.3f" % ext)
    else:
        i = min(len(t) - 1, int(np.searchsorted(t, te)))
        c = q[i, 0:3] + HOME
        k = int(np.searchsorted(t, t_rel)) + 2
        v = (q[k + 1, 6:9] - q[k, 6:9]) * HZ
        az = math.degrees(math.atan2(v[1], v[0])) + 90.0
        camobj = _free(c + np.array([0, 0, 0.05]), 0.80, az, -28.0)
    opt = mujoco.MjvOption()
    if mode == "still":   # QA only: a 4x3 contact sheet (png), never a plate
        rend = mujoco.Renderer(m, H_ // 4, W_ // 4)
        if cam == "close":
            a, b = int(np.searchsorted(t, te - pre)), int(np.searchsorted(t, te + post))
            sel = np.linspace(a, min(b, len(t) - 1), 12).astype(int)
        else:
            sel = np.linspace(0, len(t) - 1, 12).astype(int)
        ims = []
        for i in sel:
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            rend.update_scene(d, camera=camobj, scene_option=opt)
            ims.append(rend.render())
        sheet = np.ascontiguousarray(np.vstack([np.hstack(ims[k:k + 4]) for k in range(0, 12, 4)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                        f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", out], input=sheet.tobytes(), check=True)
        print(out, "frames", [round(float(t[i]), 3) for i in sel])
        sys.stdout.flush()
        os._exit(0)
    if mode == "rt":
        idx = list(range(0, len(t), HZ // 60))           # every 8th tick: real time at 60 fps
    else:
        a, b = int(np.searchsorted(t, te - pre)), int(np.searchsorted(t, te + post))
        idx = list(range(max(0, a), min(len(t), b), 2))  # every 2nd tick (240 Hz) at 60 fps: 0.25x
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    rend = mujoco.Renderer(m, H_, W_)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    for i in idx:
        d.qpos[:] = q[i]
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera=camobj, scene_option=opt)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)
    print(out, len(idx), "frames", "success" if credit > 0 else "failure", "event", round(te, 4), "t", round(float(t[idx[0]]), 3),
          round(float(t[idx[-1]]), 3), "cam", [round(float(x), 3) for x in camobj.lookat], round(camobj.distance, 3),
          round(camobj.azimuth, 1), round(camobj.elevation, 1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:7])
