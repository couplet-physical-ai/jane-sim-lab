"""Render recorded R4-floor (slow) paddle attempts (train4 paddle plates recorder, dyn aa54d79) to single-clip H.264
plates (1920x1080, 60 fps, yuv420p). Worker jh-l13-dyn-demo4.

Replays the RECORDED 500 Hz frames (t, ball xyz, paddle centre xyz, paddle quat wxyz, hits) by setting the three
mocap bodies of the recorder's VISUAL-ONLY world.xml (ball 0, paddle 1, target ring 2 at (target_xy, -0.749)) and
calling mj_forward; nothing is simulated (the physics is the trainer's numpy integrator + the event bounce law;
MuJoCo only draws). Each video frame shows the NEAREST recorded frame (<= 1 ms away); no interpolated states.
No text, no trails, no added graphics, no cuts inside an attempt.

    python render_paddle.py one WHO ATT CAM MODE OUT      WHO: trained | expert   CAM: wide | close
                                                         MODE: rt | slow (0.25x) | still (QA sheet png)
    python render_paddle.py seq WHO A,B,C,.. MODE OUT     back-to-back attempts in recorded order, one fixed wide camera
                                                         (MODE rt | still)

Render-only look (no physics meaning), as render_learned.py: sky gradient, dark grid floor, one shadowing light,
the ball emissive orange. Geometry, positions and sizes are exactly the recorder world's.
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
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo4/parts")
W_, H_ = 1920, 1080

LOOK = """
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35"
   specular="0.05 0.05 0.05"/><map znear="0.01" shadowclip="4"/></visual>
  <asset><texture name="sky2" type="skybox" builtin="gradient" rgb1="0.80 0.84 0.88" rgb2="0.36 0.40 0.46" width="512"
   height="512"/><texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.31 0.33" rgb2="0.28 0.29 0.31"
   width="512" height="512"/><material name="floormat" texture="grid" texrepeat="40 40" reflectance="0"/></asset>
"""


def load():
    x = open(os.path.join(REC, "paddle-s2-trained", "world.xml")).read()
    x2 = open(os.path.join(REC, "paddle-s2-expert", "world.xml")).read()
    assert x == x2, "trained / expert worlds differ"
    x = x.replace('<mujoco model="r4-floor-plates">', '<mujoco model="r4-floor-plates">' + LOOK, 1)
    x = x.replace('<visual><global offwidth="1920" offheight="1080"/></visual>', '', 1)   # the LOOK one replaces it
    x = x.replace('<texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" '
                  'height="32"/>', '', 1)
    x = x.replace('<geom name="floor" type="plane" size="6 6 0.1" pos="0 0 -0.75" material="flo"',
                  '<geom name="floor" type="plane" size="40 40 0.1" pos="0 0 -0.75" material="floormat"', 1)
    x = x.replace('<light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>',
                  '<light name="sun" directional="true" castshadow="true" pos="1 -1.5 4" dir="-0.15 0.35 -1" '
                  'diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>', 1)
    m = mujoco.MjModel.from_xml_string(x)
    gb = m.body_geomadr[m.body("ball").id]
    m.geom_rgba[gb] = [1.0, 0.36, 0.04, 1]
    m.geom_matid[gb] = -1
    return m


def read(who, att):
    Z = np.load(os.path.join(REC, f"paddle-s2-{who}", f"attempt{att:03d}.npz"))
    A = Z["t_ball_paddle_quat_hits"]
    return A, np.asarray(Z["target_xy"], float), float(Z["credit"])


def hit_index(A):
    k = np.flatnonzero(A[:, 11] > 0)
    return int(k[0]) if len(k) else len(A) // 2


def set_state(m, d, row, txy):
    d.mocap_pos[0] = row[1:4]
    d.mocap_pos[1] = row[4:7]
    d.mocap_quat[1] = row[7:11]
    d.mocap_pos[2] = [txy[0], txy[1], -0.749]
    d.mocap_quat[2] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)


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


def fit(points, az, el, fovy, fx=0.86, fy=0.84, min_dist=0.6):
    P = np.asarray(points, float)
    F, R, U = _basis(az, el)
    ty = math.tan(math.radians(fovy) / 2)
    tx = ty * W_ / H_
    look = 0.5 * (P.min(0) + P.max(0))
    for _ in range(8):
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


def ring_pts(txy, r=0.30, n=24):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([txy[0] + r * np.cos(a), txy[1] + r * np.sin(a), np.full(n, -0.749)], 1)


WIDE_FWD = np.array([0.12, 1.0, -0.42])   # from the -y side, ~22 deg down: toss and return cross the frame, ring readable


def wide_cam(As, fovy):
    pts = []
    for A, txy in As:
        pts += [A[:, 1:4], A[:, 4:7], A[:, 4:7] + [0, 0, 0.09], ring_pts(txy)]
    pts = np.vstack(pts)
    az = math.degrees(math.atan2(WIDE_FWD[1], WIDE_FWD[0]))
    el = math.degrees(math.asin(WIDE_FWD[2] / np.linalg.norm(WIDE_FWD)))
    look, dist = fit(pts, az, el, fovy)
    c = _free(look, dist, az, el)
    return c, extent(np.vstack([A[:, 1:4] for A, _ in As]), c, fovy)


def close_cam(A):
    """Centred on the ball at the impact, looking partly onto the paddle face (face readable) and from the -y side."""
    h = hit_index(A)
    q = A[h, 7:11]
    n = np.zeros(3)
    mujoco.mju_rotVecQuat(n, np.array([0, 0, 1.0]), q)
    nh = np.array([n[0], n[1], 0.0])
    nh = nh / (np.linalg.norm(nh) + 1e-9)
    u = 0.55 * nh + np.array([0, -0.85, 0]) + np.array([0, 0, 0.30])
    u /= np.linalg.norm(u)
    F = -u
    az = math.degrees(math.atan2(F[1], F[0]))
    el = math.degrees(math.asin(F[2]))
    c = 0.5 * (A[h, 1:4] + A[h, 4:7])
    return _free(c, 1.05, az, el)


def frames(A, t0, t1, step):
    t = A[:, 0]
    ts = np.arange(t0, t1 + 1e-9, step)
    return [int(np.argmin(np.abs(t - x))) for x in ts]


def encode(m, d, jobs, camobj, out):
    """jobs: list of (A, txy, index list)."""
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    rend = mujoco.Renderer(m, H_, W_)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    nf = 0
    opt = mujoco.MjvOption()
    for A, txy, idx in jobs:
        for i in idx:
            set_state(m, d, A[i], txy)
            rend.update_scene(d, camera=camobj, scene_option=opt)
            ff.stdin.write(rend.render().tobytes())
            nf += 1
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)
    return nf


def still(m, d, jobs, camobj, out):
    rend = mujoco.Renderer(m, H_ // 4, W_ // 4)
    flat = [(A, txy, i) for A, txy, idx in jobs for i in idx]
    sel = np.linspace(0, len(flat) - 1, 12).astype(int)
    ims = []
    for k in sel:
        A, txy, i = flat[k]
        set_state(m, d, A[i], txy)
        rend.update_scene(d, camera=camobj)
        ims.append(rend.render())
    sheet = np.ascontiguousarray(np.vstack([np.hstack(ims[k:k + 4]) for k in range(0, 12, 4)]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", out], input=sheet.tobytes(), check=True)
    return [round(float(flat[k][0][flat[k][2], 0]), 3) for k in sel]


def main(argv):
    m = load()
    d = mujoco.MjData(m)
    fovy = float(m.vis.global_.fovy)
    if argv[0] == "one":
        who, att, cam, mode, out = argv[1], int(argv[2]), argv[3], argv[4], argv[5]
        A, txy, credit = read(who, att)
        h = hit_index(A)
        th = float(A[h, 0])
        if cam == "wide":
            camobj, ext = wide_cam([(A, txy)], fovy)
            print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
            t0, t1 = float(A[0, 0]), float(A[-1, 0])
        else:
            camobj = close_cam(A)
            t0, t1 = max(float(A[0, 0]), th - 0.20), min(float(A[-1, 0]), th + 0.30)
        idx = frames(A, t0, t1, 1 / 60 if mode == "rt" else 1 / 240)
        jobs = [(A, txy, idx)]
    else:
        who, atts, mode, out = argv[1], [int(a) for a in argv[2].split(",")], argv[3], argv[4]
        loaded = [read(who, a) for a in atts]
        camobj, ext = wide_cam([(A, txy) for A, txy, _ in loaded], fovy)
        print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
        jobs = [(A, txy, frames(A, float(A[0, 0]), float(A[-1, 0]), 1 / 60)) for A, txy, _ in loaded]
        th = None
    if mode == "still":
        ts = still(m, d, jobs, camobj, out)
        print(out, "frames at t", ts)
    else:
        nf = encode(m, d, jobs, camobj, out)
        print(out, nf, "frames", "hit t", th, "cam", [round(float(x), 3) for x in camobj.lookat],
              round(camobj.distance, 3), round(camobj.azimuth, 1), round(camobj.elevation, 1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
