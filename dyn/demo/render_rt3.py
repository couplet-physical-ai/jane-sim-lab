"""[jh-l13-dyn-demo9: copy of render_rt2.py for the rt3_* batches (jh-l13-dyn-reflex3: rust:cupcatch@0.5 / rust:trap@0.4,
recorded from the clean worktree of dyn 3231bb0, scratch/jh-l13-dyn/reflex3/wt-repro). Differences from render_rt2: RTDEMO points at
that worktree's demo_a6c8c0e (self-collision world, JH_SELFCOL unset; nq and body tables asserted); MODE 'cont' also
works for the stop (trap) batch (wide trap camera fitted to every attempt); part files in scratch/jh-l13-dyn/demo9/parts.]
[render_rt2 header: jh-l13-dyn-demo6: copy of render_rt.py for the rt2_* batches (jh-l13-dyn-reflex2: rust:cupcatch@0.4 / rust:trap@0.3,
recorded from the clean worktree of dyn ef31eee). Differences: (a) the world is the SELF-COLLISION world of that clean
worktree (wt-repro/runtime/jldyn/demo_a6c8c0e/scene.py, JH_SELFCOL unset), the recorded qpos are applied to that model
(nq asserted); (b) the wide camera's fit also includes the table's near corners and the feet of its near legs, so the
table and its legs are in every wide shot; (c) MODE 'cont': SEED = comma list, one continuous real-time plate of those
attempts back to back with hard cuts between attempts (the resets between attempts are not recorded motion), one wide
camera fitted to all of them.]
Render one attempt of an rt3_* (render_rt2: rt2_*) batch to a single-clip H.264 plate (1920x1080, 60 fps). Replays the RECORDED 240 Hz state
log of that batch's attempt; nothing is re-simulated. No text.

    python render_rt3.py SETDIR SEED CAM MODE OUT.mp4    CAM: wide | close    MODE: rt | slow (0.25x) | cont | still

Framing fix (lob apex): the wide camera keeps the 3/4 direction of the earlier plates but its distance and aim are
fitted to THIS attempt's recorded ball path (release to end, above the floor) and the arm, so every recorded ball
position projects inside 88 % of the frame height and 90 % of its width.
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import json
import math
import os
import subprocess
import sys

import numpy as np

# software GL (llvmpipe) threads per render: 2 renders x 2 = the 4-core cap
os.environ["LP_NUM_THREADS"] = os.environ.get("JH_LP_THREADS", "2")
os.environ.pop("JH_SELFCOL", None)   # the self-collision world (default ON at 3231bb0)
RTDEMO = os.environ.get("DYN_RTDEMO", os.path.join(DYN_ROOT, "runtime/jldyn/demo_a6c8c0e"))
sys.path.insert(0, RTDEMO)
import mujoco   # noqa: E402
import scene    # noqa: E402  (the frozen scene the runtime's tasks load)

W_, H_ = 1920, 1080
DARK_MATS = ("c_9_9_10_255", "c_8_8_8_255", "c_3_3_3_255", "c_5_5_5_255", "c_11_11_11_255")
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo9/parts")


def style(m):
    """Render-only look (as the earlier plates): lab arm links mid-grey, ball bright. No physics change."""
    for i in range(m.nmat):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i)
        if nm in DARK_MATS:
            m.mat_rgba[i] = [0.62, 0.63, 0.66, 1]
            m.mat_specular[i], m.mat_shininess[i] = 0.4, 0.5
        if nm in ("ballmat", "stonemat"):
            m.mat_rgba[i] = [1.0, 0.30, 0.02, 1]
            m.mat_emission[i], m.mat_specular[i], m.mat_shininess[i] = 0.55, 0.7, 0.8


def _free(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def _basis(az, el):
    a, e = math.radians(az), math.radians(el)
    F = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])   # view direction
    R = np.cross(F, [0, 0, 1.0])
    R /= np.linalg.norm(R)
    U = np.cross(R, F)
    return F, R, U


def fit(points, az, el, fovy, fx=0.90, fy=0.88, min_dist=0.6):
    """Distance + aim so every point projects inside fx of the half width and fy of the half height."""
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
        xr, yu = r / z, u / z                     # tangent-plane coords
        cx, cy = 0.5 * (xr.max() + xr.min()), 0.5 * (yu.max() + yu.min())
        zc = float(np.median(z))
        look = look + R * cx * zc + U * cy * zc   # re-centre
    q = P - look
    r, u, f = q @ R, q @ U, q @ F
    dist = max(min_dist, float(np.max(np.abs(r) / (tx * fx) - f)), float(np.max(np.abs(u) / (ty * fy) - f)))
    return look, dist


def extent(points, c, fovy):
    """Largest |x|, |y| of the points on the image, as a fraction of the half width / half height."""
    F, R, U = _basis(c.azimuth, c.elevation)
    q = np.asarray(points, float) - (np.array(c.lookat) - F * c.distance)
    z = q @ F
    ty = math.tan(math.radians(fovy) / 2)
    tx = ty * W_ / H_
    return float(np.max(np.abs(q @ R) / z) / tx), float(np.max(np.abs(q @ U) / z) / ty)


def table_pts(task):
    """Near tabletop corners + near leg feet (for the wide fit): the table and its legs stay in the wide shots."""
    x0, x1 = scene.TABLE_CX - scene.TABLE_HALF[0], scene.TABLE_CX + scene.TABLE_HALF[0]
    yn = -scene.TABLE_HALF[1]
    if task == "trap":   # camera on the +x / -y side
        return [[x1, yn, scene.TABLE_Z], [x1, -yn, scene.TABLE_Z], [x0, yn, scene.TABLE_Z], [x1 - 0.05, yn + 0.05, 0.0]]
    return [[x0, yn, scene.TABLE_Z], [x1, yn, scene.TABLE_Z], [x0 + 0.05, yn + 0.05, 0.0], [x1 - 0.05, yn + 0.05, 0.0]]


def main(setdir, seed, cam, mode, out, pre=0.4, post=0.8):
    if mode == "cont":
        return cont(setdir, seed, out)
    if mode != "still" and os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    seed = int(seed)
    S = json.load(open(os.path.join(setdir, "summary.json")))
    task = S["summary"]["task"]
    r = next(a for a in S["attempts"] if a["seed"] == seed)
    Z = np.load(os.path.join(setdir, f"s{seed:04d}.npz"))
    F, hz = Z["frames"], int(Z["log_hz"])
    m = scene.load("trap" if task == "trap" else "catch", 1.0 / S["summary"]["physics_hz"])
    assert F.shape[1] == m.nq and Z["body_pos"].shape == m.body_pos.shape, (F.shape, m.nq)
    m.body_pos[:] = Z["body_pos"]
    m.body_quat[:] = Z["body_quat"]
    d = mujoco.MjData(m)
    style(m)
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    if task == "trap":
        te = r["first_touch_t"]
        if te is None:
            te = 1.0
        tool = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, scene.ARM + "hand_tcp")
    else:
        te = r["first_inside_t"] if r["first_inside_t"] is not None else r["first_touch_t"]
        if te is None:
            te = r["launch"]["release"] + r["launch"]["T"]
        tool = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cup_center")
    # recorded ball and tool paths (for framing only)
    links = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{scene.ARM}link{i}") for i in range(1, 7)]
    bp, tp, ap = [], [], []
    for i in range(0, len(F), 4):
        d.qpos[:] = F[i]
        mujoco.mj_kinematics(m, d)
        bp.append(d.xpos[ball].copy())
        tp.append(d.site_xpos[tool].copy())
        ap.extend(d.xpos[b].copy() for b in links)
    bp, tp, ap = np.array(bp), np.array(tp), np.array(ap)
    fovy = float(m.vis.global_.fovy)
    if cam == "wide":
        if task == "trap":
            keep = (bp[:, 2] > scene.TABLE_Z - 0.05) & (np.abs(bp[:, 1]) < 0.75) & (bp[:, 0] < 1.05)
            # the earlier trap plates' 3/4 direction; distance + aim fitted to this attempt's ball path and the arm
            pts = np.vstack([bp[keep], tp, ap, ap + [0, 0, 0.08], table_pts(task)])
            look, dist = fit(pts, 128.0, -32.0, fovy, fx=0.85, fy=0.85, min_dist=1.0)
            camobj = _free(look, dist, 128.0, -32.0)
            pts = bp[keep]
        else:
            p0 = np.array(r["launch"]["p0"])
            keep = bp[:, 2] > scene.TABLE_Z - 0.10
            pts = np.vstack([bp[keep], tp, ap, [p0 + [0.12, 0, 0]], [[p0[0], p0[1], scene.TABLE_Z]], table_pts(task)])
            # the earlier plates' low 3/4 direction from the arm's front-left
            x0, x1 = -0.20, p0[0] + 0.12
            fwd = np.array([0.75, 0.95 * (x1 - x0), 0.20])
            az = math.degrees(math.atan2(fwd[1], fwd[0]))
            el = math.degrees(math.asin(fwd[2] / np.linalg.norm(fwd)))   # low camera, looking slightly up
            look, dist = fit(pts, az, el, fovy)
            camobj = _free(look, dist, az, el)
            pts = bp[keep]
        ext = extent(pts, camobj, fovy)
        print("ball extent in frame (1.0 = frame edge): x %.3f y %.3f" % ext)
    else:
        d.qpos[:] = F[min(len(F) - 1, int(te * hz))]
        mujoco.mj_forward(m, d)
        if task == "trap":
            camobj = _free(d.xpos[ball].copy(), 0.70, 140.0, -28.0)
        else:
            c = d.site_xpos[tool].copy()
            v = np.array(r["launch"]["v0"])
            az = math.degrees(math.atan2(v[1], v[0])) + 90.0
            camobj = _free(c + np.array([0, 0, 0.02]), 0.85, az, -30.0)
    if mode == "still":   # QA only: a contact sheet of 6 frames, never a plate
        rend = mujoco.Renderer(m, H_ // 4, W_ // 4)
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        ims = []
        for i in np.linspace(0, len(F) - 1, 12).astype(int):
            d.qpos[:] = F[i]
            mujoco.mj_forward(m, d)
            rend.update_scene(d, camera=camobj, scene_option=opt)
            ims.append(rend.render())
        sheet = np.vstack([np.hstack(ims[k:k + 4]) for k in range(0, 12, 4)])
        with open(out, "wb") as fh:   # binary PPM (no imaging library in the venv)
            fh.write(b"P6 %d %d 255\n" % (sheet.shape[1], sheet.shape[0]))
            fh.write(np.ascontiguousarray(sheet).tobytes())
        print(out, "cam", list(camobj.lookat), camobj.distance, camobj.azimuth, camobj.elevation)
        sys.stdout.flush()
        os._exit(0)
    if mode == "rt":
        idx = list(range(0, len(F), hz // 60))
    else:
        a, b = max(0, int((te - pre) * hz)), min(len(F), int((te + post) * hz))
        idx = list(range(a, b))
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    rend = mujoco.Renderer(m, H_, W_)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    for i in idx:
        d.qpos[:] = F[i]
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera=camobj, scene_option=opt)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)      # complete plates only ever appear in the plates dir
    print(out, len(idx), "frames", "success" if r["success"] else "failure", "event", te,
          "cam", [round(float(x), 3) for x in camobj.lookat], round(camobj.distance, 3), camobj.azimuth, camobj.elevation)
    sys.stdout.flush()
    os._exit(0)


def cont(setdir, seeds, out):
    """One continuous real-time plate: the listed attempts back to back, hard cuts between attempts, one wide camera
    fitted to every attempt's ball path, arm and the table."""
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    seeds = [int(x) for x in seeds.split(",")]
    S = json.load(open(os.path.join(setdir, "summary.json")))
    task = S["summary"]["task"]
    m = scene.load("trap" if task == "trap" else "catch", 1.0 / S["summary"]["physics_hz"])
    d = mujoco.MjData(m)
    style(m)
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    tool = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, scene.ARM + "hand_tcp" if task == "trap" else "cup_center")
    links = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{scene.ARM}link{i}") for i in range(1, 7)]
    recs, allp, p0s = [], [], []
    for sd in seeds:
        r = next(a for a in S["attempts"] if a["seed"] == sd)
        Z = np.load(os.path.join(setdir, f"s{sd:04d}.npz"))
        F, hz = Z["frames"], int(Z["log_hz"])
        assert F.shape[1] == m.nq and Z["body_pos"].shape == m.body_pos.shape
        m.body_pos[:] = Z["body_pos"]
        m.body_quat[:] = Z["body_quat"]
        bp, tp, ap = [], [], []
        for i in range(0, len(F), 4):
            d.qpos[:] = F[i]
            mujoco.mj_kinematics(m, d)
            bp.append(d.xpos[ball].copy()); tp.append(d.site_xpos[tool].copy())
            ap.extend(d.xpos[b].copy() for b in links)
        bp = np.array(bp)
        if task == "trap":
            keep = (bp[:, 2] > scene.TABLE_Z - 0.05) & (np.abs(bp[:, 1]) < 0.75) & (bp[:, 0] < 1.05)
            allp.append(np.vstack([bp[keep], tp, ap, np.array(ap) + [0, 0, 0.08]]))
        else:
            p0 = np.array(r["launch"]["p0"])
            allp.append(np.vstack([bp[bp[:, 2] > scene.TABLE_Z - 0.10], tp, ap, [p0 + [0.12, 0, 0]], [[p0[0], p0[1], scene.TABLE_Z]]]))
            p0s.append(p0[0])
        recs.append((r, Z))
    pts = np.vstack(allp + [np.array(table_pts(task))])
    fovy = float(m.vis.global_.fovy)
    if task == "trap":   # the single-attempt trap wide camera's direction, fitted to every attempt
        az, el = 128.0, -32.0
        look, dist = fit(pts, az, el, fovy, fx=0.85, fy=0.85, min_dist=1.0)
    else:
        x0, x1 = -0.20, max(p0s) + 0.12
        fwd = np.array([0.75, 0.95 * (x1 - x0), 0.20])
        az = math.degrees(math.atan2(fwd[1], fwd[0]))
        el = math.degrees(math.asin(fwd[2] / np.linalg.norm(fwd)))
        look, dist = fit(pts, az, el, fovy)
    camobj = _free(look, dist, az, el)
    print("ball extent in frame (all attempts): x %.3f y %.3f" % extent(np.vstack(allp), camobj, fovy))
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    rend = mujoco.Renderer(m, H_, W_)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    n = 0
    cuts = []
    for r, Z in recs:
        F, hz = Z["frames"], int(Z["log_hz"])
        m.body_pos[:] = Z["body_pos"]
        m.body_quat[:] = Z["body_quat"]
        cuts.append(round(n / 60.0, 3))
        for i in range(0, len(F), hz // 60):
            d.qpos[:] = F[i]
            mujoco.mj_forward(m, d)
            rend.update_scene(d, camera=camobj, scene_option=opt)
            ff.stdin.write(rend.render().tobytes())
            n += 1
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)
    print(out, n, "frames; attempts start at (s):", cuts, "outcomes", ["success" if r["success"] else "failure" for r, _ in recs],
          "cam", [round(float(x), 3) for x in camobj.lookat], round(camobj.distance, 3), camobj.azimuth, camobj.elevation)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:6])
