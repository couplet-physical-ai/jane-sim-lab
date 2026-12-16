"""Render one recorded episode to a single-clip H.264 plate (1920x1080, 60 fps). No text, no cuts, no concatenation.

    python render.py TASK SEED CAM MODE OUT.mp4     MODE: rt (real time, the whole take) | slow (0.25x around the event)

The episode is re-simulated deterministically from its seed (same code, same machine) with a 240 Hz state log; the
renderer only replays logged states.
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

import scene

W_, H_ = 1920, 1080
# camera framing (render only). wide: fixed per task; close: aimed at this episode's event point.
WIDE = {"catch": dict(lookat=[1.12, 0.0, 1.08], dae=(2.35, 90.0, -6.0)),
        "trap": dict(lookat=[0.38, 0.05, 0.80], dae=(1.45, 128.0, -32.0))}
CLOSE = {"catch": dict(off=[0.0, 0, -0.02], dae=(0.80, 150.0, -36.0)),
         "trap": dict(off=[0, 0, 0.0], dae=(0.70, 140.0, -28.0))}
# legibility only (no physics change): the lab arm's near-black anodized links rendered mid-grey; the ball bright,
# slightly emissive so it reads in flight at 1080p
DARK_MATS = ("c_9_9_10_255", "c_8_8_8_255", "c_3_3_3_255", "c_5_5_5_255", "c_11_11_11_255")


def wide_frame(task, r):
    """catch: a low 3/4 view from the arm's front-left, nearer the arm, so arm, flight and launcher fill the width."""
    if task != "catch":
        return WIDE[task]
    p0 = np.array(r["launch"]["p0"])
    x0, x1 = -0.20, p0[0] + 0.12                     # arm base .. launcher
    look = np.array([0.5 * (x0 + x1), 0.0, 1.12])
    cam = np.array([look[0] - 0.75, -0.95 * (x1 - x0), 0.92])
    # high arcs: lift the aim point and pull back so the apex stays in frame
    v0 = np.array(r["launch"]["v0"])
    apex = p0[2] + max(v0[2], 0.0) ** 2 / (2 * 9.81)
    top, bot = apex + 0.10, 0.70
    if top > look[2] + 0.55:
        look[2] = 0.5 * (top + bot)
        need = 0.5 * (top - bot) / math.tan(math.radians(20)) / 0.92
        off = cam - look
        off[2] = -0.20
        cam = look + off * min(1.35, max(1.0, need / float(np.linalg.norm(off))))   # keep the arm >= 1/4 frame
    fwd = look - cam
    dist = float(np.linalg.norm(fwd))
    az = math.degrees(math.atan2(fwd[1], fwd[0]))
    el = math.degrees(math.asin(fwd[2] / dist))
    return dict(lookat=look.tolist(), dae=(dist, az, el))


def _free(lookat, dae):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dae
    return c


def style(m, r):
    """Render-only look (no physics change): launcher at this episode's pose, lab arm links lighter, ball bright."""
    if "launcher_pose" in r:
        lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "launcher")
        m.body_pos[lb], m.body_quat[lb], m.body_pos[lb + 1] = r["launcher_pose"]
    for i in range(m.nmat):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i)
        if nm in DARK_MATS:
            m.mat_rgba[i] = [0.62, 0.63, 0.66, 1]
            m.mat_specular[i], m.mat_shininess[i] = 0.4, 0.5
        if nm in ("ballmat", "stonemat"):
            m.mat_rgba[i] = [1.0, 0.30, 0.02, 1]
            m.mat_emission[i], m.mat_specular[i], m.mat_shininess[i] = 0.55, 0.7, 0.8


def OPT():
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    return opt


def camera(m, d, r, F, cam, task="catch", hz=240):
    if cam == "wide":
        return _free(**wide_frame(task, r))
    te = r["t_event"] if r["t_event"] is not None else 1.0
    d.qpos[:] = F[min(len(F) - 1, int(te * hz))]
    mujoco.mj_forward(m, d)
    if task == "catch":
        # side-on to the ball's path, a little above the rim, centred on the cup at the catch: the ball enters the cup
        c = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cup_center")].copy()
        v = np.array(r["launch"]["v0"])
        az = math.degrees(math.atan2(v[1], v[0])) + 90.0
        return _free(c + np.array([0, 0, 0.02]), (0.85, az, -30.0))
    return _free(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")] + np.array(CLOSE[task]["off"]),
                 CLOSE[task]["dae"])


def main(task, seed, cam, mode, out, pre=0.4, post=0.8):
    mod = __import__(task)
    r = mod.run(int(seed), log=True)
    task = getattr(mod, "SCENE", task)     # icatch / bcatch share the catch scene and framing
    m = scene.load(task, mod.DT)
    d = mujoco.MjData(m)
    style(m, r)
    F = r["frames"]
    hz = mod.LOG_HZ
    if mode == "rt":
        idx = list(range(0, len(F), hz // 60))
    else:
        te = r["t_event"] if r["t_event"] is not None else 1.0
        a, b = max(0, int((te - pre) * hz)), min(len(F), int((te + post) * hz))
        idx = list(range(a, b))
    tmp = os.path.join(os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo/parts"), os.path.basename(out) + ".part.mp4")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    rend = mujoco.Renderer(m, H_, W_)
    opt = OPT()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}",
                           "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-threads", "1",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", tmp],
                          stdin=subprocess.PIPE)
    camobj = camera(m, d, r, F, cam, task, hz)
    for i in idx:
        d.qpos[:] = F[i]
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera=camobj, scene_option=opt)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        os.replace(tmp, out)      # complete plates only ever appear in the plates dir
    print(out, len(idx), "frames", "success" if r["success"] else "failure")
    os._exit(0)   # skip the EGL teardown noise


if __name__ == "__main__":
    main(*sys.argv[1:6])
