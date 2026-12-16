"""v2 of render_learned.py (learned_cup_v2_* plates): the SAME recorded states, seeds and cameras, plus RENDER-ONLY
dressing that depicts the model and nothing more:
  - the stand-in 3-axis Cartesian stage drawn as plain grey parts on its own three slide bodies: a fixed x rail on
    the table (y = -0.62 m), an x carriage + a y beam riding on stage_x, a y carriage + a z sleeve riding on stage_y,
    and a z rod under the cup riding on stage_z, so the recorded x / y / z offsets visibly carry the cup;
  - a plain launcher tube (+ post to the floor) at the recorded release point, along the recorded release
    direction; the ball is hidden until its recorded release tick (it is held at the release point until then);
  - the cup drawn solid (a round wall mesh at the collision staves' outer / inner radius 83 / 75 mm and height + a round floor); the collision
    staves are hidden. No geom here has contacts and nothing is stepped, so the replay is unchanged.
The stage parts have no modelled structure or mass: the physics model is three slide joints with 0.25 kg carriages.

Original docstring:
Render one attempt of the recorded LEARNED / expert R2 cup-catch batches (export/r2_runtime.py --record: deadline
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
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo3b/parts")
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


GREY = 'rgba="0.55 0.56 0.58 1"'
DARK = 'rgba="0.38 0.39 0.41 1"'
NOC = 'contype="0" conaffinity="0" mass="0"'
YR = -0.62          # x rail line on the table (camera side, clear of every plated ball path)
Z0 = -HOME[2]       # table top (z = 0) in the stage bodies' frames


def dressing():
    """Render-only stage parts, keyed by the body they ride on."""
    rail = (f'<geom name="v_xrail" type="box" size="0.50 0.025 0.012" pos="0.45 {YR} 0.012" {GREY} {NOC}/>'
            f'<geom name="v_xrail_end0" type="box" size="0.02 0.04 0.025" pos="-0.07 {YR} 0.025" {DARK} {NOC}/>'
            f'<geom name="v_xrail_end1" type="box" size="0.02 0.04 0.025" pos="0.97 {YR} 0.025" {DARK} {NOC}/>')
    # on stage_x (moves with x): carriage on the rail + the y beam across to the cup's side
    sx = (f'<geom name="v_xcar" type="box" size="0.06 0.045 0.02" pos="0 {YR} {Z0 + 0.044:.4f}" {DARK} {NOC}/>'
          f'<geom name="v_ybeam" type="box" size="0.022 0.49 0.012" pos="0 {YR + 0.47:.4f} {Z0 + 0.076:.4f}" {GREY} {NOC}/>')
    # on stage_y (moves with x, y): carriage on the beam + the z sleeve
    sy = (f'<geom name="v_ycar" type="box" size="0.045 0.045 0.016" pos="0 0 {Z0 + 0.104:.4f}" {DARK} {NOC}/>'
          f'<geom name="v_zsleeve" type="cylinder" size="0.022 0.025" pos="0 0 {Z0 + 0.145:.4f}" {GREY} {NOC}/>')
    # on stage_z (moves with x, y, z): the rod from the sleeve up to the cup's floor
    sz = f'<geom name="v_zrod" type="cylinder" size="0.013 0.05" pos="0 0 -0.055" {GREY} {NOC}/>'
    return rail, sx, sy, sz


def cup_mesh(n=96, ro=0.083, ri=0.075, z0=0.005, z1=0.095):
    """A closed annular wall (outer, rim, inner, bottom ring), same outer / inner radius and height as the staves."""
    V, F = [], []
    for k in range(n):
        a = 2 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        V += [(ro * c, ro * s, z0), (ro * c, ro * s, z1), (ri * c, ri * s, z1), (ri * c, ri * s, z0)]
    for k in range(n):
        i, j = 4 * k, 4 * ((k + 1) % n)
        for p in range(4):
            q = (p + 1) % 4
            F += [(i + p, j + p, j + q), (i + p, j + q, i + q)]
    v = " ".join(f"{x:.5f}" for p in V for x in p)
    f = " ".join(str(x) for t in F for x in t)
    return f'<asset><mesh name="v_cupwall" vertex="{v}" face="{f}"/></asset>'


def solid_cup():
    return (f'<geom name="v_cupfloor" type="cylinder" size="0.079 0.005" pos="0 0 0" rgba=".2 .4 .8 1" {NOC}/>'
            f'<geom name="v_cupwall" type="mesh" mesh="v_cupwall" rgba=".2 .4 .8 1" {NOC}/>')


def launcher(p0, v0):
    u = np.asarray(v0, float) / np.linalg.norm(v0)
    p0 = np.asarray(p0, float)
    a, b = p0 - u * 0.24, p0 - u * 0.045            # tube: mouth 45 mm behind the ball's centre
    c = 0.5 * (a + b)
    f = lambda v: " ".join(f"{x:.4f}" for x in v)   # noqa: E731
    return (f'<geom name="v_tube" type="cylinder" fromto="{f(a)} {f(b)}" size="0.046" {DARK} {NOC}/>'
            f'<geom name="v_post" type="cylinder" fromto="{f(c)} {c[0]:.4f} {c[1]:.4f} -0.75" size="0.014" {GREY} {NOC}/>'
            f'<geom name="v_base" type="cylinder" fromto="{c[0]:.4f} {c[1]:.4f} -0.75 {c[0]:.4f} {c[1]:.4f} -0.735" '
            f'size="0.09" {DARK} {NOC}/>')


def load(who=None, seed=None):
    x = open(os.path.join(REC, "trained-lat10", "world.xml")).read()
    x2 = open(os.path.join(REC, "expert-lat10", "world.xml")).read()
    assert x == x2, "trained / expert worlds differ"
    x = x.replace('<mujoco model="r2-catch">', '<mujoco model="r2-catch">' + LOOK + cup_mesh(), 1)
    # floor: drawn 40 m wide (a plane collides as infinite in MuJoCo; render-only: no far edge in frame)
    x = x.replace('<geom name="floor" type="plane" size="6 6 0.1"', '<geom name="floor" type="plane" size="40 40 0.1" '
                  'material="floormat"', 1)
    x = x.replace("<worldbody>", '<worldbody><light name="sun" directional="true" castshadow="true" '
                  'pos="0.5 1.5 4" dir="-0.15 -0.35 -1" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>', 1)
    rail, sx, sy, sz = dressing()
    t, q, _, t_rel = read(who, int(seed))
    k = int(np.searchsorted(t, t_rel)) + 2
    v0 = (q[k + 1, 6:9] - q[k, 6:9]) * HZ
    x = x.replace('<body name="stage" pos="0.4 0.0 0.22">', rail + launcher(q[0, 6:9], v0) +
                  '<body name="stage" pos="0.4 0.0 0.22">', 1)
    for tag, extra in (('<joint name="sx" type="slide" axis="1 0 0" armature="0.01"/>', sx),
                       ('<joint name="sy" type="slide" axis="0 1 0" armature="0.01"/>', sy),
                       ('<joint name="sz" type="slide" axis="0 0 1" armature="0.01"/>', sz),
                       ('<body name="tool_body" gravcomp="1">', solid_cup())):
        assert x.count(tag) == 1, tag
        x = x.replace(tag, tag + extra, 1)
    m = mujoco.MjModel.from_xml_string(x)
    b = m.geom("ball").id
    m.geom_rgba[b] = [1.0, 0.36, 0.04, 1]
    m.geom_matid[b] = -1
    for i in range(m.ngeom):   # the collision cup (slatted staves + square floors): hidden, group 3
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm in ("tool", "tool2") or (nm.startswith("wall") and nm[4:].isdigit()):
            m.geom_group[i] = 3
    return m


def ball_shown(m, on):
    m.geom_group[m.geom("ball").id] = 0 if on else 3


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
    m = load(who, seed)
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
            ball_shown(m, t[i] >= t_rel)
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
        ball_shown(m, t[i] >= t_rel)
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
