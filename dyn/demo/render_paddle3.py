"""learned_paddle3_* plates: replay jh-l13-dyn-demo8's recordings of the paddle MID / FAST cards (training-loop.md
7.11.2: midv3-s2 / fastv3-s2 DAgger warm starts, DYN_PADDLE_HIST=24 DYN_PADDLE_ACCFIT=1, recorded with
tools/paddle_record.py from the clean worktree of dyn 5ae909b) to single-clip H.264 plates (1920x1080, 60 fps,
yuv420p). Worker jh-l13-dyn-demo8. Copied from render_paddle2.py (demo5; unchanged dressing / cameras), with the
paddle drawn as the PHYSICS paddle (render_keepup.py, demo7: face top = the event-law plane, 4 mm slab below it,
handle flush underneath) and the ball-face / rim / ball-handle checks added to `check`.

Replays the RECORDED 500 Hz frames (key t_ball_paddle_quat_hits_stage: t, ball xyz, paddle centre xyz, paddle quat
wxyz, hits, stage x / y / z offsets from its home (0.30, 0, 0.30)) by setting mocap bodies of the recorder's
VISUAL-ONLY world.xml and calling mj_forward; nothing is simulated. Each video frame shows the NEAREST recorded frame
(<= 1 ms away); no interpolated states. No text, no trails, no added graphics, no cuts inside an attempt.

RENDER-ONLY DRESSING (no geom has contacts, nothing is stepped; the replay is unchanged):
  - the stand-in 3-axis Cartesian stage as plain grey parts placed from the RECORDED stage offsets: a fixed x rail on
    the table top (y = -0.62 m), an x carriage on it at x = paddle x - 0.15 m with a y beam across the table, a y
    carriage on the beam at y = paddle y - 0.16 m with an x bracket to the z rod, and a vertical z rod up to a wrist
    knob fixed in the stage frame at paddle centre + (0, -0.16, -0.004) (just past the 0.12 m handle's reach); a
    short wrist link joins the knob to the handle end as the recorded quaternion turns it (the attitude servos are not
    modelled as a mechanism);
  - a plain launcher tube (+ post and foot on the floor) behind the recorded release point, along the recorded first
    flight direction (the ball rests at the tube mouth until its recorded release).
The stage in the physics is three slide axes + attitude servos with no geometry; these parts have no modelled shape
or mass.

    python render_paddle2.py one SET ATT CAM MODE OUT    SET: slow-trained | slow-expert | mid-trained | mid-fail
                                                        CAM: wide | close   MODE: rt | slow (0.25x) | still (QA png)
    python render_paddle2.py seq SET A,B,C,.. MODE OUT   back-to-back attempts, one fixed wide camera (MODE rt | still)
    python render_paddle2.py check SET [OUT.json]        contact check of every recording of SET (+ the dressing)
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

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco   # noqa: E402

REC = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo8/rec")
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo8/parts")
SETS = {"mid-trained": "midv3-s2-trained", "mid-expert": "midv3-s2-expert",
        "fast-trained": "fastv3-s2-trained", "fast-expert": "fastv3-s2-expert"}
W_, H_ = 1920, 1080
HOME = np.array([0.30, 0.0, 0.30])
TABLE_X, TABLE_Y, TABLE_TOP, FLOOR = (-0.30, 1.00), (-0.80, 0.80), 0.0, -0.75
R_DISC, HT_DISC, R_HANDLE, R_BALL = 0.075, 0.002, 0.012, 0.02
# Drawn paddle = the physics paddle (as render_keepup.py): the event law puts the ball on the face PLANE through the
# recorded centre and the judge's table check uses 4 mm below it, so the disc is the slab [-4 mm, 0] and the handle runs
# flush underneath (axis 16 mm below the plane, radius 12 mm). The recorder's world.xml centres an 8 mm disc on the
# plane (a ball on the face would be drawn 4 mm into it): replaced here.
D_OFF = -0.002
H_BASE = np.array([0.0, 0.0, -0.016])
H_TIP = np.array([0.0, -0.12, -0.016])     # handle end in the paddle frame

LOOK = """
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35"
   specular="0.05 0.05 0.05"/><map znear="0.01" shadowclip="4"/></visual>
  <asset><texture name="sky2" type="skybox" builtin="gradient" rgb1="0.80 0.84 0.88" rgb2="0.36 0.40 0.46" width="512"
   height="512"/><texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.31 0.33" rgb2="0.28 0.29 0.31"
   width="512" height="512"/><material name="floormat" texture="grid" texrepeat="40 40" reflectance="0"/></asset>
"""

GREY = 'rgba="0.55 0.56 0.58 1"'
DARK = 'rgba="0.38 0.39 0.41 1"'
NOC = 'contype="0" conaffinity="0"'
YR = -0.62            # x rail line on the table top
DXC = -0.15           # x carriage / y beam sit 0.15 m behind the paddle centre in x
DYC = -0.16           # y carriage / z rod / wrist knob sit 0.16 m to -y of the paddle centre (past the 0.12 m handle)
# heights above the table top (z = 0): rail 0-12 mm, x carriage 12-30, y beam 30-44, y carriage + bracket 44-58, rod 58-
Z_RAIL, Z_XCAR, Z_BEAM, Z_YCAR = (0.0, 0.012), (0.012, 0.030), (0.030, 0.044), (0.044, 0.058)
R_KNOB = 0.014
BEAM_Y = (-0.66, 0.22)
STAGE_GEOMS = ["v_xrail", "v_xrail_end0", "v_xrail_end1", "v_xcar", "v_ybeam", "v_ycar", "v_bracket", "v_zrod",
               "v_knob", "v_wrist"]
LAUNCH_GEOMS = ["v_tube", "v_post", "v_base"]


def _f(v):
    return " ".join(f"{x:.4f}" for x in v)


def dressing_xml(p0, v0):
    u = np.asarray(v0, float) / np.linalg.norm(v0)
    p0 = np.asarray(p0, float)
    a, b = p0 - u * 0.22, p0 - u * 0.025            # tube: mouth 25 mm behind the ball's centre (ball r 20 mm)
    c = 0.5 * (a + b)
    zc = lambda z: 0.5 * (z[0] + z[1])              # noqa: E731
    hz = lambda z: 0.5 * (z[1] - z[0])              # noqa: E731
    fixed = (f'<geom name="v_xrail" type="box" size="0.50 0.025 {hz(Z_RAIL)}" pos="0.49 {YR} {zc(Z_RAIL)}" {GREY} {NOC}/>'
             f'<geom name="v_xrail_end0" type="box" size="0.012 0.035 0.018" pos="-0.024 {YR} 0.018" {DARK} {NOC}/>'
             f'<geom name="v_xrail_end1" type="box" size="0.012 0.035 0.018" pos="0.983 {YR} 0.018" {DARK} {NOC}/>'
             f'<geom name="v_tube" type="cylinder" fromto="{_f(a)} {_f(b)}" size="0.040" {DARK} {NOC}/>'
             f'<geom name="v_post" type="cylinder" fromto="{_f(c)} {c[0]:.4f} {c[1]:.4f} -0.735" size="0.014" {GREY} {NOC}/>'
             f'<geom name="v_base" type="cylinder" fromto="{c[0]:.4f} {c[1]:.4f} -0.75 {c[0]:.4f} {c[1]:.4f} -0.735" '
             f'size="0.09" {DARK} {NOC}/>')
    by = 0.5 * (BEAM_Y[0] + BEAM_Y[1])
    bodies = (
        # x carriage body: at (x_c, YR, 0); carries the y beam
        f'<body name="v_sx" mocap="true" pos="0 {YR} 0">'
        f'<geom name="v_xcar" type="box" size="0.06 0.04 {hz(Z_XCAR)}" pos="0 0 {zc(Z_XCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_ybeam" type="box" size="0.022 {0.5 * (BEAM_Y[1] - BEAM_Y[0]):.4f} {hz(Z_BEAM)}" '
        f'pos="0 {by - YR:.4f} {zc(Z_BEAM)}" {GREY} {NOC}/></body>'
        # y carriage body: at (x_c, y_c, 0); carriage on the beam + bracket in +x to the rod
        f'<body name="v_sy" mocap="true" pos="0 0 0">'
        f'<geom name="v_ycar" type="box" size="0.04 0.032 {hz(Z_YCAR)}" pos="0 0 {zc(Z_YCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_bracket" type="box" size="{-DXC / 2 + 0.012:.4f} 0.012 {hz(Z_YCAR)}" '
        f'pos="{-DXC / 2:.4f} 0 {zc(Z_YCAR)}" {DARK} {NOC}/></body>'
        # rod / knob / wrist link: per-frame length and pose
        f'<body name="v_rodb" mocap="true"><geom name="v_zrod" type="cylinder" size="0.011 0.02" {GREY} {NOC}/></body>'
        f'<body name="v_knobb" mocap="true"><geom name="v_knob" type="sphere" size="{R_KNOB}" {DARK} {NOC}/></body>'
        f'<body name="v_wristb" mocap="true"><geom name="v_wrist" type="capsule" size="0.009 0.02" {DARK} {NOC}/></body>')
    return fixed + bodies


def read(st, att):
    Z = np.load(os.path.join(REC, SETS[st], f"attempt{att:03d}.npz"))
    A = Z["t_ball_paddle_quat_hits_stage"]
    return A, np.asarray(Z["target_xy"], float), float(Z["credit"]), bool(Z["paddle_table_touch"])


def atts(st):
    d = os.path.join(REC, SETS[st])
    return sorted(int(f[7:10]) for f in os.listdir(d) if f.startswith("attempt") and f.endswith(".npz"))


def release(A):
    """Release point (first frame) and first flight direction (first frames where the ball moves)."""
    p = A[:, 1:4]
    mv = np.flatnonzero(np.linalg.norm(p - p[0], axis=1) > 1e-4)
    k = int(mv[0]) if len(mv) else 1
    v = p[min(k + 3, len(p) - 1)] - p[max(k - 1, 0)]
    return p[0], v, float(A[max(k - 1, 0), 0])


def load(st, A):
    x = open(os.path.join(REC, SETS[st], "world.xml")).read()
    for other in SETS.values():
        assert open(os.path.join(REC, other, "world.xml")).read() == x, "paddle2 worlds differ"
    x = x.replace('<mujoco model="r4-floor-plates">', '<mujoco model="r4-floor-plates">' + LOOK, 1)
    x = x.replace('<visual><global offwidth="1920" offheight="1080"/></visual>', '', 1)
    x = x.replace('<texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" '
                  'height="32"/>', '', 1)
    x = x.replace('<geom name="floor" type="plane" size="6 6 0.1" pos="0 0 -0.75" material="flo"',
                  '<geom name="floor" type="plane" size="40 40 0.1" pos="0 0 -0.75" material="floormat"', 1)
    x = x.replace('<light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>',
                  '<light name="sun" directional="true" castshadow="true" pos="1 -1.5 4" dir="-0.15 0.35 -1" '
                  'diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>', 1)
    for tag in ('<geom name="floor"', '<geom name="table"', '<body name="ball"', '<body name="paddle"',
                '<body name="target"'):
        assert x.count(tag) == 1, tag
    p0, v0, _ = release(A)
    x = x.replace('<body name="ball"', dressing_xml(p0, v0) + '<body name="ball"', 1)
    # name the paddle geoms (disc, handle) and the ball for the checks
    for old, new in (('<geom type="cylinder" size="0.075 0.004"',
                      '<geom name="disc" type="cylinder" size="0.075 0.002" pos="0 0 -0.002"'),
                     ('<geom type="capsule" fromto="0 0 -0.004 0 -0.12 -0.004"',
                      '<geom name="handle" type="capsule" fromto="0 0 -0.016 0 -0.12 -0.016"')):
        assert x.count(old) == 1, old
        x = x.replace(old, new, 1)
    x = x.replace('<body name="ball" mocap="true" pos="2 0 0.4"><geom type="sphere"',
                  '<body name="ball" mocap="true" pos="2 0 0.4"><geom name="ballg" type="sphere"', 1)
    m = mujoco.MjModel.from_xml_string(x)
    gb = m.geom("ballg").id
    m.geom_rgba[gb] = [1.0, 0.36, 0.04, 1]
    m.geom_matid[gb] = -1
    for g in ("v_zrod", "v_wrist"):
        m.geom_rbound[m.geom(g).id] = 2.0
    return m


def _rot(q, v):
    o = np.zeros(3)
    mujoco.mju_rotVecQuat(o, np.asarray(v, float), np.asarray(q, float) / np.linalg.norm(q))
    return o


def set_state(m, d, row, txy):
    mid = lambda name: m.body_mocapid[m.body(name).id]   # noqa: E731
    d.mocap_pos[mid("ball")] = row[1:4]
    c = row[4:7]
    q = row[7:11] / np.linalg.norm(row[7:11])
    d.mocap_pos[mid("paddle")] = c
    d.mocap_quat[mid("paddle")] = q
    d.mocap_pos[mid("target")] = [txy[0], txy[1], -0.749]
    d.mocap_quat[mid("target")] = [1, 0, 0, 0]
    s = row[12:15]
    xc, yc = HOME[0] + s[0] + DXC, HOME[1] + s[1] + DYC
    d.mocap_pos[mid("v_sx")] = [xc, YR, 0.0]
    d.mocap_pos[mid("v_sy")] = [xc, yc, 0.0]
    knob = HOME + s + [0.0, DYC, H_TIP[2]]                  # wrist knob: fixed in the stage frame, past the handle end
    z0, z1 = Z_YCAR[1], knob[2] - R_KNOB
    d.mocap_pos[mid("v_rodb")] = [knob[0], knob[1], 0.5 * (z0 + z1)]
    m.geom_size[m.geom("v_zrod").id][1] = max(0.002, 0.5 * (z1 - z0))
    d.mocap_pos[mid("v_knobb")] = knob
    tip = c + _rot(q, H_TIP)
    dv = tip - knob
    L = float(np.linalg.norm(dv))
    wq = np.zeros(4)
    if L > 1e-6:
        mujoco.mju_quatZ2Vec(wq, dv / L)
    else:
        wq[:] = [1, 0, 0, 0]
    d.mocap_pos[mid("v_wristb")] = 0.5 * (tip + knob)
    d.mocap_quat[mid("v_wristb")] = wq
    m.geom_size[m.geom("v_wrist").id][1] = max(0.0005, 0.5 * L)
    mujoco.mj_forward(m, d)


# ------------------------------------------------------------------ contact check
def lowest(row):
    """Lowest z of the paddle disc and of the drawn handle (capsule), analytic, + the paddle xy footprint."""
    c, q = row[4:7], row[7:11]
    n = _rot(q, [0, 0, 1.0])
    nz = abs(n[2])
    disc = c[2] - R_DISC * math.sqrt(max(0.0, 1 - nz * nz)) - 2 * HT_DISC * nz if n[2] >= 0 else \
        c[2] - R_DISC * math.sqrt(max(0.0, 1 - nz * nz))
    e0, e1 = c + _rot(q, H_BASE), c + _rot(q, H_TIP)
    handle = min(e0[2], e1[2]) - R_HANDLE
    return disc, handle


def over_table(p, pad=0.10):
    return TABLE_X[0] - pad <= p[0] <= TABLE_X[1] + pad and TABLE_Y[0] - pad <= p[1] <= TABLE_Y[1] + pad


def _disc_samples(n_ang=48, n_rad=8):
    """Points on the solid disc (both faces, interior grid + rim at mid-thickness), in the paddle frame."""
    a = np.linspace(0, 2 * math.pi, n_ang, endpoint=False)
    P = [[0, 0, 0.0], [0, 0, -2 * HT_DISC]]
    for r in np.linspace(R_DISC / n_rad, R_DISC, n_rad):
        for z in (0.0, -2 * HT_DISC, D_OFF) if r == R_DISC else (0.0, -2 * HT_DISC):
            P += [[r * math.cos(t), r * math.sin(t), z] for t in a]
    return np.array(P)


DISC_S = _disc_samples()
HANDLE_S = np.linspace(H_BASE, H_TIP, 25)


def _sdf(m, d, g, P):
    """Signed distance of world points P to geom g (box / cylinder / sphere / capsule), exact for points."""
    q = (P - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        k = np.abs(q) - sz
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        k = np.stack([np.hypot(q[:, 0], q[:, 1]) - sz[0], np.abs(q[:, 2]) - sz[1]], 1)
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.linalg.norm(q, axis=1) - sz[0]
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        z = np.clip(q[:, 2], -sz[1], sz[1])
        return np.linalg.norm(q - np.stack([0 * z, 0 * z, z], 1), axis=1) - sz[0]
    else:
        raise ValueError(t)
    return np.linalg.norm(np.maximum(k, 0), axis=1) + np.minimum(k.max(1), 0)


def ball_vs_disc(row):
    """Ball vs the drawn = physics disc: signed distance of the ball surface to the solid slab, the ball centre's
    height above the face plane (+ = in front of the face) and its radial offset from the disc axis."""
    c, q = row[4:7], row[7:11] / np.linalg.norm(row[7:11])
    n = _rot(q, [0, 0, 1.0])
    v = row[1:4] - c
    h = float(v @ n)
    r = float(np.linalg.norm(v - h * n))
    k = np.array([r - R_DISC, abs(h - D_OFF) - HT_DISC])
    sd = float(np.linalg.norm(np.maximum(k, 0)) + min(k.max(), 0)) - R_BALL
    return sd, h, r


def ball_vs_handle(row):
    c, q = row[4:7], row[7:11] / np.linalg.norm(row[7:11])
    a, b = c + _rot(q, H_BASE), c + _rot(q, H_TIP)
    p = row[1:4]
    t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a)))) - R_HANDLE - R_BALL


def _on_table(m, d, g):
    """Lowest z of a dressing geom (its AABB) vs the table top, and whether its footprint is inside the table."""
    c = d.geom_xpos[g]
    R = d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    t = m.geom_type[g]
    h = np.abs(R) @ (sz if t == mujoco.mjtGeom.mjGEOM_BOX else np.array([sz[0], sz[0], sz[1]]))
    inside = TABLE_X[0] <= c[0] - h[0] and c[0] + h[0] <= TABLE_X[1] and TABLE_Y[0] <= c[1] - h[1] and c[1] + h[1] <= TABLE_Y[1]
    return float(c[2] - h[2] - TABLE_TOP), bool(inside)


def check(st, out=None):
    """Per attempt, through every recorded frame: lowest point of the paddle disc and of the drawn handle vs the table
    top (when over the table) and the floor (analytic); and the signed clearance of the disc (surface samples, ~10 mm
    grid), the handle (axis samples minus its radius) and the ball (centre minus 20 mm) to every drawn stage / launcher
    part (exact point distances); and the drawn stage parts vs the table top (bottom z, footprint inside the table)."""
    res = {"set": SETS[st], "attempts": []}
    for att in atts(st):
        A, txy, credit, touch = read(st, att)
        m = load(st, A)
        d = mujoco.MjData(m)
        g = {n: m.geom(n).id for n in STAGE_GEOMS + LAUNCH_GEOMS}
        mins = {}
        upd = lambda k, v: mins.__setitem__(k, min(mins.get(k, 9.0), float(v)))   # noqa: E731
        offtable = set()
        h = np.flatnonzero(A[:, 11] > 0)
        hi = int(h[0]) if len(h) else None
        face_cross, rim_frames, prev_h, hit_info = 0, 0, None, None
        for i, row in enumerate(A):
            sd, hb, rb = ball_vs_disc(row)
            upd("ball|disc", sd)
            upd("ball|handle", ball_vs_handle(row))
            if prev_h is not None and rb <= R_DISC + R_BALL and np.sign(hb) != np.sign(prev_h):
                face_cross += 1                      # the ball centre crossed the face plane over the disc (+ radius)
            if R_DISC < rb <= R_DISC + R_BALL and abs(hb) <= R_BALL + 0.002:
                rim_frames += 1                      # the ball at the unmodelled rim (face edge + ball radius)
            prev_h = hb
            if hi is not None and i == hi:
                w = [ball_vs_disc(rw) for rw in A[max(0, i - 3):min(len(A), i + 4)]]
                hit_info = dict(deepest_m=round(min(x[0] for x in w), 5), h_at_hit_m=round(hb, 5),
                                radial_at_hit_m=round(rb, 4), on_face=bool(rb <= R_DISC))
            ldisc, lhand = lowest(row)
            if over_table(row[4:7]):
                upd("disc_lowest-table_top", ldisc - TABLE_TOP)
                upd("handle_lowest-table_top", lhand - TABLE_TOP)
            upd("disc_lowest-floor", ldisc - FLOOR)
            upd("handle_lowest-floor", lhand - FLOOR)
            b = row[1:4]
            if TABLE_X[0] <= b[0] <= TABLE_X[1] and TABLE_Y[0] <= b[1] <= TABLE_Y[1]:
                upd("ball_bottom-table_top", b[2] - 0.02 - TABLE_TOP)
            upd("ball_bottom-floor", b[2] - 0.02 - FLOOR)
            set_state(m, d, row, txy)
            c, q = row[4:7], row[7:11] / np.linalg.norm(row[7:11])
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, q)
            Rm = Rm.reshape(3, 3)
            DP = c + DISC_S @ Rm.T
            HP = c + HANDLE_S @ Rm.T
            for n, gid in g.items():
                upd(f"disc|{n}", _sdf(m, d, gid, DP).min())
                if n != "v_wrist":              # the wrist link joins the handle end by construction
                    upd(f"handle|{n}", _sdf(m, d, gid, HP).min() - R_HANDLE)
                upd(f"ball|{n}", _sdf(m, d, gid, b[None]).min() - 0.02)
            for n in STAGE_GEOMS:
                if n in ("v_zrod", "v_knob", "v_wrist"):
                    continue
                z, ins = _on_table(m, d, g[n])
                upd(f"{n}_bottom-table_top", z)
                if not ins:
                    offtable.add(n)
            gr = g["v_zrod"]
            upd("v_zrod_length", 2 * m.geom_size[gr][1])
        res["attempts"].append({"attempt": att, "credit": credit, "paddle_table_touch": touch,
                                "hit_t": float(A[hi, 0]) if hi is not None else None, "frames": len(A),
                                "hits": int(A[-1, 11]), "ball_at_hit": hit_info,
                                "face_plane_crossings": face_cross, "rim_frames": rim_frames,
                                "landing_xy": [round(float(A[-1, 1]), 4), round(float(A[-1, 2]), 4)],
                                "landing_err_m": round(float(np.hypot(A[-1, 1] - txy[0], A[-1, 2] - txy[1])), 4),
                                "min_m": {k: round(v, 4) for k, v in sorted(mins.items())},
                                "stage_parts_off_table": sorted(offtable),
                                "ball_last_z": round(float(A[-1, 3]), 4),
                                "paddle_centre_min_z_after_hit": round(float(A[hi:, 6].min()), 4) if hi is not None else None})
    agg = {}
    for r in res["attempts"]:
        for k, v in r["min_m"].items():
            if k not in agg or v < agg[k][0]:
                agg[k] = (v, r["attempt"])
    res["min_over_set"] = {k: {"min_m": v[0], "attempt": v[1]} for k, v in sorted(agg.items())}
    # touching by construction: rail on the table top (0), ball resting at the tube mouth (5 mm)
    res["passes_through"] = sorted(k for k, v in agg.items() if v[0] < -1e-6)
    res["off_table"] = sorted({n for r in res["attempts"] for n in r["stage_parts_off_table"]})
    res["rim_attempts"] = [r["attempt"] for r in res["attempts"] if r["face_plane_crossings"] or r["rim_frames"]]
    hd = [r["ball_at_hit"]["deepest_m"] for r in res["attempts"] if r["ball_at_hit"]]
    res["ball_disc_deepest_at_hits_m"] = min(hd) if hd else None
    if out:
        json.dump(res, open(out, "w"), indent=1)
    print(st, len(res["attempts"]), "attempts,", sum(r["frames"] for r in res["attempts"]), "frames; judge table touches",
          sum(r["paddle_table_touch"] for r in res["attempts"]))
    for k, v in res["min_over_set"].items():
        print("  %-30s %8.4f m  (a%03d)" % (k, v["min_m"], v["attempt"]))
    print("  NEGATIVE (passes through):", res["passes_through"] or "none", "| stage parts off the table:",
          res["off_table"] or "none")
    print("  rim / face-plane crossing attempts:", res["rim_attempts"] or "none", "| deepest ball-disc at hits",
          res["ball_disc_deepest_at_hits_m"], "| hits", sorted({r["hits"] for r in res["attempts"]}))
    return res


# ------------------------------------------------------------------ cameras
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


WIDE_FWD = np.array([0.12, 1.0, -0.42])


def wide_cam(As, fovy):
    pts = []
    for A, txy in As:
        p0, v0, _ = release(A)
        u = v0 / np.linalg.norm(v0)
        pts += [A[:, 1:4], A[:, 4:7], A[:, 4:7] + [0, 0, 0.09], ring_pts(txy), [p0 - u * 0.22],
                A[:, 4:7] * [1, 1, 0] + [DXC, 0, 0]]          # + the stage parts on the table under the paddle
    pts = np.vstack(pts)
    az = math.degrees(math.atan2(WIDE_FWD[1], WIDE_FWD[0]))
    el = math.degrees(math.asin(WIDE_FWD[2] / np.linalg.norm(WIDE_FWD)))
    look, dist = fit(pts, az, el, fovy)
    c = _free(look, dist, az, el)
    return c, extent(np.vstack([A[:, 1:4] for A, _ in As]), c, fovy)


def hit_index(A):
    k = np.flatnonzero(A[:, 11] > 0)
    return int(k[0]) if len(k) else None


def close_cam(A):
    """Centred between the ball and the paddle at the impact (or the closest approach for a miss), looking partly onto
    the paddle face from the -y side and a little down, so the table top under the follow-through is in frame."""
    h = hit_index(A)
    if h is None:
        h = int(np.argmin(np.linalg.norm(A[:, 1:4] - A[:, 4:7], axis=1)))
    q = A[h, 7:11]
    n = _rot(q, [0, 0, 1.0])
    nh = np.array([n[0], n[1], 0.0])
    nh = nh / (np.linalg.norm(nh) + 1e-9)
    u = 0.55 * nh + np.array([0, -0.85, 0]) + np.array([0, 0, 0.30])
    u /= np.linalg.norm(u)
    F = -u
    az = math.degrees(math.atan2(F[1], F[0]))
    el = math.degrees(math.asin(F[2]))
    c = 0.5 * (A[h, 1:4] + A[h, 4:7])
    c[2] -= 0.04                              # aim a little lower: the table top under the follow-through in frame
    return _free(c, 0.75, az, el), h


def frames(A, t0, t1, step):
    t = A[:, 0]
    ts = np.arange(t0, t1 + 1e-9, step)
    return [int(np.argmin(np.abs(t - x))) for x in ts]


def encode(jobs, camobj, out):
    """jobs: list of (model, A, txy, index list); one ffmpeg stream (cuts between attempts)."""
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    nf = 0
    opt = mujoco.MjvOption()
    for m, A, txy, idx in jobs:
        d = mujoco.MjData(m)
        rend = mujoco.Renderer(m, H_, W_)
        for i in idx:
            set_state(m, d, A[i], txy)
            rend.update_scene(d, camera=camobj, scene_option=opt)
            ff.stdin.write(rend.render().tobytes())
            nf += 1
        rend.close()
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)
    return nf


def still(jobs, camobj, out, picks=None):
    flat = [(m, A, txy, i) for m, A, txy, idx in jobs for i in idx]
    sel = np.linspace(0, len(flat) - 1, 12).astype(int) if picks is None else picks
    ims = []
    cache = {}
    for k in sel:
        m, A, txy, i = flat[k]
        if id(m) not in cache:
            cache[id(m)] = (mujoco.MjData(m), mujoco.Renderer(m, H_ // 4, W_ // 4))
        d, rend = cache[id(m)]
        set_state(m, d, A[i], txy)
        rend.update_scene(d, camera=camobj)
        ims.append(rend.render())
    while len(ims) % 4:
        ims.append(np.zeros_like(ims[0]))
    sheet = np.ascontiguousarray(np.vstack([np.hstack(ims[k:k + 4]) for k in range(0, len(ims), 4)]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", out], input=sheet.tobytes(), check=True)
    return [round(float(flat[k][1][flat[k][3], 0]), 3) for k in sel]


def main(argv):
    if argv[0] == "check":
        check(argv[1], argv[2] if len(argv) > 2 else None)
        sys.stdout.flush()
        os._exit(0)
    if argv[0] == "one":
        st, att, cam, mode, out = argv[1], int(argv[2]), argv[3], argv[4], argv[5]
        A, txy, credit, touch = read(st, att)
        m = load(st, A)
        fovy = float(m.vis.global_.fovy)
        h = hit_index(A)
        if cam == "wide":
            camobj, ext = wide_cam([(A, txy)], fovy)
            print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
            t0, t1 = float(A[0, 0]), float(A[-1, 0])
        else:
            camobj, hc = close_cam(A)
            th = float(A[hc, 0])
            t0, t1 = max(float(A[0, 0]), th - 0.20), min(float(A[-1, 0]), th + 0.30)
        idx = frames(A, t0, t1, 1 / 60 if mode == "rt" else 1 / 240)
        jobs = [(m, A, txy, idx)]
        th = float(A[h, 0]) if h is not None else None
    else:
        st, alist, mode, out = argv[1], [int(a) for a in argv[2].split(",")], argv[3], argv[4]
        loaded = [read(st, a) for a in alist]
        m0 = load(st, loaded[0][0])
        camobj, ext = wide_cam([(A, txy) for A, txy, _, _ in loaded], float(m0.vis.global_.fovy))
        print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
        jobs = [(load(st, A), A, txy, frames(A, float(A[0, 0]), float(A[-1, 0]), 1 / 60)) for A, txy, _, _ in loaded]
        th = None
    if mode == "still":
        ts = still(jobs, camobj, out)
        print(out, "frames at t", ts)
    else:
        nf = encode(jobs, camobj, out)
        print(out, nf, "frames", "hit t", th, "cam", [round(float(x), 3) for x in camobj.lookat],
              round(camobj.distance, 3), round(camobj.azimuth, 1), round(camobj.elevation, 1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
