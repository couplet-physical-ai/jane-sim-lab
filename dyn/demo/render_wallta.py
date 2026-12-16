"""learned_wall_* plates: replay WALL RALLY recordings (R6a-volley SLOW tier, dyntrain/wallenv.py: stand-in 3-axis stage +
mounted paddle; paddle-table / -floor / -wall contact on, any touch fails the attempt; ball-paddle impacts by the
calibrated event law; the ball-WALL bounce by the same law with WORKING coefficients, G-WALL open) to single-clip H.264
plates (1920x1080, 60 fps, yuv420p). learned_wallta_* (worker jh-l13-dyn-demo11, Dec 2): COPY of render_wall.py
(demo10) for the TRAVEL-RESPECTING recordings (DYN_WALL_TRAVEL_ACT=0.02, dyn 6ee4709); changes: recordings dir, and the
drawn stage is now EXACTLY the physics travel box (wallenv.TRAVEL: offsets x +-0.35, y +-0.45 m from HOME (0.30, 0, 0.35);
z 0.10-0.85 m above the table): the x carriage meets its end stops exactly at x offset -0.35 / +0.35 (rail 0.83 m), the
y carriage meets the y end stops on the beam exactly at y offset -0.45 / +0.45; the check adds the carriage's excess
beyond the travel box per frame (from the recorded offsets) and the drawn carriage vs drawn end-stop gaps.
(demo10's text follows: it lengthened the x rail; this copy does not.) Copied from render_keepup.py (demo7): same render-only
stand-in stage dressing; the WALL is drawn where the physics wall plane is (face at the recorded wall_x of each attempt, |y| <=
1.5 m, floor to 2.2 m above the table) with the judge-only legal area painted on it 0.4 mm proud of the face. NO
feeder geometry (the serve leaves from a feeder AT the wall that has no geometry in the world: nothing is drawn for
it; the ball hangs at its recorded release point next to the wall plane until its recorded release, 0-0.2 s).

Recordings: train6's tools/wall_record.py @ dyn 4c34043 (key t_ball_paddle_quat_hits_L_stage: t, ball xyz, paddle
centre xyz, paddle quat wxyz, hits, legal returns L, stage x / y / z offsets from its home (0.30, 0, 0.35), wall
contacts), 500 Hz + the judged end. Each video frame shows the NEAREST recorded frame (<= 1 ms away); no interpolated states; nothing is
simulated. No text, no trails, no added graphics, no counter, no cuts inside an attempt.

RENDER-ONLY DRESSING (no geom has contacts, nothing is stepped): the stand-in 3-axis Cartesian stage as plain grey
parts placed from the RECORDED stage offsets (x rail on the table top at y -0.62, x carriage + y beam 0.15 m behind the
paddle centre in x, y carriage 0.16 m to -y of the paddle with a bracket to a vertical z rod, wrist knob at paddle
centre + (0, -0.16, -0.004), a wrist link to the handle end as the recorded quaternion turns it).

    python render_wall.py one SET ATT CAM MODE OUT [H0 H1]   SET: trained | expert | zero | s0
                     CAM: wide | side | close (paddle) | wallc (wall)
                     MODE: rt (whole attempt) | slow (0.25x; from 0.10 s before hit H0 to 0.05 s before hit H1) | still
    python render_wall.py check SET [OUT.json]               contact check of every recorded frame of SET
    python render_wall.py sheet SET ATT CAM OUT [N]           contact sheet, N (>= 16) tiles across the whole attempt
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

REC = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo11/rec")
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo11/parts")
SETS = {"trained": "ta-trained", "expert": "ta-expert", "zero": "ta-zero"}
W_, H_ = 1920, 1080
HOME = np.array([0.30, 0.0, 0.35])
WALL_Y, WALL_ZTOP, LEGAL_Y, LEGAL_Z = 1.5, 2.2, 0.60, (0.25, 1.60)
TABLE_X, TABLE_Y, TABLE_TOP, FLOOR = (-0.30, 1.00), (-0.80, 0.80), 0.0, -0.75
R_DISC, HT_DISC, R_HANDLE, R_BALL = 0.075, 0.002, 0.012, 0.02
# Drawn paddle = the physics paddle: the ball meets the face PLANE through the recorded centre (event law), the
# table check uses a 4 mm thickness below it; so the disc is drawn as the slab [-4 mm, 0] (half-thickness 2 mm, centre
# 2 mm below the recorded centre) and the drawn handle runs flush under it (axis 16 mm below, radius 12 mm). The
# recorder's world.xml draws an 8 mm disc centred on the plane with the handle axis 4 mm below the plane, which pokes
# 8 mm above the face plane near the centre (a ball on the face would be drawn 4 mm into the handle): replaced here.
D_OFF = -0.002
H_BASE = np.array([0.0, 0.0, -0.016])
H_TIP = np.array([0.0, -0.12, -0.016])     # handle end in the paddle frame

LOOK = """
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096" offsamples="0"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35"
   specular="0.05 0.05 0.05"/><map znear="0.01" shadowclip="4"/></visual>
  <asset><texture name="sky2" type="skybox" builtin="gradient" rgb1="0.80 0.84 0.88" rgb2="0.36 0.40 0.46" width="512"
   height="512"/><texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.31 0.33" rgb2="0.28 0.29 0.31"
   width="512" height="512"/><material name="floormat" texture="grid" texrepeat="40 40" reflectance="0"/></asset>
"""

GREY = 'rgba="0.55 0.56 0.58 1"'
DARK = 'rgba="0.38 0.39 0.41 1"'
NOC = 'contype="0" conaffinity="0"'
YR = -0.62
DXC = -0.15
DYC = -0.16
Z_RAIL, Z_XCAR, Z_BEAM, Z_YCAR = (0.0, 0.006), (0.006, 0.014), (0.014, 0.022), (0.022, 0.030)   # slimmer than keep-up
# (the wall rally drives the paddle centre down to ~5 cm above the table: a 58 mm stack would put the drawn knob into
# the drawn y carriage)
R_KNOB = 0.014
TRAVEL = (np.array([-0.35, -0.45, -0.25]), np.array([0.35, 0.45, 0.50]))   # = wallenv.TRAVEL (offsets from HOME; Z_T = 0)
XC_HALF, YC_HALF, STOP_HX, STOP_HY = 0.04, 0.032, 0.012, 0.006
XC_RANGE = (HOME[0] + TRAVEL[0][0] + DXC - XC_HALF, HOME[0] + TRAVEL[1][0] + DXC + XC_HALF)   # x carriage extent at the limits
YC_RANGE = (HOME[1] + TRAVEL[0][1] + DYC - YC_HALF, HOME[1] + TRAVEL[1][1] + DYC + YC_HALF)   # y carriage extent at the limits
BEAM_Y = (min(-0.66, YC_RANGE[0] - 2 * STOP_HY), YC_RANGE[1] + 2 * STOP_HY)
RAIL_X = (XC_RANGE[0] - 2 * STOP_HX, XC_RANGE[1] + 2 * STOP_HX)
STAGE_GEOMS = ["v_xrail", "v_xrail_end0", "v_xrail_end1", "v_xcar", "v_ybeam", "v_ycar", "v_bracket", "v_zrod",
               "v_knob", "v_wrist", "v_ystop0", "v_ystop1"]


def _f(v):
    return " ".join(f"{x:.4f}" for x in v)


def dressing_xml():
    zc = lambda z: 0.5 * (z[0] + z[1])              # noqa: E731
    hz = lambda z: 0.5 * (z[1] - z[0])              # noqa: E731
    rx = 0.5 * (RAIL_X[0] + RAIL_X[1])
    fixed = (f'<geom name="v_xrail" type="box" size="{0.5 * (RAIL_X[1] - RAIL_X[0]):.4f} 0.025 {hz(Z_RAIL)}" pos="{rx:.4f} {YR} {zc(Z_RAIL)}" {GREY} {NOC}/>'
             f'<geom name="v_xrail_end0" type="box" size="{STOP_HX} 0.035 0.010" pos="{XC_RANGE[0] - STOP_HX:.4f} {YR} 0.010" {DARK} {NOC}/>'
             f'<geom name="v_xrail_end1" type="box" size="{STOP_HX} 0.035 0.010" pos="{XC_RANGE[1] + STOP_HX:.4f} {YR} 0.010" {DARK} {NOC}/>')
    by = 0.5 * (BEAM_Y[0] + BEAM_Y[1])
    bodies = (
        f'<body name="v_sx" mocap="true" pos="0 {YR} 0">'
        f'<geom name="v_xcar" type="box" size="0.04 0.04 {hz(Z_XCAR)}" pos="0 0 {zc(Z_XCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_ybeam" type="box" size="0.022 {0.5 * (BEAM_Y[1] - BEAM_Y[0]):.4f} {hz(Z_BEAM)}" '
        f'pos="0 {by - YR:.4f} {zc(Z_BEAM)}" {GREY} {NOC}/>'
        f'<geom name="v_ystop0" type="box" size="0.022 {STOP_HY} {hz(Z_YCAR)}" pos="0 {YC_RANGE[0] - STOP_HY - YR:.4f} {zc(Z_YCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_ystop1" type="box" size="0.022 {STOP_HY} {hz(Z_YCAR)}" pos="0 {YC_RANGE[1] + STOP_HY - YR:.4f} {zc(Z_YCAR)}" {DARK} {NOC}/></body>'
        f'<body name="v_sy" mocap="true" pos="0 0 0">'
        f'<geom name="v_ycar" type="box" size="0.04 0.032 {hz(Z_YCAR)}" pos="0 0 {zc(Z_YCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_bracket" type="box" size="{-DXC / 2 + 0.012:.4f} 0.012 {hz(Z_YCAR)}" '
        f'pos="{-DXC / 2:.4f} 0 {zc(Z_YCAR)}" {DARK} {NOC}/></body>'
        f'<body name="v_rodb" mocap="true"><geom name="v_zrod" type="cylinder" size="0.011 0.02" {GREY} {NOC}/></body>'
        f'<body name="v_knobb" mocap="true"><geom name="v_knob" type="sphere" size="{R_KNOB}" {DARK} {NOC}/></body>'
        f'<body name="v_wristb" mocap="true"><geom name="v_wrist" type="capsule" size="0.009 0.02" {DARK} {NOC}/></body>')
    return fixed + bodies


def read(st, att):
    Z = np.load(os.path.join(REC, SETS[st], f"attempt{att:03d}.npz"))
    A = Z["t_ball_paddle_quat_hits_L_stage"]
    return A, float(Z["credit"]), bool(Z["paddle_touch"]), int(Z["L"]), int(Z["fault"]), float(Z["wall_x"])


def atts(st):
    d = os.path.join(REC, SETS[st])
    return sorted(int(f[7:10]) for f in os.listdir(d) if f.startswith("attempt") and f.endswith(".npz"))


_WORLD = {}


def load(st):
    x = open(os.path.join(REC, SETS[st], "world.xml")).read()
    for other in SETS.values():
        assert open(os.path.join(REC, other, "world.xml")).read() == x, "wall worlds differ"
    hdr = '<mujoco model="r6a-wall-plates">'
    x = x.replace(hdr, hdr + LOOK, 1)
    x = x.replace('<visual><global offwidth="1920" offheight="1080"/></visual>', '', 1)
    x = x.replace('<texture name="sky" type="skybox" builtin="flat" rgb1=".93 .93 .92" rgb2=".93 .93 .92" width="32" '
                  'height="32"/>', '', 1)
    x = x.replace('<geom name="floor" type="plane" size="6 6 0.1" pos="0 0 -0.75" material="flo"',
                  '<geom name="floor" type="plane" size="40 40 0.1" pos="0 0 -0.75" material="floormat"', 1)
    x = x.replace('<light directional="true" pos="1 -1.5 3" dir="-.35 .45 -1"/>',
                  '<light name="sun" directional="true" castshadow="true" pos="1 -1.5 4" dir="-0.15 0.35 -1" '
                  'diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>', 1)
    for tag in ('<geom name="floor" type="plane" size="40', '<geom name="table"', '<body name="ball"',
                '<body name="paddle"', '<light name="sun"', '<texture name="sky2"'):
        assert x.count(tag) == 1, tag
    x = x.replace('<body name="ball"', dressing_xml() + '<body name="ball"', 1)
    for old, new in (('<geom type="cylinder" size="0.075 0.004"', '<geom name="disc" type="cylinder" size="0.075 0.002" pos="0 0 -0.002"'),
                     ('<geom type="capsule" fromto="0 0 -0.004 0 -0.12 -0.004"',
                      '<geom name="handle" type="capsule" fromto="0 0 -0.016 0 -0.12 -0.016"'),
                     ('<geom type="box" size="0.02 1.5 1.475" pos="0.02 0 0.7250000000000001"',
                      '<geom name="wallg" type="box" size="0.02 1.5 1.475" pos="0.02 0 0.725"'),
                     ('<geom type="box" size="0.002 0.6 0.675" pos="-0.0015 0 0.925"',
                      '<geom name="legal" type="box" size="0.0002 0.6 0.675" pos="-0.0002 0 0.925"')):
        assert x.count(old) == 1, old
        x = x.replace(old, new, 1)
    x = x.replace('<geom type="sphere" size="0.02"', '<geom name="ballg" type="sphere" size="0.02"', 1)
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


def set_state(m, d, row):
    mid = lambda name: m.body_mocapid[m.body(name).id]   # noqa: E731
    d.mocap_pos[mid("ball")] = row[1:4]
    c = row[4:7]
    q = row[7:11] / np.linalg.norm(row[7:11])
    d.mocap_pos[mid("paddle")] = c
    d.mocap_quat[mid("paddle")] = q
    s = row[13:16]
    xc, yc = HOME[0] + s[0] + DXC, HOME[1] + s[1] + DYC
    d.mocap_pos[mid("v_sx")] = [xc, YR, 0.0]
    d.mocap_pos[mid("v_sy")] = [xc, yc, 0.0]
    knob = HOME + s + [0.0, DYC, H_TIP[2]]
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
    a = np.linspace(0, 2 * math.pi, n_ang, endpoint=False)
    P = [[0, 0, 0.0], [0, 0, -2 * HT_DISC]]
    for r in np.linspace(R_DISC / n_rad, R_DISC, n_rad):
        for z in (0.0, -2 * HT_DISC, D_OFF) if r == R_DISC else (0.0, -2 * HT_DISC):
            P += [[r * math.cos(t), r * math.sin(t), z] for t in a]
    return np.array(P)


DISC_S = _disc_samples()
HANDLE_S = np.linspace(H_BASE, H_TIP, 25)


def _sdf(m, d, g, P):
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
    """Ball (sphere) vs the paddle disc (solid cylinder r 75 mm, half-thickness 4 mm): signed distance of the ball
    surface to the disc (exact point-to-cylinder distance of the centre minus the ball radius), the ball's side
    (+ = above the face, along the face normal) and its radial offset from the disc axis."""
    c, q = row[4:7], row[7:11] / np.linalg.norm(row[7:11])
    n = _rot(q, [0, 0, 1.0])
    v = row[1:4] - c
    h = float(v @ n)              # height above the face plane (the physics plane)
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
    c = d.geom_xpos[g]
    R = d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    t = m.geom_type[g]
    h = np.abs(R) @ (sz if t == mujoco.mjtGeom.mjGEOM_BOX else np.array([sz[0], sz[0], sz[1]]))
    inside = TABLE_X[0] <= c[0] - h[0] and c[0] + h[0] <= TABLE_X[1] and TABLE_Y[0] <= c[1] - h[1] and c[1] + h[1] <= TABLE_Y[1]
    return float(c[2] - h[2] - TABLE_TOP), bool(inside)


def set_wall(m, d, wx):
    d.mocap_pos[m.body_mocapid[m.body("wall").id]] = [wx, 0.0, 0.0]


def _aabb(m, d, g):
    c = d.geom_xpos[g]
    R = d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        h = np.abs(R) @ sz
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        h = np.full(3, sz[0])
    else:
        h = np.abs(R) @ np.array([sz[0], sz[0], sz[1] + (sz[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)])
    return c - h, c + h


def check(st, out=None):
    """Every recorded frame of every attempt of SET:
    (1) paddle disc (drawn slab = physics: face plane through the recorded centre, 4 mm below it) and drawn handle:
        lowest point vs the table top (over the table + 0.10 m) and the floor; foremost point vs the WALL plane;
    (2) ball vs the paddle disc at every hit (exact signed distance), the side of the face, face-plane crossings over the
        disc + ball radius, rim crossings (the judge's count is in the npz-less env; here: crossings of the face plane
        with the ball centre between r 75 and 95 mm), and vs the drawn handle;
    (3) ball vs the WALL: max penetration of the ball surface past the wall plane over every frame; at every wall contact
        the frame nearest the plane: its gap and the contact's (y, z) vs the drawn legal area (margin); every turn of the
        ball's x velocity from + to - happens at the wall plane;
    (4) ball bottom vs table top / floor; (5) drawn stage parts vs disc / handle / ball, vs the table top and the wall."""
    res = {"set": SETS[st], "attempts": []}
    m = load(st)
    d = mujoco.MjData(m)
    g = {n: m.geom(n).id for n in STAGE_GEOMS}
    only = os.environ.get("WALL_CHECK_ONLY")       # optional comma list of attempts (a quick first pass on candidates)
    for att in atts(st):
        if only and att not in {int(x) for x in only.split(",")}:
            continue
        A, credit, touch, L, fault, wx = read(st, att)
        set_wall(m, d, wx)
        mins = {}
        upd = lambda k, v: mins.__setitem__(k, min(mins.get(k, 9.0), float(v)))   # noqa: E731
        offtable = set()
        face_cross = rim_cross = below_face_in_disc = 0
        hit_overlaps = []
        travel_exc = 0.0
        prev_h = prev_r = None
        hits = A[:, 11]
        walls = A[:, 16]
        for i, row in enumerate(A):
            ldisc, lhand = lowest(row)
            if over_table(row[4:7]):
                upd("disc_lowest-table_top", ldisc - TABLE_TOP)
                upd("handle_lowest-table_top", lhand - TABLE_TOP)
            upd("disc_lowest-floor", ldisc - FLOOR)
            upd("handle_lowest-floor", lhand - FLOOR)
            b = row[1:4]
            if TABLE_X[0] <= b[0] <= TABLE_X[1] and TABLE_Y[0] <= b[1] <= TABLE_Y[1]:
                upd("ball_bottom-table_top", b[2] - R_BALL - TABLE_TOP)
            upd("ball_bottom-floor", b[2] - R_BALL - FLOOR)
            upd("wall_plane-ball_surface", wx - (b[0] + R_BALL))
            sd, h, r = ball_vs_disc(row)
            upd("ball|disc", sd)
            upd("ball|handle", ball_vs_handle(row))
            if r <= R_DISC + R_BALL and h < 0:
                below_face_in_disc += 1
            if prev_h is not None and np.sign(h) != np.sign(prev_h):
                if r <= R_DISC and prev_r <= R_DISC:
                    face_cross += 1
                elif min(r, prev_r) <= R_DISC + R_BALL:
                    rim_cross += 1
            prev_h, prev_r = h, r
            if i > 0 and hits[i] > hits[i - 1]:
                w = A[max(0, i - 3):min(len(A), i + 4)]
                hit_overlaps.append(min(ball_vs_disc(rw)[0] for rw in w))
            set_state(m, d, row)
            c, q = row[4:7], row[7:11] / np.linalg.norm(row[7:11])
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, q)
            Rm = Rm.reshape(3, 3)
            DP = c + DISC_S @ Rm.T
            HP = c + HANDLE_S @ Rm.T
            bx = {n: _aabb(m, d, g[n]) for n in ("v_knob", "v_ycar", "v_xcar", "v_xrail_end0", "v_xrail_end1", "v_ystop0", "v_ystop1")}
            upd("stage_self:ycar-ystop0", bx["v_ycar"][0][1] - bx["v_ystop0"][1][1])
            upd("stage_self:ystop1-ycar", bx["v_ystop1"][0][1] - bx["v_ycar"][1][1])
            off = row[13:16]
            travel_exc = max(travel_exc, float(np.maximum(np.maximum(TRAVEL[0] - off, off - TRAVEL[1]), 0.0).max()))
            upd("stage_self:knob_bottom-ycar_top", bx["v_knob"][0][2] - bx["v_ycar"][1][2])
            upd("stage_self:xcar-end0", bx["v_xcar"][0][0] - bx["v_xrail_end0"][1][0])
            upd("stage_self:end1-xcar", bx["v_xrail_end1"][0][0] - bx["v_xcar"][1][0])
            upd("wall_plane-disc_front", wx - DP[:, 0].max())
            upd("wall_plane-handle_front", wx - HP[:, 0].max() - R_HANDLE)
            for n, gid in g.items():
                upd(f"disc|{n}", _sdf(m, d, gid, DP).min())
                if n != "v_wrist":
                    upd(f"handle|{n}", _sdf(m, d, gid, HP).min() - R_HANDLE)
                upd(f"ball|{n}", _sdf(m, d, gid, b[None]).min() - R_BALL)
                lo, hi = _aabb(m, d, gid)
                upd("wall_plane-stage_front", wx - hi[0])
            for n in STAGE_GEOMS:
                if n in ("v_zrod", "v_knob", "v_wrist"):
                    continue
                z, ins = _on_table(m, d, g[n])
                upd(f"{n}_bottom-table_top", z)
                if not ins:
                    offtable.add(n)
        # wall contacts
        vx = np.diff(A[:, 1])
        wc = []
        for i in np.flatnonzero(np.diff(walls) > 0) + 1:
            lo_, hi_ = max(0, i - 2), min(len(A), i + 2)
            k = lo_ + int(np.argmax(A[lo_:hi_, 1]))
            y, z = float(A[k, 2]), float(A[k, 3])
            gap = wx - (A[k, 1] + R_BALL)
            margin = min(LEGAL_Y - abs(y), z - LEGAL_Z[0], LEGAL_Z[1] - z)
            wc.append(dict(i=int(i), t=round(float(A[k, 0]), 3), y=round(y, 3), z=round(z, 3), gap_m=round(float(gap), 4),
                           legal_margin_m=round(float(margin), 3)))
        turns = [int(j) + 1 for j in np.flatnonzero((vx[:-1] > 0) & (vx[1:] <= 0))]
        turn_gaps = [round(float(wx - (A[j, 1] + R_BALL)), 4) for j in turns]
        rec = {"attempt": att, "credit": round(credit, 4), "L": L, "fault": fault, "wall_x": round(wx, 4),
               "paddle_touch": touch, "frames": len(A), "hits": int(hits[-1]), "wall_contacts": len(wc),
               "min_m": {k: round(v, 5) for k, v in sorted(mins.items())},
               "ball_disc_deepest_at_hits_m": round(min(hit_overlaps), 5) if hit_overlaps else None,
               "ball_crossed_face_plane_inside_disc": face_cross, "rim_crossings": rim_cross,
               "frames_ball_below_face_over_disc": below_face_in_disc,
               "wall_contact_list": wc, "max_turn_gap_m": max(turn_gaps) if turn_gaps else None, "x_turns": len(turns),
               "min_legal_margin_m": min([w["legal_margin_m"] for w in wc]) if wc else None,
               "stage_parts_off_table": sorted(offtable),
               "carriage_travel_excess_max_m": round(travel_exc, 5),
               "stage_offset_z_range": [round(float(A[:, 15].min()), 3), round(float(A[:, 15].max()), 3)],
               "paddle_centre_min_z": round(float(A[:, 6].min()), 4),
               "stage_offset_x_range": [round(float(A[:, 13].min()), 3), round(float(A[:, 13].max()), 3)],
               "stage_offset_y_range": [round(float(A[:, 14].min()), 3), round(float(A[:, 14].max()), 3)]}
        res["attempts"].append(rec)
    agg = {}
    for r in res["attempts"]:
        for k, v in r["min_m"].items():
            if k not in agg or v < agg[k][0]:
                agg[k] = (v, r["attempt"])
    res["min_over_set"] = {k: {"min_m": v[0], "attempt": v[1]} for k, v in sorted(agg.items())}
    res["negative"] = sorted(k for k, v in agg.items() if v[0] < -1e-6)
    res["face_crossings"] = sum(r["ball_crossed_face_plane_inside_disc"] for r in res["attempts"])
    res["rim_crossings"] = sum(r["rim_crossings"] for r in res["attempts"])
    res["travel_excess_max_m"] = max(r["carriage_travel_excess_max_m"] for r in res["attempts"])
    res["travel_inside"] = sum(r["carriage_travel_excess_max_m"] <= 0 for r in res["attempts"])
    res["off_table"] = sorted({n for r in res["attempts"] for n in r["stage_parts_off_table"]})
    if out:
        json.dump(res, open(out, "w"), indent=1)
    A_ = res["attempts"]
    print(st, len(A_), "attempts,", sum(r["frames"] for r in A_), "frames; mean credit %.4f" % np.mean([r["credit"] for r in A_]),
          "; L=20:", sum(r["L"] == 20 for r in A_), "; judge paddle touches", sum(r["paddle_touch"] for r in A_),
          "; face-plane crossings inside the disc", res["face_crossings"], "; rim crossings", res["rim_crossings"],
          "; deepest ball-disc overlap at hits",
          min([r["ball_disc_deepest_at_hits_m"] for r in A_ if r["ball_disc_deepest_at_hits_m"] is not None] or [None]),
          "; wall contacts", sum(r["wall_contacts"] for r in A_), "; max turn gap",
          max([r["max_turn_gap_m"] for r in A_ if r["max_turn_gap_m"] is not None] or [None]))
    for k, v in res["min_over_set"].items():
        print("  %-32s %9.5f m  (a%03d)" % (k, v["min_m"], v["attempt"]))
    print("  carriage inside the travel box (every frame):", res["travel_inside"], "of", len(A_), "; max excess %.4f m" % res["travel_excess_max_m"])
    print("  NEGATIVE:", res["negative"] or "none", "| stage parts off the table:", res["off_table"] or "none")
    for r in A_:
        print("  a%03d L %2d fault %d wall_x %.3f hits %2d walls %2d legal margin min %s turn gap max %s x-off %s y-off %s z-off %s texc %.4f" % (
            r["attempt"], r["L"], r["fault"], r["wall_x"], r["hits"], r["wall_contacts"], r["min_legal_margin_m"],
            r["max_turn_gap_m"], r["stage_offset_x_range"], r["stage_offset_y_range"], r["stage_offset_z_range"], r["carriage_travel_excess_max_m"]))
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


SIDE_FOVY = 18.0     # near-orthographic side view (long lens): the wall reads as a line, not a face
FWD = {"wide": np.array([0.55, 0.85, -0.28]),     # 3/4 from behind-left of the paddle, the wall face on the right
       "side": np.array([0.0, 1.0, -0.06]),       # side-on from -y: paddle left, wall right
       "close": np.array([0.20, 1.0, -0.22]),     # near side-on on the paddle, ~12 deg down
       "wallc": np.array([0.88, 0.45, -0.12])}    # on the wall face and its legal area, ~27 deg off its normal


def _ang(k):
    f = FWD[k]
    return math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(f[2] / np.linalg.norm(f)))


def legal_corners(wx):
    return [[wx, s * LEGAL_Y, z] for s in (-1, 1) for z in LEGAL_Z]


def make_cam(kind, A, wx, fovy, sel=None):
    S = A if sel is None else A[sel]
    az, el = _ang(kind)
    if kind == "wide":
        pts = np.vstack([A[:, 1:4], A[:, 4:7], A[:, 4:7] + [0, 0, 0.09], legal_corners(wx),
                         [[RAIL_X[0], YR - 0.04, 0.0], [RAIL_X[1], YR - 0.04, 0.0], [-0.30, -0.80, 0.0], [1.00, -0.80, 0.0]]])
        look, dist = fit(pts, az, el, fovy)
    elif kind == "side":
        pts = np.vstack([A[:, 1:4], A[:, 4:7] + [0, 0, 0.09], A[:, 4:7] - [0, 0, 0.09], [[wx, 0, LEGAL_Z[0] - 0.1], [wx, 0, LEGAL_Z[1] + 0.1]],
                         [[-0.30, -0.80, -0.04], [wx + 0.05, 0, -0.04]]])
        look, dist = fit(pts, az, el, fovy)
    elif kind == "close":
        near = S[:, 1] < S[:, 4].max() + 0.22
        B = S[near]
        pts = np.vstack([B[:, 1:4] + [0, 0, 0.03], B[:, 1:4] - [0, 0, 0.03], S[:, 4:7] + [0.09, 0, 0], S[:, 4:7] - [0.09, 0, 0],
                         S[:, 4:7] - [0, 0, 0.05], S[:, 4:7] + [0, DYC, -0.03]])
        look, dist = fit(pts, az, el, fovy, fx=0.80, fy=0.82)
    else:
        near = S[:, 1] > wx - 0.60
        B = S[near]
        pts = np.vstack([B[:, 1:4] + [0, 0.03, 0.03], B[:, 1:4] - [0, 0.03, 0.03], legal_corners(wx)])
        look, dist = fit(pts, az, el, fovy, fx=0.80, fy=0.82)
    c = _free(look, dist, az, el)
    return c, extent(S[:, 1:4], c, fovy)


def frames(A, t0, t1, step):
    t = A[:, 0]
    ts = np.arange(t0, t1 + 1e-9, step)
    return [int(np.argmin(np.abs(t - x))) for x in ts]


def hit_times(A):
    k = np.flatnonzero(np.diff(A[:, 11]) > 0) + 1
    return A[k, 0]


def encode(m, A, wx, idx, camobj, out):
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    d = mujoco.MjData(m)
    set_wall(m, d, wx)
    rend = mujoco.Renderer(m, H_, W_)
    for i in idx:
        set_state(m, d, A[i])
        rend.update_scene(d, camera=camobj)
        ff.stdin.write(rend.render().tobytes())
    rend.close()
    ff.stdin.close()
    rc = ff.wait()
    if rc == 0 and os.path.getsize(tmp) > 10_000:
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.replace(tmp, out)
    return len(idx)


def still(m, A, wx, idx, camobj, out, n=16):
    sel = np.linspace(0, len(idx) - 1, n).astype(int)
    d = mujoco.MjData(m)
    set_wall(m, d, wx)
    rend = mujoco.Renderer(m, H_ // 4, W_ // 4)
    ims = []
    for k in sel:
        set_state(m, d, A[idx[k]])
        rend.update_scene(d, camera=camobj)
        ims.append(rend.render())
    while len(ims) % 4:
        ims.append(np.zeros_like(ims[0]))
    sheet = np.ascontiguousarray(np.vstack([np.hstack(ims[k:k + 4]) for k in range(0, len(ims), 4)]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", out], input=sheet.tobytes(), check=True)
    return [round(float(A[idx[k], 0]), 3) for k in sel]


def main(argv):
    if argv[0] == "check":
        check(argv[1], argv[2] if len(argv) > 2 else None)
        sys.stdout.flush()
        os._exit(0)
    if argv[0] == "sheet":
        st, att, cam, out = argv[1], int(argv[2]), argv[3], argv[4]
        n = int(argv[5]) if len(argv) > 5 else 16
        A, credit, touch, L, fault, wx = read(st, att)
        m = load(st)
        if cam == "side":
            m.vis.global_.fovy = SIDE_FOVY
        idx = frames(A, float(A[0, 0]), float(A[-1, 0]), 1 / 60)
        camobj, ext = make_cam(cam, A, wx, float(m.vis.global_.fovy))
        print(out, "tiles at t", still(m, A, wx, idx, camobj, out, n), "L", L, "fault", fault)
        sys.stdout.flush()
        os._exit(0)
    st, att, cam, mode, out = argv[1], int(argv[2]), argv[3], argv[4], argv[5]
    A, credit, touch, L, fault, wx = read(st, att)
    m = load(st)
    if cam == "side":
        m.vis.global_.fovy = SIDE_FOVY
    fovy = float(m.vis.global_.fovy)
    ht = hit_times(A)
    if mode in ("slow", "stillslow"):
        h0, h1 = int(argv[6]), int(argv[7])            # 1-based hit numbers: from 0.10 s before hit h0 to 0.05 s before h1
        t0, t1 = float(ht[h0 - 1]) - 0.10, float(ht[h1 - 1]) - 0.05
        idx = frames(A, t0, t1, 1 / 240)
    else:
        t0, t1 = float(A[0, 0]), float(A[-1, 0])
        idx = frames(A, t0, t1, 1 / 60)
    camobj, ext = make_cam(cam, A, wx, fovy, np.arange(idx[0], idx[-1] + 1))
    print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
    if mode in ("still", "stillslow"):
        ts = still(m, A, wx, idx, camobj, out)
        print(out, "frames at t", ts)
    else:
        nf = encode(m, A, wx, idx, camobj, out)
        print(out, nf, "frames t %.3f-%.3f" % (t0, t1), "L", L, "fault", fault, "hits", len(ht), "wall_x %.3f" % wx, "cam",
              [round(float(x), 3) for x in camobj.lookat], round(camobj.distance, 3), round(camobj.azimuth, 1),
              round(camobj.elevation, 1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
