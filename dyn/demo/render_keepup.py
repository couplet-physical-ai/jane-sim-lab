"""learned_keepup_* plates: replay keep-up recordings (R5-keepup SLOW, dyntrain/keepupenv.py, the FIXED paddle world:
paddle-table / paddle-floor contact on, a paddle-table touch fails the attempt; ball-paddle impacts by the calibrated
event law) to single-clip H.264 plates (1920x1080, 60 fps, yuv420p). Worker jh-l13-dyn-demo7. Copied from
render_paddle2.py (demo5): same render-only stand-in stage dressing; NO launcher tube (the keep-up ball is released
from a holder that has no geometry in the world: nothing is drawn for it; the ball hangs at its recorded release point
until its recorded release).

Recordings: train5's tools/keepup_record.py @ dyn c148a5a (key t_ball_paddle_quat_hits_L_stage: t, ball xyz, paddle
centre xyz, paddle quat wxyz, hits, legal bounces L, stage x / y / z offsets from its home (0.30, 0, 0.30)), 500 Hz +
the judged end. Each video frame shows the NEAREST recorded frame (<= 1 ms away); no interpolated states; nothing is
simulated. No text, no trails, no added graphics, no counter, no cuts inside an attempt.

RENDER-ONLY DRESSING (no geom has contacts, nothing is stepped): the stand-in 3-axis Cartesian stage as plain grey
parts placed from the RECORDED stage offsets (x rail on the table top at y -0.62, x carriage + y beam 0.15 m behind the
paddle centre in x, y carriage 0.16 m to -y of the paddle with a bracket to a vertical z rod, wrist knob at paddle
centre + (0, -0.16, -0.004), a wrist link to the handle end as the recorded quaternion turns it).

    python render_keepup.py one SET ATT CAM MODE OUT [H0 H1]   SET: trained | expert | zero    CAM: wide | close
                     MODE: rt (whole attempt) | slow (0.25x; from 0.10 s before hit H0 to 0.05 s before hit H1) | still
    python render_keepup.py check SET [OUT.json]               contact check of every recorded frame of SET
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

REC = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo7/rec")
PARTS = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo7/parts")
SETS = {"trained": "keepup-s0-trained", "expert": "keepup-s0-expert", "zero": "keepup-s0-zero"}
W_, H_ = 1920, 1080
HOME = np.array([0.30, 0.0, 0.30])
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
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35"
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
Z_RAIL, Z_XCAR, Z_BEAM, Z_YCAR = (0.0, 0.012), (0.012, 0.030), (0.030, 0.044), (0.044, 0.058)
R_KNOB = 0.014
BEAM_Y = (-0.66, 0.22)
STAGE_GEOMS = ["v_xrail", "v_xrail_end0", "v_xrail_end1", "v_xcar", "v_ybeam", "v_ycar", "v_bracket", "v_zrod",
               "v_knob", "v_wrist"]


def _f(v):
    return " ".join(f"{x:.4f}" for x in v)


def dressing_xml():
    zc = lambda z: 0.5 * (z[0] + z[1])              # noqa: E731
    hz = lambda z: 0.5 * (z[1] - z[0])              # noqa: E731
    fixed = (f'<geom name="v_xrail" type="box" size="0.50 0.025 {hz(Z_RAIL)}" pos="0.49 {YR} {zc(Z_RAIL)}" {GREY} {NOC}/>'
             f'<geom name="v_xrail_end0" type="box" size="0.012 0.035 0.018" pos="-0.024 {YR} 0.018" {DARK} {NOC}/>'
             f'<geom name="v_xrail_end1" type="box" size="0.012 0.035 0.018" pos="0.983 {YR} 0.018" {DARK} {NOC}/>')
    by = 0.5 * (BEAM_Y[0] + BEAM_Y[1])
    bodies = (
        f'<body name="v_sx" mocap="true" pos="0 {YR} 0">'
        f'<geom name="v_xcar" type="box" size="0.06 0.04 {hz(Z_XCAR)}" pos="0 0 {zc(Z_XCAR)}" {DARK} {NOC}/>'
        f'<geom name="v_ybeam" type="box" size="0.022 {0.5 * (BEAM_Y[1] - BEAM_Y[0]):.4f} {hz(Z_BEAM)}" '
        f'pos="0 {by - YR:.4f} {zc(Z_BEAM)}" {GREY} {NOC}/></body>'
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
    return A, float(Z["credit"]), bool(Z["paddle_table_touch"]), int(Z["L"]), int(Z["fault"])


def atts(st):
    d = os.path.join(REC, SETS[st])
    return sorted(int(f[7:10]) for f in os.listdir(d) if f.startswith("attempt") and f.endswith(".npz"))


_WORLD = {}


def load(st):
    x = open(os.path.join(REC, SETS[st], "world.xml")).read()
    for other in SETS.values():
        assert open(os.path.join(REC, other, "world.xml")).read() == x, "keep-up worlds differ"
    hdr = '<mujoco model="r5-keepup-plates">'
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
                      '<geom name="handle" type="capsule" fromto="0 0 -0.016 0 -0.12 -0.016"')):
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


def check(st, out=None):
    """Every recorded frame of every attempt of SET: (1) paddle disc and drawn handle lowest point vs the table top
    (while over the table + 0.10 m) and the floor (analytic); (2) ball vs the paddle disc (exact signed distance;
    deepest overlap at the hits, which side of the face the ball is on, a crossing of the face plane inside the
    disc + ball radius = pass-through) and vs the drawn handle; (3) the ball's bottom vs the table top / floor; (4) the
    signed clearance of the disc (surface samples), the handle (axis samples minus radius) and the ball to every drawn
    stage part; (5) the drawn stage parts vs the table top."""
    res = {"set": SETS[st], "attempts": []}
    m = load(st)
    d = mujoco.MjData(m)
    g = {n: m.geom(n).id for n in STAGE_GEOMS}
    for att in atts(st):
        A, credit, touch, L, fault = read(st, att)
        mins = {}
        upd = lambda k, v: mins.__setitem__(k, min(mins.get(k, 9.0), float(v)))   # noqa: E731
        offtable = set()
        face_cross = 0
        below_face_in_disc = 0
        hit_overlaps = []
        prev_h = None
        hits = A[:, 11]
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
            sd, h, r = ball_vs_disc(row)
            upd("ball|disc", sd)
            upd("ball|handle", ball_vs_handle(row))
            if r <= R_DISC + R_BALL and h < 0:
                below_face_in_disc += 1        # ball centre under the face plane while over the disc (+ ball radius)
            if prev_h is not None and r <= R_DISC + R_BALL and np.sign(h) != np.sign(prev_h):
                face_cross += 1
            prev_h = h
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
            for n, gid in g.items():
                upd(f"disc|{n}", _sdf(m, d, gid, DP).min())
                if n != "v_wrist":
                    upd(f"handle|{n}", _sdf(m, d, gid, HP).min() - R_HANDLE)
                upd(f"ball|{n}", _sdf(m, d, gid, b[None]).min() - R_BALL)
            for n in STAGE_GEOMS:
                if n in ("v_zrod", "v_knob", "v_wrist"):
                    continue
                z, ins = _on_table(m, d, g[n])
                upd(f"{n}_bottom-table_top", z)
                if not ins:
                    offtable.add(n)
        res["attempts"].append({"attempt": att, "credit": round(credit, 4), "L": L, "fault": fault,
                                "paddle_table_touch": touch, "frames": len(A), "hits": int(hits[-1]),
                                "min_m": {k: round(v, 5) for k, v in sorted(mins.items())},
                                "ball_disc_deepest_at_hits_m": round(min(hit_overlaps), 5) if hit_overlaps else None,
                                "ball_crossed_face_plane_inside_disc": face_cross,
                                "frames_ball_below_face_over_disc": below_face_in_disc,
                                "stage_parts_off_table": sorted(offtable),
                                "ball_last_z": round(float(A[-1, 3]), 4),
                                "paddle_centre_min_z": round(float(A[:, 6].min()), 4)})
    agg = {}
    for r in res["attempts"]:
        for k, v in r["min_m"].items():
            if k not in agg or v < agg[k][0]:
                agg[k] = (v, r["attempt"])
    res["min_over_set"] = {k: {"min_m": v[0], "attempt": v[1]} for k, v in sorted(agg.items())}
    res["negative"] = sorted(k for k, v in agg.items() if v[0] < -1e-6)
    res["face_crossings"] = sum(r["ball_crossed_face_plane_inside_disc"] for r in res["attempts"])
    res["off_table"] = sorted({n for r in res["attempts"] for n in r["stage_parts_off_table"]})
    if out:
        json.dump(res, open(out, "w"), indent=1)
    print(st, len(res["attempts"]), "attempts,", sum(r["frames"] for r in res["attempts"]), "frames; judge table touches",
          sum(r["paddle_table_touch"] for r in res["attempts"]), "; face-plane crossings inside the disc",
          res["face_crossings"], "; deepest ball-disc overlap at hits",
          min([r["ball_disc_deepest_at_hits_m"] for r in res["attempts"] if r["ball_disc_deepest_at_hits_m"] is not None]
              or [None]))
    for k, v in res["min_over_set"].items():
        print("  %-30s %9.5f m  (a%03d)" % (k, v["min_m"], v["attempt"]))
    print("  NEGATIVE:", res["negative"] or "none", "| stage parts off the table:", res["off_table"] or "none")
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


WIDE_FWD = np.array([0.30, 1.0, -0.30])     # from the -y side, a little from -x, ~16 deg down
CLOSE_FWD = np.array([0.20, 1.0, -0.22])    # near side-on, ~12 deg down (the face top readable)


def wide_cam(A, fovy):
    """The whole stage + table near half + ball / paddle path in frame."""
    pts = np.vstack([A[:, 1:4], A[:, 4:7], A[:, 4:7] + [0, 0, 0.09],
                     A[:, 1:4] + [0, 0, 0.06], [[-0.04, YR - 0.04, 0.0], [1.00, YR - 0.04, 0.0], [-0.30, -0.80, 0.0],
                     [1.00, -0.80, 0.0], [0.30, 0.25, 0.0]]])
    az = math.degrees(math.atan2(WIDE_FWD[1], WIDE_FWD[0]))
    el = math.degrees(math.asin(WIDE_FWD[2] / np.linalg.norm(WIDE_FWD)))
    look, dist = fit(pts, az, el, fovy)
    c = _free(look, dist, az, el)
    return c, extent(A[:, 1:4], c, fovy)


def close_cam(A, fovy, sel=None):
    """Fitted to the ball and paddle path (+ the rod top / wrist and the face's rest height) of the frames shown."""
    S = A if sel is None else A[sel]
    pts = np.vstack([S[:, 1:4] + [0, 0, 0.03], S[:, 1:4] - [0, 0, 0.03], S[:, 4:7] + [0.09, 0, 0], S[:, 4:7] - [0.09, 0, 0],
                     S[:, 4:7] - [0, 0, 0.05], S[:, 4:7] + [0, DYC, -0.03]])
    az = math.degrees(math.atan2(CLOSE_FWD[1], CLOSE_FWD[0]))
    el = math.degrees(math.asin(CLOSE_FWD[2] / np.linalg.norm(CLOSE_FWD)))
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


def encode(m, A, idx, camobj, out):
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(PARTS, exist_ok=True)
    tmp = os.path.join(PARTS, os.path.basename(out) + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W_}x{H_}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                           tmp], stdin=subprocess.PIPE)
    d = mujoco.MjData(m)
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


def still(m, A, idx, camobj, out, n=12):
    sel = np.linspace(0, len(idx) - 1, n).astype(int)
    d = mujoco.MjData(m)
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
    st, att, cam, mode, out = argv[1], int(argv[2]), argv[3], argv[4], argv[5]
    A, credit, touch, L, fault = read(st, att)
    m = load(st)
    fovy = float(m.vis.global_.fovy)
    ht = hit_times(A)
    if mode == "slow":
        h0, h1 = int(argv[6]), int(argv[7])            # 1-based hit numbers: from 0.10 s before hit h0 to 0.05 s before h1
        t0, t1 = float(ht[h0 - 1]) - 0.10, float(ht[h1 - 1]) - 0.05
        idx = frames(A, t0, t1, 1 / 240)
    else:
        t0, t1 = float(A[0, 0]), float(A[-1, 0])
        idx = frames(A, t0, t1, 1 / 60)
    if cam == "wide":
        camobj, ext = wide_cam(A, fovy)
    else:
        camobj, ext = close_cam(A, fovy, np.arange(idx[0], idx[-1] + 1))
    print("ball extent in frame (1.0 = edge): x %.3f y %.3f" % ext)
    if mode == "still":
        ts = still(m, A, idx, camobj, out)
        print(out, "frames at t", ts)
    else:
        nf = encode(m, A, idx, camobj, out)
        print(out, nf, "frames t %.3f-%.3f" % (t0, t1), "L", L, "fault", fault, "hits", len(ht), "cam",
              [round(float(x), 3) for x in camobj.lookat], round(camobj.distance, 3), round(camobj.azimuth, 1),
              round(camobj.elevation, 1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
