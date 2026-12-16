"""Thermal-analyzer station, fully autonomous: P8 TPS on the Thermtest MP-1 and P6 handheld type-K probe.

The cell stands at the front of bench_mobile_1 (north wall) facing north (robots/tools/scenarios/thermal.py; pose
from robots/tools/thermal_cell_check.py). The MP-1's two-sided TPS holder sits on the instrument's top, 0.65 m
ahead of the cell and 0.3 m above the bench: seat at lab (0.348, 4.045, 1.156).

P8 TPS (assets/equipment/thermal_analyzer_gray/README.md "Process"), two hands like a technician:
  1. head arm (left) pinches the dead-weight head and lifts it ~50 mm || place arm (right) looks at the sample dish
     with its wrist camera and finds the two hemispheres (height map: flat top = dome-down half, cap = dome-up half)
  2. head arm holds the head up for the whole loading; place arm swings the TPS sensor arm out (closed fingertips
     push its fork round the pivot pin), places the dome-down half in the seat, swings the sensor arm back in (the
     sensor rides up onto the flat face; the detent clicks), places the second half flat face down on the sensor
     (lowered slowly to 0.5 mm over the sensor top, released: lab-equip's placement guidance)
  3. head arm lowers the head onto the upper dome and lets go || place arm parks
  4. head arm touches Start on the touchscreen; the MP-1 measures (10 s, 0.127 W) and reports k (machine state)
P6 thermocouple: see TCProbe.

Everything is contact physics: the head rises because the fingers pinch it and the arm lifts against its weight;
the sensor arm swings because a fingertip pushes it; the hemispheres are contact grasps under Anvil's gripper law.
What the robot is told vs senses:
- Taught (a deployment teaches a machine once): the MP-1's affordance frames and joint signals (machine.list, live
  from the instrument's link poses, like the furnace's), the dish spot.
- Sensed: the hemispheres / ball from the wrist camera's depth; the MP-1 state (sample detected, clamp, k) from the
  instrument's own signals; the probe reading from the reader.
- Ground truth only scores (score()).

The twin's MP-1 has no touch sensing on its screen (lab-equip's behaviour reads exowatt:cmd_start only), so after the
fingertip has touched the Start key the touch is registered as the MP-1's DAQ-software start (machine.set
cmd_start); captioned.

    python -m lab_autonomy.thermal tps --target ws://127.0.0.1:8772 --config robots/config/lab_thermal.yaml --video
"""
from __future__ import annotations

import logging
import math
import sys

import numpy as np
from openyam_bench.geometry import Pose

from . import perception as P
from .capacity import CAPS, GRIPPER, check_trajectory, grip_check
from .executor import StepResult
from .transfer import PAD_X, TIP_BELOW_TCP, JointGoal, LineTo, Transfer, _pose, smooth_path_time

log = logging.getLogger("lab_autonomy.thermal")
_DEBUG = bool(int(__import__("os").environ.get("LAB_DEBUG_GT", "0")))
UP = np.array([0, 0, 1.0])
# finger geometry near the tips (transfer.FINGER_X, finger_footprint.py): hand x 0 .. 24.5 mm, tip at hand z 0.1027
F_X0, F_X1 = 0.0, 0.0245
F_TIP = TIP_BELOW_TCP          # fingertip below the TCP along hand +Z
HEMI_R = 0.014


def frame(X, Z, p) -> Pose:
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    Z = Z / np.linalg.norm(Z)
    X = X - np.dot(X, Z) * Z
    X /= np.linalg.norm(X)
    return _pose(np.stack([X, np.cross(Z, X), Z], axis=1), p)


def _tz(d: float) -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = d
    return T


def _shift(M, d) -> np.ndarray:
    M = np.array(M.matrix if isinstance(M, Pose) else M, float)
    M[:3, 3] += np.asarray(d, float)
    return M


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rot_a_to_b(a, b) -> np.ndarray:
    """Smallest rotation (3x3) taking direction ``a`` onto ``b``."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    s_, c = float(np.linalg.norm(v)), float(np.dot(a, b))
    if s_ < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s_
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = math.atan2(s_, c)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class _Margin:
    def __init__(self, ck, margin):
        self.ck, self.m = ck, margin

    def __enter__(self):
        self.old, self.ck.margin = self.ck.margin, self.m

    def __exit__(self, *a):
        self.ck.margin = self.old


def pitched_axes(phi: float, h, sgn: int = 1):
    """Hand axes (X, Y, Z) for a grasp whose approach Z is tilted ``phi`` from straight down toward the horizontal
    unit vector ``h`` (bench world), fingers closing horizontally (Y = +-(up x h)). sgn +1: hand +X (camera side, the
    fingertip's long edge) points away from h and down; -1: toward h and up."""
    h = np.asarray(h, float)
    h = h / np.linalg.norm(h)
    Z = math.sin(phi) * h - math.cos(phi) * UP
    Y = sgn * np.cross(UP, h)
    X = np.cross(Y, Z)
    return X, Y, Z


def tcp_matrix(X, Y, Z, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.stack([X, Y, Z], axis=1)
    T[:3, 3] = p
    return T


# the closed/open fine-tip finger blade near its tip, hand_tcp frame (finger_footprint.py): (hand x, height above the
# tip) samples of its outline: the tip spans x 10.1-24.5 mm over its last 4 mm, the inner edge runs back to x -8 mm
# 30 mm up the finger, the outer edge stays at x 24.5 mm
_BLADE = [(0.0245, 0.0), (0.0101, 0.0), (0.0101, 0.004), (0.0073, 0.008), (0.0045, 0.012), (0.0017, 0.016),
          (-0.0011, 0.020), (-0.008, 0.030), (0.0245, 0.015), (0.0245, 0.030)]


def blade_points(T_tcp: np.ndarray) -> np.ndarray:
    X, Z, p = T_tcp[:3, 0], T_tcp[:3, 2], T_tcp[:3, 3]
    return np.array([p + (F_TIP - hh) * Z + x * X for x, hh in _BLADE])


def finger_low_z(T_tcp: np.ndarray) -> float:
    """Lowest point of the two fingertips (hand x 0..24.5 mm at the tip) for a TCP pose (4x4)."""
    X, Z, p = T_tcp[:3, 0], T_tcp[:3, 2], T_tcp[:3, 3]
    return float(min((p + F_TIP * Z + hx * X)[2] for hx in (F_X0, F_X1)))


class HolderMesh:
    """Exact clearance of the Anvil fingers + hand (their URDF collision meshes, sampled at 0.8 mm) from the MP-1
    holder's own colliders (the stage's collision prims as convex hulls: posts, crossbar, pins, pedestal, base, seat
    ring, sensor arm + lever, sensor, head) posed at a sensor-arm angle and head lift, plus a seated lower half.
    Distance = the largest plane distance of the hull (a lower bound outside, so conservative). The planner's
    finger spheres (23-27 mm) are far too coarse here (P8 offline screen 2026-11-13: the runtime blade outline passed
    pushes the exact meshes put 4.5 mm into post_l)."""

    def __init__(self, ts, stage_path, root):
        from pxr import Usd, UsdGeom

        st = Usd.Stage.Open(str(stage_path))
        xc = UsdGeom.XformCache()
        W = ts.world_T_stage
        self.ts, self.parts, self._local = ts, {}, {}
        affs = {}
        for p in Usd.PrimRange(st.GetPrimAtPath(root)):
            s = str(p.GetPath())
            if p.GetName().startswith("aff_"):
                affs[f"{p.GetParent().GetName()}/{p.GetName()}"] = (W @ np.array(xc.GetLocalToWorldTransform(p)).T)[:3, 3]
            if "/collision/" not in s or p.GetTypeName() not in ("Cube", "Mesh"):
                continue
            link = s.split(root + "/")[1].split("/")[0]
            if link == "body":
                continue
            M = np.array(xc.GetLocalToWorldTransform(p)).T
            if p.GetTypeName() == "Cube":
                h = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
                V = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
            else:
                V = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
            V = (W @ (M @ np.c_[V, np.ones(len(V))].T)).T[:, :3]
            self.parts[f"{link}/{p.GetName()}"] = (link, V)
        self.pivot0 = self.parts["sensor_arm/hub"][1].mean(axis=0)
        self.seat0 = affs.get("holder/aff_lower_seat")
        self.lever = [n for n, (lk, _) in self.parts.items() if lk == "sensor_arm" and n.split("/")[1] not in ("hub", "fork_lower", "fork_upper")]
        self.lever_aff = next((k for k in affs if k.startswith("sensor_arm/") and k != "sensor_arm/aff_sensor_tab"), None)

    def lever_geom(self):
        """The hub lever at q = 0 (rest): unit direction from the pivot (horizontal), tip radius, half width, centre
        offset across it, z range (all relative to the pivot). None if the holder has no lever."""
        if not self.lever:
            return None
        kn = [n for n in self.lever if n.endswith("knob")]
        if kn:   # a 6 mm knob hangs from the lever tip at fork height: the contact
            d = self.parts[kn[0]][1] - self.pivot0
            c = 0.5 * (d.min(axis=0) + d.max(axis=0))
            return {"v": np.r_[c[:2], 0.0] / np.linalg.norm(c[:2]), "tip": float(np.linalg.norm(c[:2])),
                    "half_w": float(0.5 * (d[:, 0].max() - d[:, 0].min())), "w_mid": 0.0, "z0": float(d[:, 2].min()), "z1": float(d[:, 2].max()),
                    "knob": True}
        V = np.concatenate([self.parts[n][1] for n in self.lever])
        d = V - self.pivot0
        dh = d[:, :2]
        far = np.linalg.norm(dh, axis=1)
        v = np.r_[np.mean(dh[far > 0.6 * far.max()], axis=0), 0.0]
        v /= np.linalg.norm(v)
        n = np.cross(UP, v)
        s, w = d @ v, d @ n
        return {"v": v, "tip": float(s.max()), "half_w": float((w.max() - w.min()) / 2), "w_mid": float((w.max() + w.min()) / 2),
                "z0": float(d[:, 2].min()), "z1": float(d[:, 2].max())}

    def posed(self, q_arm, lift, shift=None, with_hemi=True):
        from scipy.spatial import ConvexHull

        shift = np.zeros(3) if shift is None else np.asarray(shift, float)
        R = _rz(q_arm)
        out = {}
        items = list(self.parts.items())
        if with_hemi and self.seat0 is not None:
            hv = [self.seat0.copy()] + [self.seat0 + HEMI_R * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)])
                                       for e in np.radians([0, 20, 40, 60, 80]) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
            items.append(("hemi_lower", ("hemi", np.array(hv + [self.seat0 - HEMI_R * UP]))))
        for n, (link, V) in items:
            if link in ("sensor_arm", "sensor"):
                V = (V - self.pivot0) @ R.T + self.pivot0 + (0.0005 * UP if link == "sensor" else 0.0)
            elif link == "head":
                V = V + lift * UP
            V = V + shift
            out[n] = (ConvexHull(V).equations, V.min(axis=0) - 0.02, V.max(axis=0) + 0.02)
        return out

    def tcp_local(self, side, finger_q):
        from .robot_model import sample_triangles

        key = (side, round(float(finger_q), 4))
        if key not in self._local:
            m = self.ts.models[side]
            T = m.link_transforms(np.zeros((1, 6)), finger_q)[0]
            inv = np.linalg.inv(T[m.tcp_index])
            pts = []
            for ln in ("left_finger", "right_finger", "hand"):
                Tl = inv @ T[m.link_index[ln]]
                for V, F in m.collision_meshes(ln):
                    P_ = np.concatenate(list(sample_triangles(V[F], 0.0015)))
                    P_ = P_[np.unique(np.floor(P_ / 0.0008).astype(np.int64), axis=0, return_index=True)[1]]
                    pts.append(P_ @ Tl[:3, :3].T + Tl[:3, 3])
            self._local[key] = np.concatenate(pts)
        return self._local[key]

    def clearance(self, side, T_tcp, finger_q, parts, skip=()) -> tuple:
        """-> (smallest distance m, part name) of the fingers + hand at TCP pose ``T_tcp`` from ``parts`` (posed())."""
        P_ = self.tcp_local(side, finger_q) @ T_tcp[:3, :3].T + T_tcp[:3, 3]
        best = (0.02, "")
        for n, (E, lo, hi) in parts.items():
            if any(n.startswith(s_) for s_ in skip):
                continue
            sel = np.all((P_ > lo) & (P_ < hi), axis=1)
            if sel.any():
                d = float((P_[sel] @ E[:, :3].T + E[:, 3]).max(axis=1).min())
                if d < best[0]:
                    best = (d, n)
        return best


class ThermalStation(Transfer):
    """The station: machine interface of the MP-1 / the probe reader, hemisphere and ball perception, pitched
    grasps, two-arm helpers. Subclasses: TPS (P8), TCProbe (P6)."""

    MP1_LINKS = ("head", "sensor_arm", "sensor")

    def __init__(self, bench, cfg: dict, *, stage_path, extra_exclude=()):
        self.mc, self.hc = cfg["mp1"], cfg["hemi"]
        root = self.mc["root"]
        excl = tuple(f"{root}/{l_}" for l_ in self.MP1_LINKS) + tuple(f"/World/Props/{h}" for h in self.hc["props"]) + tuple(extra_exclude)
        self._stage_path = stage_path
        super().__init__(bench, cfg, stage_path=stage_path, env_exclude=excl,
                         env_region=((-0.45, -0.9, -0.95), (1.1, 0.9, 1.0)))
        self.home = np.asarray(cfg["cell"]["start_q"], float)
        self.head_arm, self.place_arm = self.mc.get("head_arm", "left"), self.mc.get("place_arm", "right")
        self.held = {}          # side -> hand-in-object transform of what it carries (for the attached spheres)
        self.head_held = False

    # ------------------------------------------------------------------ machine interface (as furnace.py)
    def _req(self, op, **kw):
        return self.bench._l.run(self.bench.aio._t.request(op, **kw))

    def machine(self, mid: str | None = None) -> dict:
        mid = mid or self.mc["machine"]
        return next(m for m in self._req("machine.list") if m["id"] == mid)

    def aff(self, name: str, m: dict | None = None) -> np.ndarray:
        m = m or self.machine()
        return np.array(next(a["T_world"] for k, a in m["affordances"].items() if k.endswith(name)), float)

    def joint(self, name: str, m: dict | None = None) -> float:
        m = m or self.machine()
        j = m["joints"]
        return float((j if isinstance(j, dict) else dict((x[0], x[1]) for x in j))[name])

    def state(self, m: dict | None = None) -> dict:
        return (m or self.machine())["state"]

    def lab(self, xyz) -> np.ndarray:
        return (self.world_T_stage @ np.array([*xyz, 1.0]))[:3]

    def to_lab(self, xyz) -> np.ndarray:
        return (self.stage_T_world @ np.array([*xyz, 1.0]))[:3]

    def read_fresh(self, cam: str):
        """Transfer.read_fresh, read again if the server's RTX render comes back empty (GPU runs P6 s4b / P8 dev3: the
        server's camera.read raised IndexError on a 0-d array); a real camera's next frame."""
        for k in range(4):
            try:
                return super().read_fresh(cam)
            except Exception as e:  # noqa: BLE001
                if "IndexError" not in str(e) or k == 3:
                    raise
                self.note("camera_retry", cam=cam, k=k, err=str(e)[:160])
                if k and self.ex is not None:
                    self.ex.settle(0.05)

    def tcp(self, side) -> np.ndarray:
        return self.models[side].tcp_pose(np.asarray(getattr(self.bench.refresh(), side).q, float)).matrix

    def q(self, side) -> np.ndarray:
        return np.asarray(getattr(self.bench.refresh(), side).q, float)

    # ------------------------------------------------------------------ MP-1 moving parts as obstacles
    def _mp1_geom(self, m=None):
        """Seat axis, pivot, head lift and sensor-arm angle from the MP-1's live frames (bench world)."""
        m = m or self.machine()
        seat = self.aff("holder/aff_lower_seat", m)[:3, 3]
        tab = self.aff("sensor_arm/aff_sensor_tab", m)[:3, 3]
        q_arm = self.joint("sensor_hinge", m)
        lift = self.joint("head_slide", m)
        # the tab is 6 mm from the pivot toward the sensor (build: aff at PY - 0.006); the sensor arm points from
        # the pivot at lab angle 180 deg + q (q = 0: toward -x, the seat axis)
        u = self.lab_dir(math.pi + q_arm)
        pivot = tab - 0.006 * u
        pivot[2] = seat[2]
        return {"seat": seat, "pivot": pivot, "q_arm": q_arm, "lift": lift, "tab": tab}

    def lab_dir(self, a: float) -> np.ndarray:
        """Unit vector at lab heading ``a`` (rad, about +z), in the bench world frame."""
        return self.world_T_stage[:3, :3] @ np.array([math.cos(a), math.sin(a), 0.0])

    def head_spheres(self, lift: float, seat=None):
        """The dead-weight head (pad, plate, weight disc, rod, knob) at ``lift`` as spheres (bench world)."""
        seat = self.aff("holder/aff_lower_seat")[:3, 3] if seat is None else seat
        ex, ey = self.lab_dir(0.0), self.lab_dir(math.pi / 2)  # lab x (= asset y), lab y (= asset -x)
        z0 = seat[2] + 0.0054 + lift          # pad bottom (no sample: 5.4 mm over the flat-face level)
        pts, rr = [], []
        for x in np.arange(-0.024, 0.0241, 0.012):       # plate 60 (lab x) x 30 (lab y) x 12 mm
            for y in (-0.008, 0.008):
                pts.append(seat + x * ex + y * ey + (z0 + 0.006 + 0.006 - seat[2]) * UP)
                rr.append(0.009)
        pts.append(seat + (z0 + 0.003 - seat[2]) * UP)   # pad r 10
        rr.append(0.011)
        for dz in (0.026, 0.034):                        # weight disc r 20, 16 mm
            for x in (-0.010, 0.010):
                pts.append(seat + x * ex + (z0 + dz - seat[2]) * UP)
                rr.append(0.012)
        for dz in np.arange(0.05, 0.16, 0.02):            # rod r 4 up to the knob
            pts.append(seat + (z0 + dz - seat[2]) * UP)
            rr.append(0.007)
        pts.append(seat + (z0 + 0.188 - seat[2]) * UP)    # knob r 12.5
        rr.append(0.014)
        return np.array(pts), np.array(rr)

    def sensor_spheres(self, q_arm: float, g=None):
        """Sensor arm + floating sensor (fork, clamp, lead strip, disc) at hinge angle ``q_arm`` (bench world)."""
        g = g or self._mp1_geom()
        u = self.lab_dir(math.pi + q_arm)
        pts = [g["pivot"] + s * u + 0.003 * UP for s in np.arange(0.0, 0.0501, 0.008)]
        return np.array(pts), np.full(len(pts), 0.006)

    def support_z(self, xy_world) -> float:
        """Height (world) of the MP-1 housing under a world xy near the sample spot: its flat top behind the front edge,
        the sloped front panel in front of it."""
        hc = self.hc
        top = self.lab((0, 0, hc["spot_z"]))[2]
        y_lab = self.to_lab((*xy_world[:2], top))[1]
        if y_lab >= hc["edge_y"]:
            return top
        return top - (hc["edge_y"] - y_lab) * hc["slope_dz_dy"]

    def blade_clear(self, T_tcp) -> float:
        """Smallest height of the finger blades over the MP-1 housing (m) for a grasp on its top."""
        return float(min(p[2] - self.support_z(p) for p in blade_points(T_tcp)))

    # ------------------------------------------------------------------ perception: the dish
    def look_at_dish(self, side, center_lab, label="look at the sample dish", z_lab=None, other_q=None, other_finger=0.02):
        """``other_q``: where the other arm is going meanwhile (its spheres there are obstacles too, so a parallel move
        to both goals ends clear: GPU P8 dev5)."""
        c = self.lab((*center_lab, self.cfg["dish"]["surface_z"] if z_lab is None else z_lab))
        q0 = self.q(side)
        q = None
        ck = self._ck(side, avoid_balls=False)
        if other_q is not None:
            o = "right" if side == "left" else "left"
            c2, r2, _ = self.models[o].spheres_world(np.asarray(other_q, float), other_finger)
            c1, r1 = ck["other_spheres"]
            ck["other_spheres"] = (np.vstack([c1, c2]), np.r_[r1, np.asarray(r2, float) + 0.01])
        for hgt in (0.24, 0.20, 0.28):
            poses = [self.tcp_for_cam_look(c, hgt, yaw) for yaw in np.radians([90, 120, 60, 150, 30, 180, 0, 270])]
            q, _ = self.ik_any(side, poses, q0, **ck)
            if q is not None:
                break
        return q, c

    def watch_pose(self, side, target, *, dists=(0.28, 0.33, 0.24), elevs=(55, 45, 65), seed=None):
        """Joint configuration that points ``side``'s wrist camera at ``target`` (world) from the arm's side, obliquely
        (eye ``dist`` from the target at elevation ``elev`` deg, azimuth from the target toward the arm's base +-40 deg),
        any roll about the optical axis. -> q | None"""
        from .run_transfer import look_at_optical

        base = self.desc.arms[side].base.position
        az0 = math.atan2(base[1] - target[1], base[0] - target[0])
        seed = self.q(side) if seed is None else seed
        for d in dists:
            for el in np.radians(elevs):
                for daz in np.radians([0, 20, -20, 40, -40]):
                    az = az0 + daz
                    eye = np.asarray(target, float) + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                    C0 = look_at_optical(eye, target).matrix
                    for roll in np.radians([0, 90, -90, 180]):
                        Rz = np.eye(4)
                        Rz[:3, :3] = _rz(roll)
                        cam = C0 @ Rz
                        hand = cam @ np.linalg.inv(self.cam_in_hand)
                        tcp = hand @ _tz(0.08)
                        q = self.ik(side, tcp, self._ck(side, avoid_balls=False, finger_q=0.045), seed=seed, margin=0.012)
                        if q is not None:
                            return q
        return None

    def perceive_dish(self, side, c, *, want="hemis"):
        """Wrist-camera depth over the dish: the dish floor plane and the objects on it. ``want='hemis'``: the two
        hemisphere halves (dome-down = flat top plateau at r above the floor, dome-up = spherical cap); 'ball': the
        whole ball (known-radius sphere fit)."""
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.8)
        R = self.cfg["dish"]["inner_r"] if want == "ball" else 0.065
        floor0 = c[2] + (0.002 if want == "ball" else 0.0)
        d = np.linalg.norm(pts[:, :2] - c[:2], axis=1)
        sp = pts[(d < R + 0.02) & (np.abs(pts[:, 2] - c[2]) < 0.06)]
        inner = sp[np.linalg.norm(sp[:, :2] - c[:2], axis=1) < R - 0.006]
        pl = P.fit_plane(inner[np.abs(inner[:, 2] - floor0) < 0.004], rng=np.random.default_rng(0))
        if pl is None:
            self.note("perceive_dish", camera=f"wrist_{side[0]}", floor=None)
            return None
        floor = float(pl.z_at)
        out = {"floor_z": floor, "camera": f"wrist_{side[0]}"}
        if want == "ball":
            balls = [b for b in P.detect_spheres(inner, self.r, support=pl, rng=np.random.default_rng(1)) if b.inliers >= 12]
            out["balls"] = balls
            self.note("perceive_dish", camera=out["camera"], floor=round(floor, 4), balls=[np.round(b.center, 4).tolist() for b in balls])
            return out
        from scipy import ndimage

        hm = P.height_map(inner, c[:2], R, res=0.002)
        h = hm.z - floor
        mask = ndimage.binary_closing(np.nan_to_num(h, nan=0.0) > 0.004, iterations=2)
        lab, n = ndimage.label(mask)
        hemis = []
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            hz = h[cells[:, 0], cells[:, 1]]
            ok_ = ~np.isnan(hz)
            cells, hz = cells[ok_], hz[ok_]
            if len(cells) < 25:
                continue
            xy = np.array([hm.xy(i, j) for i, j in cells])
            top = float(np.nanmax(hz))
            # a cut face is a plane: the cells more than 8 mm up fit one to < 0.8 mm RMS (cut face up); the upper
            # part of a dome does not (cut face down)
            up = hz > 0.008
            flat, kind = 0.0, "dome_up"
            if up.sum() >= 12:
                A = np.c_[xy[up], np.ones(int(up.sum()))]
                coef, *_ = np.linalg.lstsq(A, hz[up], rcond=None)
                rms = float(np.sqrt(np.mean((A @ coef - hz[up]) ** 2)))
                flat = round(1e3 * rms, 2)
                if rms < 0.0008 and up.sum() > 0.5 * len(hz):
                    kind = "dome_down"
            if kind == "dome_down":
                cxy = xy[up].mean(axis=0)
                o_z = floor + float(np.r_[cxy, 1.0] @ coef)
            else:  # dome up: sphere fit x^2+y^2+z^2 = r^2 around the axis (centre on the floor)
                sel = hz > 0.003
                X, Y_, Z_ = xy[sel, 0], xy[sel, 1], hz[sel]
                A = np.c_[2 * X, 2 * Y_, -np.ones_like(X)]
                b = X**2 + Y_**2 + Z_**2 - HEMI_R**2
                sol, *_ = np.linalg.lstsq(A, b, rcond=None)
                cxy = sol[:2]
                o_z = floor
            hemis.append({"kind": kind, "o": np.array([cxy[0], cxy[1], o_z]), "top": floor + top, "cells": int(len(cells)), "flat": round(flat, 2)})
        out["hemis"] = hemis
        self.note("perceive_dish", camera=out["camera"], floor=round(floor, 4),
                  hemis=[{"kind": x["kind"], "o": np.round(x["o"], 4).tolist(), "top_mm": round(1e3 * (x["top"] - floor), 1), "rms_mm": x["flat"]} for x in hemis],
                  _gt=self.gt_hemis() if _DEBUG else None)
        return out

    def gt_hemis(self):
        """Ground truth (debug/scoring only): hemisphere flat-face centres and dome direction."""
        out = {}
        for h in self.hc["props"]:
            try:
                p = self.bench.world[h].pose
                R = p.matrix[:3, :3]
                out[h] = {"o": np.round(p.position, 4).tolist(), "dome_z": round(float(R[2, 2]), 3)}
            except Exception:  # noqa: BLE001
                pass
        return out

    # ------------------------------------------------------------------ grasp / contact poses (bench world 4x4)
    def into(self) -> np.ndarray:
        """Horizontal unit vector from the cell toward the MP-1 (lab +y, the holder's approach direction)."""
        return self.lab_dir(math.pi / 2)

    def hemi_grasp(self, o, kind: str, phi: float, h, sgn: int = 1, floor_z: float | None = None) -> np.ndarray | None:
        """TCP pinching a hemisphere whose flat-face centre is ``o``, hand pitched ``phi`` toward ``h``.
        dome_down (cut face up): pads 3.5 mm below the rim (27.1 mm wide there). dome_up (cut face down): pads 4 mm
        above the cut face (26.8 mm wide). None if a fingertip would come within 1.5 mm of ``floor_z``."""
        X, Y, Z = pitched_axes(phi, h, sgn)
        p = np.asarray(o, float) + self.pad_dz(kind) * UP
        T = tcp_matrix(X, Y, Z, p - PAD_X * X - (F_TIP - 0.005) * Z)
        if floor_z is not None and finger_low_z(T) < floor_z + 0.0015:
            return None
        return T

    def pad_dz(self, kind: str) -> float:
        """Pad height over the flat-face centre: dome_down (cut face up) 3.5 mm below the rim; dome_up (cut face down)
        8 mm up the dome (7 mm left the pitched fingertips 0.3 mm over the MP-1 top; at 8 mm the dome's surface is
        tilted 35 deg, inside the pads' friction cone, mu 1.0)."""
        return -0.0035 if kind == "dome_down" else float(self.mc.get("upper_pad_dz", 0.008))

    def pad_halfwidth(self, kind: str) -> float:
        """Half-width of the half at the pad height (where the fingers stop)."""
        return math.sqrt(max(0.0, HEMI_R ** 2 - self.pad_dz(kind) ** 2))

    def hemi_attached(self, T_tcp, o, kind):
        """The carried hemisphere as spheres in the TCP frame (collision checks)."""
        Ti = np.linalg.inv(T_tcp)
        sg = 1.0 if kind == "dome_up" else -1.0
        c = np.asarray(o, float) + sg * 0.005 * UP
        pts = [c] + [c + 0.0075 * v for v in (self.lab_dir(0), -self.lab_dir(0), self.into(), -self.into())]
        P_ = (Ti @ np.c_[np.array(pts), np.ones(len(pts))].T).T[:, :3]
        return P_, np.array([0.009] + [0.0065] * 4)

    def heading_from(self, side, target) -> np.ndarray:
        """Horizontal unit vector from ``side``'s arm base toward ``target`` (bench world)."""
        d = np.asarray(target, float)[:3] - self.desc.arms[side].base.position
        d[2] = 0.0
        return d / np.linalg.norm(d)

    def approach_dirs(self, side, target, offs_deg=(0, 15, -15, 30, -30)) -> list:
        h0 = self.heading_from(side, target)
        return [_rz(math.radians(o)) @ h0 for o in offs_deg]

    def head_grasps(self, side, g=None) -> list:
        """TCP poses pinching the dead-weight head: its knob (25 mm) or its steel weight disc (40 mm, just above the
        plate), approached from the arm's side (pitch 50-90 deg from straight down), fingers closing horizontally.
        -> [(name, T, finger_q_open)]"""
        g = g or self._mp1_geom()
        knob = self.aff("head/aff_knob")[:3, 3]
        disc = g["seat"] + (0.0313 + g["lift"]) * UP      # weight-disc mid-height (head at rest: seat + 31.3 mm)
        out = []
        for nm, c, w in (("knob", knob, 0.020), ("disc", disc, 0.028)):
            for phi in np.radians([105, 90, 120, 75] if nm == "knob" else [90, 75, 60]):
                for h in self.approach_dirs(side, c, (0, -20, 20)):
                    for sgn in (-1, 1):
                        X, Y, Z = pitched_axes(phi, h, sgn)
                        # pads at the sides of the round part: pad centre on its axis (fingers straddle it)
                        out.append((nm, tcp_matrix(X, Y, Z, c - PAD_X * X - (F_TIP - 0.006) * Z), w))
        return out

    def knob_grasps(self, knob) -> list:
        return [T for _, T, _ in self.head_grasps(self.head_arm)]

    # the closed fingertips as a box in the hand_tcp frame (the last 4 mm of the fine-tip fingers: hand x 10-24.5 mm,
    # y +-4.4 mm, finger_footprint.py), centre and half extents
    TIP_BOX_C = np.array([0.0173, 0.0, F_TIP - 0.002])
    TIP_BOX_E = np.array([0.0072, 0.0044, 0.002])

    def swing_push(self, q_arm: float, out: bool, g=None, *, r: float = 0.017, phi: float = math.radians(60),
                   h=None, sgn: int = 1, side: str | None = None) -> np.ndarray:
        """TCP putting the closed fingertips against the sensor arm's fork / clamp block ``r`` from the pivot pin,
        on the side that pushes it OUT (toward the back, q decreasing) or IN, with the arm at ``q_arm``: the tip box's
        support point in the push direction touches the 6 mm wide fork. Hand pitched ``phi`` toward ``h`` (default:
        from the place arm's base); the tip box centred on the fork's mid-height."""
        g = g or self._mp1_geom()
        u = self.lab_dir(math.pi + q_arm)              # pivot -> sensor
        t = self.lab_dir(math.pi / 2 + q_arm)          # motion of the arm's points when swinging OUT
        push = t if out else -t
        bar = g["pivot"] + r * u
        # 0..17 mm from the pivot: the fork (mid-height 4.7 mm under its top); beyond: the sensor's lead strip (6 mm wide,
        # 0.5 mm Kapton at the sensor's top face, 6.6 mm under the fork top) up to the disc at 38 mm
        bar[2] = g["tab"][2] - (0.0047 if r <= 0.017 else 0.0066)
        h = self.heading_from(side or self.place_arm, bar) if h is None else h
        X, Y, Z = pitched_axes(phi, h, sgn)
        R = np.stack([X, Y, Z], axis=1)
        pl = R.T @ push
        sup = float(np.sum(np.abs(pl) * self.TIP_BOX_E))
        c = bar - (0.003 + sup) * push
        return tcp_matrix(X, Y, Z, c - R @ self.TIP_BOX_C)

    def swing_clear(self, path, g) -> float:
        """Smallest clearance (m) of the closed fine-tip fingers' blades (both fingers, their exact outline, not the
        23-27 mm collision spheres the planner ignores here) from the holder's posts, the pivot pedestal and the 'in'
        stop pin along a push path (GPU P8 dev6: the blade ran into the post beside the pivot at -25 deg; the hand
        stalled 18 mm short and the arm never swung further)."""
        y_h = np.r_[(g["pivot"] - g["seat"])[:2], 0.0]
        y_h /= np.linalg.norm(y_h)
        x_h = np.cross(y_h, UP)
        piv = g["pivot"]
        posts = [(piv + 0.009 * y_h, 0.005, 9.0), (piv - 0.107 * y_h, 0.005, 9.0),    # post beside the pivot / far post
                 (piv, 0.004, g["tab"][2] - 0.0093),                                  # pivot pedestal (below the fork)
                 (piv + 0.0051 * x_h - 0.010 * y_h, 0.002, g["tab"][2] + 0.0015)]     # 'in' stop pin
        best = 9.0
        for T in path:
            P_ = blade_points(T)
            dense = [P_[i] + a * (P_[i + 1] - P_[i]) for i in range(len(P_) - 1) for a in (0.0, 0.33, 0.67)] + [P_[-1]]
            Y = T[:3, 1]
            pts = np.array([p_ + d * Y for p_ in dense for d in (-0.005, 0.0, 0.005)])
            for c, rad, ztop in posts:
                sel = pts[:, 2] < ztop
                if sel.any():
                    best = min(best, float(np.min(np.linalg.norm((pts[sel] - c)[:, :2], axis=1))) - rad)
        return best

    def swing_path(self, q_from: float, q_to: float, out: bool, g=None, *, n: int = 25, **kw) -> list:
        """TCP poses pushing the sensor arm from ``q_from`` to ``q_to`` (hand orientation fixed)."""
        g = g or self._mp1_geom()
        T0 = self.swing_push(q_from, out, g, **kw)
        R0 = T0[:3, :3]
        out_l = []
        for q in np.linspace(q_from, q_to, n):
            T = self.swing_push(q, out, g, **kw)
            T[:3, :3] = R0
            out_l.append(T)
        return out_l

    def press_poses(self, aff_T) -> list:
        """Closed fingertips on a touch key: the lowest fingertip region (hand x 10-24.5 mm) on the key centre,
        pressing along the key normal tilted 0-45 deg further down (a touchscreen takes an oblique press; the scanned
        handheld meter stands in front of the screen's lower half), several rolls."""
        T = np.asarray(aff_T, float)
        n0, c = T[:3, 2], T[:3, 3]
        out = []
        for tilt in np.radians([30, 40, 50, 20, 0]):
            hz = n0 - np.dot(n0, UP) * UP
            hz /= np.linalg.norm(hz)
            el = math.atan2(-np.dot(n0, UP), np.dot(n0, hz)) + tilt
            n = math.cos(el) * hz - math.sin(el) * UP
            for roll in np.radians([0, 180, 90, -90]):
                a = np.cross(n, UP)
                a /= np.linalg.norm(a)
                b = np.cross(n, a)
                X = math.cos(roll) * a + math.sin(roll) * b
                Y = np.cross(n, X)
                out.append(tcp_matrix(X, Y, n, c - 0.017 * X - (F_TIP - 0.001) * n))
        return out

    # ------------------------------------------------------------------ motion helpers
    def cart(self, side, T_goal, *, ck, label, holding_mass=0.0, step=0.003, from_cmd=False, margin=None, stroke=False) -> StepResult:
        if margin is not None:
            with _Margin(self.checkers[side], margin):
                return self.cart(side, T_goal, ck=ck, label=label, holding_mass=holding_mass, step=step, from_cmd=from_cmd, stroke=stroke)
        """Straight TCP line, capacity checked (payload ``holding_mass`` kg at the TCP). ``from_cmd``: start from the
        arm's last commanded configuration instead of the measured one (an arm sagging under a load keeps its
        position target; starting from the sagged pose would command it lower still)."""
        pl = self.planners[side]
        q0 = self.q_cmd[side] if from_cmd and side in getattr(self, "q_cmd", {}) else self.q(side)
        if not hasattr(self, "q_cmd"):
            self.q_cmd = {}
        path = pl.cartesian(q0, Pose.from_matrix(T_goal), step=step, **ck)
        if path is None and "joint jump" in pl.last_status:
            path = pl.cartesian(q0, Pose.from_matrix(T_goal), step=0.0015, **ck)
        if path is None:
            self.note("linear_failed", label=label, side=side, status=pl.last_status)
            return StepResult(False, f"no straight-line path ({label}: {pl.last_status})")
        if stroke:   # a gripped stroke (carry, lift once pinched): Transfer.time_stroke, contact caps as its fallback
            traj, rep, mode, tcp_v = self.time_stroke(side, path, payload=holding_mass, label=label)
        else:
            traj = smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
            rep = check_trajectory(self.models[side], traj, payload_mass=holding_mass,
                                   theta0=self.ex.monitors[side].theta if self.ex else None)
            mode, tcp_v = "contact", None
        self.note("linear", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2), capacity_ok=rep.ok,
                  peak_ratio=rep.peak_ratio.round(2).tolist(), timing=mode, **({"tcp_mps": tcp_v} if tcp_v is not None else {}))
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        self.q_cmd[side] = np.asarray(path[-1], float)
        return self.ex.follow(side, traj)

    def slow_line(self, side, T_goal, speed, *, ck, label, holding_mass=0.0, margin=0.003, from_cmd=False, run=True):
        if margin is not None:
            with _Margin(self.checkers[side], margin):
                return self.slow_line(side, T_goal, speed, ck=ck, label=label, holding_mass=holding_mass, margin=None, from_cmd=from_cmd, run=run)
        """Straight TCP line at a constant slow TCP speed (m/s), e.g. 4 mm/s for a sample's last millimetres.
        ``from_cmd``: from the arm's last commanded configuration (see cart)."""
        pl = self.planners[side]
        q0 = self.q_cmd[side] if from_cmd and side in getattr(self, "q_cmd", {}) else self.q(side)
        path = pl.cartesian(q0, Pose.from_matrix(T_goal), step=0.0005, **ck)
        if path is None:
            self.note("linear_failed", label=label, side=side, status=pl.last_status)
            return StepResult(False, f"no straight-line path ({label})")
        from openyam_bench.control.trajectory import Trajectory

        L = float(np.linalg.norm(np.asarray(T_goal)[:3, 3] - self.models[side].tcp_pose(q0).position))
        T = max(0.2, L / speed)
        t = np.linspace(0, T, len(path))
        traj = Trajectory(t, np.array(path))
        rep = check_trajectory(self.models[side], traj, payload_mass=holding_mass,
                               theta0=self.ex.monitors[side].theta if self.ex else None)
        self.note("slow_line", label=label, side=side, mm=round(1e3 * L, 1), duration=round(T, 2), capacity_ok=rep.ok)
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        if not hasattr(self, "q_cmd"):
            self.q_cmd = {}
        self.q_cmd[side] = np.asarray(path[-1], float)
        if not run:   # the checked trajectory, for a parallel() with the other arm
            return traj
        return self.ex.follow(side, traj)

    def grip(self, side, position, **kw):
        """Executor.gripper + an event with its duration (the film cutter plays every motion at 1x)."""
        g = self.ex.gripper(side, position, **kw)
        self.note("gripper", side=side, target=round(float(position), 4), finger=round(float(g.info.get("position", 0.0)), 4),
                  duration=round(float(g.t_end - g.t_start), 2))
        return g

    def park_side(self, side, label=None):
        if np.max(np.abs(self.q(side) - self.home)) < 0.02:
            return StepResult(True, "")
        return self.plan_and_go(side, self.home, label=label or f"park {side}", ck=self._ck(side, avoid_balls=False), timeout=8.0)

    def past_deadline(self) -> bool:
        """LAB_WALL_DEADLINE (unix time): stop the task cleanly so a recording closes before a session cap kills it."""
        d = __import__("os").environ.get("LAB_WALL_DEADLINE", "")
        return bool(d) and __import__("time").time() > float(d)

    def step(self, verdict, name, r) -> bool:
        verdict["steps"][name] = {"ok": bool(r.ok), "reason": r.reason}
        self.note("step", name=name, ok=bool(r.ok), reason=r.reason)
        if r.ok and self.past_deadline():
            verdict["steps"]["wall-clock cap"] = {"ok": False, "reason": f"stopped after '{name}': session wall-clock cap"}
            self.note("wall_cap", after=name)
            return False
        return bool(r.ok)

    # ------------------------------------------------------------------ shared building blocks
    def ck_contact(self, side, *, finger_q, dyn=None, attached=None, margin=None) -> dict:
        ck = {**self._ck(side, avoid_balls=False, finger_q=finger_q), "ignore_env": "fingers"}
        if dyn is not None:
            ck["dynamic"] = dyn
        if attached is not None:
            ck["attached"] = attached
        return ck

    def ik(self, side, T, ck, seed=None, margin=None):
        pl = self.planners[side]
        seed = self.q(side) if seed is None else seed
        if margin is None:
            return pl.ik(Pose.from_matrix(T), seed, collision_kwargs=ck)
        with _Margin(self.checkers[side], margin):
            return pl.ik(Pose.from_matrix(T), seed, collision_kwargs=ck)

    def go_pose(self, side, T, *, ck, label, margin=None, payload=0.0, seed=None) -> StepResult:
        """Plan to the TCP pose ``T`` (collision-free IK closest to ``seed`` (default: now), then RRT) and execute it.
        Seed with the configuration of the contact move that follows, so the straight line from there stays on the
        same IK branch."""
        q = self.ik(side, T, ck, margin=margin, seed=seed)
        if q is None:
            self.note("ik_failed", label=label, side=side, status=self.planners[side].last_status)
            return StepResult(False, f"no collision-free IK ({label})")
        if margin is None:
            return self.plan_and_go_payload(side, q, ck=ck, label=label, payload=payload)
        with _Margin(self.checkers[side], margin):
            return self.plan_and_go_payload(side, q, ck=ck, label=label, payload=payload)

    def plan_and_go_payload(self, side, q_goal, *, ck, label, payload=0.0, timeout=6.0) -> StepResult:
        if payload <= 0.0:
            return self.plan_and_go(side, q_goal, label=label, ck=ck, timeout=timeout)
        pl = self.planners[side]
        q0 = self.q(side)
        # a fixed joint goal: the angles nearest the start (goal_nearest_turn; bit for bit unchanged unless more than planner.GOAL_TURN_THRESHOLD away)
        q_goal = self.goal_nearest_turn(side, q0, np.asarray(q_goal, float), label=label, site="thermal.plan_and_go_payload")
        path = pl.plan(q0, q_goal, timeout=timeout, seed=len(self.events), **ck)
        if path is None:
            self.note("plan_failed", label=label, side=side, status=pl.last_status)
            return StepResult(False, f"no collision-free path ({label}: {pl.last_status})")
        traj = self.time_path(side, path, slow=True, ck=ck)
        rep = check_trajectory(self.models[side], traj, payload_mass=payload, theta0=self.ex.monitors[side].theta)
        self.note("plan", label=label, side=side, waypoints=len(path), duration=round(float(traj.duration), 2), capacity_ok=rep.ok,
                  payload=payload, peak_ratio=rep.peak_ratio.round(2).tolist())
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        return self.ex.follow(side, traj)

    def follow_qs(self, side, qs, *, label, payload=0.0) -> StepResult:
        traj = self._exact_time(side, qs, slow=True)
        rep = check_trajectory(self.models[side], traj, payload_mass=payload, theta0=self.ex.monitors[side].theta)
        self.note("path", label=label, side=side, waypoints=len(qs), duration=round(float(traj.duration), 2), capacity_ok=rep.ok)
        if not rep.ok:
            return StepResult(False, f"capacity check failed ({label}): {rep.detail}")
        return self.ex.follow(side, traj)

    # IK seeds for the holder contact moves (joint configurations that reach the MP-1 holder from this cart pose)
    seed_bank = {"left": [np.array([-0.59, 1.906, 1.565, 0.088, 0.02, 0.0]), np.array([-0.749, 1.969, 1.639, -0.015, -0.699, -0.227]),
                          np.array([-0.415, 1.763, 2.213, -1.238, -0.298, -0.283])]}

    def retreat(self, side, *, ck, label, dist=0.03) -> StepResult:
        """Take the hand away from a contact: straight back along its approach axis, else up, else back and up."""
        T = self.tcp(side)
        Z = T[:3, 2]
        r = StepResult(False, "no retreat")
        for d in (-dist * Z, dist * UP, -0.7 * dist * Z + 0.7 * dist * UP, -0.5 * dist * Z):
            r = self.cart(side, _shift(T, d), ck=ck, label=label, margin=0.0)
            if r.ok:
                return r
        return r

    def servo_tip(self, side, tip_in_hand, p_goal, *, ck, label, tol=0.0008, iters=4, xy_goal=None, holding_mass=0.045):
        """Steer the held probe's tip (``tip_in_hand``, a hand-frame point) to ``p_goal`` (or only horizontally onto
        ``xy_goal``): measure the hand (FK of the joint encoders), shift the arm's commanded pose by the tip's error,
        repeat (the soft Anvil position loop leaves the hand a few mm off its target). -> (StepResult, last error)"""
        r, e = StepResult(True, ""), np.zeros(3)
        for k in range(iters + 1):
            self.ex.settle(0.2)
            tip = (self.tcp(side) @ np.r_[tip_in_hand, 1.0])[:3]
            e = (p_goal - tip) if p_goal is not None else np.r_[np.asarray(xy_goal, float) - tip[:2], 0.0]
            self.note("tip_servo", label=label, k=k, err_mm=np.round(1e3 * e, 1).tolist(), **self._gt_probe(side, tip_in_hand))
            if np.linalg.norm(e) < tol or k == iters:
                break
            Tc = self.models[side].tcp_pose(self.q_cmd[side]).matrix if side in getattr(self, "q_cmd", {}) else self.tcp(side)
            r = self.cart(side, _shift(Tc, e), ck=ck, label=f"{label} ({1e3 * np.linalg.norm(e):.1f} mm)", holding_mass=holding_mass,
                          step=0.001, from_cmd=True, margin=0.0)
            if not r.ok:
                break
        return r, e

    def _gt_probe(self, side, tip_in_hand) -> dict:   # (TCProbe: the probe tip's GT error)
        return {}

    def free_hand(self, side, *, margin, finger_q, label="hand clear", ck=None) -> bool:
        """Short straight moves (back along the approach, up, both) until the hand is outside the planner's margin, so
        the next free-space plan starts collision-free (GPU P8 dev7: after the sensor-arm push the hand sat 2 mm
        inside the 6 mm pre-grasp margin by the holder and the planner's own back-out line hit it)."""
        ck = self._ck(side, avoid_balls=False, finger_q=finger_q) if ck is None else ck
        for _ in range(4):
            with _Margin(self.checkers[side], margin):
                if not self.checkers[side].in_collision(self.q(side), **ck):
                    return True
            T = self.tcp(side)
            Z = T[:3, 2]
            if not any(self.cart(side, _shift(T, d), ck=self.ck_contact(side, finger_q=finger_q), label=label, margin=0.0).ok
                       for d in (-0.025 * Z, 0.025 * UP, 0.018 * UP - 0.018 * Z, 0.012 * UP)):
                return False
        with _Margin(self.checkers[side], margin):
            return not self.checkers[side].in_collision(self.q(side), **ck)

    def line_path(self, side, q_from, T_to, ck, margin=None, step=0.003):
        """Joint waypoints of a straight TCP line from ``q_from`` to ``T_to`` (collision-checked), or None."""
        pl = self.planners[side]
        if margin is None:
            return pl.cartesian(np.asarray(q_from, float), Pose.from_matrix(T_to), step=step, **ck)
        with _Margin(self.checkers[side], margin):
            return pl.cartesian(np.asarray(q_from, float), Pose.from_matrix(T_to), step=step, **ck)

    def ik_chain(self, side, poses, ck, seed, margin=None, jump=0.35):
        qs = []
        q = seed
        for T in poses:
            q2 = self.ik(side, T, ck, seed=q, margin=margin) if not qs else None
            if qs:
                pl = self.planners[side]
                r = pl.chain.ik(pl._base_inv @ Pose.from_matrix(T), q, restarts=0, max_iters=100, tol_m=2e-4, tol_rad=2e-3)
                q2 = None
                if r.success:
                    from .planner import _wrap_to
                    q2 = _wrap_to(r.q, q)
                    if np.max(np.abs(q2 - q)) > jump:
                        q2 = None
                    elif margin is not None:
                        with _Margin(self.checkers[side], margin):
                            q2 = None if self.checkers[side].in_collision(q2, **ck) else q2
                    elif self.checkers[side].in_collision(q2, **ck):
                        q2 = None
            if q2 is None:
                return None
            qs.append(q2)
            q = q2
        return qs

    def wait_state(self, pred, *, timeout, step=0.25, mid=None):
        t_end = self.ex.t + timeout
        st = self.state(self.machine(mid))
        while not pred(st) and self.ex.t < t_end and not self.past_deadline():
            self.ex.settle(step)
            st = self.state(self.machine(mid))
        return st


class TPS(ThermalStation):
    """P8: two-sided TPS on the MP-1 with the two Denstone halves, both arms (see the module docstring)."""

    def __init__(self, bench, cfg: dict, *, stage_path):
        super().__init__(bench, cfg, stage_path=stage_path)
        self.k_read = None

    # -------------------------------------------------------------- head arm
    def head_plan(self, g):
        H = self.head_arm
        for nm, T, w in self.head_grasps(H, g):
            ck = self.ck_contact(H, finger_q=w)
            q = self.ik(H, T, ck, seed=self.home)
            if q is None:
                continue
            ck["finger_q"] = 0.012
            path = self.planners[H].cartesian(q, Pose.from_matrix(_shift(T, UP * self.mc["head_lift"])), step=0.003, **ck)
            if path is None:
                continue
            rep = check_trajectory(self.models[H], smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow), payload_mass=self.mc["head_mass"], theta0=np.zeros(6))
            if not rep.ok:
                continue
            Z = T[:3, 2]
            pre = _shift(T, -0.05 * Z)
            q_pre = self.ik(H, pre, self._ck(H, avoid_balls=False, finger_q=w), seed=q)
            if q_pre is None:
                continue
            return {"name": nm, "T": T, "q": q, "pre": pre, "q_pre": q_pre, "open": w}
        return None

    def lift_head(self, hp) -> StepResult:
        H = self.head_arm
        self.caption(f"{H} hand: pinch the head's knob")
        # from the commanded pre-grasp (GPU dev4: the line from the MEASURED configuration, a soft-loop lag off it,
        # found no collision-free path at the 4 mm margin; offline the commanded one has 17 mm)
        self.q_cmd = getattr(self, "q_cmd", {})
        self.q_cmd[H] = np.asarray(hp["q_pre"], float)
        r = self.cart(H, hp["T"], ck=self.ck_contact(H, finger_q=hp["open"]), label="to the knob", margin=0.004, from_cmd=True)
        for mg in (0.002, 0.0):
            if r.ok:
                break
            r = self.cart(H, hp["T"], ck=self.ck_contact(H, finger_q=hp["open"]), label="to the knob", margin=mg)
        if not r.ok:
            q = self.q(H)
            with _Margin(self.checkers[H], 0.0):
                t = {k: round(float(v[0]) * 1e3, 1) for k, v in self.checkers[H].terms_batch(q[None], **self.ck_contact(H, finger_q=hp["open"])).items()}
            self.note("knob_line_diag", q_err=np.round(q - hp["q_pre"], 3).tolist(), terms_now_mm=t)
            return r
        g = self.grip(H, 0.0125 - 0.003, torque=GRIPPER.feedforward_torque, max_time=1.5, speed=0.03)
        pos = float(g.info.get("position", 0.0))
        self.note("close", side=H, on=hp["name"], finger=round(pos, 4), effort=round(float(g.info.get("effort", 0.0)), 3))
        # (P8 GPU dev20: a hand-over DISC grasp stopped at 24.4 mm, nothing between the pads, and the lift dragged the
        # holder 15 mm) the fingers must stop on the part: knob 25 mm (12.4 mm on GPU), disc 40 mm
        wide = (0.0125 if hp["name"] == "knob" else 0.020) + 0.004
        if pos < 0.006 or pos > wide:
            self.grip(H, hp["open"], max_time=0.5)
            return StepResult(False, f"{hp['name']} grasp missed (fingers at {2e3 * pos:.1f} mm)")
        self.caption(f"{H} hand lifts the dead-weight head {1e3 * self.mc['head_lift']:.0f} mm ({self.mc['head_mass']:.2f} kg) and holds it")
        return self.servo_head(self.mc["head_lift"], label="lift the head")

    def servo_head(self, lift_goal: float, *, label: str, step_mm: float = 12.0, tol: float = 0.003) -> StepResult:
        """Move the pinched head to ``lift_goal`` keeping its rod vertical: short Cartesian moves of the hand, each
        corrected by the knob's measured offset from where it should be (the holder's seat axis, the head's lift
        signal). The arm's position servo sags under the 0.72 kg head and a pull off the rod axis binds the rod in
        its crossbar bushing and tips the free-standing holder, so the knob, not the hand, is steered."""
        H = self.head_arm
        r = StepResult(True, "")
        lift0 = self.joint("head_slide")
        n = max(1, int(math.ceil(abs(lift_goal - lift0) / (step_mm * 1e-3))))
        for k in range(1, n + 7):
            m = self.machine()
            seat = self.aff("holder/aff_lower_seat", m)[:3, 3]
            knob = self.aff("head/aff_knob", m)[:3, 3]
            lift = self.joint("head_slide", m)
            want_lift = lift0 + (lift_goal - lift0) * min(1.0, k / n)
            e = np.array([seat[0] - knob[0], seat[1] - knob[1], want_lift - lift])
            if k > n and np.max(np.abs(e)) < tol:
                break
            T = _shift(self.models[H].tcp_pose(self.q_cmd[H]).matrix, e)
            r = self.cart(H, T, ck=self.ck_contact(H, finger_q=0.010), label=f"{label} ({1e3 * want_lift:.0f} mm)",
                          holding_mass=self.mc["head_mass"], step=0.002, from_cmd=True, margin=0.003, stroke=True)
            if not r.ok:   # (P8 GPU dev10: the last 11 mm down onto the rest, sensor arm out: no line at 3 mm) the same move at 1 mm
                r = self.cart(H, T, ck=self.ck_contact(H, finger_q=0.010), label=f"{label} ({1e3 * want_lift:.0f} mm, 1 mm margin)",
                              holding_mass=self.mc["head_mass"], step=0.002, from_cmd=True, margin=0.001, stroke=True)
            if not r.ok:
                break
            self.ex.settle(0.15)
        lift = self.joint("head_slide")
        knob = self.aff("head/aff_knob")[:3, 3]
        seat = self.aff("holder/aff_lower_seat")[:3, 3]
        self.note("head_lift", lift_mm=round(1e3 * lift, 1), goal_mm=round(1e3 * lift_goal, 1), seat_lab=np.round(self.to_lab(seat), 4).tolist(),
                  rod_off_axis_mm=round(1e3 * float(np.hypot(*(knob - seat)[:2])), 1))
        if r.ok and abs(lift - lift_goal) > 0.012:
            return StepResult(False, f"head at {1e3 * lift:.1f} mm, wanted {1e3 * lift_goal:.0f} mm")
        return r

    def lower_head(self) -> StepResult:
        """Lower the held head onto the upper dome (rests at lift ~9-10 mm) and let go 1 mm above it."""
        H = self.head_arm
        rest = 0.0098   # pad on the upper dome (flat face + sensor 1.2 mm + 14 mm dome vs the no-sample rest)
        self.caption(f"{H} hand lowers the head onto the upper half: clamp = head weight")
        r = self.servo_head(rest + 0.001, label="lower the head", step_mm=10.0)
        self.grip(H, 0.022, max_time=0.8)
        self.ex.settle(0.4)
        self.note("head_lowered", lift_mm=round(1e3 * self.joint("head_slide"), 1))
        return r

    # -------------------------------------------------------------- sensor arm
    def swing(self, side, out: bool, dyn, passes: int = 5) -> StepResult:
        """Swing the sensor arm out / in with fingertip pushes. The 2 g arm slips off the fixed-orientation fingertips
        part way (dev 2026-11-12: one push from -0 to -54 deg left it at -34 deg), so the push overshoots the goal and is
        repeated from the arm's measured angle (up to ``passes`` pushes)."""
        r = StepResult(False, "no push")
        for k in range(passes):
            if self.past_deadline():
                return StepResult(False, "wall-clock cap reached (session deadline)")
            r = self._swing_once(side, out, dyn, k)
            if r.ok or not r.reason.startswith("sensor arm not"):
                return r
            self.note("sensor_arm_repush", out=out, after_pass=k + 1, reason=r.reason)
        return r

    def plan_swing(self, side, out: bool, dyn, q0: float, k: int = 0, g=None, seed=None):
        """Plan one fingertip push of the sensor arm from its angle ``q0`` (no motion). -> (best | None, tried, q1s)
        with best = (phi, sgn, path, qs, pre, q_pre, rr, q1, mg)."""
        g = g or self._mp1_geom()
        # 'in': at most 23-34 deg per push with the hand orientation of its start (live: no fixed-orientation push path
        # over the whole -55 -> +2 deg sweep under the raised head); the passes in swing() chain the pushes
        q1s = (-1.30, -1.15, -0.95) if out else tuple(dict.fromkeys(min(0.03, q0 + d_) for d_ in (0.6, 0.4)))
        lead = 0.12 if out else -0.12
        # fingers not checked (their collision spheres are 23-27 mm, far coarser than the holder's 2 mm stop pins): the
        # push point is chosen so the tip clears the 'in' stop pin (it touches the fork's front face 10 mm from the
        # pivot): 20 mm out, on the fork's end and the sensor's clamp block / lead strip
        ck = self.ck_contact(side, finger_q=0.0, dyn=dyn)
        tried = []
        # the push radius matters most (dev 2026-11-12: r 18 mm slid past the fork end, r 22 mm swung it), then the
        # overshoot, then the hand pitch
        # re-pushes from part way out: r 20 mm first (live: -36.5 -> -51.7 deg at r 20; r 22 crept -33.2 -> -33.9 -> -38.0)
        rrs = ((0.020, 0.022, 0.018) if k else (0.022, 0.020, 0.018)) if out else (0.022, 0.020, 0.024, 0.026)
        cands = ([(rr_, q_, p_, 0.001) for rr_ in rrs for q_ in q1s for p_ in np.radians([75, 70, 80, 65, 85])] if out else
                 [(rr_, q_, p_, 0.001) for q_ in q1s for rr_ in rrs for p_ in np.radians([75, 70, 80, 65, 85, 60, 90])])
        if not out:
            # then 2 mm into the head's sphere model (its spheres are ~3 mm proud of the plate / pad)
            cands += [(c_[0], c_[1], c_[2], -0.002) for c_ in cands]
        seeds = [self.q(side) if seed is None else seed, self.home, *self.seed_bank.get(side, [])]
        h0 = self.heading_from(side, g["pivot"])
        for rr, q1, phi, mg in cands:
            for sgn, off in ((s_, o_) for s_ in (-1, 1) for o_ in (0, 20, -20, 40, -40, -60, 60)):
                path = self.swing_path(q0 + lead, q1, out, g, phi=phi, sgn=sgn, r=rr, side=side, h=_rz(math.radians(off)) @ h0)
                if self.swing_clear(path, g) < 0.0015:
                    tried.append((round(math.degrees(phi)), sgn, rr, off, "blade on the holder"))
                    continue
                qs = None
                for sd in seeds:
                    # margin 1 mm: the head's spheres are ~3 mm proud of the plate / pad (head_spheres)
                    qs = self.ik_chain(side, path, ck, sd, margin=mg)
                    if qs is not None:
                        break
                if qs is None:
                    tried.append((round(math.degrees(phi)), sgn, rr, "chain"))
                    continue
                for back in (0.03, 0.02, 0.04):
                    pre = _shift(path[0], -back * path[0][:3, 2] + 0.005 * UP)
                    q_pre = self.ik(side, pre, ck, seed=qs[0], margin=0.004)
                    if q_pre is None:
                        continue
                    lp = self.line_path(side, q_pre, path[0], ck, margin=min(0.002, mg + 0.001))
                    if lp is None:
                        continue
                    return (phi, sgn, path, qs, pre, q_pre, rr, q1, mg), tried, q1s
                tried.append((round(math.degrees(phi)), sgn, rr, "approach"))
        return None, tried, q1s

    # -------------------------------------------------------------- sensor arm by its hub lever (lab-world holder lever)
    def holder_mesh(self) -> HolderMesh:
        if getattr(self, "_hm", None) is None:
            self._hm = HolderMesh(self, self._stage_path, self.mc["root"])
        return self._hm

    def lever_T(self, q_arm, lg, base, rl, phi, sgn, h, inward=True) -> np.ndarray:
        """TCP putting the closed fingertips (their tip box) against the side of the hub lever ``rl`` from the pivot that
        swings the arm IN (q increasing) or out, the lever at hinge angle ``q_arm``; ``base`` = the live pivot (hub
        centre); hand pitched ``phi`` toward ``h``."""
        v = _rz(q_arm) @ lg["v"]
        m = np.cross(UP, v)                                  # motion of the lever's points when q increases (in)
        p = base + rl * v + lg["w_mid"] * m + 0.5 * (lg["z0"] + lg["z1"]) * UP
        push = m if inward else -m
        X, Y, Z = pitched_axes(phi, h, sgn)
        R = np.stack([X, Y, Z], axis=1)
        sup = float(np.sum(np.abs(R.T @ push) * self.TIP_BOX_E))
        c = p - (lg["half_w"] + 0.0005 + sup) * push
        return tcp_matrix(X, Y, Z, c - R @ self.TIP_BOX_C)

    def plan_lever(self, side, inward: bool, dyn, q0: float, q1: float, *, min_clear=0.003, wall_s=150.0):
        """One fixed-orientation fingertip push of the hub lever from ``q0`` to ``q1`` (no motion): every pose of the
        push and of its approach line >= ``min_clear`` from every holder part but the lever (HolderMesh, exact
        fingers), then the runtime IK chain. Candidate order = the offline screen's best first (P8 lever screen:
        lever tip - 3 mm, pitch 75, hand from straight in front, 5.2-5.3 mm, reachable for either arm).
        -> (best | None, tried) with best = dict(path, qs, pre, q_pre, ...). The candidate grid is finite, so the search is
        deterministic; ``wall_s`` x planner.WALL_SAFETY wall seconds is only a safety net (until 2026-11-14 ``wall_s``
        itself cut the search, so a loaded box tried fewer candidates)."""
        import time as _time

        from .planner import WALL_SAFETY

        hm = self.holder_mesh()
        lg = hm.lever_geom()
        if lg is None:
            return None, ["no lever on this holder"]
        m = self.machine()
        seat = self.aff("holder/aff_lower_seat", m)[:3, 3]
        lift = self.joint("head_slide", m)
        shift = seat - hm.seat0
        base = hm.pivot0 + shift
        parts_q = {}

        def parts(q):
            k_ = round(float(q), 3)
            if k_ not in parts_q:
                parts_q[k_] = hm.posed(q, lift, shift)
            return parts_q[k_]

        lead = 0.06 if inward else -0.06
        qs_ = np.linspace(q0 - lead, q1, max(8, int(abs(q1 - q0 + lead) / math.radians(3)) + 1))
        ck = self.ck_contact(side, finger_q=0.0, dyn=dyn)
        seeds = [self.q(side), self.home, *self.seed_bank.get(side, [])]
        tried, t_start = [], _time.monotonic()
        hd0 = self.into()
        # the pushed body (knob + the lever bar it hangs from: the finger beside the knob passes ~2.9 mm from the bar
        # above it, the same rigid lever); everything else, the hub cap included, keeps min_clear
        skip = tuple(n for n in hm.lever if n.endswith("knob") or n.endswith("/lever")) or tuple(hm.lever)
        rls = (lg["tip"],) if lg.get("knob") else (lg["tip"] - 0.003, lg["tip"] - 0.007, lg["tip"] - 0.012)
        # headings (deg from straight in, + = to the left): the screen's best for the left arm first (-60: 4.0 mm,
        # -45: 3.3 mm, lever knob, from -53 deg out)
        hds = (-60, -45, -75, -30, -15, 0, 15, 30, 45, 60) if side == "left" else (0, 15, -15, 30, -30, 45, -45, 60, -60)
        for rl in rls:
            for phi in (75, 60, 45, 30):
                for hd in hds:
                    for sgn in (-1, 1):
                        if _time.monotonic() - t_start > WALL_SAFETY * wall_s:
                            log.warning("plan_lever: WALL-TIME SAFETY CAP %.0f s hit after %d candidates (nondeterministic)",
                                        WALL_SAFETY * wall_s, len(tried))
                            tried.append("wall-time safety cap (nondeterministic)")
                            return None, tried
                        h = _rz(math.radians(hd)) @ hd0
                        path = [self.lever_T(q, lg, base, rl, math.radians(phi), sgn, h, inward) for q in qs_]
                        R0 = path[0][:3, :3]
                        for T in path:
                            T[:3, :3] = R0
                        pre = _shift(path[0], -0.035 * R0[:, 2] + 0.005 * UP)
                        worst = (9.0, "")
                        checks = [(q0, pre + a * (path[0] - pre)) for a in (0.0, 0.25, 0.5, 0.75)]
                        checks += [(max(q, q0) if inward else min(q, q0), T) for q, T in zip(qs_, path)]
                        for qa, T in checks:
                            d = hm.clearance(side, T, 0.0, parts(qa), skip=skip)
                            if d[0] < worst[0]:
                                worst = d
                            if worst[0] < min_clear:
                                break
                        if worst[0] < min_clear:
                            tried.append((round(rl * 1e3), phi, hd, sgn, f"{worst[1]} {1e3 * worst[0]:.1f} mm"))
                            continue
                        qs = None
                        for mg in (0.003, 0.001):
                            for sd in seeds:
                                qs = self.ik_chain(side, path, ck, sd, margin=mg, jump=0.5)
                                if qs is not None:
                                    break
                            if qs is not None:
                                break
                        if qs is None:
                            tried.append((round(rl * 1e3), phi, hd, sgn, "ik chain"))
                            continue
                        q_pre = self.ik(side, pre, ck, seed=qs[0], margin=0.004)
                        if q_pre is None or self.line_path(side, q_pre, path[0], ck, margin=0.002) is None:
                            tried.append((round(rl * 1e3), phi, hd, sgn, "approach"))
                            continue
                        bar = min((hm.clearance(side, T, 0.0, {k_: v_ for k_, v_ in parts(max(q, q0) if inward else min(q, q0)).items() if k_ in skip and not k_.endswith("knob")})[0]
                                   for q, T in zip(qs_, path)), default=0.02)
                        return {"path": path, "qs": qs, "pre": pre, "q_pre": q_pre, "rl": rl, "phi": phi, "hd": hd, "sgn": sgn,
                                "clear_mm": round(1e3 * worst[0], 1), "near": worst[1], "bar_mm": round(1e3 * bar, 1), "q1": q1}, tried
        return None, tried

    def swing_lever(self, side, inward: bool, dyn, passes: int = 3) -> StepResult:
        """Swing the sensor arm in (or out) by a fingertip push on its hub lever (lab-world's lever on the generic
        holder), repeated from the measured angle if it stops short."""
        r = StepResult(False, "no lever push")
        for k in range(passes):
            if self.past_deadline():
                return StepResult(False, "wall-clock cap reached (session deadline)")
            q0 = self.joint("sensor_hinge")
            # in: to 1 deg past 'in' (the stop pin takes the rest, slowly: follow_qs is the slow profile); out: to
            # lever_out_rad, short of full out (from there the knob sits against the lower half: no push back in)
            q1 = min(0.017, q0 + 1.2) if inward else max(float(self.mc.get("lever_out_rad", -1.0)), q0 - 1.2)
            best, tried = self.plan_lever(side, inward, dyn, q0, q1)
            if best is None:
                self.note("lever_plan_failed", inward=inward, q_deg=round(math.degrees(q0), 1), tried=tried[:16], n=len(tried))
                return StepResult(False, f"sensor arm {'in' if inward else 'out'}: no lever push with {3} mm clearance")
            self.note("lever_plan", inward=inward, q_deg=round(math.degrees(q0), 1), rl_mm=round(1e3 * best["rl"], 1), pitch=best["phi"],
                      heading=best["hd"], sgn=best["sgn"], clear_mm=best["clear_mm"], nearest=best["near"], lever_bar_mm=best["bar_mm"], n_rejected=len(tried))
            self.caption(f"{side} fingertip pushes the sensor arm's lever: the arm swings {'back in over the lower half' if inward else 'out'}"
                         + (" (pushes again)" if k else ""), cam=f"wrist_{side[0]}")
            ck = self.ck_contact(side, finger_q=0.0, dyn=dyn)
            self.grip(side, 0.0, max_time=0.5)
            self.free_hand(side, margin=0.004, finger_q=0.0, label="lever: hand clear", ck=ck)
            with _Margin(self.checkers[side], 0.004):
                r = self.plan_and_go(side, best["q_pre"], label="lever: approach", ck=ck, timeout=6.0)
            if not r.ok:
                return r
            r = self.cart(side, best["path"][0], ck=ck, label="lever: fingertip to the lever", margin=0.002)
            if not r.ok:
                return r
            qs = self.ik_chain(side, best["path"], ck, self.q(side), margin=0.0, jump=0.5) or best["qs"]
            r = self.follow_qs(side, qs, label="lever: push")
            self.ex.settle(0.3)
            qa = self.joint("sensor_hinge")
            self.note("sensor_arm", out=not inward, q_deg=round(math.degrees(qa), 1), via="lever", push=k + 1)
            self.retreat(side, ck=self.ck_contact(side, finger_q=0.0, dyn=dyn), label="lever: hand away")
            if inward and abs(qa) <= math.radians(2.0):
                return StepResult(True, "", info={"q_deg": math.degrees(qa)})
            if not inward and qa <= float(self.mc.get("out_min_rad", -1.05)):
                return StepResult(True, "", info={"q_deg": math.degrees(qa)})
            r = StepResult(False, f"sensor arm not {'in' if inward else 'out'} ({math.degrees(qa):.1f} deg)")
            self.note("sensor_arm_repush", out=not inward, after_pass=k + 1, reason=r.reason)
        return r

    def _swing_once(self, side, out: bool, dyn, k: int = 0) -> StepResult:
        g = self._mp1_geom()
        q0 = g["q_arm"]
        lead = 0.12 if out else -0.12
        ck = self.ck_contact(side, finger_q=0.0, dyn=dyn)
        ck_pre = ck
        best, tried, q1s = self.plan_swing(side, out, dyn, q0, k, g)
        if best is None:
            # diagnosis: along the most likely candidate, the first pose without a collision-free IK and its terms
            path = self.swing_path(q0 + lead, q1s[-1], out, g, phi=math.radians(75), sgn=-1, r=0.018, side=side)
            diag = []
            for i, T in enumerate(path[::4]):
                q = self.planners[side].ik(Pose.from_matrix(T), self.home, collision_kwargs={"ignore_env": True})
                if q is None:
                    diag.append((i * 4, "no ik"))
                    continue
                t = {k: round(float(v[0]) * 1e3, 1) for k, v in self.checkers[side].terms_batch(q[None], **ck).items()}
                c, rr_, _ = self.models[side].spheres_world(q, 0.0)
                sl = self.models[side].sphere_link
                dd = self.env.distance(c) - rr_
                j = int(np.argmin(np.where(sl > 2, dd, 9.0)))
                diag.append((i * 4, t, self.models[side].link_names[sl[j]], np.round(self.to_lab(c[j]), 3).tolist()))
            self.note("swing_plan_failed", out=out, tried=tried[:12], diag=diag, other_q=np.round(self.q("right" if side == "left" else "left"), 3).tolist())
            return StepResult(False, f"sensor arm {'out' if out else 'in'}: no reachable push path")
        phi, sgn, path, qs, pre, q_pre, rr, q1, mg = best
        self.caption(f"{side} hand swings the TPS sensor arm {'out' if out else 'back in over the lower half'}"
                     + (" (pushes again: it slipped off the fingertips)" if k else ""), cam=f"wrist_{side[0]}")
        self.grip(side, 0.0, max_time=0.5)
        self.free_hand(side, margin=0.004, finger_q=0.0, label="sensor arm: hand clear", ck=ck_pre)
        with _Margin(self.checkers[side], 0.004):
            r = self.plan_and_go(side, q_pre, label="sensor arm: approach", ck=ck_pre, timeout=6.0)
        if not r.ok:
            return r
        r = self.cart(side, path[0], ck=ck, label="sensor arm: tip to the fork", margin=0.002)
        if not r.ok:
            return r
        qs = self.ik_chain(side, path, ck, self.q(side), margin=min(0.0, mg)) or self.ik_chain(side, path, {**ck, "ignore_env": True}, self.q(side))
        if qs is None:
            return StepResult(False, "push path lost")
        r = self.follow_qs(side, qs, label="sensor arm: push")
        self.ex.settle(0.2)
        qa = self.joint("sensor_hinge")
        self.note("sensor_arm", out=out, q_deg=round(math.degrees(qa), 1), phi=round(math.degrees(phi)), sgn=sgn, r_mm=round(1e3 * rr, 1),
                  push_to_deg=round(math.degrees(q1), 1), push=k + 1)
        self.retreat(side, ck=self.ck_contact(side, finger_q=0.0, dyn=dyn), label="sensor arm: hand away")
        # out far enough to swing back in (offline, blades clear of the holder: plannable from >= 60 deg out, not from
        # 53 deg where GPU dev9's single push left it); re-pushed from where it is (plannable from 53 deg)
        if out and qa > float(self.mc.get("out_min_rad", -1.05)):
            return StepResult(False, f"sensor arm not out ({math.degrees(qa):.1f} deg)")
        if not out and abs(qa) > math.radians(2.0):
            return StepResult(False, f"sensor arm not in ({math.degrees(qa):.1f} deg)")
        return StepResult(True, "", info={"q_deg": math.degrees(qa)})

    # -------------------------------------------------------------- hemispheres
    def plan_hemi(self, side, kind, o, place_o, dyn):
        """Pick (in the dish) + place (in the holder) pair with the same hand pitch/sense; the approach lines and the
        lift checked. -> (plan | None, failure counts)"""
        open_q = 0.020
        why = {}

        def f(k):
            why[k] = why.get(k, 0) + 1

        for phi in np.radians(self.mc["pitch_deg"]):
            for sgn in (-1, 1):
                pl_ = None
                for h in self.approach_dirs(side, place_o, (0, 30, -30, 15, -15, 45)):
                    Tl = self.hemi_grasp(place_o, kind, phi, h, sgn)
                    ck = self.ck_contact(side, finger_q=0.0135, dyn=dyn, attached=self.hemi_attached(Tl, place_o, kind))
                    ql = self.ik(side, Tl, ck, seed=self.home, margin=0.003)
                    if ql is None:
                        f("place ik")
                        continue
                    pre_l = _shift(Tl, -0.04 * Tl[:3, 2] + 0.005 * UP)
                    q_pre_l = self.ik(side, pre_l, ck, seed=ql, margin=0.004)
                    if q_pre_l is None:
                        f("pre-place ik")
                        continue
                    if self.line_path(side, q_pre_l, _shift(Tl, 0.003 * UP), ck, margin=0.002) is None:
                        f("place line")
                        continue
                    pl_ = (Tl, pre_l, q_pre_l)
                    break
                if pl_ is None:
                    continue
                for h in self.approach_dirs(side, o, (0, 15, -15, 30, -30, 45, -45)):
                    Tp = self.hemi_grasp(o, kind, phi, h, sgn)
                    if self.blade_clear(Tp) < 0.0008:
                        f("pick: fingers into the MP-1")
                        continue
                    ck = self.ck_contact(side, finger_q=open_q)
                    qp = self.ik(side, Tp, ck, seed=self.home, margin=0.003)
                    if qp is None:
                        f("pick ik")
                        continue
                    pre_p = _shift(Tp, -0.04 * Tp[:3, 2] + 0.01 * UP)
                    q_pre_p = self.ik(side, pre_p, self._ck(side, avoid_balls=False, finger_q=open_q), seed=qp, margin=0.005)
                    if q_pre_p is None:
                        f("pre-pick ik")
                        continue
                    if self.line_path(side, q_pre_p, Tp, ck, margin=0.002) is None:
                        f("pick line")
                        continue
                    if self.line_path(side, qp, _shift(Tp, 0.04 * UP), self.ck_contact(side, finger_q=0.0135), margin=0.002) is None:
                        f("lift line")
                        continue
                    return {"phi": phi, "sgn": sgn, "Tp": Tp, "pre_p": pre_p, "Tl": pl_[0], "pre_l": pl_[1], "qp": q_pre_p, "ql": pl_[2]}, why
        return None, why

    def carry_hemi(self, side, hemi, place_o, dyn, *, label) -> StepResult:
        kind, o = hemi["kind"], np.asarray(hemi["o"], float)
        open_q = 0.020
        plan, why = self.plan_hemi(side, kind, o, place_o, dyn)
        if plan is None:
            self.note("hemi_plan_failed", label=label, why=why)
        if plan is None:
            return StepResult(False, f"{label}: no reachable pick + place pair")
        self.note("hemi_plan", label=label, kind=kind, pitch=round(math.degrees(plan["phi"])), sgn=plan["sgn"])
        self.caption(f"{side} hand picks the {label} ({'cut face up' if kind == 'dome_down' else 'cut face down'})", cam=f"wrist_{side[0]}")
        self.grip(side, open_q, max_time=0.6)
        self.free_hand(side, margin=0.006, finger_q=open_q, label=f"{label}: hand clear")
        with _Margin(self.checkers[side], 0.006):
            r = self.plan_and_go(side, plan["qp"], label=f"{label}: pre-grasp", ck=self._ck(side, avoid_balls=False, finger_q=open_q), timeout=6.0)
        if not r.ok:
            return r
        r = self.cart(side, plan["Tp"], ck=self.ck_contact(side, finger_q=open_q), label=f"{label}: approach", margin=0.002)
        if not r.ok:
            return r
        # close the loop on the hand before the fingers close (GPU lesson, Transfer.pick): the soft position loop leaves
        # it a few mm off; the joint encoders (FK) say where it is, the wrist camera where the half is
        self.servo_tip(side, np.zeros(3), plan["Tp"][:3, 3], ck=self.ck_contact(side, finger_q=open_q), label=f"{label}: centre the fingers",
                       tol=0.001, iters=2, holding_mass=0.0)
        self.ex.settle(0.1)
        # GPU lesson (Transfer.pick): 2 mm preload inside the half's width at the pads (the gentler target slid out on GPU)
        tgt = self.pad_halfwidth(kind) - 0.002
        # torque=None: the plain Anvil close (default 0.8 N*m feed-forward), not the force-commanded squeeze. A
        # free half-ball on its dome squeezes out of the pads during the light find (P8 GPU dev13/15/16: fingers past
        # the target, effort 0; dev10/11 plain: 13.1-13.5 mm held). A free light object, no launch risk (lead, 14:55Z)
        g = self.grip(side, tgt, torque=None, max_time=2.5, speed=0.02)
        pos = float(g.info.get("position", 0.0))
        if pos < tgt + 0.0008:
            # (P8 GPU dev13, the force-commanded close: the fingers ended at 9.6 mm, past the 11.6 mm target,
            # effort 0: nothing between the pads) open, centre again and close once more
            self.note("close_missed", side=side, on=label, finger=round(pos, 4), target=round(tgt, 4), info={k: g.info.get(k) for k in ("one_sided", "effort")})
            self.grip(side, open_q, max_time=0.6)
            self.ex.settle(0.2)
            self.servo_tip(side, np.zeros(3), plan["Tp"][:3, 3], ck=self.ck_contact(side, finger_q=open_q), label=f"{label}: centre the fingers again",
                           tol=0.001, iters=2, holding_mass=0.0)
            self.ex.settle(0.1)
            g = self.grip(side, tgt, torque=None, max_time=2.5, speed=0.02)
            pos = float(g.info.get("position", 0.0))
        tq = abs(float(g.info.get("effort", 0.0)))
        gc = grip_check(float(self.hc.get("mass", 0.013)), 0.43, torque=tq)
        self.note("close", side=side, on=label, finger=round(pos, 4), effort=round(tq, 3), squeeze_N=round(gc["squeeze_N"], 2),
                  required_N=round(gc["required_N"], 2), within_rating=bool(tq <= GRIPPER.safe_torque + 1e-6),
                  duration=round(float(g.t_end - g.t_start), 2))
        if pos < self.pad_halfwidth(kind) - 0.004 or pos < tgt + 0.0008:
            self.grip(side, open_q, max_time=0.5)
            self.cart(side, plan["pre_p"], ck=self.ck_contact(side, finger_q=open_q), label="retreat (missed)")
            return StepResult(False, f"{label}: grasp missed (fingers {2e3 * pos:.1f} mm)")
        att = self.hemi_attached(plan["Tp"], o, kind)
        ck_h = self.ck_contact(side, finger_q=pos, attached=att)
        r = self.cart(side, _shift(plan["Tp"], 0.04 * UP), ck=ck_h, label=f"{label}: lift", holding_mass=0.013, margin=0.002, stroke=True)
        if not r.ok:
            return r
        self.caption(f"{side} hand carries the {label} to the MP-1's sample holder")
        att_l = self.hemi_attached(plan["Tl"], place_o, kind)
        ck_m = {**self._ck(side, avoid_balls=False, finger_q=pos), "attached": att_l, "dynamic": dyn}
        with _Margin(self.checkers[side], 0.004):
            r = self.plan_and_go_payload(side, plan["ql"], ck=ck_m, label=f"{label}: to the holder", payload=0.013)
        if not r.ok:
            # (P8 GPU dev11/dev13, pitch 70: the pre-place pose was planned with the fingers allowed near the holder, the
            # transit checks them: 'goal in collision') transit to a pose further back and up, then the line in to the
            # pre-place with the fingers allowed near the holder (as planned)
            Z = plan["pre_l"][:3, 2]
            ck_in = self.ck_contact(side, finger_q=pos, dyn=dyn, attached=att_l)
            for back, up_ in ((0.03, 0.015), (0.05, 0.03), (0.02, 0.04)):
                Tb = _shift(plan["pre_l"], -back * Z + up_ * UP)
                qb = self.ik(side, Tb, ck_m, seed=plan["ql"], margin=0.003)
                if qb is None:
                    continue
                with _Margin(self.checkers[side], 0.003):
                    r = self.plan_and_go_payload(side, qb, ck=ck_m, label=f"{label}: to the holder (back {1e3 * back:.0f} mm)", payload=0.013)
                if not r.ok:
                    continue
                r = self.cart(side, plan["pre_l"], ck=ck_in, label=f"{label}: to the pre-place", margin=0.002)
                if r.ok:
                    break
        if not r.ok:
            return r
        ck_l = self.ck_contact(side, finger_q=pos, dyn=dyn, attached=att_l)
        T3 = _shift(plan["Tl"], 0.003 * UP)
        r = self.cart(side, T3, ck=ck_l, label=f"{label}: in", margin=0.002)
        if not r.ok:
            return r
        # the carried half over its seat: correct the hand's measured offset (FK) before setting it down
        self.servo_tip(side, np.zeros(3), T3[:3, 3], ck=ck_l, label=f"{label}: centre over the seat", tol=0.001, iters=2, holding_mass=0.013)
        rel = self.mc["lower_release_dz"] if kind == "dome_down" else self.mc["upper_release_dz"]
        self.caption(f"lower the {label} at 4 mm/s and release it {rel * 1e3:.1f} mm above its seat")
        Tc = self.models[side].tcp_pose(self.q_cmd[side]).matrix   # the corrected command (keeps the servo's offset)
        r = self.slow_line(side, _shift(Tc, -(0.003 - rel) * UP), 0.004, ck=ck_l, label=f"{label}: set down", from_cmd=True)
        self.grip(side, open_q, max_time=0.6)
        self.ex.settle(0.3)
        r2 = self.cart(side, _shift(self.tcp(side), -0.035 * plan["Tl"][:3, 2] + 0.01 * UP), ck=self.ck_contact(side, finger_q=open_q, dyn=dyn),
                       label=f"{label}: retreat", margin=0.002)
        return r if not r.ok else r2

    # -------------------------------------------------------------- start key
    def press_start(self, side) -> StepResult:
        A = self.aff("body/aff_screen_start")
        ck = self.ck_contact(side, finger_q=0.0)
        for T in self.press_poses(A):
            n = T[:3, 2]
            pre = _shift(T, -0.03 * n)
            q = self.ik(side, pre, self._ck(side, avoid_balls=False, finger_q=0.0), margin=0.005)
            if q is None or self.ik(side, _shift(T, self.mc["screen_press_depth"] * n), ck, seed=q, margin=0.003) is None:
                continue
            self.caption(f"{side} fingertip touches Start on the MP-1 touchscreen", cam=f"wrist_{side[0]}")
            self.grip(side, 0.0, max_time=0.5)
            r = self.plan_and_go(side, q, label="Start: approach", ck=self._ck(side, avoid_balls=False, finger_q=0.0))
            if not r.ok:
                continue
            r = self.slow_line(side, _shift(T, self.mc["screen_press_depth"] * n), 0.03, ck=ck, label="Start: touch")
            self.ex.settle(0.3)
            # the twin's touchscreen has no touch sensing: the fingertip's touch is registered as the MP-1 software Start
            self._req("machine.set", id=self.mc["machine"], name="cmd_start", value=True)
            self.note("start_touched", registered_as="exowatt:cmd_start (the twin's screen has no touch sensing)")
            self.ex.settle(0.2)
            self.cart(side, pre, ck=ck, label="Start: back off", margin=0.002)
            return StepResult(True, "")
        return StepResult(False, "Start key unreachable")

    # -------------------------------------------------------------- the task
    def release_head(self, label="set the head back down") -> StepResult:
        """The head arm sets the held head back onto its rest (rod collar on the crossbar, 5.4 mm over the lower half's
        flat face, so it does not touch the sample or the sensor), lets go and takes the hand away."""
        H = self.head_arm
        self.caption(f"{H} hand sets the head back down on its rest and lets go")
        r = self.servo_head(0.002, label=label, step_mm=12.0)
        lift_at = self.joint("head_slide")
        self.grip(H, 0.022, max_time=0.8)
        self.ex.settle(0.3)
        lift_now = self.joint("head_slide")
        self.note("head_released", lift_mm=round(1e3 * lift_now, 1), released_at_mm=round(1e3 * lift_at, 1), servo_ok=r.ok)
        r2 = self.retreat(H, ck=self.ck_contact(H, finger_q=0.022), label="head: hand away", dist=0.04)
        if not r.ok and lift_at < 0.015 and lift_now < 0.0015:   # let go short of the rest: it slid the rest down onto it
            r = StepResult(True, "")
        return r if not r.ok else r2

    def park_clear(self, side, *, label, finger_q=0.02, dyn=None) -> StepResult:
        """Park ``side`` at home (``dyn``: the head's spheres when it is held up). If it starts inside the planner's
        margin (P8 GPU dev19: the right hand where it left the lower half sat 7.3 mm from the left arm holding the head
        over it, the planner's straight-up back-out hit it, the left then had no look at the upper half), a short
        straight move toward its own base / away from the other hand first (offline: toward the base 40 mm -> 31 mm
        from the left arm, park plans)."""
        ck = self._ck(side, avoid_balls=False, finger_q=finger_q)
        if dyn is not None:
            ck["dynamic"] = dyn
        if np.max(np.abs(self.q(side) - self.home)) < 0.02:
            return StepResult(True, "")
        r = self.plan_and_go(side, self.home, label=label, ck=ck, timeout=6.0)
        if r.ok:
            return r
        o = "left" if side == "right" else "right"
        T = self.tcp(side)
        base = np.asarray(self.desc.arms[side].base.position, float)
        tob = base - T[:3, 3]
        tob[2] = 0.0
        tob /= max(1e-9, float(np.linalg.norm(tob)))
        away = T[:3, 3] - self.tcp(o)[:3, 3]
        away[2] = 0.0
        away /= max(1e-9, float(np.linalg.norm(away)))
        Z = T[:3, 2]
        ckc = self.ck_contact(side, finger_q=finger_q, dyn=dyn)
        for nm, d in (("toward its base", 0.04 * tob), ("toward its base and up", 0.04 * tob + 0.02 * UP),
                      ("away from the other hand", 0.03 * away), ("away and back", 0.03 * away - 0.02 * Z)):
            rc = self.cart(side, _shift(T, d), ck=ckc, label=f"{label}: clear ({nm})", margin=0.0)
            if not rc.ok:
                continue
            r = self.plan_and_go(side, self.home, label=label, ck=ck, timeout=6.0)
            if r.ok:
                return r
            T = self.tcp(side)
        return r

    def find_half(self, side, spot, kind, other_q=None, other_finger=0.02) -> tuple:
        """Wrist-camera look target for the half laid out at ``spot`` (lab xy). -> (q_look, centre)"""
        return self.look_at_dish(side, spot, z_lab=self.hc["spot_z"], other_q=other_q, other_finger=other_finger)

    def run(self, ex) -> dict:
        """Two hands, handing the head over half way (offline reach check, robots/tools/thermal_cell_check.py pattern:
        the TPS sensor arm swings back in only from the right side, the right arm cannot place the upper half under
        the head, the left can):
          left lifts + holds the head || right finds the lower half; right swings the sensor arm out, sets the lower half
          in the seat, swings the sensor arm back in over it; left sets the head back on its rest || right takes the
          knob and lifts it, left finds the upper half; left sets the upper half on the sensor; right lowers the head
          onto it; left touches Start."""
        self.ex = ex
        v = {"success": False, "steps": {}}
        A, B = self.mc.get("first_head_arm", "left"), self.mc.get("sensor_arm_side", "right")
        lo_spot, up_spot = self.hc["lower_spot"], self.hc["upper_spot"]
        self.caption("P8 TPS: the ball was sectioned on the diamond saw (not in the twin); its two halves lie on the MP-1", cam="top")
        lever = bool(self.holder_mesh().lever)
        if lever:
            self.caption(self.mc.get("holder_caption", "holder: generic model, not photographed; swing lever added for operability"), cam="top")
        st0 = self.state()
        self.note("mp1", state=st0.get("state"), error=st0.get("error"))
        g = self._mp1_geom()
        self.head_arm, self.place_arm = A, B
        hp = self.head_plan(g)
        if hp is None:
            self.step(v, "head plan", StepResult(False, "no reachable knob grasp + lift"))
            return v
        q_look, c = self.find_half(B, lo_spot, "dome_down", other_q=hp["q_pre"], other_finger=hp["open"])
        if q_look is None:
            self.step(v, "look plan", StepResult(False, "no wrist-camera look at the lower half"))
            return v
        self.caption(f"{A} hand to the head's knob | {B} wrist camera looks at the lower half")
        self.grip(A, hp["open"], max_time=0.5)
        self.grip(B, 0.045, max_time=0.5)      # open fingers spread out of the wrist camera's view
        r = self.parallel(**{B: JointGoal(q=q_look, ck=self._ck(B, avoid_balls=False)),
                             A: JointGoal(q=hp["q_pre"], ck=self._ck(A, avoid_balls=False, finger_q=hp["open"]))}, label="knob | half look")
        if not self.step(v, "to knob | look", r):
            return v
        det = self.perceive_dish(B, c)
        dd = [h for h in (det or {}).get("hemis", []) if h["kind"] == "dome_down"]
        if not dd:
            self.step(v, "perceive halves", StepResult(False, f"lower half not found ({[h['kind'] for h in (det or {}).get('hemis', [])]})"))
            return v
        self.caption(f"{B} wrist camera: lower half found (cut face up)", cam=f"wrist_{B[0]}")
        if not self.step(v, "lift head", self.lift_head(hp)):
            return v
        dyn = self.head_spheres(self.joint("head_slide"), g["seat"])
        # (with the lever the fork push out would put the finger 2.9 mm into the knob: the knob is pushed out instead)
        if not self.step(v, "sensor arm out", self.swing_lever(B, False, dyn) if lever else self.swing(B, True, dyn)):
            return v
        seat = self.aff("holder/aff_lower_seat")[:3, 3]
        if not self.step(v, "lower half", self.carry_hemi(B, dd[0], seat, dyn, label="lower half")):
            return v
        st = self.state()
        self.note("mp1", state=st.get("state"), sample_lower=st.get("sample_lower"))
        if not lever:
            rh = self.servo_head(float(self.mc.get("head_lift_in", 0.080)), label="lift the head higher", step_mm=8.0)
            self.note("head_raise", ok=bool(rh.ok), reason=rh.reason)
            dyn = self.head_spheres(self.joint("head_slide"), g["seat"])
            if not self.step(v, "sensor arm in", self.swing(B, False, dyn)):
                return v
            st = self.state()
            self.note("mp1", state=st.get("state"), sensor_seated=st.get("sensor_seated"))
        # (with the lever, the sensor arm goes in after the hand-over, pushed by the FIRST hand's
        # fingertip on the lever's knob while the other hand holds the head at 80 mm: offline screen, the only
        # reachable push with >= 3 mm to everything but the knob is the left's, from the front-left, 4.0 mm)
        # hand-over: the first head arm sets the head down; the sensor-arm hand takes the knob, the first finds the upper half
        if lever:
            # (P8 GPU dev19/dev20, lever order: the right hand where it left the lower half sits under the left arm
            # holding the head (7.3 mm); after the left let go and drew back, neither the right's knob grasp (dev20 got a
            # disc grasp, which missed and dragged the holder) nor the left's look at the upper half was clear. Offline
            # with both hands parked: knob grasp + look OK) both hands park in turn around the head set-down
            rp = self.park_clear(B, label=f"{B} hand parks", finger_q=0.020, dyn=self.head_spheres(self.joint("head_slide"), g["seat"]))
            self.note("park", side=B, ok=bool(rp.ok), reason=rp.reason)
        if not self.step(v, "head down (hand-over)", self.release_head()):
            return v
        if lever:
            rp = self.park_clear(A, label=f"{A} hand parks", finger_q=0.022, dyn=self.head_spheres(self.joint("head_slide"), g["seat"]))
            self.note("park", side=A, ok=bool(rp.ok), reason=rp.reason)
        self.head_arm, self.place_arm = B, A
        g = self._mp1_geom()
        hp2 = self.head_plan(g)
        q_look2, c2 = self.find_half(A, up_spot, "dome_up", other_q=None if hp2 is None else hp2["q_pre"], other_finger=0.02 if hp2 is None else hp2["open"])
        seq = False
        if hp2 is not None and q_look2 is None:
            # (P8 GPU dev12, lever order: no look with the right hand where it left the lower half + its knob pre-pose)
            # the right parks first; else the left looks alone first and the right goes to the knob after
            self.note("look2_retry", why="no look at the upper half beside the second hand")
            self.plan_and_go(B, self.home, label=f"{B} hand parks", ck=self._ck(B, avoid_balls=False))
            q_look2, c2 = self.find_half(A, up_spot, "dome_up", other_q=hp2["q_pre"], other_finger=hp2["open"])
            if q_look2 is None:
                q_look2, c2 = self.find_half(A, up_spot, "dome_up")
                seq = q_look2 is not None
        if hp2 is None or q_look2 is None:
            self.step(v, "hand-over plan", StepResult(False, "no knob grasp for the second hand" if hp2 is None else "no look at the upper half"))
            return v
        self.caption(f"{B} hand to the head's knob | {A} wrist camera looks at the upper half")
        self.grip(B, hp2["open"], max_time=0.5)
        self.grip(A, 0.045, max_time=0.5)
        if seq:
            r = self.parallel(**{A: JointGoal(q=q_look2, ck=self._ck(A, avoid_balls=False))}, label="half look")
            if r.ok:
                r = self.parallel(**{B: JointGoal(q=hp2["q_pre"], ck=self._ck(B, avoid_balls=False, finger_q=hp2["open"]))}, label="to the knob")
        else:
            r = self.parallel(**{A: JointGoal(q=q_look2, ck=self._ck(A, avoid_balls=False)),
                                 B: JointGoal(q=hp2["q_pre"], ck=self._ck(B, avoid_balls=False, finger_q=hp2["open"]))}, label="knob | half look")
        if not self.step(v, "to knob | look (2)", r):
            return v
        det = self.perceive_dish(A, c2)
        du = [h for h in (det or {}).get("hemis", []) if h["kind"] == "dome_up"]
        if not du:
            self.step(v, "perceive halves", StepResult(False, f"upper half not found ({[h['kind'] for h in (det or {}).get('hemis', [])]})"))
            return v
        self.caption(f"{A} wrist camera: upper half found (cut face down)", cam=f"wrist_{A[0]}")
        if not self.step(v, "lift head (2)", self.lift_head(hp2)):
            return v
        if lever:
            rh = self.servo_head(float(self.mc.get("head_lift_in", 0.080)), label="lift the head higher", step_mm=8.0)
            self.note("head_raise", ok=bool(rh.ok), reason=rh.reason)
            dyn = self.head_spheres(self.joint("head_slide"), g["seat"])
            if not self.step(v, "sensor arm in", self.swing_lever(A, True, dyn)):
                return v
            st = self.state()
            self.note("mp1", state=st.get("state"), sensor_seated=st.get("sensor_seated"))
        dyn = self.head_spheres(self.joint("head_slide"), g["seat"])
        site = self.aff("sensor/aff_upper_site")[:3, 3]
        if not self.step(v, "upper half", self.carry_hemi(A, du[0], site, dyn, label="upper half")):
            return v
        st = self.state()
        self.note("mp1", state=st.get("state"), sample_upper=st.get("sample_upper"))
        if not self.step(v, "lower head", self.lower_head()):
            return v
        r = self.parallel(**{B: JointGoal(q=self.home, ck=self._ck(B, avoid_balls=False))}, label="head arm parks")
        self.step(v, "head arm park", r)
        st = self.wait_state(lambda s: s.get("state") in ("ready", "error"), timeout=2.0)
        self.note("mp1", state=st.get("state"), clamp_n=st.get("clamp_force_n"), error=st.get("error"))
        if not self.step(v, "start", self.press_start(A)):
            return v
        st = self.wait_state(lambda s: s.get("state") == "measuring" or s.get("state") == "error", timeout=2.0)
        if st.get("state") != "measuring":
            self.step(v, "measuring", StepResult(False, f"MP-1 did not start: {st.get('state')} {st.get('error')}"))
            return v
        self.caption("MP-1 measuring: TPS heating pulse 0.127 W, 10 s", cam="top")
        r = self.parallel(**{A: JointGoal(q=self.home, ck=self._ck(A, avoid_balls=False))}, label=f"{A} hand parks")
        st = self.wait_state(lambda s: s.get("state") in ("done", "error"), timeout=40.0, step=0.5)
        if st.get("state") != "done":
            self.step(v, "result", StepResult(False, f"MP-1 ended in {st.get('state')}: {st.get('error')}"))
            return v
        self.k_read = float(st.get("result_k_w_mk"))
        from .phase import reading
        reading(self, "k", round(self.k_read, 3), "W/m·K", alpha_mm2_s=st.get("result_alpha_mm2_s"), rho_cp_mj_m3k=st.get("result_cp_mj_m3k"))
        self.caption(f"MP-1 result: k = {self.k_read:.2f} W/m·K (Thermtest measured Denstone 57: 1.09)")
        self.ex.settle(1.5)
        v["success"] = True
        v["k_w_mk"] = self.k_read
        v["final_state"] = {k: st.get(k) for k in ("state", "result_k_w_mk", "result_alpha_mm2_s", "clamp_force_n", "sample_lower", "sample_upper")}
        return v

    def score(self) -> dict:
        st = self.state()
        return {"success": st.get("state") == "done" and abs(float(st.get("result_k_w_mk") or 0) - 1.09) < 0.05,
                "state": st.get("state"), "k": st.get("result_k_w_mk"), "halves": self.gt_hemis()}


class TCProbe(ThermalStation):
    """P6: the left hand takes the type-K pen probe from its clip on the reader, touches the tip to the ball in its
    dish until the reading settles, and puts the probe back; the right hand steadies the dish (or, if the dish rim is
    out of its reach, holds its wrist camera on the touch)."""

    def __init__(self, bench, cfg: dict, *, stage_path):
        super().__init__(bench, cfg, stage_path=stage_path,
                         extra_exclude=(f"/World/Props/{cfg['probe']['prop']}/probe",))
        self.pc = cfg["probe"]
        self.reading = None

    def probe_machine(self):
        return self.machine(self.pc["machine"])

    def probe_state(self):
        return self.state(self.probe_machine())

    # the reader's housing (scan bbox, lab x 0.142..0.228, y 3.705..3.748, top 1.063): a free body on the bench, so not
    # in the lab map; an arm or the hanging probe that hits it shifts it (GPU s7: it was pushed 22 mm, the shaft then
    # came down on its top and was knocked 28 deg round in the pinch). Its upper 110 mm as spheres for every plan near it,
    # following its live clip / display frames
    READER_BOX_LAB = ((0.142, 3.705, 0.953), (0.228, 3.748, 1.063))

    def reader_obs(self, m=None):
        m = m or self.probe_machine()
        c, d = self.aff("body/aff_clip", m)[:3, 3], self.aff("body/aff_display", m)[:3, 3]

        def F(c_, d_):
            x = np.r_[(d_ - c_)[:2], 0.0]
            x /= np.linalg.norm(x)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = np.stack([x, np.cross(UP, x), UP], axis=1), c_
            return T

        if getattr(self, "_reader0", None) is None:
            lo, hi = self.READER_BOX_LAB
            rr = 0.010
            g = np.stack(np.meshgrid(*[np.linspace(lo[i] + rr, hi[i] - rr, n) for i, n in enumerate((6, 2, 7))], indexing="ij"), -1).reshape(-1, 3)
            self._reader0 = (np.array([self.lab(p_) for p_ in g]), F(c, d), rr)
        P0, F0, rr = self._reader0
        T = F(c, d) @ np.linalg.inv(F0)
        P_ = (T @ np.c_[P0, np.ones(len(P0))].T).T[:, :3]
        return P_, np.full(len(P_), rr)

    @staticmethod
    def dyn_cat(*parts):
        parts = [p_ for p_ in parts if p_ is not None]
        return np.vstack([p_[0] for p_ in parts]), np.concatenate([np.asarray(p_[1], float) for p_ in parts])

    def probe_attached(self, T_tcp, grip_pt, tip_pt):
        Ti = np.linalg.inv(T_tcp)
        pts, rr = [], []
        for a in np.linspace(0.0, 1.0, 9):
            pts.append(grip_pt + a * (tip_pt - grip_pt))
            rr.append(0.004)
        for dz in (0.012, 0.024):
            pts.append(grip_pt + dz * UP)
            rr.append(0.009)
        P_ = (Ti @ np.c_[np.array(pts), np.ones(len(pts))].T).T[:, :3]
        return P_, np.array(rr)

    def handle_grasp(self, m, phis=(30, 40, 20, 50), offs=(30, -30, 0, 60, -60)) -> list:
        """Pitched pinches of the probe handle at its grasp affordance: hand Z tilted ``phi`` from straight down toward
        the handle (heading from the arm's base +- ``offs`` deg), fingers closing horizontally (pads flat on the
        vertical handle), pads centred on its axis."""
        c = self.aff("probe/aff_handle", m)[:3, 3]
        out = []
        # sgn -1 first: hand +X (the wrist camera's side) toward the handle and up, so the probe hangs from the pads
        # back under the wrist camera, whose view then covers the whole shaft (measure_probe)
        for phi in np.radians(phis):
            for h in self.approach_dirs(self.pc["arm"], c, offs):
                for sgn in (-1, 1):
                    X, Y, Z = pitched_axes(phi, h, sgn)
                    out.append(tcp_matrix(X, Y, Z, c - PAD_X * X - (F_TIP - 0.006) * Z))
        return out

    R_TIP = 0.003    # probe tip radius (flat 6 mm tip)

    def plan_touch(self, side, ball, T_ref, grip_h, tip_h, finger, *, seed, margins=(0.004,)):
        """The probe tilted 45-60 deg toward the ball like a pen (vertical over a ball on the MP-1's top is out of
        reach: grip 164 mm above the tip), its tip's lowest rim point straight over the ball's top: it comes straight
        down onto the top, so the contact force is vertical and does not roll the ball in its dish (a touch along the
        tilted probe would push it sideways). The probe sits in the hand as measured at the grasp (``T_ref``: hand
        pose with the probe vertical; ``grip_h`` / ``tip_h``: its grip point and tip in the hand frame); the hand is
        turned about the vertical (the probe's own axis then) and tilted with it.
        -> (T_over 20 mm up, T_touch 1 mm into the top, q_over, tilt, ck_over) | None"""
        top = np.asarray(ball, float) + self.r * UP
        R0 = np.asarray(T_ref, float)[:3, :3]
        att = lambda T: self.probe_attached(T, (T @ np.r_[grip_h, 1.0])[:3], (T @ np.r_[tip_h, 1.0])[:3])  # noqa: E731
        for phi in np.radians([45, 55, 60, 50, 35]):
            for off in (0, 30, -30, 15, -15, 45, -45, 60, -60):
                h = self.approach_dirs(side, ball, (off,))[0]
                dw = math.sin(phi) * h - math.cos(phi) * UP          # probe axis, grip -> tip
                tilt = _rot_a_to_b(-UP, dw)
                d = -UP - float(np.dot(-UP, dw)) * dw
                d /= np.linalg.norm(d)                                # the tip face's downhill direction
                c_tip = top - 0.001 * UP - self.R_TIP * d            # lowest rim point 1 mm into the top
                ax = np.cross(-UP, dw)
                ax /= np.linalg.norm(ax)                              # the tilt axis (horizontal)
                # pinch axis across the tilt; among the feasible yaws the one nearest the arm's configuration now
                # (GPU s8: the yaw -90 twin of the usual +90 was taken first, a 1.3 s swing of the hanging probe
                # instead of 0.5 s, and it knocked the ball out of the dish)
                yaws = sorted(np.radians(np.arange(-180, 180, 15)), key=lambda y_: abs(float((_rz(y_) @ R0[:, 1]) @ ax)))
                best = None
                for yaw in yaws[:8]:
                    if best is not None and round(abs(float((_rz(yaw) @ R0[:, 1]) @ ax)), 1) > best[0]:
                        break
                    R = tilt @ _rz(yaw) @ R0
                    T_t = np.eye(4)
                    T_t[:3, :3], T_t[:3, 3] = R, c_tip - R @ tip_h
                    T_o = _shift(T_t, 0.020 * UP)
                    ck_o = {**self._ck(side, avoid_balls=False, finger_q=finger), "attached": att(T_o),
                            "dynamic": (np.asarray(ball, float)[None], np.array([self.r + 0.004]))}
                    q_o = None
                    for mg in margins:
                        q_o = self.ik(side, T_o, ck_o, seed=seed, margin=mg)
                        if q_o is not None:
                            break
                    if q_o is None:
                        continue
                    if self.line_path(side, q_o, T_t, {**self._ck(side, avoid_balls=False, finger_q=finger), "ignore_env": True}, step=0.001) is None:
                        continue
                    crit = round(abs(float((_rz(yaw) @ R0[:, 1]) @ ax)), 1)
                    dq = float(np.max(np.abs(np.asarray(q_o) - np.asarray(seed, float))))
                    if best is None or (crit, dq) < (best[0], best[1]):
                        best = (crit, dq, yaw, T_o, T_t, q_o, ck_o)
                if best is not None:
                    crit, dq, yaw, T_o, T_t, q_o, ck_o = best
                    self.touch_yaw = (round(math.degrees(yaw)), round(abs(float((_rz(yaw) @ R0[:, 1]) @ ax)), 2), round(dq, 2))
                    return T_o, T_t, q_o, phi, ck_o
        return None

    def plan_probe_grasp(self, side, m, ball, clip0, tip0, h0, open_q):
        """First handle grasp (handle_grasp order) whose approach, lift out of the clip, touch over the ball and
        +-3 mm corrections over the clip are reachable (nominal hand pose). -> (T, pre, q, q_pre) | None"""
        ckg = self.ck_contact(side, finger_q=open_q)
        pos = 0.0075
        ck_i = {**self.ck_contact(side, finger_q=pos), "ignore_env": True}
        why = {}
        for T in self.handle_grasp(m):
            qg = self.ik(side, T, ckg, seed=self.home, margin=0.004)
            if qg is None:
                why["ik"] = why.get("ik", 0) + 1
                continue
            pre = _shift(T, -0.05 * T[:3, 2] + 0.02 * UP)
            qpre = self.ik(side, pre, self._ck(side, avoid_balls=False, finger_q=open_q), seed=qg, margin=0.006)
            if qpre is None or self.line_path(side, qpre, T, ckg, margin=0.003) is None:
                why["approach"] = why.get("approach", 0) + 1
                continue
            T_clip = _shift(T, clip0 + 0.008 * UP - tip0)
            pu = self.line_path(side, qg, T_clip, self.ck_contact(side, finger_q=pos), margin=0.0)
            if pu is None:
                why["lift"] = why.get("lift", 0) + 1
                continue
            if not all(self.line_path(side, pu[-1], _shift(T_clip, np.array(e)), ck_i, margin=0.0, step=0.001) is not None
                       for e in ((0.003, 0, 0), (-0.003, 0, 0), (0, 0.003, 0), (0, -0.003, 0))):
                why["corrections"] = why.get("corrections", 0) + 1
                continue
            Ti = np.linalg.inv(T)
            if self.plan_touch(side, ball, T, (Ti @ np.r_[h0, 1.0])[:3], (Ti @ np.r_[tip0, 1.0])[:3], pos, seed=self.home) is None:
                why["touch"] = why.get("touch", 0) + 1
                continue
            self.note("probe_grasp_choice", rejected=why)
            return T, pre, qg, qpre
        self.note("probe_grasp_choice", rejected=why, chosen=None)
        return None

    def run(self, ex) -> dict:
        self.ex = ex
        v = {"success": False, "steps": {}}
        L, R = self.pc["arm"], self.pc["steady_arm"]
        self.caption("P6 thermocouple: the ball came out of the furnace and sits in its dish (P5 hand-off, scenario)", cam="top")
        m = self.probe_machine()
        h0, tip0, clip0 = (self.aff(n, m)[:3, 3] for n in ("probe/aff_handle", "probe/aff_tip", "body/aff_clip"))
        self.reader_dyn = self.reader_obs(m)
        st = self.state(m)
        self.note("tc_reader", reading_c=st.get("reading_c"), probe_in_clip=st.get("probe_in_clip"))
        q_look, c = self.look_at_dish(L, self.hc["dish_center"])
        if q_look is None:
            self.step(v, "look plan", StepResult(False, "no wrist-camera look at the dish"))
            return v
        self.grip(L, 0.045, max_time=0.5)
        self.grip(R, 0.045, max_time=0.5)
        self.caption("left wrist camera looks into the dish", cam=f"wrist_{L[0]}")
        r = self.plan_and_go(L, q_look, label="dish look", ck=self._ck(L, avoid_balls=False, finger_q=0.045))
        if not self.step(v, "look", r):
            return v
        det = self.perceive_dish(L, c, want="ball")
        balls = (det or {}).get("balls", [])
        if not balls:
            self.step(v, "perceive ball", StepResult(False, "no ball in the dish"))
            return v
        ball = balls[0].center
        self.caption("left wrist camera: ball found in the dish", cam=f"wrist_{L[0]}")
        # the probe grasp: the handle pinched with the hand pitched 20-50 deg from straight down, approached from the
        # arm's side (fingers closing horizontally, pads flat on the vertical handle). A straight-down hand needs the
        # forearm nearly vertical over the clip (the reader stands close to the arm's base), and there the arm cannot
        # make the small sideways moves that steer the probe back into its clip (cartesian IK fails / joint jumps,
        # offline robots/tools/thermal_cell_check.py pattern); a pitched hand keeps the wrist bent and well
        # conditioned. Chosen so that the approach, the lift out, the touch over the ball and small corrections over
        # the clip are all reachable (nominal hand pose; the real one is measured at the grasp)
        open_q = 0.016
        ckg = self.ck_contact(L, finger_q=open_q)
        grasp = self.plan_probe_grasp(L, m, ball, clip0, tip0, h0, open_q)
        if grasp is None:
            self.step(v, "probe grasp plan", StepResult(False, "no reachable grasp on the probe handle"))
            return v
        Tg, pre, qg, qpre = grasp
        self.note("probe_grasp_plan", pitch_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, -float(Tg[2, 2]))))), 1))
        self.grip(L, open_q, max_time=0.5)
        with _Margin(self.checkers[L], 0.006):
            r = self.plan_and_go(L, qpre, label="probe: by the handle", ck=self._ck(L, avoid_balls=False, finger_q=open_q))
        if not self.step(v, "to probe", r):
            return v
        r = self.cart(L, Tg, ck=ckg, label="probe: to the handle", margin=0.003)
        if not self.step(v, "to handle", r):
            return v
        # close the loop on the hand before the fingers close: the soft position loop leaves it a few mm off its
        # target; the joint encoders (FK) say where it really is, the taught parking pose where the handle is
        self.note("handle_in_hand", **self._gt_handle(L))
        r, e = self.servo_tip(L, np.zeros(3), Tg[:3, 3], ck=ckg, label="probe: centre the fingers on the handle", tol=0.001, iters=3,
                              holding_mass=0.0)
        self.note("handle_in_hand", servo_err_mm=np.round(1e3 * e, 1).tolist(), **self._gt_handle(L))
        g = self.grip(L, 0.0075 - 0.002, torque=GRIPPER.feedforward_torque, max_time=2.0, speed=0.03)
        pos = float(g.info.get("position", 0.0))
        tq = abs(float(g.info.get("effort", 0.0)))
        gc = grip_check(self.pc.get("mass", 0.045), 0.5, torque=tq)
        self.note("close", side=L, on="probe handle", finger=round(pos, 4), effort=round(tq, 3), squeeze_N=round(gc["squeeze_N"], 2),
                  required_N=round(gc["required_N"], 2), within_rating=bool(tq <= GRIPPER.safe_torque + 1e-6), **self._gt_handle(L))
        if pos < 0.005:
            self.step(v, "grasp probe", StepResult(False, f"probe grasp missed ({2e3 * pos:.1f} mm)"))
            return v
        # where the probe sits in the hand: it still stands in its clip at its taught parking pose, so the hand's
        # MEASURED pose now (FK of the joint encoders: the soft position loop leaves it a few mm off its target) fixes
        # the probe (grip point, tip) in the hand frame; the touch and the return are planned with it
        self.ex.settle(0.2)
        T_close = self.tcp(L)
        Ti = np.linalg.inv(T_close)
        tip_in_hand = (Ti @ np.r_[tip0, 1.0])[:3]
        grip_in_hand = (Ti @ np.r_[h0, 1.0])[:3]
        self.note("probe_in_hand", tip_in_hand_mm=np.round(1e3 * tip_in_hand, 1).tolist(),
                  hand_off_mm=np.round(1e3 * (T_close[:3, 3] - Tg[:3, 3]), 1).tolist())
        self.caption("left hand draws the probe out of its clip", cam=f"wrist_{L[0]}")
        att = lambda T: self.probe_attached(T, (T @ np.r_[grip_in_hand, 1.0])[:3], (T @ np.r_[tip_in_hand, 1.0])[:3])  # noqa: E731
        ball_obs = lambda b, extra=0.008: (np.asarray(b, float)[None], np.array([self.r + extra]))  # noqa: E731
        # straight up from where the hand is until the tip is 6 mm over the clip's rim (the shaft is 93 mm deep in it)
        lift = float(clip0[2] - tip0[2]) + 0.006
        T_up = _shift(T_close, lift * UP)
        r = self.cart(L, T_up, ck=self.ck_contact(L, finger_q=pos), label="probe: out of the clip",
                      holding_mass=0.045, margin=0.0, stroke=True)
        if not self.step(v, "probe out", r):
            return v
        self.note("probe_check", **self._gt_probe(L, tip_in_hand))   # debug (GT): the grasp-time estimate once out
        q_up = self.q_cmd.get(L, self.q(L)).copy() if hasattr(self, "q_cmd") else self.q(L)
        # clear of the clip sideways (the tip is only 6 mm over its rim): 40 mm toward the arm
        base = self.desc.arms[L].base.position
        toward = np.array([base[0] - T_up[0, 3], base[1] - T_up[1, 3], 0.0])
        toward /= np.linalg.norm(toward)
        T_side = _shift(T_up, 0.04 * toward + 0.06 * UP)   # up clear of the reader housing (its top 45 mm over the rim)
        r = self.cart(L, T_side, ck={**self.ck_contact(L, finger_q=pos), "attached": att(T_side)}, label="probe: clear of the clip",
                      margin=0.0, holding_mass=0.045, stroke=True)
        if not self.step(v, "clear of clip", r):
            return v
        self.ex.settle(0.3)
        st = self.probe_state()
        self.note("tc_reader", reading_c=st.get("reading_c"), _gt_probe_in_clip=st.get("probe_in_clip") if _DEBUG else None)
        self.note("probe_check", **self._gt_probe(L, tip_in_hand))   # debug (GT): the grasp-time estimate before the touch
        plan_touch = lambda b: self.plan_touch(L, b, T_close, grip_in_hand, tip_in_hand, pos, seed=self.q(L))  # noqa: E731
        touch = plan_touch(ball)
        if touch is None:
            self.step(v, "touch plan", StepResult(False, "no reachable probe pose over the ball"))
            return v
        T_over, T_touch, q_over, phi_t, ck_o = touch
        self.note("touch_plan", tilt_deg=round(math.degrees(phi_t)), yaw_deg=self.touch_yaw[0], pinch_axis_off_tilt=self.touch_yaw[1])
        self.caption("left hand brings the probe to the ball | right wrist camera turns to watch it")
        q_watch = self.watch_pose(R, ball + 0.6 * self.r * UP)
        # (the reader is NOT added to the touch-side plans: with it the touch pose flipped to yaw -90, a 1.3 s swing of
        # the hanging probe that knocked the ball out of the dish, GPU s8; the touch side was clean in s5-s7)
        ck_w = {**self._ck(R, avoid_balls=False, finger_q=0.045), "dynamic": ball_obs(ball, 0.02)}
        r = StepResult(False, "no watch pose")
        watched = False
        if q_watch is not None:   # both hands at once: the probe over the ball || the right wrist camera onto the ball
            with _Margin(self.checkers[L], 0.003), _Margin(self.checkers[R], 0.008):
                r = self.parallel(left=JointGoal(q=q_over, ck=ck_o, payload=0.045, label="probe: over the ball"),
                                  right=JointGoal(q=q_watch, ck=ck_w, label="watch the ball"), label="probe over the ball | right wrist camera watches",
                                  first="left")
            watched = r.ok
            self.note("watch", ok=r.ok)
        if not r.ok:   # the watch pose is a camera nicety: never let it block the task
            if np.max(np.abs(self.q(L) - q_over)) > 0.10:   # (a sequential fallback may already have taken it there: measured q sags 0.03-0.08 rad off)
                with _Margin(self.checkers[L], 0.003):
                    r = self.plan_and_go_payload(L, q_over, ck={**ck_o, "other_spheres": self._other_spheres(L)}, label="probe: over the ball", payload=0.045)
            else:
                r = StepResult(True, "")
            if r.ok and not watched:   # the right wrist camera, planned round the probe where it now is (GPU s0/s4)
                q_w2 = self.watch_pose(R, ball + 0.6 * self.r * UP)
                if q_w2 is not None:
                    with _Margin(self.checkers[R], 0.008):
                        rw = self.plan_and_go(R, q_w2, label="watch the ball", ck={**ck_w, "other_spheres": self._other_spheres(R)})
                    watched = rw.ok
                    self.note("watch", ok=rw.ok, second_try=True)
        if not self.step(v, "over ball", r):
            return v
        if watched:   # second look from the other side: the ball's position for the touch
            det = self.perceive_dish(R, c, want="ball")
            b2 = (det or {}).get("balls", [])
            if b2:
                d = float(np.linalg.norm(b2[0].center - ball))
                self.note("ball_recheck", camera=f"wrist_{R[0]}", moved_mm=round(1e3 * d, 1))
                if d > 0.002:
                    ball = b2[0].center
                    touch = plan_touch(ball)
                    if touch is None:
                        self.step(v, "touch plan", StepResult(False, "no reachable probe pose over the ball (re-check)"))
                        return v
                    T_over, T_touch, q_over, phi_t, ck_o = touch
                    with _Margin(self.checkers[L], 0.003):
                        r = self.plan_and_go_payload(L, q_over, ck=ck_o, label="probe: over the ball (re-aimed)", payload=0.045)
                    if not self.step(v, "over ball (re-aimed)", r):
                        return v
        self.caption("the probe tip comes straight down onto the top of the ball at 3 mm/s until the reading jumps", cam=f"wrist_{R[0]}")
        air = float(self.probe_state().get("reading_c"))

        def touched(_f):
            if float(self.probe_state().get("reading_c", air)) > air + 1.0:
                return "touch: reading rising"
            return None

        path = self.line_path(L, self.q(L), T_touch, {**self._ck(L, avoid_balls=False, finger_q=pos), "ignore_env": True}, step=0.0005)
        if path is None:
            self.step(v, "touch", StepResult(False, "no straight line to the ball"))
            return v
        from openyam_bench.control.trajectory import Trajectory

        Lm = float(np.linalg.norm(T_touch[:3, 3] - self.models[L].tcp_pose(self.q(L)).position))
        traj = Trajectory(np.linspace(0, max(0.3, Lm / 0.003), len(path)), np.array(path))
        r = self.ex.follow(L, traj, on_frame=touched)
        if r.reason == "touch: reading rising":   # first contact: a light press (more rolls the ball away under the tip)
            self.cart(L, _shift(self.tcp(L), -1e-3 * float(self.pc.get("touch_press_mm", 0.5)) * UP), ck={**self._ck(L, avoid_balls=False, finger_q=pos), "ignore_env": True},
                      label="probe: light press", margin=0.0, holding_mass=0.045)
        else:   # at the end of the line: give the probe a moment
            self.ex.settle(1.0)
        st = self.probe_state()
        rising = float(st.get("reading_c", air)) > air + 1.0
        self.note("touch", reason=r.reason, reading_c=st.get("reading_c"), rising=rising,
                  _gt_tip_contact=st.get("tip_contact") if _DEBUG else None)
        if not rising:
            self.step(v, "touch", StepResult(False, "the reading did not move: tip not on the ball"))
            return v
        self.step(v, "touch", StepResult(True, ""))
        # hold until the reading settles: rising < 0.1 C/s over settle_window_s
        from .phase import reading
        t0 = self.ex.t
        hist = []
        settled = False
        nudges = 0
        # keep the tip on the ball while it settles (GPU s9/s10/s11/s16: under the 45 deg probe the ball crept 1-2.6 mm
        # forward in its dish over 11-14 s, the contact was lost before the ~15 s settle and re-aims lost it again in
        # 2-4 s): the right wrist camera, already watching, re-locates the ball every follow_every_s; once it has moved
        # more than follow_min_mm the hand follows it by the same amount, the tip staying on its top (a technician keeps
        # the probe on the sample). The reference is the camera's own fix right after the touch, so its bias cancels.
        follow_ref, t_follow, followed = None, self.ex.t, 0.0
        if watched:
            b_ref = ((self.perceive_dish(R, c, want="ball") or {}).get("balls") or [None])[0]
            follow_ref = None if b_ref is None else np.asarray(b_ref.center, float)
        while self.ex.t - t0 < float(self.pc["max_hold_s"]):
            self.ex.settle(0.5)
            st = self.probe_state()
            rd = float(st.get("reading_c"))
            hist.append((self.ex.t, rd))
            self.caption(f"type-K reading: {rd:.1f} C", cam=f"wrist_{R[0]}")
            prev = hist[-2][1] if len(hist) >= 2 else rd
            if follow_ref is not None and rd >= prev - 1.0 and self.ex.t - t_follow >= float(self.pc.get("follow_every_s", 1.0)) - 1e-6:
                t_follow = self.ex.t
                b2 = ((self.perceive_dish(R, c, want="ball") or {}).get("balls") or [None])[0]
                if b2 is not None:
                    dxy = np.r_[(np.asarray(b2.center, float) - follow_ref)[:2], 0.0]
                    if 1e-3 * float(self.pc.get("follow_min_mm", 0.4)) < float(np.linalg.norm(dxy)) < 0.005 and L in getattr(self, "q_cmd", {}):
                        Tc = self.models[L].tcp_pose(self.q_cmd[L]).matrix   # the commanded press (the measured pose sags up)
                        rf = self.cart(L, _shift(Tc, dxy), ck={**self._ck(L, avoid_balls=False, finger_q=pos), "ignore_env": True},
                                       label="probe: follow the ball", margin=0.0, holding_mass=0.045, step=0.0005, from_cmd=True)
                        followed += float(np.linalg.norm(dxy))
                        self.note("tc_follow", moved_mm=np.round(1e3 * dxy[:2], 2).tolist(), total_mm=round(1e3 * followed, 2), ok=rf.ok, reading_c=rd)
                        if rf.ok:
                            follow_ref = follow_ref + dxy
                            ball = ball + dxy
                            T_touch = _shift(T_touch, dxy)
                            T_over = _shift(T_over, dxy)
                        continue
            # falling fast (> 2 C/s: toward the air at (T - 23)/tau, the ball itself cools < 0.5 C/s): the tip lost the
            # ball; press 0.5 mm more
            if rd < prev - 1.0 and nudges < 5:
                peak = max(h[1] for h in hist)
                nudges += 1
                # the tip lost the ball: the right wrist camera looks again; if the ball has rolled (> 1.5 mm, GPU s2:
                # it crept 3 mm under the tip), the probe goes 4 mm up, across by the same amount and down again at
                # 3 mm/s until the reading rises; else it presses 0.5 mm more
                moved, b2 = None, None
                if watched:
                    b2 = ((self.perceive_dish(R, c, want="ball") or {}).get("balls") or [None])[0]
                    if b2 is not None:
                        dxy = np.r_[(b2.center - ball)[:2], 0.0]
                        moved = float(np.linalg.norm(dxy))
                self.note("tc_nudge", reading_c=rd, peak_c=peak, ball_moved_mm=None if moved is None else round(1e3 * moved, 1))
                ck_t = {**self._ck(L, avoid_balls=False, finger_q=pos), "ignore_env": True}
                # first a quick re-press where it is, without lifting off: 0.4 mm down (and across by the ball's drift the
                # follow camera sees, if under 1.5 mm); the reading turning up again within 0.3 s = contact back, the
                # warm probe re-settles in seconds (GPU s19: the ball stayed put within 0.3 mm and the contact still
                # went at 11 s; a full re-aim costs ~2.5 s off the ball and ~8 s of re-heating)
                if L in getattr(self, "q_cmd", {}) and nudges <= 3:
                    d_q = np.zeros(3)
                    if follow_ref is not None and b2 is not None:
                        d_f = np.r_[(np.asarray(b2.center, float) - follow_ref)[:2], 0.0]
                        d_q = d_f if float(np.linalg.norm(d_f)) < 0.0015 else d_q
                    Tq = _shift(self.models[L].tcp_pose(self.q_cmd[L]).matrix, d_q - 0.0004 * UP)
                    rq = self.cart(L, Tq, ck=ck_t, label="probe: press again", margin=0.0, holding_mass=0.045, step=0.0005, from_cmd=True)
                    self.ex.settle(0.3)
                    rd2 = float(self.probe_state().get("reading_c", rd))
                    self.note("tc_repress", ok=bool(rq.ok and rd2 > rd + 0.3), reading_before=rd, reading_after=rd2, moved_mm=np.round(1e3 * d_q[:2], 2).tolist())
                    if rq.ok and rd2 > rd + 0.3:
                        if follow_ref is not None:
                            follow_ref = follow_ref + d_q
                        ball, T_touch, T_over = ball + d_q, _shift(T_touch, d_q), _shift(T_over, d_q)
                        hist = [(self.ex.t, rd2)]
                        continue
                # (always re-aimed when the camera sees the ball, not only past 1.5 mm: GPU s9, after one re-aim three
                # 0.5 mm presses over a ball that had crept 0.4-0.6 mm never regained the contact)
                if moved is not None and moved < 0.02:
                    ball = ball + dxy
                    T_touch = _shift(T_touch, dxy)
                    if follow_ref is not None:
                        follow_ref = np.asarray(b2.center, float)
                    self.cart(L, _shift(self.tcp(L), 0.004 * UP + dxy), ck=ck_t, label="probe: over the ball again", margin=0.0, holding_mass=0.045)
                    path = self.line_path(L, self.q(L), T_touch, ck_t, step=0.0005)
                    if path is not None:
                        Lm = float(np.linalg.norm(T_touch[:3, 3] - self.models[L].tcp_pose(self.q(L)).position))
                        lo = [float(self.probe_state().get("reading_c", air))]

                        def touched_again(_f, lo=lo):   # the probe is still warm: 'rising' = 1 C over its lowest since
                            rd_ = float(self.probe_state().get("reading_c", air))
                            lo[0] = min(lo[0], rd_)
                            return "touch: reading rising" if rd_ > lo[0] + 1.0 else None

                        rt = self.ex.follow(L, Trajectory(np.linspace(0, max(0.3, Lm / 0.003), len(path)), np.array(path)), on_frame=touched_again)
                        self.note("retouch", duration=round(max(0.3, Lm / 0.003), 2), reason=rt.reason)
                        if rt.reason == "touch: reading rising":   # the same light press as the first touch (GPU s10:
                            # stopping at the first rise left a grazing contact that was lost again within 2-4 s)
                            self.cart(L, _shift(self.tcp(L), -0.0005 * UP), ck=ck_t, label="probe: light press", margin=0.0, holding_mass=0.045)
                else:
                    self.cart(L, _shift(self.tcp(L), -0.0005 * UP), ck=ck_t, label="probe: press again", margin=0.0, holding_mass=0.045)
                hist = [(self.ex.t, float(self.probe_state().get("reading_c")))]
                continue
            w = [h for h in hist if h[0] >= self.ex.t - float(self.pc["settle_window_s"])]
            # settled = no longer rising: up less than settle_band_c over settle_window_s (the ball keeps cooling at
            # ~0.4 C/s, so the reading peaks and then follows it down; a technician reads it at the peak)
            # and not falling faster than the ball itself cools (< 0.7 C/s): a reading that falls because the tip lost
            # the ball is no reading (GPU s2: 'settled' at 125.6 C on the way down to the air, ball 152 C)
            if (len(w) >= 3 and w[-1][0] - w[0][0] >= 0.8 * float(self.pc["settle_window_s"]) and rd > air + 5.0
                    and -0.7 * (w[-1][0] - w[0][0]) < w[-1][1] - w[0][1] < float(self.pc["settle_band_c"])):
                settled = True
                break
        st = self.probe_state()
        self.reading = float(st.get("reading_c"))
        reading(self, "TC", round(self.reading, 1), "C", settled=settled, hold_s=round(self.ex.t - t0, 1),
                _gt_ball_c=st.get("object_temp_c") if _DEBUG else None)
        self.note("tc_settled", settled=settled, reading_c=self.reading, hold_s=round(self.ex.t - t0, 1))
        self.caption(f"ball surface: {self.reading:.1f} C (type-K, held {self.ex.t - t0:.0f} s)")
        self.ex.settle(1.0)
        if not settled:
            self.step(v, "settle", StepResult(False, "reading did not settle"))
        self.gt_ball_at_read = st.get("object_temp_c")
        self.gt_contact_at_read = st.get("tip_contact")   # (scoring: object_temp_c is the TOUCHED body's, the air if none)
        # probe back into its clip (both hands at once: the left takes the probe back to beside the clip while the right,
        # done watching, parks): off the ball, beside the clip, across over it with the tip 8 mm over the rim, the tip
        # steered onto the clip's axis from the joint encoders (FK + where the probe sits in the hand, measured at the
        # grasp), down into the bore in two slow strokes with a re-centre between them, release
        self.caption("probe back into its clip", cam=f"wrist_{L[0]}")
        # straight up off the ball, as far as the arm reaches; if not even 25 mm up is reachable (GPU s13/s13b, seed 13:
        # every straight lift failed IK, the carry began 20 mm over the ball, and in s13b it knocked the ball off the MP-1
        # and the probe round in the pinch), the probe is withdrawn back along its own axis (up and toward the arm)
        ck_off = {**self._ck(L, avoid_balls=False, finger_q=pos), "ignore_env": True}
        d_ax = self.tcp(L)[:3, :3] @ (grip_in_hand - tip_in_hand)
        d_ax /= np.linalg.norm(d_ax)
        offs = [(f"up {1e3 * u_:.0f} mm", u_ * UP) for u_ in (0.12, 0.09, 0.06, 0.04, 0.025)]
        offs += [(f"back along the probe {1e3 * a_:.0f} mm", a_ * d_ax) for a_ in (0.08, 0.06, 0.045, 0.03)]
        offs += [("over the ball", 0.0 * UP)]
        for nm_, d_ in offs:
            if self.cart(L, _shift(T_over, d_), ck=ck_off, label="probe: off the ball", margin=0.0, holding_mass=0.045, stroke=True).ok:
                self.note("off_ball", how=nm_)
                break
        # where the probe sits in the hand now (it can turn in the pinch while it touches): the left wrist camera sees
        # the probe's shaft hanging from the pads; the return holds it vertical over the clip from that measurement
        self.note("probe_check", **self._gt_probe(L, tip_in_hand))   # debug (GT): the estimate after the touch
        meas = self.measure_probe(L, grip_in_hand, tip_in_hand, cam_side=R) if watched else None
        if meas is not None:
            grip_in_hand, tip_in_hand = meas
        d_h = tip_in_hand - grip_in_hand
        d_h /= np.linalg.norm(d_h)
        R_v = _rot_a_to_b(T_close[:3, :3] @ d_h, -UP) @ T_close[:3, :3]   # grasp orientation, probe turned back vertical
        # the clip where it is now (the reader's live frames: a free body that may have been nudged)
        m2 = self.probe_machine()
        dclip = self.aff("body/aff_clip", m2)[:3, 3] - clip0
        self.reader_dyn = self.reader_obs(m2)
        self.note("clip_now", moved_mm=np.round(1e3 * dclip, 1).tolist())
        clip0, tip0, h0 = clip0 + dclip, tip0 + dclip, h0 + dclip
        p_goal = clip0 + 0.008 * UP                       # tip on the clip's axis, 8 mm over its rim
        ret = None
        for yaw in np.radians([0, 15, -15, 30, -30, 45, -45, 60, -60]):   # any turn about the probe's (vertical) axis
            Rr = _rz(yaw) @ R_v
            T_clip = np.eye(4)
            T_clip[:3, :3], T_clip[:3, 3] = Rr, p_goal - Rr @ tip_in_hand
            # 'beside the clip' = where the probe came out to (40 mm toward the arm, 60 mm up: clear of the reader's
            # housing), so the way in is the way out reversed (GPU s2: a lower pose beside the housing, reached with a
            # turned hand, knocked the probe round in the pinch)
            T_side = _shift(T_clip, 0.04 * toward + 0.06 * UP)
            ck_s = {**self._ck(L, avoid_balls=False, finger_q=pos), "attached": att(T_side), "dynamic": self.reader_dyn}
            for mg_s in (0.003, 0.0015, 0.0):   # the probe's shaft hangs beside the reader's housing there
                q_side = self.ik(L, T_side, ck_s, seed=q_up, margin=mg_s)
                if q_side is not None:
                    break
            # the way in: across at the carry height to straight over the clip (the tip ~20 mm over the reader's top),
            # then straight down (the shaft 12 mm off the housing's side): GPU s5, the diagonal from beside to over the
            # clip took the shaft through the housing's top edge and knocked the probe 7 deg round in the pinch
            T_above = _shift(T_clip, 0.06 * UP)
            p_in = None
            if q_side is not None:
                p_a = self.line_path(L, q_side, T_above, {**self.ck_contact(L, finger_q=pos, dyn=self.reader_dyn), "attached": att(T_above)}, margin=0.0)
                if p_a is not None:
                    p_in = (self.line_path(L, p_a[-1], T_clip, {**self.ck_contact(L, finger_q=pos, dyn=self.reader_dyn), "attached": att(T_clip)}, margin=0.0)
                            or self.line_path(L, p_a[-1], T_clip, self.ck_contact(L, finger_q=pos), margin=0.0))
            if p_in is None:
                continue
            ret = (T_clip, T_side, ck_s, q_side, mg_s, yaw, p_in[-1])
            break
        if ret is None:
            self.step(v, "back to clip", StepResult(False, "no pose beside the clip"))
            return v
        T_clip, T_side, ck_s, q_side, mg_s, yaw_r, q_clip = ret
        self.note("return_plan", yaw_deg=round(math.degrees(yaw_r)), probe_turn_deg=round(math.degrees(math.acos(min(1.0, float(-(T_close[:3, :3] @ d_h)[2])))), 1))
        # the free-space carry ends 60 mm above 'beside the clip' (planned with a 4 mm margin, contact speed caps: the
        # soft loop lags up to ~0.08 rad on a fast move, and a probe swinging 164 mm below the hand knocked the ball off
        # the MP-1 in GPU s1); then straight down beside the clip (the shaft passes the reader's housing there)
        ck_h = {**ck_s, "dynamic": self.dyn_cat(ball_obs(ball, 0.015), self.reader_dyn)}
        mg_h, q_high = mg_s, q_side
        with _Margin(self.checkers[L], mg_h):
            if self.checkers[L].in_collision(self.q(L), **{**ck_h, "attached": att(self.tcp(L))}):
                # (GPU s13: no lift off the ball was reachable beyond the 20 mm over-ball pose, so the carry started
                # inside the ball's 15 mm keep-out and no plan began) the tight 4 mm keep-out from there
                ck_h = {**ck_s, "dynamic": self.dyn_cat(ball_obs(ball, 0.004), self.reader_dyn)}
                self.note("carry_keepout", ball_extra_mm=4)
        # the right wrist camera turns to where the probe will hang over its clip (GPU s4: the probe turned ~2 deg in
        # the pinch on the carry back, 6.5 mm at the tip, the bore takes 3): it measures the probe in the hand there,
        # just before the shaft goes in. No such view -> the right hand parks (the estimate from the touch is used)
        q_wc = self.probe_watch_pose(R, L, q_clip, pos, (T_clip @ np.r_[grip_in_hand, 1.0])[:3], (T_clip @ np.r_[tip_in_hand, 1.0])[:3])
        self.note("clip_watch_plan", ok=q_wc is not None, geom=getattr(self, "probe_watch_geom", None) if q_wc is not None else None)
        ck_rw = {**self._ck(R, avoid_balls=False), "dynamic": self.dyn_cat(ball_obs(ball, 0.02), self.reader_dyn)}
        r = StepResult(False, "")
        if q_wc is not None:
            with _Margin(self.checkers[L], mg_h), _Margin(self.checkers[R], 0.003):
                r = self.parallel(left=JointGoal(q=q_high, ck=ck_h, payload=0.045, slow=True, label="probe: over beside the clip"),
                                  right=JointGoal(q=q_wc, ck=ck_rw, label="right wrist camera to the clip"),
                                  label="probe to beside its clip | right wrist camera turns to the clip", first="left")
            if not r.ok and np.max(np.abs(self.q(L) - q_high)) < 0.10:   # (sequential fallback: the left got there)
                r = StepResult(True, "")
            watch_clip = r.ok and np.max(np.abs(self.q(R) - q_wc)) < 0.10
        if q_wc is None or not r.ok:
            watch_clip = False
            with _Margin(self.checkers[L], mg_h), _Margin(self.checkers[R], 0.003):
                r = self.parallel(left=JointGoal(q=q_high, ck=ck_h, payload=0.045, slow=True, label="probe: over beside the clip"),
                                  right=JointGoal(q=self.home, ck=ck_rw, label="right hand parks"),
                                  label="probe to beside its clip | right hand parks")
        if not self.step(v, "beside clip", r):
            return v
        if not watch_clip and np.max(np.abs(self.q(R) - self.home)) > 0.02:   # (the right's move failed above: park it)
            self.park_side(R, label="right hand parks")
        self.note("probe_check", where="beside the clip", **self._gt_probe(L, tip_in_hand))   # debug (GT)
        if q_high is not q_side:
            r = self.cart(L, T_side, ck=ck_s, label="probe: down beside the clip", margin=mg_s, holding_mass=0.045, stroke=True)
            if not self.step(v, "down beside clip", r):
                return v
            q_side = self.q_cmd[L]
        self.q_cmd = getattr(self, "q_cmd", {})
        self.q_cmd[L] = np.asarray(q_side, float)
        ck_in = {**self.ck_contact(L, finger_q=pos), "ignore_env": True}
        T_above = _shift(T_clip, 0.06 * UP)
        r = self.cart(L, T_above, ck={**self.ck_contact(L, finger_q=pos, dyn=self.reader_dyn), "attached": att(T_above)}, label="probe: across over the clip",
                      margin=0.0, holding_mass=0.045, from_cmd=True, stroke=True)
        self.note("probe_check", where="above the clip", **self._gt_probe(L, tip_in_hand))   # debug (GT)
        if r.ok:
            r = self.cart(L, T_clip, ck=self.ck_contact(L, finger_q=pos), label="probe: over the clip", margin=0.0, holding_mass=0.045, from_cmd=True, stroke=True)
        if not self.step(v, "over clip", r):
            return v
        self.note("probe_check", where="over the clip", **self._gt_probe(L, tip_in_hand))   # debug (GT)
        uprighted = 0
        for k_m in range(4 if watch_clip else 1):
            if watch_clip:   # the right wrist camera measures the probe in the hand (only the shaft above the clip's rim)
                if k_m == 0:
                    self.caption("right wrist camera measures the probe in the hand over its clip", cam=f"wrist_{R[0]}")
                meas = self.measure_probe(L, grip_in_hand, tip_in_hand, cam_side=R, s_extra=0.004)
                if meas is None and k_m == 0:   # not where it should hang: look for it turned further in the pinch
                    meas = self.measure_probe(L, grip_in_hand, tip_in_hand, cam_side=R, s_extra=0.004, cone=1.0, max_turn=60.0)
                if meas is not None:
                    shift = float(np.linalg.norm((meas[1] - tip_in_hand)[:2]))
                    grip_in_hand, tip_in_hand = meas
                    # turned in the pinch: the hand turns about the tip until the measured shaft is vertical again (a
                    # tilted shaft meets the bore's wall before the collar reaches the rim)
                    Tm = self.models[L].tcp_pose(self.q_cmd[L]).matrix
                    d_w = Tm[:3, :3] @ ((tip_in_hand - grip_in_hand) / np.linalg.norm(tip_in_hand - grip_in_hand))
                    tilt = math.degrees(math.acos(min(1.0, float(-d_w[2]))))
                    self.note("probe_tilt", deg=round(tilt, 1))
                    if tilt > 1.5 and uprighted < 2:
                        uprighted += 1
                        Rn = _rot_a_to_b(d_w, -UP) @ Tm[:3, :3]
                        Tn = np.eye(4)
                        Tn[:3, :3], Tn[:3, 3] = Rn, p_goal - Rn @ tip_in_hand
                        ru = self.cart(L, Tn, ck=ck_in, label=f"probe: upright over the clip ({tilt:.1f} deg)", margin=0.0, holding_mass=0.045,
                                       step=0.001, from_cmd=True)
                        if ru.ok:
                            r, e = StepResult(True, ""), None   # (servoed after the next measurement)
                            continue
                    if k_m > 0 and shift < 0.001 and tilt <= 1.5:
                        break
                elif k_m > 0:
                    break
            r, e = self.servo_tip(L, tip_in_hand, p_goal, ck=ck_in, label="probe tip onto the clip axis")
            if not r.ok:
                break
        if r.ok and e is None:   # the last move was an upright turn: put the tip on the axis
            r, e = self.servo_tip(L, tip_in_hand, p_goal, ck=ck_in, label="probe tip onto the clip axis")
        if not self.step(v, "tip over the bore", r):
            return v
        self.caption("probe shaft down into the clip's bore", cam=f"wrist_{L[0]}")
        # stroke 1: 20 mm (the tip 12 mm into the 30 mm tube), re-centre, stroke 2: down until the collar is 1.5 mm
        # over the rim (the parked height), slow (the bore guides the shaft; a soft arm follows it)
        Tc = self.models[L].tcp_pose(self.q_cmd[L]).matrix
        r = self.slow_line(L, _shift(Tc, -0.020 * UP), 0.008, ck=ck_in, label="probe: into the bore", margin=0.0, from_cmd=True,
                           holding_mass=0.045)
        if r.ok:
            r, e = self.servo_tip(L, tip_in_hand, None, ck=ck_in, label="probe tip on the bore axis", xy_goal=clip0[:2], iters=2)
        if r.ok:
            T = self.tcp(L)
            dz = float((T @ np.r_[tip_in_hand, 1.0])[2] - (tip0[2] + 0.0015))
            Tc = self.models[L].tcp_pose(self.q_cmd[L]).matrix
            if watch_clip:   # the shaft is in the bore: the right hand parks while the left lowers it the rest of the way
                tr = self.slow_line(L, _shift(Tc, -dz * UP), 0.010, ck=ck_in, label="probe: down into the clip", margin=0.0, from_cmd=True,
                                    holding_mass=0.045, run=False)
                if isinstance(tr, StepResult):
                    r = tr
                else:
                    with _Margin(self.checkers[R], 0.003):
                        r = self.parallel(left=tr, right=JointGoal(q=self.home, ck=self._ck(R, avoid_balls=False), label="right hand parks"),
                                          label="probe down into the clip | right hand parks", first="left")
                    watch_clip = False
            else:
                r = self.slow_line(L, _shift(Tc, -dz * UP), 0.010, ck=ck_in, label="probe: down into the clip", margin=0.0, from_cmd=True,
                                   holding_mass=0.045)
        self.ex.settle(0.3)
        self.note("probe_lowered", ok=r.ok, reason=r.reason, **self._gt_probe(L, tip_in_hand))
        self.grip(L, open_q, max_time=0.6)
        self.ex.settle(0.5)
        self.caption("left wrist camera checks the probe stands in its clip", cam=f"wrist_{L[0]}")
        ck_up = {**self.ck_contact(L, finger_q=open_q), "ignore_env": True}
        for d_ in (0.06, 0.04, 0.025):
            if self.cart(L, _shift(self.tcp(L), d_ * UP), ck=ck_up, label="release: up", margin=0.0).ok:
                break
        parked, info = self.verify_parked(L, clip0, h0)
        st = self.probe_state()
        self.note("tc_reader", reading_c=st.get("reading_c"), _gt_probe_in_clip=st.get("probe_in_clip") if _DEBUG else None)
        self.step(v, "probe parked", StepResult(parked, "" if parked else f"probe not seen standing in its clip ({info})"))
        if np.max(np.abs(self.q(R) - self.home)) > 0.02:
            self.parallel(left=JointGoal(q=self.home, ck=self._ck(L, avoid_balls=False)), right=JointGoal(q=self.home, ck=self._ck(R, avoid_balls=False)),
                          label="both hands park")
        else:
            self.parallel(left=JointGoal(q=self.home, ck=self._ck(L, avoid_balls=False)), label="left hand parks")
        v["success"] = bool(settled and parked)
        v["reading_c"] = self.reading
        v["parked_check"] = info
        return v

    # ------------------------------------------------------------------ probe return helpers
    def _gt_probe(self, side, tip_in_hand) -> dict:
        """Debug only (LAB_DEBUG_GT): the probe tip's true position vs where the robot thinks it is (FK x in-hand)."""
        if not _DEBUG:
            return {}
        try:
            tip_t = self.aff("probe/aff_tip", self.probe_machine())[:3, 3]
            tip_p = (self.tcp(side) @ np.r_[tip_in_hand, 1.0])[:3]
            return {"_gt_tip_lab": np.round(self.to_lab(tip_t), 4).tolist(), "_gt_tip_err_mm": np.round(1e3 * (tip_t - tip_p), 1).tolist()}
        except Exception as e:  # noqa: BLE001
            return {"_gt_err": repr(e)}

    def _gt_handle(self, side) -> dict:
        """Debug only (LAB_DEBUG_GT): the probe handle's grasp point (live) in the measured hand frame, mm."""
        if not _DEBUG:
            return {}
        try:
            h = self.aff("probe/aff_handle", self.probe_machine())[:3, 3]
            return {"_gt_handle_in_hand_mm": np.round(1e3 * (np.linalg.inv(self.tcp(side)) @ np.r_[h, 1.0])[:3], 1).tolist()}
        except Exception as e:  # noqa: BLE001
            return {"_gt_err": repr(e)}

    def probe_watch_pose(self, cam_side, hold_side, q_hold, finger, grip_w, tip_w, *, seed=None):
        """Joint configuration of ``cam_side`` whose wrist camera sees the lower shaft of the probe held by ``hold_side``
        (at ``q_hold``; ``grip_w`` / ``tip_w``: its grip point and tip, world) from the side, every sight line clear of
        the holding arm: eye 20-32 cm from the shaft 3/4 of the way down, 25-55 deg up, azimuth from there toward
        ``cam_side``'s base +-60 deg; the holding arm (at ``q_hold``) and the probe are obstacles. -> q | None"""
        from .run_transfer import look_at_optical

        g, t = np.asarray(grip_w, float), np.asarray(tip_w, float)
        shaft = np.array([g + a * (t - g) for a in np.linspace(0.5, 1.0, 11)])
        target = g + 0.75 * (t - g)
        c_o, r_o, _ = self.models[hold_side].spheres_world(np.asarray(q_hold, float), finger)
        c_o, r_o = np.asarray(c_o, float), np.asarray(r_o, float)
        probe = np.array([g + a * (t - g) for a in np.linspace(0.0, 1.0, 12)])
        ck = {**self._ck(cam_side, avoid_balls=False, finger_q=0.045), "other_spheres": (c_o, r_o),
              "dynamic": self.dyn_cat((probe, np.full(len(probe), 0.012)), getattr(self, "reader_dyn", None))}

        def hidden(eye):   # a sight line eye -> shaft point passing within 5 mm of a holding-arm sphere
            for p in shaft:
                v = p - eye
                L2 = float(v @ v)
                s_ = np.clip(((c_o - eye) @ v) / L2, 0.0, 1.0)
                d = np.linalg.norm(eye + np.outer(s_, v) - c_o, axis=1)
                if np.any(d < r_o + 0.005):
                    return True
            return False

        base = self.desc.arms[cam_side].base.position
        az0 = math.atan2(base[1] - target[1], base[0] - target[0])
        seed = self.q(cam_side) if seed is None else seed
        for d in (0.24, 0.28, 0.32, 0.20):
            for el in np.radians((35, 25, 45, 55)):
                for daz in np.radians((0, 20, -20, 40, -40, 60, -60)):
                    az = az0 + daz
                    eye = target + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                    if hidden(eye):
                        continue
                    C0 = look_at_optical(eye, target).matrix
                    for roll in np.radians([0, 90, -90, 180]):
                        Rz = np.eye(4)
                        Rz[:3, :3] = _rz(roll)
                        tcp = C0 @ Rz @ np.linalg.inv(self.cam_in_hand) @ _tz(0.08)
                        q = self.ik(cam_side, tcp, ck, seed=seed, margin=0.010)
                        if q is not None:
                            self.probe_watch_geom = (round(1e3 * d), round(math.degrees(el)), round(math.degrees(daz)))
                            return q
        return None

    def measure_probe(self, side, grip_h, tip_h, cam_side=None, s_extra=0.015, cone=0.45, max_turn=35.0):
        """The held probe in the hand frame from a wrist camera's depth (``cam_side``: the OTHER hand's camera, which
        watches the probe from the side; the holding hand's own camera looks straight down the probe's axis, its 15 mm
        handle hiding the 3.2 mm shaft): the shaft (71-161 mm below the grip); a RANSAC line through the depth points within ~30 deg of the
        expected axis beyond the handle, refined by PCA; the tip = the far end of the shaft points. -> (grip, tip) in
        the hand frame | None (too few points: keep the estimate)."""
        cam_side = cam_side or side
        self.ex.settle(0.2)
        fr = self.read_fresh(f"wrist_{cam_side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.6)
        T = self.tcp(side)
        loc = (pts - T[:3, 3]) @ T[:3, :3]
        if _DEBUG:   # debug only: the hand-frame cloud for offline tuning
            try:
                np.savez_compressed(f"/tmp/probe_meas_{int(round(self.ex.t * 100))}.npz", loc=loc.astype(np.float32), grip=grip_h, tip=tip_h)
            except Exception:  # noqa: BLE001
                pass
        L0 = float(np.linalg.norm(tip_h - grip_h))
        d0 = (tip_h - grip_h) / L0
        w = loc - grip_h
        s_ = w @ d0
        perp = np.linalg.norm(w - np.outer(s_, d0), axis=1)
        cand = loc[(s_ > 0.075) & (s_ < L0 + s_extra) & (perp < cone * s_)]
        info = {"camera": f"wrist_{cam_side[0]}", "n": int(len(cand))}
        if len(cand) < 40:
            self.note("probe_measured", ok=False, **info)
            return None
        # RANSAC for a THIN ROD through the pinch point: each hypothesis is the line from the grip point through one
        # candidate point, scored by its points within 2.5 mm minus 1.5 x those 3.5-10 mm from it (a surface in the
        # background, e.g. the reader's housing beside the clip, has many points around any line on it; the 3.2 mm
        # shaft in free air has none); then the best line is refined by PCA of its inliers (no pinch-point constraint)
        rng = np.random.default_rng(0)
        best = None
        ww = cand - grip_h
        for i in rng.choice(len(cand), min(len(cand), 600), replace=False):
            d = ww[i] / max(1e-9, float(np.linalg.norm(ww[i])))
            dist = np.linalg.norm(ww - np.outer(ww @ d, d), axis=1)
            n_in = int((dist < 0.0025).sum())
            score = n_in - 1.5 * int(((dist > 0.0035) & (dist < 0.010)).sum())
            if best is None or score > best[0]:
                best = (score, dist < 0.0025, n_in)
        if best is None or best[2] < 30 or best[0] <= 0:
            self.note("probe_measured", ok=False, inliers=0 if best is None else best[2], score=None if best is None else round(best[0]), **info)
            return None
        inl = cand[best[1]]
        c = inl.mean(axis=0)
        d = np.linalg.svd(inl - c)[2][0]
        d = d if d @ d0 > 0 else -d
        t_end = float(np.percentile((inl - c) @ d, 99))
        tip_new = c + t_end * d
        span = float(np.ptp((inl - c) @ d))
        if span < 0.04 or float(d @ d0) < math.cos(math.radians(max_turn)):
            self.note("probe_measured", ok=False, inliers=int(len(inl)), span_mm=round(1e3 * span, 1), **info)
            return None
        grip_new = tip_new - L0 * d
        self.note("probe_measured", ok=True, inliers=int(len(inl)), span_mm=round(1e3 * span, 1), turn_deg=round(math.degrees(math.acos(min(1.0, float(d @ d0)))), 1),
                  tip_shift_mm=round(1e3 * float(np.linalg.norm(tip_new - tip_h)), 1), **info, **self._gt_probe(side, tip_new))
        return grip_new, tip_new

    def verify_parked(self, side, clip0, h0) -> tuple[bool, dict]:
        """Robot check that the probe stands in its clip: the wrist camera looks at the clip from ~25 cm; in its depth,
        points within 10 mm of the clip's axis whose top is the handle's parked height (+-6 mm). A probe that missed
        the bore falls over (nothing up there); one still in the hand is higher."""
        top = h0[2] + 0.035                                # handle top when parked (grip point 35 mm below it)
        tgt = np.r_[clip0[:2], top - 0.02]
        q = self.watch_pose(side, tgt, dists=(0.25, 0.30, 0.22), elevs=(60, 50, 70))
        info = {"seen": 0}
        if q is None:
            info["look"] = "no pose"
            return False, info
        r = self.plan_and_go(side, q, label="look at the clip", ck=self._ck(side, avoid_balls=False, finger_q=0.016))
        if not r.ok:
            info["look"] = r.reason
            return False, info
        self.ex.settle(0.15)
        fr = self.read_fresh(f"wrist_{side[0]}")
        pts, _ = P.deproject(fr, max_depth=0.6)
        d = np.linalg.norm(pts[:, :2] - clip0[:2], axis=1)
        sel = pts[(d < 0.010) & (pts[:, 2] > top - 0.05) & (pts[:, 2] < top + 0.03)]
        info["seen"] = int(len(sel))
        if len(sel) < 30:
            return False, info
        z_top = float(np.percentile(sel[:, 2], 97))
        info["top_mm"] = round(1e3 * (z_top - top), 1)
        self.note("parked_check", camera=f"wrist_{side[0]}", **info)
        return abs(z_top - top) < 0.006, info

    def score(self) -> dict:
        st = self.probe_state()
        tb = getattr(self, "gt_ball_at_read", None)
        contact = getattr(self, "gt_contact_at_read", None) or ""
        # a reading of the BALL: the tip on the ball when it was taken (GPU s9: a lost contact read 23.6 C against the
        # air's 23.0 and scored as a match)
        ok_read = (self.reading is not None and tb is not None and abs(self.reading - float(tb)) < 5.0
                   and self.cfg["densetone"]["prop"] in contact)
        return {"success": bool(ok_read and st.get("probe_in_clip")), "tip_contact_at_reading": contact,
                "reading_c": self.reading, "ball_true_c_at_reading": tb, "ball_true_c_now": st.get("object_temp_c"),
                "probe_in_clip": st.get("probe_in_clip")}


def tc_setup(bench, task, rng, a):
    """Scenario setup (the P5 hand-off): the ball, out of the furnace at exit_temp_c exit_age_s ago (+-10 s), is in its
    dish; its thermal state is written on the prop (exowatt:temperature_c / temperature_t0) for the probe to read."""
    from .run_transfer import place_prop

    pc = task.pc
    dc = np.asarray(task.hc["dish_center"], float)
    j = rng.uniform(-0.01, 0.01, 2)
    p = task.lab((dc[0] + j[0], dc[1] + j[1], task.hc["dish_floor_z"] + task.r + 0.0005))
    place_prop(bench, task.cfg["densetone"]["prop"], [*p.tolist(), 0.0, 0.0, 0.0, 1.0])
    bench.sim.step(120)
    age = float(pc["exit_age_s"]) + float(rng.uniform(-10, 10))
    r0 = task._req("prop.set", prop=task.cfg["densetone"]["prop"], name="temperature_c", value=float(pc["exit_temp_c"]))
    t_now = float(r0["t"])
    task._req("prop.set", prop=task.cfg["densetone"]["prop"], name="temperature_t0", value=t_now - age)
    task.note("setup", caption=f"P5 hand-off (scenario): ball out of the furnace at {pc['exit_temp_c']:.0f} C, {age:.0f} s ago",
              exit_temp_c=pc["exit_temp_c"], exit_age_s=round(age, 1))
    return {"exit_temp_c": pc["exit_temp_c"], "exit_age_s": round(age, 1), "ball_lab": task.to_lab(bench.world[task.cfg["densetone"]["prop"]].pose.position).round(4).tolist()}


# ------------------------------------------------------------------------------ scenario setup + CLI
def tps_setup(bench, task, rng, a):
    """Scenario setup (before the run, like a person laying out the cut halves): on the MP-1 top at its front edge, the
    lower half turned cut face up (rocking on its dome until it settles) right of the holder, the upper half cut face
    down left of it, +-2 mm."""
    from .run_transfer import place_prop

    top = task.hc["spot_z"]
    lo_s, up_s = task.hc["lower_spot"], task.hc["upper_spot"]
    j = rng.uniform(-0.002, 0.002, 4)
    p_lo = task.lab((lo_s[0] + j[0], lo_s[1] + j[1], top + 0.014 + 0.0003))
    p_up = task.lab((up_s[0] + j[2], up_s[1] + j[3], top + 0.0003))
    place_prop(bench, "hemi_upper", [*p_up.tolist(), 0.0, 0.0, 0.0, 1.0])
    for k in range(4):   # like a person laying it out: put down again if it did not stay (GPU dev1: it rolled off the edge)
        place_prop(bench, "hemi_lower", [*p_lo.tolist(), 1.0, 0.0, 0.0, 0.0])   # 180 deg about x: cut face up
        bench.sim.step(480)   # 2 s: the cut-face-up half rocks on its dome until it settles
        po = bench.world["hemi_lower"].pose
        if np.linalg.norm(np.asarray(po.position)[:2] - p_lo[:2]) < 0.010 and float(po.matrix[2, 2]) < -0.85:
            break
        task.note("setup_retry", half="hemi_lower", k=k, dome_z=round(float(po.matrix[2, 2]), 3), lab=task.to_lab(po.position).round(4).tolist())
    lo = task.to_lab(bench.world["hemi_lower"].pose.position).round(4).tolist()
    up = task.to_lab(bench.world["hemi_upper"].pose.position).round(4).tolist()
    task.note("setup", caption="halves laid out on the MP-1 (scenario: sectioned on the diamond saw, not in the twin); "
                               "the TC reader set aside so the MP-1 screen is free (scenario)", lower=lo, upper=up)
    return {"lower_lab": lo, "upper_lab": up}


# ------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    from . import phase

    argv = list(sys.argv[1:] if argv is None else argv)
    which = argv.pop(0) if argv and argv[0] in ("tps", "tc") else "tps"
    if which == "tps":
        ap = phase.parser("P8 TPS on the Thermtest MP-1", config="robots/config/lab_thermal.yaml", phase="P8_tps", station="thermal_analyzer")
        a = ap.parse_args(argv)
        return phase.run_phase(lambda bench, cfg: TPS(bench, cfg, stage_path=phase.REPO / cfg["stage"]), a, setup=tps_setup)
    ap = phase.parser("P6 handheld type-K probe", config="robots/config/lab_thermal.yaml", phase="P6_thermocouple", station="thermal_analyzer")
    a = ap.parse_args(argv)
    return phase.run_phase(lambda bench, cfg: TCProbe(bench, cfg, stage_path=phase.REPO / cfg["stage_tc"]), a, setup=tc_setup)


if __name__ == "__main__":
    sys.exit(main())
