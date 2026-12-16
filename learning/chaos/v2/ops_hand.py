"""chaos v2 family "hand": the server plugin that drives the chaos hand (an external kinematic body: a nitrile-gloved
human hand + forearm) every physics tick, plus the hand's geometry (shared with hand.py, which authors it into the
episode stage through learning/chaos/v2/stage.py).

The hand is ONE rigid body at ``HAND_PATH`` with ``physics:kinematicEnabled = true`` and collision on: palm (box),
four finger capsules, a thumb capsule and a forearm capsule (r 4 cm, 30 cm + caps). It is authored parked far below
the lab floor (``PARK``: outside every camera's view, away from everything). It never touches the robot model or its
controller: it is part of the WORLD (NO limits, clamps, damping or rate limits anywhere; BRIEF).

Ops (client: ``learning.chaos.v2.req(bench, op, **args)``; all poses in the LAB = USD stage frame, quaternions xyzw):

    chaos.hand_go(traj=[[t, x, y, z, qx, qy, qz, qw, teleport], ...], grab=None | {body, t_on, t_off}, tag="")
        replace the hand's plan: waypoints in SIM time (server state.t), rest-to-rest min-jerk between consecutive
        waypoints (position: quintic 10s^3-15s^4+6s^5; orientation: slerp with the same s), held at the last one.
        ``teleport`` (0/1) on a waypoint: the hand jumps there (set_transforms, zero velocity) when it becomes the
        current waypoint; only used far away from everything (park <-> entry point). Every other motion is a
        kinematic target per physics tick (PhysX derives the hand's velocity from it, so contacts see the real
        human-speed velocity; GPU-safe tensor API: RigidBodyView.set_kinematic_targets).
        ``grab``: from t_on to t_off the rigid body ``body`` follows the hand rigidly (its pose relative to the hand is
        taken at t_on, as it IS then): every tick its transform is set to hand(t) * offset and its velocity to the
        hand's (v + w x r, w); at t_off it is released with the hand's velocity. Tensor API, live on GPU.
    chaos.hand_poll(bodies=[path, ...], links=False)
        -> {t, hand: [x y z qx qy qz qw], busy, events, bodies: {path: [x y z qx qy qz qw vx vy vz] | None},
            links: {side: {name: [x y z]}}}: what the client's trigger / planner reads (cheap: tensor reads only).
    chaos.hand_abort(rise, T, why, dir)  pull back now: ``rise`` m along ``dir`` (default up; the client passes "away
                           from the robot") in ``T`` s from where it is, then park (an active grab lets go). The
                           client calls it when the robot reaches into the hand's way.
    chaos.hand_park()      the hand back to PARK now (teleport), plan cleared.

Every op is deterministic given its arguments; the plugin is passive until called (no plan -> on_tick returns at once).
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger("chaos.v2.hand")

HAND_PATH = "/World/Chaos/hand"
PARK = (0.0, 0.0, -30.0)  # lab frame: 30 m below the lab floor (outside every camera's view, away from everything)

# The exit teleport (-> PARK) happens only where the hand is clear of the robot. The planned exits are checked when
# they are planned (hand.ARM_CLEAR), but an abort's exit (or any exit, once the arm has moved) can be next to or
# touching an arm that kept moving toward the hand; teleporting a kinematic body out of contact with the arm drove the
# PhysX state non-finite (v2:hand_block_path, 163 of 165 sim blow-ups in lineages 1-3 at exactly that frame). So at
# an exit teleport the server checks the live clearance (hand sample points to the arm link-origin segments, the
# measure hand.ARM_CLEAR uses) and, while it is under EXIT_CLEAR, keeps withdrawing the hand away from the arms
# (EXIT_STEP m in EXIT_T s, the abort's own retreat) before it teleports. This moves only the hand (part of the
# world), never the robot (NO limits).
EXIT_CLEAR = 0.10
EXIT_STEP, EXIT_T = 0.15, 0.45
EXIT_TRIES = 6

# ---------------------------------------------------------------------------------------------- geometry (hand frame)
# Hand frame H: origin at the palm centre; +x from the wrist to the fingertips; +y across the palm (thumb side);
# +z = back of the hand (the palm faces -z). Sizes: an adult hand in a nitrile glove (palm 10 x 9 x 3 cm, fingers
# 17 mm thick, forearm 8 cm diameter x 38 cm). The forearm leaves the wrist bent back by WRIST_DEG (wrist extension),
# so with the palm flat (or vertical) the forearm rises away from the bench toward the person.
PALM = {"center": (0.0, 0.0, 0.0), "size": (0.100, 0.090, 0.030)}
FINGER_R, FINGER_H = 0.0085, 0.055  # capsule radius, cylinder height (axis x); tip = palm edge + H + r
FINGER_Y = (-0.0315, -0.0105, 0.0105, 0.0315)
FINGER_X = 0.050 + FINGER_H / 2  # capsule centres
FINGER_TIP_X = 0.050 + FINGER_H + FINGER_R  # 0.1135
THUMB = {"r": 0.0100, "h": 0.040, "center": (0.000, 0.0560, -0.0060), "yaw_deg": 40.0}
WRIST_DEG = 25.0
FOREARM_R, FOREARM_H = 0.040, 0.300
WRIST = np.array([-0.055, 0.0, 0.004])
_A = np.array([-math.cos(math.radians(WRIST_DEG)), 0.0, math.sin(math.radians(WRIST_DEG))])  # forearm axis (wrist -> elbow)
FOREARM_CENTER = WRIST + _A * (FOREARM_H / 2 + 0.012)
GLOVE_SRGB = (0.24, 0.45, 0.86)  # nitrile-glove blue, an sRGB (display) triple


def _srgb_to_linear(c: float) -> float:
    """The sRGB transfer function, decoded (IEC 61966-2-1): display value 0-1 -> linear 0-1."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# USD/MDL diffuseColor and displayColor are LINEAR: the sRGB triple written there as-is rendered a paler, washed-out
# blue (0.24 shown as ~0.53). jane-hegemon L12 colour fix (lab side): decode it (0.047, 0.1706, 0.7106).
GLOVE_RGB = tuple(round(_srgb_to_linear(c), 4) for c in GLOVE_SRGB)  # linear, what the stage gets
GLOVE_MU = (0.70, 0.60)  # nitrile on glass / alumina / powder coat (static, dynamic): a firm hand contact


def _q_axis_angle(axis, deg) -> tuple:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2
    return tuple(round(float(x), 6) for x in (math.cos(h), *(a * math.sin(h))))  # wxyz (USD quatf order)


def shapes() -> list[dict]:
    """The hand's collision / render shapes in the hand frame (also used offline: test_hand.py, planning margins)."""
    out = [{"name": "palm", "kind": "box", "center": PALM["center"], "size": PALM["size"], "quat_wxyz": (1, 0, 0, 0)}]
    for i, y in enumerate(FINGER_Y):
        out.append({"name": f"finger_{i}", "kind": "capsule", "axis": "X", "r": FINGER_R, "h": FINGER_H - 0.004 * (i in (0, 3)),
                    "center": (FINGER_X - 0.002 * (i in (0, 3)), y, 0.0), "quat_wxyz": (1, 0, 0, 0)})
    out.append({"name": "thumb", "kind": "capsule", "axis": "X", "r": THUMB["r"], "h": THUMB["h"], "center": THUMB["center"],
                "quat_wxyz": _q_axis_angle((0, 0, 1), THUMB["yaw_deg"])})
    # forearm: a capsule along local x rotated about y by +WRIST_DEG: local x -> (cos, 0, -sin) = -_A (its axis is _A)
    pitch = WRIST_DEG
    out.append({"name": "forearm", "kind": "capsule", "axis": "X", "r": FOREARM_R, "h": FOREARM_H,
                "center": tuple(float(x) for x in FOREARM_CENTER.round(5)),
                "quat_wxyz": _q_axis_angle((0, 1, 0), pitch)})
    return out


def sample_points(spacing: float = 0.01) -> np.ndarray:
    """Surface-ish sample points of the hand (hand frame) for offline clearance checks."""
    pts = []
    for s in shapes():
        c = np.asarray(s["center"], float)
        w, x, y, z = s["quat_wxyz"]
        R = _R_wxyz(w, x, y, z)
        if s["kind"] == "box":
            hx, hy, hz = (np.asarray(s["size"]) / 2)
            for u in _lin(-hx, hx, spacing):
                for v in _lin(-hy, hy, spacing):
                    for wz in (-hz, hz):
                        pts.append(c + R @ np.array([u, v, wz]))
        else:
            r, h = s["r"], s["h"]
            for u in _lin(-h / 2 - r, h / 2 + r, spacing):
                rr = r if abs(u) <= h / 2 else math.sqrt(max(r * r - (abs(u) - h / 2) ** 2, 0.0))
                for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                    pts.append(c + R @ np.array([u, rr * math.cos(a), rr * math.sin(a)]))
    return np.asarray(pts)


def _lin(a: float, b: float, spacing: float) -> np.ndarray:
    return np.linspace(a, b, max(2, int(math.ceil((b - a) / spacing)) + 1))


def _R_wxyz(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def hand_usda(indent: str = "        ") -> str:
    """USD text of /World/Chaos/hand + its look (to be placed inside ``over "World" { def Xform "Chaos" {...} }``)."""
    I = indent
    L = [f'{I}def Xform "hand" (\n{I}    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]\n{I})\n{I}{{\n',
         f"{I}    bool physics:kinematicEnabled = 1\n{I}    bool physics:rigidBodyEnabled = 1\n{I}    float physics:mass = 1.5\n",
         f"{I}    double3 xformOp:translate = ({PARK[0]}, {PARK[1]}, {PARK[2]})\n{I}    quatf xformOp:orient = (1, 0, 0, 0)\n",
         f'{I}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]\n']
    for s in shapes():
        w, x, y, z = s["quat_wxyz"]
        c = s["center"]
        L.append(f'\n{I}    def {"Cube" if s["kind"] == "box" else "Capsule"} "{s["name"]}" (\n'
                 f'{I}        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n{I}    )\n{I}    {{\n')
        if s["kind"] == "box":
            L.append(f"{I}        double size = 1\n")
        else:
            L.append(f'{I}        uniform token axis = "{s["axis"]}"\n{I}        double height = {s["h"]}\n{I}        double radius = {s["r"]}\n')
        L.append(f"{I}        color3f[] primvars:displayColor = [{GLOVE_RGB}]\n")
        L.append(f"{I}        rel material:binding = </World/Chaos/Looks/nitrile>\n{I}        rel material:binding:physics = </World/Chaos/Looks/nitrile>\n")
        L.append(f"{I}        double3 xformOp:translate = ({c[0]}, {c[1]}, {c[2]})\n{I}        quatf xformOp:orient = ({w}, {x}, {y}, {z})\n")
        if s["kind"] == "box":
            sx, sy, sz = s["size"]
            L.append(f"{I}        float3 xformOp:scale = ({sx}, {sy}, {sz})\n"
                     f'{I}        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n')
        else:
            L.append(f'{I}        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]\n')
        L.append(f"{I}    }}\n")
    L.append(f"{I}}}\n\n")
    r, g, b = GLOVE_RGB
    L.append(f'{I}def Scope "Looks"\n{I}{{\n{I}    def Material "nitrile" (\n{I}        prepend apiSchemas = ["PhysicsMaterialAPI"]\n{I}    )\n{I}    {{\n'
             f"{I}        float physics:staticFriction = {GLOVE_MU[0]}\n{I}        float physics:dynamicFriction = {GLOVE_MU[1]}\n"
             f"{I}        float physics:restitution = 0\n"
             f"{I}        token outputs:surface.connect = </World/Chaos/Looks/nitrile/pbr.outputs:surface>\n"
             f'{I}        def Shader "pbr"\n{I}        {{\n{I}            uniform token info:id = "UsdPreviewSurface"\n'
             f"{I}            color3f inputs:diffuseColor = ({r}, {g}, {b})\n{I}            float inputs:roughness = 0.55\n"
             f"{I}            float inputs:metallic = 0\n{I}            token outputs:surface\n{I}        }}\n{I}    }}\n{I}}}\n")
    return "".join(L)


# ---------------------------------------------------------------------------------------------- trajectory maths
def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return _R_wxyz(w, x, y, z)


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    w, x, y, z = q
    out = np.array([x, y, z, w], float)
    out /= np.linalg.norm(out)
    return out if out[3] >= 0 else -out


def slerp(q0, q1, s: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


def minjerk(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


class Traj:
    """Waypoints [t, x, y, z, qx, qy, qz, qw, teleport]; rest-to-rest min-jerk segments; held before / after."""

    def __init__(self, wps):
        self.w = [list(map(float, w[:8])) + [float(w[8]) if len(w) > 8 else 0.0] for w in wps]
        self.w.sort(key=lambda r: r[0])

    @property
    def t_end(self) -> float:
        return self.w[-1][0]

    def seg(self, t: float) -> int:
        """Index i of the waypoint the hand is heading to (i >= 1), or 0 before the first, len after the last."""
        for i, w in enumerate(self.w):
            if t < w[0]:
                return i
        return len(self.w)

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        w = self.w
        if t <= w[0][0]:
            return np.array(w[0][1:4]), np.array(w[0][4:8])
        if t >= w[-1][0]:
            return np.array(w[-1][1:4]), np.array(w[-1][4:8])
        i = self.seg(t)
        a, b = w[i - 1], w[i]
        if b[8]:  # teleport target: hold at a until b's time (then jump)
            return np.array(a[1:4]), np.array(a[4:8])
        s = minjerk((t - a[0]) / max(b[0] - a[0], 1e-9))
        p = np.array(a[1:4]) + s * (np.array(b[1:4]) - np.array(a[1:4]))
        return p, slerp(a[4:8], b[4:8], s)

    def vel(self, t: float, h: float = 1.0 / 960) -> tuple[np.ndarray, np.ndarray]:
        """Linear (m/s) and angular (rad/s) velocity of the hand at t (central difference)."""
        p0, q0 = self.pose(t - h)
        p1, q1 = self.pose(t + h)
        v = (p1 - p0) / (2 * h)
        R0, R1 = quat_xyzw_to_R(q0), quat_xyzw_to_R(q1)
        dR = R1 @ R0.T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
        if ang < 1e-9:
            return v, np.zeros(3)
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(ang))
        return v, ax * ang / (2 * h)

    def peak_speed(self, n: int = 400) -> float:
        if len(self.w) < 2:
            return 0.0
        best = 0.0
        for a, b in zip(self.w[:-1], self.w[1:]):
            if b[8]:
                continue
            T = b[0] - a[0]
            if T <= 0:
                continue
            best = max(best, 1.875 * float(np.linalg.norm(np.array(b[1:4]) - np.array(a[1:4]))) / T)
        return best


def T_of(p, q) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_R(q)
    T[:3, 3] = p
    return T



# ---------------------------------------------------------------------------------------------- the plugin
class HandOps:
    """openyam_bench server plugin (duck-typed: start / on_tick / close). See the module docstring."""

    def __init__(self):
        self.server = None
        self.traj: Traj | None = None
        self.grab: dict | None = None
        self.tag = ""
        self.events: list[dict] = []
        self._views: dict = {}
        self._devs: dict = {}
        self._wp_done = 0
        self._err = None
        self._exit_tries = 0
        self._pts = None

    # -------------------------------------------------------------- plugin hooks
    def start(self, server) -> None:
        self.server = server
        server.extra_ops["chaos.hand_go"] = self._op_go
        server.extra_ops["chaos.hand_poll"] = self._op_poll
        server.extra_ops["chaos.hand_park"] = self._op_park
        server.extra_ops["chaos.hand_abort"] = self._op_abort
        log.info("chaos hand ops installed (chaos.hand_go / hand_poll / hand_park; body %s)", HAND_PATH)

    def close(self) -> None:
        pass

    # -------------------------------------------------------------- rigid-body views (GPU-safe tensor API)
    def _view(self, body: str):
        """A rigid-body view: ``body`` = a world prop name (the backend's own view) or a rigid-body prim path."""
        be = self.server.backend
        props = getattr(be, "_props", {})
        if not body.startswith("/") and body in props:
            return be._prop_view(props[body])
        v = self._views.get(body)
        if v is not None:
            try:
                if v.is_physics_tensor_entity_valid():
                    return v
            except Exception:  # noqa: BLE001
                pass
        from isaacsim.core.experimental.prims import RigidPrim

        if not be.stage.GetPrimAtPath(body).IsValid():
            raise KeyError(f"no prim {body}")
        v = RigidPrim(body)
        self._views[body] = v
        return v

    @staticmethod
    def _np(x) -> np.ndarray:
        return np.asarray(x.numpy() if hasattr(x, "numpy") else x, float)

    def _read(self, body: str) -> np.ndarray:
        """[x y z qx qy qz qw vx vy vz wx wy wz] of a rigid body, stage (lab) frame, live from PhysX."""
        rbv = self._view(body)._physics_rigid_body_view
        tr = self._np(rbv.get_transforms()).reshape(-1, 7)[0]
        vel = self._np(rbv.get_velocities()).reshape(-1, 6)[0]
        return np.concatenate([tr, vel])

    def _dev(self, body: str, rbv):
        """(device, index array) of a view, cached per view object (no GPU read per tick)."""
        import warp as wp

        c = self._devs.get(body)
        if c is None or c[0] is not rbv:
            like = rbv.get_transforms()
            dev = like.device if hasattr(like, "device") else "cpu"
            c = (rbv, dev, wp.array([0], dtype=wp.int32, device=dev))
            self._devs[body] = c
        return c[1], c[2]

    def _set(self, body: str, p, q, v=None, w=None, *, kinematic: bool = False, teleport: bool = False) -> None:
        import warp as wp

        rbv = self._view(body)._physics_rigid_body_view
        dev, idx = self._dev(body, rbv)
        data = wp.array(np.array([[*p, *q]], np.float32), dtype=wp.float32, device=dev)
        if kinematic and not teleport:
            rbv.set_kinematic_targets(data, idx)
            return
        rbv.set_transforms(data, idx)
        if kinematic:
            rbv.set_kinematic_targets(data, idx)
            return
        vv = np.zeros((1, 6), np.float32)
        if v is not None:
            vv[0, :3] = v
        if w is not None:
            vv[0, 3:] = w
        rbv.set_velocities(wp.array(vv, dtype=wp.float32, device=dev), idx)

    # -------------------------------------------------------------- per physics tick
    def on_tick(self, server, state, commands) -> None:
        tr = self.traj
        if tr is None:
            return
        be = server.backend
        try:
            dt = float(be.dt)
            t = float(be.now())  # after this tick's physics step; the target set now is reached by the next step
            t_next = t + dt
            n_due = tr.seg(t_next + 1e-9)  # waypoints with time <= t_next
            while self._wp_done < n_due:
                k = self._wp_done
                if tr.w[k][8] and k > 0 and _is_park(tr.w[k]) and self._exit_defer(t, tr, k):
                    tr = self.traj  # withdrawn further first: the teleport is the new plan's last waypoint
                    break
                self._wp_done += 1
                if tr.w[k][8]:  # a teleport waypoint (only ever far away from everything: park <-> entry)
                    self._set(HAND_PATH, tr.w[k][1:4], tr.w[k][4:8], kinematic=True, teleport=True)
                    self.events.append({"t": round(t, 4), "event": "teleport", "wp": k, "p": [round(x, 4) for x in tr.w[k][1:4]]})
            p, q = tr.pose(t_next)
            self._set(HAND_PATH, p, q, kinematic=True)
            g = self.grab
            if g is not None and not g.get("released") and t >= g["t_on"] - 1e-9:
                ph, qh = tr.pose(t)
                Th = T_of(ph, qh)
                if g.get("offset") is None:  # the body's pose relative to the hand, as it IS at t_on
                    b = self._read(g["body"])
                    g["offset"] = np.linalg.inv(Th) @ T_of(b[:3], b[3:7])
                    self.events.append({"t": round(t, 4), "event": "grab", "body": g["body"], "at": b[:3].round(5).tolist()})
                # follow: the body where the hand holds it NOW, moving with the hand's velocity through the next step
                Tn = Th @ g["offset"]
                v, w = tr.vel(t)
                vb = v + np.cross(w, Tn[:3, 3] - ph)
                self._set(g["body"], Tn[:3, 3], R_to_quat_xyzw(Tn[:3, :3]), v=vb, w=w)
                if t_next >= g["t_off"] - 1e-9:
                    g["released"] = True
                    self.events.append({"t": round(t, 4), "event": "release", "body": g["body"], "at": Tn[:3, 3].round(5).tolist(),
                                        "v": vb.round(4).tolist()})
            if t > tr.t_end + dt and (g is None or g.get("released")):
                self.events.append({"t": round(t, 4), "event": "done", "tag": self.tag})
                self.traj, self.grab = None, None
        except Exception as e:  # noqa: BLE001 - never take the control loop down; reported to the client by hand_poll
            if self._err is None:
                log.exception("chaos hand tick failed")
            self._err = repr(e)
            self.events.append({"t": round(float(be.now()), 4), "event": "error", "error": repr(e)})
            self.traj, self.grab = None, None

    def _exit_defer(self, t: float, tr: Traj, k: int) -> bool:
        """At an exit teleport (waypoint k -> PARK): if the hand is within EXIT_CLEAR of an arm, replace the plan with a
        further withdrawal away from the arms (then the teleport) and return True; False = teleport now."""
        if self._exit_tries >= EXIT_TRIES:
            self.events.append({"t": round(t, 4), "event": "exit_near_arm", "tries": self._exit_tries})
            return False
        p, q = tr.pose(t)
        segs = _arm_segments(self._links(), self._tcps())
        if not segs:
            return False
        if self._pts is None:
            self._pts = sample_points(0.02)
        P = self._pts @ quat_xyzw_to_R(q).T + np.asarray(p, float)
        d, u = clearance(P, segs)
        if d >= EXIT_CLEAR:
            return False
        self._exit_tries += 1
        e = np.asarray(p, float) + u * EXIT_STEP
        rows = [[t, *map(float, p), *map(float, q), 0.0], [t + EXIT_T, *map(float, e), *map(float, q), 0.0],
                [t + EXIT_T + 0.05, *PARK, 0, 0, 0, 1, 1.0]]
        self.traj, self._wp_done = Traj(rows), 1
        self.events.append({"t": round(t, 4), "event": "exit_withdraw", "clear_m": round(d, 4), "try": self._exit_tries,
                            "p": [round(float(x), 4) for x in p], "to": [round(float(x), 4) for x in e]})
        return True

    # -------------------------------------------------------------- ops
    async def _op_go(self, net, conn, traj=(), grab=None, tag: str = "", **_):
        """traj rows [dt, x, y, z, qx, qy, qz, qw, teleport] with dt relative to the server's sim time now (the twin is
        paused between executor frames, so 'now' is the frame the client triggered on); grab {body, t_on, t_off}
        relative too."""
        def go():
            now = float(self.server.backend.now())
            rows = [[now + float(r[0]), *map(float, r[1:8]), float(r[8]) if len(r) > 8 else 0.0] for r in traj]
            tr = Traj(rows)
            self.traj, self.tag, self._wp_done, self._exit_tries = tr, str(tag), 0, 0
            self.grab = None
            if grab:
                self.grab = {"body": str(grab["body"]), "t_on": now + float(grab["t_on"]), "t_off": now + float(grab["t_off"]),
                             "offset": None, "released": False}
            info = {"t": round(now, 4), "n": len(tr.w), "t_end": round(tr.t_end, 4), "peak_mps": round(tr.peak_speed(), 3), "tag": self.tag}
            self.events.append({"event": "go", **info})
            return info

        return await net._call(go)

    async def _op_poll(self, net, conn, bodies=(), links: bool = False, **_):
        def go():
            be = self.server.backend
            out = {"t": float(be.now()), "busy": self.traj is not None, "error": self._err}
            try:
                out["hand"] = self._read(HAND_PATH)[:7].round(5).tolist()
            except Exception as e:  # noqa: BLE001
                out["hand"], out["hand_error"] = None, repr(e)
            bs = {}
            for b in bodies or ():
                try:
                    bs[b] = self._read(b)[:10].round(5).tolist()
                except Exception as e:  # noqa: BLE001
                    bs[b] = None
                    out.setdefault("body_errors", {})[b] = repr(e)
            out["bodies"] = bs
            out["tcp"] = self._tcps()
            try:  # the bench (robot) frame in the stage: origin = bracket, f = forward, l = robot-left
                S = np.asarray(be._stage_T_world, float)
                out["bench"] = {"o": S[:3, 3].round(5).tolist(), "f": S[:3, 0].round(5).tolist(), "l": S[:3, 1].round(5).tolist()}
            except Exception as e:  # noqa: BLE001
                out["bench"] = {"error": repr(e)}
            if links:
                out["links"] = self._links()
            out["events"], self.events = self.events, []
            return out

        return await net._call(go)

    async def _op_abort(self, net, conn, rise: float = 0.15, T: float = 0.45, why: str = "", dir=None, **_):
        """Pull back NOW (a person withdrawing when the robot reaches in): from the hand's current pose ``rise`` m
        along ``dir`` (default straight up; the client passes "away from the robot"), min-jerk in ``T`` s, then park.
        An active grab lets go at once (the object falls from there)."""
        u = np.asarray(dir if dir is not None else (0.0, 0.0, 1.0), float)
        u = u / max(float(np.linalg.norm(u)), 1e-9)

        def go():
            be = self.server.backend
            now = float(be.now())
            if self.traj is None:
                return {"t": now, "aborted": False}
            p, q = self.traj.pose(now)
            e = np.asarray(p, float) + u * rise
            rows = [[now, *p, *q, 0.0], [now + T, *map(float, e), *q, 0.0], [now + T + 0.05, *PARK, 0, 0, 0, 1, 1.0]]
            g = self.grab
            if g is not None and not g.get("released") and now >= g["t_on"] - 1e-9:
                g["released"] = True
                self.events.append({"t": round(now, 4), "event": "release", "body": g["body"], "why": "abort"})
            self.grab = None
            self.traj, self._wp_done = Traj(rows), 0
            self.events.append({"t": round(now, 4), "event": "abort", "why": str(why), "p": [round(float(x), 4) for x in p]})
            return {"t": now, "aborted": True}

        return await net._call(go)

    async def _op_park(self, net, conn, **_):
        def go():
            self.traj, self.grab = None, None
            self._set(HAND_PATH, PARK, (0, 0, 0, 1), kinematic=True, teleport=True)
            self.events.append({"t": round(float(self.server.backend.now()), 4), "event": "park"})
            return {"t": float(self.server.backend.now())}

        return await net._call(go)

    def _tcps(self) -> dict:
        """Both TCP positions (stage frame) from the server's latest state (world = bench frame -> stage)."""
        out = {}
        try:
            st = self.server._state
            S = np.asarray(self.server.backend._stage_T_world, float)
            for side in ("left", "right"):
                tcp = getattr(st, side).tcp
                pw = np.asarray(tcp.position if hasattr(tcp, "position") else np.asarray(tcp)[:3, 3], float)
                out[side] = (S @ np.array([*pw, 1.0]))[:3].round(5).tolist()
        except Exception as e:  # noqa: BLE001
            out["error"] = repr(e)
        return out

    def _links(self) -> dict:
        """Arm link origins (stage frame) from the articulation tensor views: link3..link6 + hand, per arm."""
        be = self.server.backend
        out = {}
        for side, a in getattr(be, "_arms", {}).items():
            try:
                names = list(a.view.link_names)
                tr = self._np(a.view._physics_articulation_view.get_link_transforms()).reshape(-1, len(names), 7)[0]
                keep = {}
                for i, n in enumerate(names):
                    base = n.split("_")[-1]
                    if base in ("link2", "link3", "link4", "link5", "link6", "hand"):
                        keep[base] = tr[i, :3].round(5).tolist()
                out[side] = keep
            except Exception as e:  # noqa: BLE001
                out[side] = {"error": repr(e)}
        return out


def _is_park(w) -> bool:
    return all(abs(float(a) - b) < 1e-6 for a, b in zip(w[1:4], PARK))


def _arm_segments(links: dict, tcps: dict) -> list:
    """Both arms as segments between their link origins (+ the TCP), stage frame (hand.arm_segments, server side)."""
    segs = []
    for side, L in (links or {}).items():
        pts = [L[n] for n in ("link2", "link3", "link4", "link5", "link6", "hand") if isinstance(L.get(n), list)]
        tcp = (tcps or {}).get(side)
        if isinstance(tcp, list):
            pts.append(tcp)
        segs += [(np.asarray(a, float), np.asarray(b, float)) for a, b in zip(pts[:-1], pts[1:])]
    return segs


def clearance(P: np.ndarray, segs: list) -> tuple[float, np.ndarray]:
    """(min distance of the points P to the segments, unit withdrawal direction): from the closest arm point toward
    the closest hand point, never downward, mixed with up (hand.BlockPath._away)."""
    best = (float("inf"), None, None)
    for a, b in segs:
        ab = b - a
        tt = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        Q = a + tt[:, None] * ab
        dd = np.linalg.norm(P - Q, axis=1)
        i = int(np.argmin(dd))
        if dd[i] < best[0]:
            best = (float(dd[i]), P[i], Q[i])
    z = np.array([0.0, 0.0, 1.0])
    if best[1] is None:
        return best[0], z
    v = best[1] - best[2]
    n = float(np.linalg.norm(v))
    v = v / n if n > 1e-6 else z.copy()
    v[2] = max(v[2], 0.0)
    v = v + 0.5 * z
    return best[0], v / float(np.linalg.norm(v))


PLUGINS = [HandOps]
