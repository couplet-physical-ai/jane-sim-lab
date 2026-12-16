"""chaos v2 "sensing" family: server ops (installed into every eval server via learning/chaos/v2/server_ops.py).

One plugin, :class:`SensingFx`, owns every sensing perturbation on the server side:

- camera images at the SOURCE: it wraps ``backend.read_camera`` (on top of praxrec's camera_fx wrapper), so every
  path a policy reads a camera through sees it: the client's ``camera.read`` (scripted perception, Praxis), the eval
  server's ``eval.read_cams`` (the vla protocol, the lag probe) and the camera streams. Only the cameras named in
  ``cams`` (chaos v2 POLICY_CAMS) are touched; referee / hero / establishing cameras never are.
  Whole-episode effects: lens smudge, exposure gain / white balance, Gaussian noise, JPEG blockiness.
  Windowed effects (sim time from the policy start): black frames (drop-outs) and frozen frames (the camera keeps
  returning the frame it had when the window opened; captured in ``on_tick`` at the window start for every camera
  that is already rendering, so a policy that reads rarely gets the same stale frame as one that reads at 15 Hz).
- lights (rendering only): a schedule of light attribute changes in sim time (dimmer steps, a flickering driver),
  applied in ``on_tick`` (240 Hz); new lamps (a work lamp blowing out part of the top view, a hard side light) placed
  from the top camera's own depth at setup.
- world objects: a render-only occluder (no collider, no mass) hanging in front of the top camera.
- extrinsics: a camera prim physically moved in its mount (the top camera bumped, a wrist camera rotated); frames keep
  reporting the CALIBRATED pose (``fr.pose`` = the pose the calibration file holds), so a consumer that trusts its
  extrinsics (the scripted perception) is off, as on a real robot.

Ops: ``chaos.sensing_set(**cfg)`` (at scenario setup), ``chaos.sensing_arm(t0)`` (first scenario tick: windows and
light events count from here), ``chaos.sensing_status()`` (the log), ``chaos.sensing_clear()``.

Rules: rendering / images / a render-only object only; NOTHING touches the robot model, its controller, physics
or any limit. Every effect is a deterministic function of its arguments and the sim time (noise: rng keyed on
[seed, crc32(camera), physics tick]).

Pure helpers (image effects, geometry) import no Isaac module, so test_sensing.py runs them offline.
"""
from __future__ import annotations

import io
import logging
import math
import zlib

import numpy as np

log = logging.getLogger("chaos.v2.sensing")

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # ROS optical <-> USD camera (flip y and z); its own inverse


# ---------------------------------------------------------------------------------------------- pure helpers: images
def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 2.2)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / 2.2)


def box_blur(img: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur (radius r px, edge-clamped) of an HxW or HxWxC float array."""
    if r <= 0:
        return img
    out = img
    for ax in (0, 1):
        n = out.shape[ax]
        pad = [(0, 0)] * out.ndim
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax, dtype=np.float64)
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax)
        lo = np.take(c, np.arange(0, n), axis=ax)
        out = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return out


def smudge_mask(h: int, w: int, blobs: list) -> np.ndarray:
    """Lens dirt: sum of anisotropic Gaussian blobs [cx, cy, rx, ry, angle_deg, strength] in image fractions -> HxW in
    [0, 1]."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= float(w)
    yy /= float(h)
    m = np.zeros((h, w), np.float32)
    for cx, cy, rx, ry, ang, s in blobs:
        a = math.radians(ang)
        dx, dy = xx - cx, (yy - cy) * (h / w)  # isotropic in pixels
        u = dx * math.cos(a) + dy * math.sin(a)
        v = -dx * math.sin(a) + dy * math.cos(a)
        m += float(s) * np.exp(-0.5 * ((u / rx) ** 2 + (v / ry) ** 2))
    return np.clip(m, 0.0, 1.0)


def apply_smudge(rgb: np.ndarray, mask: np.ndarray, haze: float = 0.35, blur_frac: float = 0.03) -> np.ndarray:
    """A greasy smudge on the lens: inside the mask the image is blurred and veiled (light scattered by the film)."""
    f = rgb.astype(np.float32)
    r = max(1, int(round(blur_frac * rgb.shape[1])))
    b = box_blur(box_blur(f, r), r)
    sm = b * (1.0 - haze) + 235.0 * haze
    m = mask[..., None]
    return np.clip(f * (1.0 - m) + sm * m, 0, 255).astype(np.uint8)


def apply_gain_wb(rgb: np.ndarray, gain: float = 1.0, wb=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Exposure gain and white balance in linear light (a sensor's analogue gain / a wrong WB preset), back to sRGB."""
    lin = _srgb_to_lin(rgb.astype(np.float32) / 255.0) * float(gain) * np.asarray(wb, np.float32)
    return np.clip(np.round(_lin_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)


def noise_field(seed: int, cam: str, tick: int, shape, sigma: float) -> np.ndarray:
    """Deterministic Gaussian sensor noise for (seed, camera, physics tick): the same instant gives the same noise
    however often (or by which policy) the camera is read."""
    g = np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(cam.encode()), int(tick) & 0x7FFFFFFF])
    return g.standard_normal(size=shape, dtype=np.float32) * np.float32(sigma)


def jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    """Compression blockiness: encode / decode as baseline JPEG at ``quality`` (PIL; 4:2:0 chroma)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def process(rgb: np.ndarray, fx: dict, cam: str, tick: int, seed: int, mask_cache: dict | None = None) -> np.ndarray:
    """The whole-episode image chain of one camera, in physical order: lens (smudge) -> sensor exposure / WB ->
    sensor noise -> compression."""
    out = rgb
    sm = fx.get("smudge")
    if sm and cam in (sm.get("cams") or ()):
        key = (cam, out.shape[0], out.shape[1])
        m = None if mask_cache is None else mask_cache.get(key)
        if m is None:
            m = smudge_mask(out.shape[0], out.shape[1], sm["blobs"])
            if mask_cache is not None:
                mask_cache[key] = m
        out = apply_smudge(out, m, haze=float(sm.get("haze", 0.35)), blur_frac=float(sm.get("blur_frac", 0.03)))
    if fx.get("gain", 1.0) != 1.0 or tuple(fx.get("wb", (1.0, 1.0, 1.0))) != (1.0, 1.0, 1.0):
        wb = fx.get("wb", (1.0, 1.0, 1.0))
        if isinstance(wb, dict):
            wb = wb.get(cam, (1.0, 1.0, 1.0))
        out = apply_gain_wb(out, float(fx.get("gain", 1.0)), wb)
    if float(fx.get("noise_std", 0.0)) > 0:
        n = noise_field(seed, cam, tick, out.shape, float(fx["noise_std"]))
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if fx.get("jpeg_q"):
        out = jpeg_roundtrip(out, int(fx["jpeg_q"]))
    return out


# ---------------------------------------------------------------------------------------------- pure helpers: geometry
def rotvec(v) -> np.ndarray:
    """Rotation vector (rad) -> 3x3."""
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def delta_T(dpos, drot_deg) -> np.ndarray:
    """A small rigid move in a camera's own optical frame (translation m, rotation vector deg)."""
    T = np.eye(4)
    T[:3, :3] = rotvec(np.radians(np.asarray(drot_deg, float)))
    T[:3, 3] = np.asarray(dpos, float)
    return T


def aim_matrix(pos, target) -> np.ndarray:
    """4x4 (column convention) of a UsdLux light at ``pos`` whose emission axis (-Z) points at ``target``."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = pos - target
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, pos
    return T


def lamp_position(target, cam_pos, mode: str, az_deg: float, el_deg: float, dist_m: float) -> np.ndarray:
    """Where a lamp stands (stage frame, z up): ``mode`` "toward_cam" = on the camera's side of the target (azimuth
    measured from the horizontal target->camera direction), "side" = 90 deg off it (az_deg adds to +-90)."""
    target, cam_pos = np.asarray(target, float), np.asarray(cam_pos, float)
    h = cam_pos - target
    h[2] = 0.0
    n = float(np.linalg.norm(h))
    h = h / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    a = math.radians(az_deg)
    hr = np.array([h[0] * math.cos(a) - h[1] * math.sin(a), h[0] * math.sin(a) + h[1] * math.cos(a), 0.0])
    e = math.radians(el_deg)
    return target + dist_m * (math.cos(e) * hr + np.array([0.0, 0.0, math.sin(e)]))


def lamp_candidates(spec: dict):
    """(azimuth deg, elevation deg, distance m) to try for a lamp, in a fixed order: the drawn spot first; then, per
    azimuth (the drawn one, then ``az_step_deg`` steps alternating around it; ``side`` mode: then the mirrored side) and
    elevation (drawn, +15, +30 deg), the distance shrunk to 80 / 60 / 45 % (a lamp set up closer / higher where the room
    is tight: the benches sit in alcoves next to the furnace and other equipment)."""
    az0, el0, d0 = float(spec["az_deg"]), float(spec["el_deg"]), float(spec["dist_m"])
    step, n = float(spec.get("az_step_deg", 15.0)), int(spec.get("az_steps", 6))
    azs = [az0]
    for k in range(1, n + 1):
        azs += [az0 + k * step, az0 - k * step]
    if spec.get("mode") == "side":
        azs += [-a for a in azs]
    for a in azs:
        for de in (0.0, 15.0, 30.0):
            for f in (1.0, 0.8, 0.6, 0.45):
                yield a, min(el0 + de, 85.0), d0 * f


def occluder_box(K: np.ndarray, w: int, h: int, side: str, cover: float, depth_m: float, tilt_deg: float = 0.0,
                 thickness: float = 0.01, overhang: float = 0.12) -> np.ndarray:
    """4x4 (optical frame of the camera, column convention, includes the box's scale) of a flat box at ``depth_m``
    covering the image from its ``side`` edge ("left" / "right") to ``cover`` of the width, full height, tilted
    ``tilt_deg`` about the optical axis (a hanging sleeve / cable is never exactly vertical). Unit cube (size 1)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u_out = -overhang * w if side == "left" else (1 + overhang) * w
    u_in = cover * w if side == "left" else (1 - cover) * w
    x0, x1 = (u_out - cx) / fx * depth_m, (u_in - cx) / fx * depth_m
    y0, y1 = (-overhang * h - cy) / fy * depth_m, ((1 + overhang) * h - cy) / fy * depth_m
    S = np.diag([abs(x1 - x0), abs(y1 - y0), thickness, 1.0])
    T = np.eye(4)
    T[:3, :3] = rotvec([0.0, 0.0, math.radians(tilt_deg)])
    T[:3, 3] = [(x0 + x1) / 2, (y0 + y1) / 2, depth_m + thickness / 2]
    return T @ S


def box_coverage(T_cam_box: np.ndarray, K: np.ndarray, w: int, h: int, nx: int = 96, ny: int = 60) -> float:
    """Fraction of the image whose ray (pinhole K, optical frame) hits the unit box placed by ``T_cam_box`` (incl. scale)."""
    us = (np.arange(nx) + 0.5) / nx * w
    vs = (np.arange(ny) + 0.5) / ny * h
    U, V = np.meshgrid(us, vs)
    d = np.stack([(U - K[0, 2]) / K[0, 0], (V - K[1, 2]) / K[1, 1], np.ones_like(U)], -1).reshape(-1, 3)
    Mi = np.linalg.inv(T_cam_box)
    o = Mi[:3, 3]  # camera origin in box coordinates
    dl = d @ Mi[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-0.5 - o) / dl
        t2 = (0.5 - o) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmax > 0)
    return float(hit.mean())


def window_active(windows: list, cam: str, t_rel: float | None):
    """(index, window) of the active window for ``cam`` at ``t_rel`` (sim s from the policy start), or (None, None)."""
    if t_rel is None:
        return None, None
    for i, wdw in enumerate(windows):
        if wdw["t0"] <= t_rel < wdw["t1"] and cam in wdw["cams"]:
            return i, wdw
    return None, None


def _replace(fr, **kw):
    try:
        for k, v in kw.items():
            setattr(fr, k, v)
        return fr
    except Exception:  # noqa: BLE001 - frozen dataclass
        import dataclasses

        return dataclasses.replace(fr, **kw)


# ---------------------------------------------------------------------------------------------- the server plugin
class SensingFx:
    """openyam-bench server plugin (duck-typed: start / on_tick / close)."""

    def __init__(self):
        self.server = None
        self._orig = None
        self.cfg: dict | None = None
        self.t0: float | None = None
        self.log: list = []
        self._ev_i = 0
        self._light_base: dict = {}
        self._frozen: dict = {}  # (window index, cam) -> (rgb, depth)
        self._win_seen: set = set()
        self._masks: dict = {}
        self._pose_fix: dict = {}  # cam -> inv(D) (optical frame)
        self._made: list = []  # prims this plugin created (cleared on chaos.sensing_clear)
        self._moved: dict = {}  # cam prim path -> its original xform ops (restored on clear)
        self.stats = {"reads": 0, "fx_reads": 0, "black": 0, "frozen": 0, "light_events": 0}

    # ------------------------------------------------------------------ plugin hooks
    def start(self, server) -> None:
        self.server = server
        server.extra_ops["chaos.sensing_set"] = self._op_set
        server.extra_ops["chaos.sensing_arm"] = self._op_arm
        server.extra_ops["chaos.sensing_status"] = self._op_status
        server.extra_ops["chaos.sensing_clear"] = self._op_clear
        be = server.backend
        if hasattr(be, "read_camera") and self._orig is None:
            self._orig = be.read_camera  # praxrec's wrapper (v1 camera_fx) or the backend's own

            def read_camera(name, depth=False, _orig=self._orig):
                fr = _orig(name, depth=depth)
                return self._apply(name, fr)

            be.read_camera = read_camera
        log.info("chaos v2 sensing ops installed (chaos.sensing_*)")

    def close(self) -> None:
        pass

    def _now(self) -> float:
        return float(self.server.backend.now())

    def _tick_index(self) -> int:
        be = self.server.backend
        return int(round(self._now() / float(getattr(be, "dt", 1.0 / 240.0))))

    def _t_rel(self) -> float | None:
        return None if self.t0 is None else self._now() - self.t0

    def on_tick(self, server, state, commands) -> None:
        cfg = self.cfg
        if not cfg or self.t0 is None:
            return
        t = self._now() - self.t0
        evs = cfg.get("light_events") or []
        while self._ev_i < len(evs) and evs[self._ev_i]["t"] <= t:
            ev = evs[self._ev_i]
            try:
                self._set_light(ev)
                self.stats["light_events"] += 1
                if ev.get("log"):
                    self.log.append({"t_rel": round(t, 4), "event": "light", **{k: ev[k] for k in ev if k != "log"}})
            except Exception as e:  # noqa: BLE001
                self.log.append({"t_rel": round(t, 4), "event": "light_error", "error": repr(e)})
            self._ev_i += 1
        for i, w in enumerate(cfg.get("windows") or []):
            if i in self._win_seen or t < w["t0"]:
                continue
            self._win_seen.add(i)
            entry = {"t_rel": round(t, 4), "event": f"window_{w['kind']}", "index": i, "cams": w["group"], "t0": w["t0"], "t1": w["t1"]}
            if w["kind"] == "freeze":
                entry["captured"] = self._capture(i, w)
            self.log.append(entry)

    # ------------------------------------------------------------------ cameras
    def _capture(self, i: int, w: dict) -> list:
        """The frame each (already rendering) camera of a freeze window shows NOW: the stale frame it will keep returning.
        Cameras with no render product yet are captured on their first read inside the window (never created here)."""
        be = self.server.backend
        cams = [c for c in w["cams"] if c in getattr(be, "_cams", {}) and getattr(be._cams[c], "sensor", None) is not None]
        if not cams:
            return []
        for _ in range(4):  # a paused RTX annotator hands a render's frame over some renders later: flush
            be.render()
        out = []
        for c in cams:
            fr = self._orig(c, depth=True)
            rgb = process(np.asarray(fr.rgb), self.cfg.get("fx") or {}, c, self._tick_index(), int(self.cfg.get("seed", 0)), self._masks)
            self._frozen[(i, c)] = (rgb.copy(), None if fr.depth is None else np.array(fr.depth, copy=True))
            out.append(c)
        return out

    def _apply(self, name: str, fr):
        self.stats["reads"] += 1
        cfg = self.cfg
        if not cfg or name not in cfg.get("cams", ()):
            return fr
        self.stats["fx_reads"] += 1
        kw = {}
        Di = self._pose_fix.get(name)
        if Di is not None and getattr(fr, "pose", None) is not None:
            from openyam_bench.geometry import Pose

            kw["pose"] = Pose.from_matrix(np.asarray(fr.pose.matrix, float) @ Di)
        i, w = window_active(cfg.get("windows") or [], name, self._t_rel())
        if w is not None and w["kind"] == "black":
            self.stats["black"] += 1
            kw["rgb"] = np.zeros_like(np.asarray(fr.rgb))
            if getattr(fr, "depth", None) is not None:
                kw["depth"] = np.zeros_like(np.asarray(fr.depth))  # no data: a dropped camera delivers nothing
            return _replace(fr, **kw)
        if w is not None and w["kind"] == "freeze":
            self.stats["frozen"] += 1
            if (i, name) not in self._frozen:  # first read of a camera that was not rendering at the window start
                rgb = process(np.asarray(fr.rgb), cfg.get("fx") or {}, name, self._tick_index(), int(cfg.get("seed", 0)), self._masks)
                self._frozen[(i, name)] = (rgb.copy(), None if fr.depth is None else np.array(fr.depth, copy=True))
            rgb, dep = self._frozen[(i, name)]
            kw["rgb"] = rgb.copy()
            if getattr(fr, "depth", None) is not None and dep is not None:
                kw["depth"] = dep.copy()
            return _replace(fr, **kw)
        fx = cfg.get("fx") or {}
        if fx:
            kw["rgb"] = process(np.asarray(fr.rgb), fx, name, self._tick_index(), int(cfg.get("seed", 0)), self._masks)
        return _replace(fr, **kw) if kw else fr

    # ------------------------------------------------------------------ USD helpers (sim thread only)
    def _stage(self):
        return self.server.backend.stage

    def _set_light(self, ev: dict) -> None:
        prim = self._stage().GetPrimAtPath(ev["path"])
        if not prim.IsValid():
            raise KeyError(ev["path"])
        a = prim.GetAttribute(ev["attr"])
        if not a:
            raise KeyError(f"{ev['path']}.{ev['attr']}")
        key = (ev["path"], ev["attr"])
        if key not in self._light_base:
            self._light_base[key] = float(a.Get())
        v = float(ev["value"]) if "value" in ev else self._light_base[key] * float(ev["scale"])
        a.Set(v)

    def _xform_set(self, path: str, T: np.ndarray, suffix: str = "chaos") -> None:
        from pxr import Gf, UsdGeom

        prim = self._stage().GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        op = None
        for o in prim.GetAttributes():
            if o.GetName() == f"xformOp:transform:{suffix}":
                op = UsdGeom.XformOp(o)
        if op is None:
            op = xf.AddTransformOp(opSuffix=suffix)
        else:
            xf.SetXformOpOrder([op])
        op.Set(Gf.Matrix4d(np.asarray(T, float).T.tolist()))

    def _parent_world(self, path: str) -> np.ndarray:
        be = self.server.backend
        return be._world_matrix(self._stage().GetPrimAtPath(path).GetParent().GetPath().pathString)

    def _optical(self, cam: str) -> np.ndarray:
        """Stage pose of a camera's optical frame (rotation normalised)."""
        be = self.server.backend
        return be._optical_in_stage(be._cams[cam].path)

    def _K(self, cam: str, shape=None) -> tuple[np.ndarray, int, int]:
        cd = self.server.backend.description.cameras[cam]
        K = np.array(cd.intrinsics, float)
        w, h = int(cd.width), int(cd.height)
        if shape is not None and (shape[1], shape[0]) != (w, h):
            s = np.diag([shape[1] / w, shape[0] / h, 1.0])
            K, w, h = s @ K, int(shape[1]), int(shape[0])
        return K, w, h

    def _depth_target(self, cam: str, uv) -> dict:
        """A stage point the camera sees at image fraction ``uv`` (median depth of a 9x9 patch; the arms and the props
        at their start state, identical for every policy). A camera that was not rendering yet gets a temporary render
        product that is destroyed again (no render cost added to the episode)."""
        be = self.server.backend
        c = be._cams[cam]
        had = c.sensor is not None
        for _ in range(4):
            be.render()
        fr = self._orig(cam, depth=True)
        if not had and c.sensor is not None:
            try:
                if hasattr(c.sensor, "destroy"):
                    c.sensor.destroy()
            finally:
                c.sensor, c.rtx, c.ready = None, None, False
        d = np.asarray(fr.depth, float)
        K, w, h = self._K(cam, d.shape)
        u, v = int(uv[0] * w), int(uv[1] * h)
        patch = d[max(0, v - 4): v + 5, max(0, u - 4): u + 5]
        ok = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 10.0)]
        z = float(np.median(ok)) if ok.size else float("nan")
        T = self._optical(cam)
        p_opt = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, 1.0])
        return {"cam_pos": T[:3, 3], "target": (T @ p_opt)[:3], "depth_m": z, "pixel": [u, v], "had_sensor": had}

    def _illuminance_ref(self, target: np.ndarray, path: str) -> float:
        """The main light's (a DiskLight / SphereLight, unnormalised) illuminance proxy at ``target``: L * pi r^2 / d^2."""
        prim = self._stage().GetPrimAtPath(path)
        L = float(prim.GetAttribute("inputs:intensity").Get())
        r = float(prim.GetAttribute("inputs:radius").Get() or 0.1)
        p = self.server.backend._world_matrix(path)[:3, 3]
        return L * math.pi * r * r / max(float(np.sum((p - target) ** 2)), 1e-6)

    def _line_of_sight(self, a: np.ndarray, b: np.ndarray):
        """True if no collider lies between stage points a and b (PhysX scene query, both ends 3 cm clear), False if
        one does, None if the query is unavailable."""
        try:
            import carb
            from omni.physx import get_physx_scene_query_interface

            d = np.asarray(b, float) - np.asarray(a, float)
            L = float(np.linalg.norm(d))
            u = d / L
            o = np.asarray(a, float) + 0.03 * u
            hit = get_physx_scene_query_interface().raycast_closest(carb.Float3(*o.tolist()), carb.Float3(*u.tolist()), L - 0.06)
            if hit and hit.get("hit"):
                self._last_hit = [str(hit.get("collision", ""))[-60:], round(float(hit.get("distance", 0.0)) + 0.03, 3)]
                return False
            self._last_hit = None
            return True
        except Exception:  # noqa: BLE001
            log.exception("line of sight query failed")
            return None

    def _clearance(self, p: np.ndarray, reach: float = 1.0):
        """Distance from stage point p to the nearest collider over 26 directions (cube faces / edges / corners), capped
        at ``reach``; None if the query is unavailable."""
        try:
            import carb
            from omni.physx import get_physx_scene_query_interface

            q = get_physx_scene_query_interface()
            best = reach
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == dy == dz == 0:
                            continue
                        u = np.array([dx, dy, dz], float)
                        u /= np.linalg.norm(u)
                        hit = q.raycast_closest(carb.Float3(*np.asarray(p, float).tolist()), carb.Float3(*u.tolist()), reach)
                        if hit and hit.get("hit"):
                            best = min(best, float(hit.get("distance", reach)))
            return best
        except Exception:  # noqa: BLE001
            log.exception("clearance query failed")
            return None

    def _lights(self) -> list:
        """Every light in the stage with its intensity (evidence: what lights the scene)."""
        out = []
        try:
            from pxr import Usd, UsdLux

            for prim in Usd.PrimRange(self._stage().GetPrimAtPath("/World")):
                if prim.HasAPI(UsdLux.LightAPI) if hasattr(UsdLux, "LightAPI") else prim.GetTypeName().endswith("Light"):
                    a = prim.GetAttribute("inputs:intensity")
                    e = prim.GetAttribute("inputs:exposure")
                    out.append([prim.GetPath().pathString, prim.GetTypeName(), None if not a else float(a.Get() or 0.0),
                                None if not e else float(e.Get() or 0.0)])
        except Exception as ex:  # noqa: BLE001
            out.append(["error", repr(ex)])
        return out

    def _make_lamp(self, spec: dict, ref_light: str) -> dict:
        from pxr import Gf, UsdGeom, UsdLux

        tg = self._depth_target(spec.get("cam", "top"), spec["uv"])
        if not np.isfinite(tg["depth_m"]):
            raise RuntimeError(f"lamp {spec['name']}: no depth at {spec['uv']} in {spec.get('cam', 'top')}")
        target = tg["target"]
        pos, tries = None, []
        for az, el, dist in lamp_candidates(spec):  # the drawn spot first; if a wall / the robot / equipment is between
            p = lamp_position(target, tg["cam_pos"], spec["mode"], az, el, dist)  # the lamp and the target, the
            free = self._line_of_sight(target, p)  # next free spot in a fixed order (someone sets a lamp where there is room)
            clear = self._clearance(p) if free is not False else None  # and not right against a wall / shelf / the robot
            ok = free is not False and (clear is None or clear >= float(spec.get("min_clear_m", 0.3)))
            tries.append([round(az, 1), round(el, 1), round(dist, 3), free, None if clear is None else round(clear, 3),
                          getattr(self, "_last_hit", None) if free is False else None])
            if ok:
                pos, chosen = p, [round(az, 2), round(el, 2), round(dist, 4)]
                break
        if pos is None:
            raise RuntimeError(f"lamp {spec['name']}: no free spot with a line of sight to the target ({tries})")
        e_ref = self._illuminance_ref(target, ref_light)  # the main light at its CURRENT (episode DR) intensity
        r = float(spec.get("radius_m", 0.04))
        d2 = float(np.sum((pos - target) ** 2))
        L = float(spec["ratio"]) * e_ref * d2 / (math.pi * r * r)
        stage = self._stage()
        if not stage.GetPrimAtPath("/World/ChaosSensing").IsValid():
            UsdGeom.Xform.Define(stage, "/World/ChaosSensing")
        path = f"/World/ChaosSensing/{spec['name']}"
        kind = spec.get("type", "sphere")
        if kind == "disk":
            lt = UsdLux.DiskLight.Define(stage, path)
            lt.CreateRadiusAttr(r)
        elif kind == "rect":  # a panel of the same area as the disk of radius r
            lt = UsdLux.RectLight.Define(stage, path)
            lt.CreateWidthAttr(r * math.sqrt(math.pi))
            lt.CreateHeightAttr(r * math.sqrt(math.pi))
        else:
            lt = UsdLux.SphereLight.Define(stage, path)
            lt.CreateRadiusAttr(r)
        lt.CreateIntensityAttr(L)
        lt.CreateNormalizeAttr(False)
        lt.CreateEnableColorTemperatureAttr(True)
        lt.CreateColorTemperatureAttr(float(spec.get("cct_k", 4000.0)))
        if spec.get("cone_deg"):
            sh = UsdLux.ShapingAPI.Apply(lt.GetPrim())
            sh.CreateShapingConeAngleAttr(float(spec["cone_deg"]))
            sh.CreateShapingConeSoftnessAttr(float(spec.get("softness", 0.2)))
        self._xform_set(path, aim_matrix(pos, target))
        self._made.append(path)
        del Gf
        Wl = self.server.backend._world_matrix(path)
        aim = -Wl[:3, 2] / np.linalg.norm(Wl[:3, 2])
        want = (target - pos) / np.linalg.norm(target - pos)
        return {"type": kind, "chosen_az_el_dist": chosen, "n_tries": len(tries), "tries": tries[:12], "aim_err_deg": round(math.degrees(math.acos(float(np.clip(aim @ want, -1, 1)))), 3),"path": path, "target_stage": np.round(target, 4).tolist(), "pos_stage": np.round(pos, 4).tolist(),
                "depth_m": round(tg["depth_m"], 4), "pixel": tg["pixel"], "intensity": round(L, 1), "radius_m": r,
                "ref_illuminance": round(e_ref, 3), "ratio": spec["ratio"], "dist_m": round(math.sqrt(d2), 4),
                "temp_sensor": not tg["had_sensor"]}

    def _make_occluder(self, spec: dict) -> dict:
        """The same object (kind, side, cover, distance, tilt) hanging in front of each top view that exists: the cell's
        ``top`` (scripted perception, vla protocol) and Praxis's ``praxis_top`` (a different camera pose in the rig), so
        every policy's top view loses the same share. Coverage per camera: own object and all objects (ray-cast)."""
        from pxr import Gf, UsdGeom

        be = self.server.backend
        stage = self._stage()
        if not stage.GetPrimAtPath("/World/ChaosSensing").IsValid():
            UsdGeom.Xform.Define(stage, "/World/ChaosSensing")
        boxes, out = {}, {"objects": {}, "side": spec["side"], "kind": spec.get("kind")}
        for cam in [c for c in spec.get("cams", [spec.get("cam", "top")]) if c in be._cams]:
            K, w, h = self._K(cam)
            camprim = UsdGeom.Camera(stage.GetPrimAtPath(be._cams[cam].path))
            near = float((camprim.GetClippingRangeAttr().Get() or (0.01, 1000.0))[0])
            d = max(float(spec["depth_m"]), near + 0.03)
            Tb = occluder_box(K, w, h, spec["side"], float(spec["cover"]), d, float(spec.get("tilt_deg", 0.0)), float(spec.get("thickness", 0.012)))
            T_stage = self._optical(cam) @ Tb
            path = f"/World/ChaosSensing/{spec.get('name', 'occluder')}_{cam}"
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in spec.get("color", (0.8, 0.8, 0.8))])])
            self._xform_set(path, T_stage)
            self._made.append(path)
            boxes[cam] = T_stage
            out["objects"][cam] = {"path": path, "depth_m": round(d, 4), "near_clip": round(near, 4),
                                   "size_m": np.round(np.linalg.norm(T_stage[:3, :3], axis=0), 4).tolist()}
        cover = {}
        for c in spec.get("report_cams", list(boxes)):
            if c in be._cams:
                Kc, wc, hc = self._K(c)
                Ti = np.linalg.inv(self._optical(c))
                cover[c] = {o: round(box_coverage(Ti @ T, Kc, wc, hc), 3) for o, T in boxes.items()}
        out["coverage"] = cover
        return out

    def _bump(self, cam: str, dpos, drot_deg) -> dict:
        """Move a camera prim in its mount by D (its own optical frame): W_new = W @ D (scale kept)."""
        be = self.server.backend
        path = be._cams[cam].path
        W0 = be._world_matrix(path)
        sc = np.linalg.norm(W0[:3, :3], axis=0)
        Wn = W0.copy()
        Wn[:3, :3] = W0[:3, :3] / sc
        D = delta_T(dpos, drot_deg)
        Wn_new = Wn @ FLIP @ D @ FLIP  # USD camera frame: optical = usd @ FLIP
        W_new = Wn_new.copy()
        W_new[:3, :3] = Wn_new[:3, :3] * sc
        L_new = np.linalg.inv(self._parent_world(path)) @ W_new
        before = self._optical(cam)
        self._xform_set(path, L_new, suffix="chaos_bump")
        after = self._optical(cam)
        self._pose_fix[cam] = np.linalg.inv(D)
        dR = before[:3, :3].T @ after[:3, :3]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
        return {"path": path, "dpos_m": list(map(float, dpos)), "drot_deg": list(map(float, drot_deg)),
                "moved_mm": round(1e3 * float(np.linalg.norm(after[:3, 3] - before[:3, 3])), 2), "rotated_deg": round(ang, 3)}

    # ------------------------------------------------------------------ ops
    async def _op_set(self, net, conn, **cfg):
        def go():
            self.cfg = None
            self.t0, self._ev_i = None, 0
            self._frozen, self._win_seen, self._masks, self._pose_fix = {}, set(), {}, {}
            self.log = []
            out = {"lights_set": [], "lamps": [], "bumps": {}, "occluder": None}
            be = self.server.backend
            ref_light = cfg.get("ref_light", "/World/Lab/Lights/highbay_1/emitter")
            for spec in cfg.get("lamps") or []:  # place lamps first: their intensity is relative to the main light as authored
                out["lamps"].append(self._make_lamp(spec, ref_light))
            for ev in cfg.get("light_set") or []:  # at setup (e.g. the main light switched off)
                self._set_light(ev)
                out["lights_set"].append({**ev, "base": self._light_base.get((ev["path"], ev["attr"]))})
            for ev in cfg.get("light_events") or []:  # remember every base value now (before anything changes)
                prim = self._stage().GetPrimAtPath(ev["path"])
                if not prim.IsValid() or not prim.GetAttribute(ev["attr"]):
                    raise KeyError(f"{ev['path']}.{ev['attr']}")
                self._light_base.setdefault((ev["path"], ev["attr"]), float(prim.GetAttribute(ev["attr"]).Get()))
            if cfg.get("occluder"):
                out["occluder"] = self._make_occluder(cfg["occluder"])
            for cam, b in (cfg.get("bump") or {}).items():
                if cam in getattr(be, "_cams", {}):
                    out["bumps"][cam] = self._bump(cam, b["dpos"], b["drot_deg"])
            self.cfg = dict(cfg)
            self.cfg["cams"] = list(cfg.get("cams") or [])
            out["light_base"] = {f"{k[0]}.{k[1]}": v for k, v in self._light_base.items()}
            out["lights"] = self._lights()
            out["cams_present"] = sorted(c for c in self.cfg["cams"] if c in getattr(be, "_cams", {}))
            out["n_windows"] = len(cfg.get("windows") or [])
            out["n_light_events"] = len(cfg.get("light_events") or [])
            out["t_sim"] = self._now()
            self.log.append({"t_sim": round(self._now(), 4), "event": "set", "summary": {k: v for k, v in out.items() if k != "light_base"}})
            return out

        return await net._call(go)

    async def _op_arm(self, net, conn, t0: float | None = None, **_):
        def go():
            now = self._now()
            self.t0 = float(t0) if t0 is not None else now
            self.log.append({"t_sim": round(now, 4), "event": "arm", "t0": self.t0})
            return {"t0": self.t0, "server_now": now}

        return await net._call(go)

    async def _op_status(self, net, conn, **_):
        def go():
            return {"t0": self.t0, "t_rel": self._t_rel(), "stats": dict(self.stats), "log": list(self.log)[-400:],
                    "light_events_applied": self._ev_i, "frozen_captures": len(self._frozen)}

        return await net._call(go)

    async def _op_clear(self, net, conn, **_):
        def go():
            self.cfg, self.t0 = None, None
            for path in self._made:
                try:
                    self._stage().RemovePrim(path)
                except Exception:  # noqa: BLE001
                    pass
            self._made = []
            return {"cleared": True}

        return await net._call(go)


PLUGINS = [SensingFx]
