"""PraxisRecorder: server-side episode recorder for the Praxis-1 post-training datasets (praxis-data thread).

Installed into the lab's openyam_bench Isaac server by ``learning/data/serve_rec.py`` (an additive wrapper around
``robots/tools/serve_lab.py``; nothing in robots/ changes). It records ONE episode into ONE directory, in the
row layout praxis-train agreed (LeRobot v2.1 rows, 15 Hz, see learning/data/README.md); ``aggregate.py`` later
numbers the episodes and writes the dataset ``meta/``.

Timing is exact and cannot change the physics: the twin runs PAUSED (the client's Executor steps it 8 ticks per
1/30 s frame), every PhysX tick is 1/240 s, and a row is captured on the control thread at the tick where
``(ticks since begin) % 16 == 0``, i.e. at sim time ``t0 + i/15`` exactly. Rendering (``app.update`` with
``/app/player/playSimulations`` false) never steps physics; encoding runs on a writer thread and only ever makes the
paused control loop wait (wall time), never the simulation.

Per row: ``observation.state`` = measured positions, ``action`` = the position targets the controller sent to
PhysX on that tick (``ArmCommand.q`` + ``gripper_q``: the trajectory setpoint, what the real robot receives on
``/follower_x_forward_position_controller/commands``), both in ``BenchDescription.state_names()`` order
(per arm: finger_joint1 FIRST, then joint1..joint6; left then right); ``action.gripper_torque`` [2] (the commanded
gripper torque, N m, left/right); ``observation.link6.{left,right}`` = the link6 (J6 flange) pose read from the
PhysX articulation tensor view (live on GPU; USD/Fabric not involved), as ``[x y z qw qx qy qz]`` in the bench
``world`` frame; one image per camera, centre-cropped to 16:10 and resized to 416x260.

Camera frames show the row's own state (``capture="deferred"``, the default). An RTX camera's annotators get the frame
rendered by an ``app.update`` no earlier than the NEXT update whose Fabric (= PhysX step) time differs. Renders at an
unchanged sim time only hand the frame over 3-5 renders later. So ``render(); read_camera()`` at row i returned the
frame of row i-1: a constant 1-row lag on every view. Extra renders at the same tick did not help: they all have time
t_i. The recorder therefore renders each row ONCE, as before (same render cadence, so the same look and cost). It
attaches an ``rpFabricTime`` annotator to every recorded camera's render product, and after every render on the
server (its own, the client's camera reads, camera streams) it takes each camera's image whose frame time equals a
pending row's sim time. Rows go to the encoder in order once all their cameras are in. ``praxrec.end`` flushes the
last row with a few renders (never physics). ``capture="sync"`` renders at the row tick until the frame arrives (4-5
renders; more temporal samples per state). ``capture="legacy"`` is the old 1-row-late path, for A/B.
``rec.json`` reports the measured lag per camera (``frame_lag_ticks``: sim time of the row minus frame time, in
ticks).

Protocol ops (client: ``bench._l.run(bench.aio._t.request(op, **args))``):

    praxrec.begin(out, cams={feature: camera_name}, fps=15, size=[416, 260], crf=18)  -> {t0, tick_hz, ...}
    praxrec.end(save=True)                                                             -> {frames, t0, t_end, ...}
    praxrec.status()
    praxrec.camera_fx(cams=[...] | None, noise_std=0.0, dropout_p=0.0, seed=0, blackout=False)   (chaos suite)
    praxrec.prop_velocity(prop, linear=[vx,vy,vz], angular=[...])                                (chaos suite)
    praxrec.usd_set(path, attr, value)                                                           (chaos suite: lights)

The chaos ops act on the SOURCE (the server), so a perturbation hits the scripted robot's perception, Praxis's
observations and the recording identically.
"""
from __future__ import annotations

import json
import logging
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("praxis_data.rec")

TICK_HZ = 240
VIEW_W, VIEW_H = 416, 260
RENDERS_PER_ROW = 1  # legacy capture only: renders before each row's camera reads (3 did NOT make frames fresher)
CAPTURE = "deferred"  # deferred | sync | legacy (see the module docstring)
_T_TOL = 1e-6  # s: frame times and row times are both PhysX step times (ticks are 1/240 s apart)
_FLUSH_RENDERS = 16  # praxrec.end: renders allowed to deliver the last row's frames
_SYNC_MAX_RENDERS = 12  # capture="sync": renders per row before falling back to deferred delivery
_FT_WARMUP_RENDERS = 30  # praxrec.begin: renders allowed for new frame-time annotators to get their first frame


def to_view(img: np.ndarray, size=(VIEW_W, VIEW_H)) -> np.ndarray:
    """Centre-crop to the target aspect (16:10) and resize (PIL LANCZOS); same geometry as
    openyam_bench.policies.praxis.rig.to_view (the Praxis client)."""
    from PIL import Image

    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    h, w = img.shape[:2]
    target = size[0] / size[1]
    if abs(w / h - target) > 1e-3:
        if w / h > target:
            nw = int(round(h * target))
            x0 = (w - nw) // 2
            img = img[:, x0:x0 + nw]
        else:
            nh = int(round(w / target))
            y0 = (h - nh) // 2
            img = img[y0:y0 + nh]
    if img.shape[1] != size[0] or img.shape[0] != size[1]:
        img = np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize(size, Image.Resampling.LANCZOS))
    return np.ascontiguousarray(img, dtype=np.uint8)


def _quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_to_quat_wxyz(R: np.ndarray) -> list[float]:
    import math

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
    q = np.asarray(q, float)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q.tolist()


class _Enc:
    """One H.264 yuv420p mp4 per camera (ffmpeg on stdin, rgb24 raw frames)."""

    def __init__(self, path: Path, w: int, h: int, fps: int, crf: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.n = path, 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-g", str(fps), "-bf", "0",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(rgb, np.uint8).tobytes())
        self.n += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=600)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}: {self.proc.stderr.read().decode()[-500:]}")

    def abort(self) -> None:
        try:
            self.proc.kill()
        except Exception:  # noqa: BLE001
            pass


class PraxisRecorder:
    """openyam_bench server Plugin (duck-typed: start / on_tick / close)."""

    def __init__(self, max_backlog: int = 48):
        self.server: Any = None
        self.max_backlog = max_backlog
        self._ep: dict | None = None
        self._q: "queue.SimpleQueue" = queue.SimpleQueue()
        self._cv = threading.Condition()
        self._backlog = 0
        self._thread: threading.Thread | None = None
        self._link6: dict = {}
        self._views: dict = {}
        # chaos: camera effects at the source (applied to every read_camera of the named cameras)
        self._fx: dict | None = None
        self._fx_rng = np.random.default_rng(0)
        self._orig_read_camera = None
        self._orig_render = None
        self._ft: dict = {}  # camera name -> (render product path, rpFabricTime annotator)
        self._ft_warmup = 0  # renders the frame-time annotators needed before their first frame (QA, rec.json)

    # ------------------------------------------------------------------ plugin hooks
    def start(self, server) -> None:
        self.server = server
        server.extra_ops["praxrec.begin"] = self._op_begin
        server.extra_ops["praxrec.end"] = self._op_end
        server.extra_ops["praxrec.status"] = self._op_status
        server.extra_ops["praxrec.camera_fx"] = self._op_camera_fx
        server.extra_ops["praxrec.prop_velocity"] = self._op_prop_velocity
        server.extra_ops["praxrec.usd_set"] = self._op_usd_set
        be = server.backend
        if hasattr(be, "read_camera") and self._orig_read_camera is None:
            self._orig_read_camera = be.read_camera

            def read_camera(name, depth=False, _orig=self._orig_read_camera):
                fr = _orig(name, depth=depth)
                return self._apply_fx(name, fr)

            be.read_camera = read_camera
        if hasattr(be, "render") and self._orig_render is None:
            # every render on this server (the row's, the client's camera reads, camera streams) may hand over a pending
            # row's frame: collect it right after the update that delivered it (frame time == the row's sim time)
            self._orig_render = be.render

            def render(_orig=self._orig_render):
                _orig()
                ep = self._ep
                if ep is not None and ep.get("pending"):
                    self._harvest(ep)

            be.render = render
        self._thread = threading.Thread(target=self._writer, daemon=True, name="praxrec-writer")
        self._thread.start()
        log.info("PraxisRecorder installed (ops praxrec.*)")

    def close(self) -> None:
        if self._ep is not None:
            try:
                self._end(save=False)
            except Exception:  # noqa: BLE001
                pass
        self._q.put(None)

    # ------------------------------------------------------------------ chaos: camera effects at the source
    def _apply_fx(self, name: str, fr):
        fx = self._fx
        if not fx or (fx.get("cams") and name not in fx["cams"]):
            return fr
        rgb = np.asarray(fr.rgb)
        if fx.get("blackout") or (fx.get("dropout_p", 0.0) > 0 and self._fx_rng.random() < fx["dropout_p"]):
            rgb = np.zeros_like(rgb)
        elif fx.get("noise_std", 0.0) > 0:
            n = self._fx_rng.normal(0.0, float(fx["noise_std"]), rgb.shape)
            rgb = np.clip(rgb.astype(np.float32) + n, 0, 255).astype(np.uint8)
        try:
            fr.rgb = rgb
            return fr
        except Exception:  # noqa: BLE001  (frozen dataclass)
            import dataclasses

            return dataclasses.replace(fr, rgb=rgb)

    async def _op_camera_fx(self, net, conn, cams=None, noise_std: float = 0.0, dropout_p: float = 0.0, seed: int = 0,
                            blackout: bool = False, **_):
        def go():
            self._fx = None if (not noise_std and not dropout_p and not blackout) else {
                "cams": list(cams) if cams else None, "noise_std": float(noise_std), "dropout_p": float(dropout_p), "blackout": bool(blackout)}
            self._fx_rng = np.random.default_rng(int(seed))
            return {"fx": self._fx}

        return await net._call(go)

    async def _op_prop_velocity(self, net, conn, prop: str = "", path: str = "", linear=None, angular=None, **_):
        """Chaos: an external nudge = set a free body's velocity (bench world frame, m/s, rad/s) once, like a bump from
        a hand. ``prop`` = a world prop name (e.g. densetone), or ``path`` = a rigid-body prim (e.g. the boat's
        /World/Props/alumina_boat_crucible/body). Live PhysX rigid-body view (works on GPU)."""
        be = self.server.backend

        def go():
            if path:
                if path not in self._views:
                    from isaacsim.core.experimental.prims import RigidPrim

                    self._views[path] = RigidPrim(path)
                view = self._views[path]
            else:
                view = be._prop_view(be._props[prop])
            Rw = be._stage_T_world[:3, :3]  # world -> stage rotation
            lv = Rw @ np.asarray(linear if linear is not None else [0, 0, 0], float)
            av = Rw @ np.asarray(angular if angular is not None else [0, 0, 0], float)
            view.set_velocities(linear_velocities=[lv.tolist()], angular_velocities=[av.tolist()])
            return {"prop": prop or path, "linear_stage": lv.tolist(), "angular_stage": av.tolist()}

        return await net._call(go)

    async def _op_usd_set(self, net, conn, path: str, attr: str, value=None, **_):
        """Chaos: set a USD attribute at runtime (lights / looks only: rendering, never physics)."""
        be = self.server.backend

        def go():
            prim = be.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise KeyError(path)
            a = prim.GetAttribute(attr)
            if not a:
                raise KeyError(f"{path}.{attr}")
            old = a.Get()
            v = value
            if isinstance(value, list):
                from pxr import Gf

                v = Gf.Vec3f(*value) if len(value) == 3 else value
            a.Set(v)
            return {"path": path, "attr": attr, "old": None if old is None else str(old), "new": str(a.Get())}

        return await net._call(go)

    # ------------------------------------------------------------------ recording ops
    async def _op_begin(self, net, conn, out: str, cams: dict, fps: int = 15, size=(VIEW_W, VIEW_H), crf: int = 18,
                        renders_per_row: int = RENDERS_PER_ROW, capture: str = CAPTURE, track: dict | None = None, **_):
        return await net._call(lambda: self._begin(out, cams, int(fps), tuple(size), int(crf), int(renders_per_row), str(capture),
                                                   dict(track or {})), timeout=120)

    async def _op_end(self, net, conn, save: bool = True, timeout: float = 900.0, **_):
        import asyncio

        fut = await net._call(lambda: self._end(save))
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout)

    async def _op_status(self, net, conn, **_):
        ep = self._ep
        return {"recording": ep is not None, "frames": 0 if ep is None else ep["n"], "backlog": self._backlog}

    def _link6_setup(self) -> dict:
        """Per arm: (articulation tensor view, link6 index). The tensor view reads PhysX directly (GPU: live)."""
        be = self.server.backend
        out = {}
        for side, a in getattr(be, "_arms", {}).items():
            try:
                names = list(a.view.link_names)
                idx = next(i for i, n in enumerate(names) if n == "link6" or n.endswith("_link6"))
                out[side] = (a.view, idx)
            except Exception as e:  # noqa: BLE001
                log.warning("link6 view for %s unavailable: %r", side, e)
        return out

    def _link6_read(self) -> dict:
        be = self.server.backend
        res = {}
        for side, (view, idx) in self._link6.items():
            try:
                tr = view._physics_articulation_view.get_link_transforms()  # (N, max_links, 7) xyzw, stage frame
                tr = tr.numpy() if hasattr(tr, "numpy") else np.asarray(tr)
                tr = np.asarray(tr).reshape(-1, tr.shape[-2] if tr.ndim == 3 else 1, 7)[0, idx]
                T = np.eye(4)
                T[:3, :3] = _quat_xyzw_to_R(tr[3:7])
                T[:3, 3] = tr[:3]
                Tw = be._to_world(T).matrix if hasattr(be, "_to_world") else T
                res[side] = np.array([*Tw[:3, 3].tolist(), *_R_to_quat_wxyz(Tw[:3, :3])], np.float32)
            except Exception as e:  # noqa: BLE001
                if not getattr(self, "_l6warn", False):
                    log.warning("link6 read failed: %r", e)
                    self._l6warn = True
        return res

    # ------------------------------------------------------------------ frame timing (see the module docstring)
    def _sim_time(self) -> float | None:
        """PhysX simulation time of the current state: the Fabric time a render of this state is stamped with."""
        sm = getattr(self.server.backend, "_sm", None)
        try:
            return float(sm.get_simulation_time()) if sm is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _ft_setup(self, cams) -> bool:
        """An ``rpFabricTime`` annotator on each recorded camera's render product: the Fabric time of the frame the
        camera's annotators hold. Read-only (it renders nothing, changes no render setting)."""
        be = self.server.backend
        try:
            import omni.replicator.core as rep

            for cam in cams:
                path = be._cams[cam].sensor.render_product.GetPath().pathString
                if cam in self._ft and self._ft[cam][0] == path:
                    continue
                ann = rep.AnnotatorRegistry.get_annotator("rpFabricTime")
                ann.attach(path)
                self._ft[cam] = (path, ann)
            # a new annotator gets its first frame some renders later (at an unchanged sim time 3-5 or more); warm-up
            # renders never step physics
            for k in range(_FT_WARMUP_RENDERS + 1):
                if all(self._frame_time(c) is not None for c in cams):
                    self._ft_warmup = k
                    return True
                if k < _FT_WARMUP_RENDERS:
                    self._orig_render()
            log.warning("frame-time annotators gave no data after %d renders: legacy capture", _FT_WARMUP_RENDERS)
            return False
        except Exception as e:  # noqa: BLE001
            log.warning("frame-time annotators unavailable (%r): legacy capture", e)
            return False

    def _frame_time(self, cam: str) -> float | None:
        try:
            d = self._ft[cam][1].get_data()
            if isinstance(d, dict) and "fabricFrameTimeNumerator" not in d and isinstance(d.get("data"), dict):
                d = d["data"]
            return float(d["fabricFrameTimeNumerator"]) / float(d["fabricFrameTimeDenominator"])
        except Exception:  # noqa: BLE001
            return None

    def _note_lag(self, ep: dict, feat: str, t_row: float, t_frame: float | None) -> None:
        lag = "none" if t_frame is None else str(int(round((t_row - t_frame) * TICK_HZ)))
        h = ep["lag"].setdefault(feat, {})
        h[lag] = h.get(lag, 0) + 1

    def _harvest(self, ep: dict) -> None:
        """After a render: take every camera image whose frame time is a pending row's sim time; hand complete rows to
        the encoder in row order. A frame newer than a pending row means that row's frame was never handed over
        (not seen in tests): the newer frame is used and counted in ``late_frames``."""
        try:
            be = self.server.backend
            cams = ep["cams"]
            ft = {feat: self._frame_time(cam) for feat, cam in cams.items()}
            pend = ep["pending"]
            for p in pend:
                for feat, cam in cams.items():
                    if feat in p["imgs"] or ft[feat] is None:
                        continue
                    d = ft[feat] - p["t"]
                    if abs(d) <= _T_TOL or (d > _T_TOL and p is not pend[-1]):
                        p["imgs"][feat] = np.array(be.read_camera(cam).rgb, dtype=np.uint8, copy=True)
                        self._note_lag(ep, feat, p["t"], ft[feat])
                        if abs(d) > _T_TOL:
                            ep["late"].append([p["i"], feat, round(d * TICK_HZ, 3)])
            while pend and len(pend[0]["imgs"]) == len(cams):
                self._enqueue(ep, pend.pop(0)["imgs"])
        except Exception as e:  # noqa: BLE001
            log.exception("praxrec frame harvest failed")
            ep.setdefault("error", repr(e))

    def _enqueue(self, ep: dict, imgs: dict) -> None:
        with self._cv:
            self._backlog += 1
            if self.server.clock.mode != "realtime":
                self._cv.wait_for(lambda: self._backlog <= self.max_backlog, timeout=120)
        self._q.put(("frame", ep, imgs))

    def _track_setup(self, track: dict) -> dict | None:
        """Station-drift tracking: {key: body name} -> a live physics view (GPU-safe) over the rigid bodies found for
        those names (the body itself or its ``body`` child, under /World/Props or /World/Lab/Equipment); names with no
        rigid body in this stage are kept as None. Positions are read once per recorded row (_track_row)."""
        if not track:
            return None
        from pxr import UsdPhysics

        stage = self.server.backend.stage
        paths = {}
        for key, name in track.items():
            paths[key] = None
            for root in ("/World/Props", "/World/Lab/Equipment"):
                for pth in (f"{root}/{name}/body", f"{root}/{name}"):
                    prim = stage.GetPrimAtPath(pth)
                    if prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        paths[key] = pth
                        break
                if paths[key]:
                    break
        keys = [k for k, v in paths.items() if v]
        tr = {"paths": paths, "keys": keys, "view": None, "p0": None, "max": np.zeros(len(keys)), "error": None}
        if keys:
            try:
                from isaacsim.core.experimental.prims import RigidPrim

                tr["view"] = RigidPrim([paths[k] for k in keys])
            except Exception as e:  # noqa: BLE001
                tr["error"] = repr(e)
        return tr

    @staticmethod
    def _track_row(tr: dict) -> None:
        if tr is None or tr["view"] is None or tr["error"]:
            return
        try:
            pos, _q = tr["view"].get_world_poses()
            p = np.asarray(pos.numpy() if hasattr(pos, "numpy") else pos, float).reshape(-1, 3)
            if tr["p0"] is None:
                tr["p0"] = p.copy()
            tr["max"] = np.maximum(tr["max"], np.linalg.norm(p - tr["p0"], axis=1))
        except Exception as e:  # noqa: BLE001
            tr["error"] = repr(e)

    @staticmethod
    def _track_meta(tr: dict | None) -> dict:
        if tr is None:
            return {}
        out = {k: None for k in tr["paths"]}
        if tr["p0"] is not None and not tr["error"]:
            out.update({k: round(1e3 * float(m), 2) for k, m in zip(tr["keys"], tr["max"])})
        return {"station_drift_mm": out, "station_paths": tr["paths"], "station_track_error": tr["error"]}

    def _begin(self, out: str, cams: dict, fps: int, size: tuple, crf: int, renders: int = RENDERS_PER_ROW,
               capture: str = CAPTURE, track: dict | None = None) -> dict:
        srv = self.server
        if self._ep is not None:
            raise RuntimeError("already recording")
        if TICK_HZ % fps:
            raise ValueError(f"fps must divide {TICK_HZ}")
        if capture not in ("deferred", "sync", "legacy"):
            raise ValueError("capture must be deferred | sync | legacy")
        desc = srv.desc
        unknown = [c for c in cams.values() if c not in desc.cameras]
        if unknown:
            raise KeyError(f"unknown cameras {unknown}; have {list(desc.cameras)}")
        be = srv.backend
        be.render()
        for c in cams.values():
            be.read_camera(c)  # create the sensors now (warm-up renders do not step physics), fail early
        timed = self._ft_setup(list(cams.values())) and self._sim_time() is not None
        if not timed and capture != "legacy":
            log.warning("no frame times on this backend: capture %s -> legacy (frames 1 row late)", capture)
            capture = "legacy"
        self._link6 = self._link6_setup()
        names = desc.state_names()
        from openyam_bench.description import ARM_SIDES

        def idx7(arm, j):
            return len(arm.joint_names) if j == arm.gripper.joint else arm.joint_names.index(j)

        layout = [(s, idx7(desc.arms[s], j)) for s, j in (n.split("_", 1) for n in names)]
        outp = Path(out)
        (outp / "videos").mkdir(parents=True, exist_ok=True)
        encs = {feat: _Enc(outp / "videos" / f"{feat}.mp4", size[0], size[1], fps, crf) for feat in cams}
        self._ep = {"out": outp, "cams": dict(cams), "fps": fps, "size": size, "every": TICK_HZ // fps, "ticks": 0, "n": 0,
                    "t0": None, "layout": layout, "names": names, "sides": list(ARM_SIDES), "rows": [], "encs": encs,
                    "wall0": time.time(), "renders": max(1, renders), "capture": capture, "timed": timed, "pending": [], "lag": {},
                    "late": [], "row_renders": 0, "flush_renders": 0, "ft_warmup": self._ft_warmup,
                    "track": self._track_setup(track or {})}
        return {"out": str(outp), "fps": fps, "renders_per_row": max(1, renders), "capture": capture, "tick_hz": TICK_HZ,
                "every_ticks": TICK_HZ // fps, "state_names": names, "link6": sorted(self._link6), "cams": cams}

    def on_tick(self, server, state, commands) -> None:
        ep = self._ep
        if ep is None:
            return
        k = ep["ticks"]
        ep["ticks"] += 1
        if k % ep["every"]:
            return
        if ep["t0"] is None:
            ep["t0"] = float(state.t)
        i = ep["n"]
        arms = {s: state.arm(s) for s in ep["sides"]}
        pos = {s: arms[s].positions7 for s in ep["sides"]}
        cmd = {s: np.append(commands[s].q, commands[s].gripper_q) for s in ep["sides"]}
        lay = ep["layout"]
        row = {"timestamp": np.float32(i / ep["fps"]), "frame_index": i, "t_sim": float(state.t),
               "observation.state": np.array([pos[s][j] for s, j in lay], np.float32),
               "action": np.array([cmd[s][j] for s, j in lay], np.float32),
               "action.gripper_torque": np.array([float(commands[s].gripper_torque) for s in ep["sides"]], np.float32)}
        l6 = self._link6_read()
        for s in ep["sides"]:
            row[f"observation.link6.{s}"] = l6.get(s, np.full(7, np.nan, np.float32))
        ep["rows"].append(row)
        self._track_row(ep["track"])  # station drift: body positions at this row (physics only, before any render)
        be = server.backend
        # Rendering never steps physics (/app/player/playSimulations false; checked: dt 0, dq 0 over 5 renders).
        if ep["capture"] == "legacy":  # the frame the annotators hold after this render is the PREVIOUS row's
            t_row = self._sim_time()
            for _ in range(ep["renders"]):
                be.render()
            ep["row_renders"] += ep["renders"]
            imgs = {}
            for feat, cam in ep["cams"].items():
                imgs[feat] = np.array(be.read_camera(cam).rgb, dtype=np.uint8, copy=True)
                if ep["timed"]:
                    self._note_lag(ep, feat, t_row, self._frame_time(cam))
            ep["n"] += 1
            self._enqueue(ep, imgs)
            return
        # deferred / sync: render this row's state once; its frame is collected by the render wrapper (_harvest) at the
        # first later render that hands it over (normally the next row's or the client's next camera read)
        ep["pending"].append({"i": i, "t": self._sim_time(), "imgs": {}})
        ep["n"] += 1
        be.render()
        ep["row_renders"] += 1
        if ep["capture"] == "sync":
            k = 1
            while ep["pending"] and k < _SYNC_MAX_RENDERS:
                be.render()
                k += 1
            ep["row_renders"] += k - 1

    def _end(self, save: bool):
        from concurrent.futures import Future

        ep, self._ep = self._ep, None
        if ep is None:
            raise RuntimeError("not recording")
        if ep["pending"] and save and "error" not in ep:  # the last row's frames: hand them over with renders (never physics)
            k = 0
            while ep["pending"] and k < _FLUSH_RENDERS:
                self._orig_render()
                self._harvest(ep)
                k += 1
            ep["flush_renders"] = k
            for p in ep["pending"]:  # not handed over (not seen in tests): the newest frame, counted in late_frames
                for feat, cam in ep["cams"].items():
                    if feat not in p["imgs"]:
                        t_f = self._frame_time(cam)
                        p["imgs"][feat] = np.array(self.server.backend.read_camera(cam).rgb, dtype=np.uint8, copy=True)
                        self._note_lag(ep, feat, p["t"], t_f)
                        ep["late"].append([p["i"], feat, None if t_f is None else round((t_f - p["t"]) * TICK_HZ, 3)])
                self._enqueue(ep, p["imgs"])
            ep["pending"] = []
        fut: Future = Future()
        self._q.put(("end", ep, save, fut))
        return fut

    # ------------------------------------------------------------------ writer thread
    def _writer(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, ep = item[0], item[1]
            try:
                if kind == "frame":
                    if "error" not in ep:
                        for feat, img in item[2].items():
                            ep["encs"][feat].write(to_view(img, ep["size"]))
                elif kind == "end":
                    self._finish(ep, item[2], item[3])
            except Exception as e:  # noqa: BLE001
                log.exception("praxrec writer %s failed", kind)
                ep.setdefault("error", repr(e))
                if kind == "end" and not item[3].done():
                    item[3].set_exception(e)
            finally:
                if kind == "frame":
                    with self._cv:
                        self._backlog -= 1
                        self._cv.notify_all()

    def _finish(self, ep: dict, save: bool, fut) -> None:
        if not save or "error" in ep:
            for e in ep["encs"].values():
                e.abort()
            if "error" in ep:
                raise RuntimeError(f"recording failed: {ep['error']}")
            fut.set_result({"saved": False, "frames": ep["n"]})
            return
        for e in ep["encs"].values():
            e.close()
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = ep["rows"]
        n = len(rows)
        cols = {}
        for key in ("timestamp", "frame_index", "t_sim"):
            cols[key] = [r[key] for r in rows]
        vec_keys = [k for k in rows[0] if isinstance(rows[0][k], np.ndarray)]
        table = {"timestamp": pa.array(np.array(cols["timestamp"], np.float32)),
                 "frame_index": pa.array(np.array(cols["frame_index"], np.int64)),
                 "t_sim": pa.array(np.array(cols["t_sim"], np.float64))}
        for k in vec_keys:
            arr = np.stack([r[k] for r in rows]).astype(np.float32)
            table[k] = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), arr.shape[1])
        pq.write_table(pa.table(table), ep["out"] / "rows.parquet")
        frames = {feat: e.n for feat, e in ep["encs"].items()}
        meta = {"frames": n, "video_frames": frames, "fps": ep["fps"], "t0": ep["t0"], "t_end": rows[-1]["t_sim"] if rows else None,
                "state_names": ep["names"], "cams": ep["cams"], "size": list(ep["size"]), "link6_measured": sorted(self._link6),
                "renders_per_row": ep["renders"] if ep["capture"] == "legacy" else 1, "wall_s": round(time.time() - ep["wall0"], 1),
                "capture": ep["capture"], "frame_lag_ticks": ep["lag"], "late_frames": len(ep["late"]), "late_examples": ep["late"][:20],
                "row_renders": ep["row_renders"], "flush_renders": ep["flush_renders"], "ft_warmup_renders": ep["ft_warmup"],
                **self._track_meta(ep.get("track"))}
        (ep["out"] / "rec.json").write_text(json.dumps(meta, indent=1))
        fut.set_result({"saved": True, **meta})
