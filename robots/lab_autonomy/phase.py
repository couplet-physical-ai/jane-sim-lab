"""Phase runner for the materials-testing loop (robots/LOOP_BRIEF.md): one station phase = one real autonomous run.

A station module provides a task class (subclass of transfer.Transfer, or of a station class built on it) with

    run(self, ex) -> dict        # {"success": bool, "steps": {...}, ...}: the robot's own verdict
    score(self) -> dict          # optional: ground truth (simulator only), {"success": bool, ...}

and calls ``run_phase``::

    def main(argv=None):
        ap = phase.parser("P2 weigh: ...", config="robots/config/lab_balance.yaml", phase="P2_weigh", station="balance")
        a = ap.parse_args(argv)
        return phase.run_phase(lambda bench, cfg: Weigh(bench, cfg, stage_path=phase.REPO / cfg["stage"]), a,
                               setup=my_setup)  # setup(bench, task, rng, args): scenario setup before the run

``--video`` records, on the same timeline (1920x1080, 30 fps, H.264 yuv420p, +faststart):
    demo/videos/loop/<phase>.mp4               PiP composite: hero + robot-cam inset + captions (fallback cut)
    demo/videos/loop/<phase>_hero.mp4          the station's hero cam (tools/showcase/robot_cams.json), no overlay
    demo/videos/loop/<phase>_robot.mp4         the active robot camera (pole/wrist, whichever the task shows), no overlay
    demo/videos/loop/<phase>_establishing.mp4  the first --establishing-s seconds from the establishing cam
and writes demo/results/loop/<phase>/run.json (verdict, ground truth, timings, motor peaks) and events.json:
every note()/caption()/robot-camera switch with its sim time and video frame index, plus `reading` events
(name, value, unit) for numbers shown on screen.
"""
from __future__ import annotations

import argparse
import json
import os
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from openyam_bench.geometry import Pose

from .executor import Capture, Executor

log = logging.getLogger("lab_autonomy.phase")
REPO = Path(__file__).resolve().parents[2]
CAMS_JSON = REPO / "tools/showcase/robot_cams.json"
SIZE, FPS = (1920, 1080), 30
CAM_LABEL = {"top": "robot view: pole camera", "wrist_l": "robot view: left wrist camera", "wrist_r": "robot view: right wrist camera"}


def parser(description: str, *, config: str, phase: str, station: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--target", default="ws://127.0.0.1:8769")
    ap.add_argument("--config", default=config)
    ap.add_argument("--phase", default=phase, help="output name, e.g. P2_weigh")
    ap.add_argument("--station", default=station, help="key in tools/showcase/robot_cams.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--establishing-s", type=float, default=4.0)
    ap.add_argument("--inset-cam", default="top", help="robot camera shown first (the task switches it with caption(cam=))")
    ap.add_argument("--title", default="")
    ap.add_argument("--results", default="demo/results/loop")
    ap.add_argument("--videos", default="demo/videos/loop")
    ap.add_argument("--tag", default="", help="suffix for trial runs (e.g. _s3): outputs P2_weigh_s3*")
    return ap


class _Enc:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                                      "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                                      "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.n = 0

    def write(self, img) -> None:
        self.proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=900)
        from .run_transfer import check_mp4

        check_mp4(self.path)


class Recorder:
    """Executor capture sink: PiP composite + clean hero + clean robot cam (+ establishing for the first seconds),
    and the event log (caption / robot-camera changes with frame indices)."""

    def __init__(self, vdir: Path, name: str, title: str, establishing_s: float):
        from .run_transfer import VideoSink

        self.pip = VideoSink(vdir / f"{name}.mp4", title=title)
        self.hero = _Enc(vdir / f"{name}_hero.mp4")
        self.robot = _Enc(vdir / f"{name}_robot.mp4")
        self.est = _Enc(vdir / f"{name}_establishing.mp4") if establishing_s > 0 else None
        self.est_frames = int(round(establishing_s * FPS))
        self.events: list[dict] = []
        self._last = (None, None)
        self.t0 = None

    def __call__(self, n: int, pkt: dict) -> None:
        from PIL import Image

        fr = pkt["frames"]
        if self.t0 is None:
            self.t0 = pkt["t"]
        cap, cam = (pkt.get("overlay") or {}).get("caption", ""), pkt.get("robot_cam") or "top"
        if (cap, cam) != self._last:
            if cap != self._last[0]:
                self.events.append({"t": round(pkt["t"], 3), "frame": self.hero.n, "event": "caption", "text": cap})
            if cam != self._last[1]:
                self.events.append({"t": round(pkt["t"], 3), "frame": self.hero.n, "event": "robot_cam", "cam": cam, "label": CAM_LABEL.get(cam, cam)})
            self._last = (cap, cam)
        self.pip(n, pkt)
        self.hero.write(Image.fromarray(fr["hero"].rgb).convert("RGB").resize(SIZE))
        if cam in fr:
            self.robot.write(Image.fromarray(fr[cam].rgb).convert("RGB").resize(SIZE))
        else:  # keep the timelines identical
            self.robot.write(np.zeros((SIZE[1], SIZE[0], 3), np.uint8))
        if self.est is not None and "establishing" in fr:
            self.est.write(Image.fromarray(fr["establishing"].rgb).convert("RGB").resize(SIZE))

    def wants_establishing(self) -> bool:
        return self.est is not None and self.est.n < self.est_frames

    def close(self) -> None:
        for e in (self.pip, self.hero, self.robot, self.est):
            if e is not None:
                e.close()


class PhaseCapture(Capture):
    def __init__(self, bench, rec: Recorder):
        super().__init__(bench, ["hero", "establishing", "top", "wrist_l", "wrist_r"], sink=rec)
        self.rec = rec

    def grab(self, ex) -> None:
        want = ["hero", self.active_robot_cam or "top"]
        if self.rec.wants_establishing():
            want.append("establishing")
        frames = {c: self.bench.cameras[c].read(encoding="raw") for c in want}
        self.sink(self.n, {"t": ex.t, "frames": frames, "overlay": dict(self.overlay), "robot_cam": self.active_robot_cam})
        self.n += 1


def station_cams(station: str) -> dict:
    d = json.loads(CAMS_JSON.read_text())["stations"][station]
    return {c["name"]: c for c in d["cams"]}


def add_cameras(bench, station: str) -> None:
    from .run_transfer import look_at_optical, warm_camera

    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)  # lab (stage) -> world
    for name, c in station_cams(station).items():
        if name not in ("hero", "establishing") or name in bench.cameras.names:
            continue
        eye, tgt = (W_S @ np.array([*c["eye"], 1.0]))[:3], (W_S @ np.array([*c["target"], 1.0]))[:3]
        bench.cameras.add(name, mount="world", pose=look_at_optical(eye, tgt), width=SIZE[0], height=SIZE[1], hfov_deg=float(c["hfov_deg"]),
                          fps=FPS, depth=False)
    for c in ("hero", "establishing", "top", "wrist_l", "wrist_r"):
        if c in bench.cameras.names:
            warm_camera(bench, c)


def _physx(target: str) -> dict:
    try:
        port = int(target.rsplit(":", 1)[1].split("/")[0])
        d = json.loads(Path(f"/tmp/labrobots_physx_{port}.json").read_text())
        return {"physx_device": d["physx_device"], "physx_hz": d["physx_hz"], "physx_scene": d.get("scene_effective"),
                "repo_commit": d.get("repo_commit"), "assets_dirty": d.get("assets_dirty")}
    except Exception:  # noqa: BLE001
        return {"physx_device": "cpu", "physx_hz": 240, "physx_scene": None, "repo_commit": None, "assets_dirty": None}


def reading(task, name: str, value, unit: str = "", **kw) -> None:
    """Log a number shown on screen (balance g, caliper mm, chamber C, TC C, k W/m.K) as an event."""
    task.note("reading", name=name, value=value, unit=unit, **kw)


def run_phase(task_factory, a, *, setup=None, after=None) -> int:
    """Connect, reset, scenario setup, record, run, score, write outputs. ``after(task, ex, rec_events)`` may keep
    recording after the robot's run (e.g. the furnace heat-up watch) and returns a dict merged into run.json."""
    import openyam_bench as yam

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("websockets", "asyncio", "openyam_bench.client", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = yaml.safe_load(open(a.config))
    name = a.phase + a.tag
    rdir = REPO / a.results / name
    rdir.mkdir(parents=True, exist_ok=True)
    bench = yam.connect(a.target, timeout=120)
    bench.sim.pause()
    task = task_factory(bench, cfg)
    if a.video:
        add_cameras(bench, a.station)
    t_wall = time.monotonic()
    bench.sim.reset(int(a.seed), home=False)
    setup_info = {}
    if setup is not None:
        setup_info = setup(bench, task, np.random.default_rng(a.seed), a) or {}
    rec = Recorder(REPO / a.videos, name, a.title, a.establishing_s) if a.video else None
    cap = PhaseCapture(bench, rec) if rec is not None else None
    ex = Executor(bench, capture=cap)
    if cap is not None:
        cap.active_robot_cam = a.inset_cam
    task.ex = ex
    ex.settle(0.5)
    err = ""
    try:
        verdict = task.run(ex)
    except Exception as e:  # noqa: BLE001
        log.exception("%s crashed", name)
        verdict, err = {"success": False, "steps": {}}, repr(e)
    extra = {}
    if after is not None and not err:
        try:
            extra = after(task, ex, verdict) or {}
        except Exception as e:  # noqa: BLE001
            log.exception("%s after() crashed", name)
            err = repr(e)
    if rec is not None:
        ex.settle(1.0)  # a beat at the end for the cut
        rec.close()
    gt = {}
    if bench.simulated and hasattr(task, "score"):
        try:
            gt = task.score()
        except Exception as e:  # noqa: BLE001
            gt = {"error": repr(e)}
    mon = {s: ex.monitors[s].summary() for s in ("left", "right")}
    row = {"phase": a.phase, "station": a.station, "seed": a.seed,
           # what the server's PhysX runs (robots/tools/serve_lab.py writes it at start; no file = the openyam_bench
           # default, cpu at 240 Hz)
           **_physx(a.target), "success_robot": bool(verdict.get("success")),
           "success_gt": gt.get("success"), "gt": gt, "verdict": verdict, "setup": setup_info, "sim_s": round(ex.t, 2),
           "wall_s": round(time.monotonic() - t_wall, 1), "peak_torque_ratio": {s: max(mon[s]["peak_tau_ratio"]) for s in mon},
           "monitor": mon, "error": err, **extra}
    events = sorted(getattr(task, "events", []) + (rec.events if rec else []), key=lambda e: e["t"])
    t0 = rec.t0 if rec is not None and rec.t0 is not None else 0.0
    for e in events:
        e.setdefault("frame", int(round((e["t"] - t0) * FPS)))
    (rdir / "run.json").write_text(json.dumps(row, indent=1, default=float))
    (rdir / "events.json").write_text(json.dumps({"phase": a.phase, "fps": FPS, "t0_sim": t0, "events": events}, indent=1, default=float))
    log.info("PHASE %s success_robot=%s success_gt=%s sim %.1f s wall %.0f s -> %s", name, row["success_robot"], row["success_gt"],
             row["sim_s"], row["wall_s"], rdir)
    bench.close()
    return 0 if row["success_robot"] else 1


if __name__ == "__main__":
    sys.exit(0)
