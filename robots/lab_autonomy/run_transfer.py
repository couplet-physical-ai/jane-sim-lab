"""One command, zero human input: N seeded trials of the autonomous densetone transfer, with metrics, recordings
and (optionally) the demo video.

    python -m lab_autonomy.run_transfer --config robots/config/standin_transfer.yaml --trials 5 --seed 0 \
        --out demo/runs/standin --record both [--video]

Per trial: reset the twin, randomize the densetone's initial pose on the pick fixture (seeded; scenario setup, not
robot behaviour), run :class:`lab_autonomy.transfer.Transfer` (perception -> plan -> grasp -> place -> verify ->
retry), then score against simulator ground truth (used for scoring ONLY). Writes ``metrics.json``, ``metrics.csv``,
``metrics.md`` and one LeRobot v3 / MCAP episode per trial under ``--out``.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import openyam_bench as yam
from openyam_bench.geometry import Pose

from .executor import Capture, Executor
from .transfer import Transfer

log = logging.getLogger("lab_autonomy.run")
REPO = Path(__file__).resolve().parents[2]


def look_at_optical(eye, target) -> Pose:
    """Optical frame (+Z forward, +X right, +Y down) at ``eye`` looking at ``target`` (world frame)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return Pose.from_matrix(T)


def random_quat(rng) -> list[float]:
    u = rng.random(3)
    q = [math.sqrt(1 - u[0]) * math.sin(2 * math.pi * u[1]), math.sqrt(1 - u[0]) * math.cos(2 * math.pi * u[1]),
         math.sqrt(u[0]) * math.sin(2 * math.pi * u[2]), math.sqrt(u[0]) * math.cos(2 * math.pi * u[2])]
    return q


class VideoSink:
    """Composites hero view + robot-camera picture-in-picture + caption and pipes frames to ffmpeg (H.264, 30 fps).

    No coloured borders/boxes: the inset sits on the frame with a 1 px neutral grey hairline; captions are white
    text with a soft dark shadow."""

    def __init__(self, path: Path, size=(1920, 1080), fps=30, title: str = ""):
        from PIL import ImageFont

        self.path, self.size, self.title = path, size, title
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                                      "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                                      "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        # Inter = Exowatt's web fallback for Helvetica Neue (OFL; ~/.local/share/fonts), then DejaVu / Liberation
        home = Path.home() / ".local/share/fonts"
        fonts = [home / "Inter-Medium.ttf", home / "nimbus/Inter-Medium.ttf", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                 Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")]
        fp = next((str(f) for f in fonts if f.exists()), None)
        fs = next((str(f) for f in [home / "Inter-Regular.ttf", home / "nimbus/Inter-Regular.ttf"] if f.exists()), fp)
        self.font = ImageFont.truetype(fp, 30) if fp else ImageFont.load_default()
        self.small = ImageFont.truetype(fs, 22) if fs else ImageFont.load_default()
        self.n = 0

    def _text(self, d, xy, s, font):
        x, y = xy
        for dx, dy in ((2, 2), (1, 1)):
            d.text((x + dx, y + dy), s, font=font, fill=(0, 0, 0))
        d.text((x, y), s, font=font, fill=(245, 245, 245))

    def __call__(self, n: int, pkt: dict) -> None:
        from PIL import Image, ImageDraw

        fr = pkt["frames"]
        hero = Image.fromarray(fr["hero"].rgb).convert("RGB").resize(self.size)
        cam = pkt.get("robot_cam") or "top"
        if cam in fr:
            inset = Image.fromarray(fr[cam].rgb).convert("RGB").resize((576, 432))
            x0, y0 = self.size[0] - 576 - 40, self.size[1] - 432 - 40
            d = ImageDraw.Draw(hero)
            d.rectangle([x0 - 1, y0 - 1, x0 + 576, y0 + 432], outline=(150, 150, 150), width=1)
            hero.paste(inset, (x0, y0))
            self._text(d, (x0, y0 - 34), {"top": "robot view: pole camera", "wrist_l": "robot view: left wrist camera",
                                          "wrist_r": "robot view: right wrist camera"}.get(cam, cam), self.small)
        d = ImageDraw.Draw(hero)
        ov = pkt.get("overlay") or {}
        self._text(d, (40, 36), self.title, self.font)
        if ov.get("trial"):
            self._text(d, (40, 78), ov["trial"], self.small)
        if ov.get("caption"):
            self._text(d, (40, self.size[1] - 80), ov["caption"], self.font)
        self._text(d, (40, self.size[1] - 120), f"t = {pkt['t']:.2f} s (sim)", self.small)
        self.proc.stdin.write(np.asarray(hero, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=600)
        check_mp4(self.path)


def check_mp4(path) -> None:
    """Every clip must play inline in Slack / browsers: H.264, yuv420p and +faststart (moov atom before mdat; a
    WIP clip with the moov at the end did not play in Slack). Raises if the file breaks any of these."""
    import json as _json

    path = Path(path)
    order = []
    with open(path, "rb") as f:  # top-level MP4 boxes in file order
        while len(order) < 16:
            h = f.read(8)
            if len(h) < 8:
                break
            size, kind = int.from_bytes(h[:4], "big"), h[4:8].decode("latin-1")
            if size == 1:
                size = int.from_bytes(f.read(8), "big") - 8
            order.append(kind)
            if size < 8:
                break
            f.seek(size - 8, 1)
    if "moov" not in order or ("mdat" in order and order.index("moov") > order.index("mdat")):
        raise RuntimeError(f"{path}: not faststart (top-level boxes {order})")
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt",
                         "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    st = (_json.loads(pr.stdout or "{}").get("streams") or [{}])[0]
    if st.get("codec_name") != "h264" or st.get("pix_fmt") != "yuv420p":
        raise RuntimeError(f"{path}: {st} (need h264 yuv420p)")


def place_prop(bench, name: str, pose7, tries: int = 4) -> None:
    """Scenario setup (the harness putting the ball in the dish, like a person would): set the prop's pose and
    check it took. On Isaac 6.2 the first pose write after a camera was added can be lost (the prop's physics view
    is re-created under it), so the write is repeated until the twin reports the new position."""
    target = np.asarray(pose7[:3], float)
    for _ in range(tries):
        bench.world.set_pose(name, pose7)
        bench.sim.step(2)
        if np.linalg.norm(bench.world[name].pose.position - target) < 0.005:
            return
    raise RuntimeError(f"could not place {name} at {target.round(4).tolist()}")


def warm_camera(bench, name: str, tries: int = 8) -> None:
    """A freshly created RTX sensor has no data on its first reads (the server raises); read until it has."""
    for k in range(tries):
        try:
            bench.cameras[name].read()
            return
        except yam.RemoteError:
            time.sleep(0.2)
    raise RuntimeError(f"camera {name} produced no image after {tries} reads")


def gt_score(bench, cfg, W_S, r) -> dict:
    """Ground-truth scoring (simulator only): is the ball resting in one of the target fixture's spots?"""
    ps = bench.world[cfg["densetone"]["prop"]]
    p = ps.pose.position
    # at rest = no motion over 0.25 s (< 1 mm). Under GPU dynamics a resting 26 g ball reports 2-3 cm/s of contact
    # jitter in its velocity while its position holds to 0.1 mm, so the velocity alone cannot say "at rest"
    try:  # 2 s for a just-released ball to come to rest, then the 0.25 s drift test
        bench.sim.step(480)
        p = bench.world[cfg["densetone"]["prop"]].pose.position
        bench.sim.step(60)
        p2 = bench.world[cfg["densetone"]["prop"]].pose.position
        moved = float(np.linalg.norm(np.asarray(p2) - np.asarray(p)))
        ps, p = bench.world[cfg["densetone"]["prop"]], p2
    except Exception:  # noqa: BLE001
        moved = 0.0
    gi = cfg["place"].get("gt_inside")
    if gi:  # inside a box fixture (lab_autonomy.machines plugin gives its live frames in bench world)
        ms = bench._l.run(bench.aio._t.request("machine.list"))
        m = next(x for x in ms if x["id"] == gi["machine"])
        # the boat's floor centre = mean of its ball-site frames (a symmetric grid on the floor)
        As = [np.array(a["T_world"]) for k_, a in m["affordances"].items() if k_.split("/")[-1].startswith(gi["aff_prefix"])]
        Ta = As[0].copy()
        Ta[:3, 3] = np.mean([A[:3, 3] for A in As], axis=0)
        loc = np.linalg.inv(Ta) @ np.array([*p, 1.0])
        # aff frames point their +Z INTO the feature (down): local z of a resting ball = -rest_dz
        lim = gi["inner_half"] - r + 0.002
        dz = float(-loc[2] - gi["rest_dz"])
        speed = float(np.linalg.norm(ps.linear_velocity))
        ok = abs(loc[0]) < lim and abs(loc[1]) < lim and abs(dz) < 0.003 and moved < 0.001
        return {"gt_success": bool(ok), "gt_final": np.round(p, 4).tolist(), "gt_spot": gi["machine"],
                "gt_err_xy_mm": round(1e3 * float(np.hypot(loc[0], loc[1])), 2), "gt_box_mm": np.round(1e3 * loc[:2], 1).tolist(),
                "gt_err_z_mm": round(1e3 * dz, 2), "gt_speed": round(speed, 4), "gt_moved_mm": round(1e3 * moved, 2)}
    ga = cfg["place"].get("gt_affordances")
    if ga:  # live affordance frames of the target fixture (lab_autonomy.machines plugin), already in bench world
        ms = bench._l.run(bench.aio._t.request("machine.list"))
        m = next(x for x in ms if x["id"] == ga["machine"])
        spots = [np.array(a["T_world"])[:, 3] + np.array([0, 0, ga["seat_dz"] - r, 0]) for k_, a in sorted(m["affordances"].items())
                 if k_.split("/")[-1].startswith(ga["prefix"])]
    else:
        spots = [W_S @ np.array([s[0], s[1], cfg["place"]["floor_z"], 1.0]) for s in cfg["place"]["gt_spots"]]
    d = [float(np.linalg.norm(p[:2] - s[:2])) for s in spots]
    k = int(np.argmin(d))
    dz = float(p[2] - (spots[k][2] + r))
    speed = float(np.linalg.norm(ps.linear_velocity))
    ok = d[k] < cfg["place"].get("gt_tol_xy", 0.008) and abs(dz) < 0.003 and moved < 0.001
    return {"gt_success": bool(ok), "gt_final": np.round(p, 4).tolist(), "gt_spot": k, "gt_err_xy_mm": round(1e3 * d[k], 2),
            "gt_err_z_mm": round(1e3 * dz, 2), "gt_speed": round(speed, 4), "gt_moved_mm": round(1e3 * moved, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="ws://127.0.0.1:8765")
    ap.add_argument("--config", default="robots/config/standin_transfer.yaml")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="demo/runs/standin")
    ap.add_argument("--record", default="none", choices=["none", "lerobot", "mcap", "both"])
    ap.add_argument("--video", action="store_true", help="capture the 1080p hero + robot-camera demo video per trial")
    ap.add_argument("--video-trials", type=int, default=1, help="how many trials to film (from the first)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("websockets", "asyncio", "openyam_bench.client", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = yam.connect(a.target, timeout=120)
    bench.sim.pause()
    W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
    r = cfg["densetone"]["diameter"] / 2
    stage = REPO / cfg["stage"]
    tr = Transfer(bench, cfg, stage_path=stage)
    hero_cfg = cfg.get("hero", {"eye": [1.85, 1.25, 1.55], "target": [0.38, 0.0, 0.82], "hfov_deg": 50})
    if a.video and "hero" not in bench.cameras.names:
        eye = (W_S @ np.array([*hero_cfg["eye"], 1.0]))[:3]
        tgt = (W_S @ np.array([*hero_cfg["target"], 1.0]))[:3]
        bench.cameras.add("hero", mount="world", pose=look_at_optical(eye, tgt), width=1920, height=1080, hfov_deg=hero_cfg["hfov_deg"], fps=30, depth=False)
    if a.video:
        warm_camera(bench, "hero")
        for c in ("top", "wrist_l", "wrist_r"):
            warm_camera(bench, c)
    if a.record != "none":
        try:  # a previous run that was killed can leave the server recording
            bench.stop_recording(save=False)
        except yam.RemoteError:
            pass
    rows = []
    for k in range(a.trials):
        seed = a.seed + k
        rng = np.random.default_rng(seed)
        t_wall = time.monotonic()
        bench.sim.pause()
        bench.sim.reset(seed, home=True)  # scenario setup: fresh twin, arms at Anvil home
        rz = cfg["randomize"]
        ang, rad = rng.uniform(0, 2 * np.pi), rz["pick_radius"] * math.sqrt(rng.random())
        cx, cy = rz["fixture_center"]
        p0s = np.array([cx + rad * math.cos(ang), cy + rad * math.sin(ang), rz["fixture_floor_z"] + r + 0.001, 1.0])
        p0 = (W_S @ p0s)[:3]
        place_prop(bench, cfg["densetone"]["prop"], [*p0.tolist(), *random_quat(rng)])
        film = a.video and k < a.video_trials
        sink = VideoSink(out / "video" / f"trial_{k:02d}.mp4", title="OpenYAM, fully autonomous: densetone transfer") if film else None
        cap = Capture(bench, ["hero", "top", "wrist_l", "wrist_r"], sink=sink) if film else None
        ex = Executor(bench, capture=cap)
        if cap is not None:
            cap.overlay["trial"] = f"trial {k + 1} / seed {seed}: physics-only grasp, perception from the robot's cameras"
            cap.active_robot_cam = "top"
        ex.settle(0.8)
        gt0 = bench.world[cfg["densetone"]["prop"]].pose.position.copy()
        if a.record != "none":
            bench.start_recording(str(out / "lerobot"), task="move the densetone ball from the sample dish to the furnace tray",
                                  format=a.record, mcap_root=str(out / "mcap"), session=f"seed{seed:03d}")
        t_sim0 = ex.t
        try:
            verdict = tr.run(ex)
            err = ""
        except Exception as e:  # noqa: BLE001 - a crash is a failed trial, not a failed batch
            log.exception("trial %d crashed", k)
            verdict, err = {"success": False, "reason": f"exception: {e}", "attempts": 0}, repr(e)
        ex.settle(0.5)
        rec = bench.stop_recording(save=True) if a.record != "none" else {}
        if sink is not None:
            sink.close()
        sc = gt_score(bench, cfg, W_S, r)
        first = next((e for e in tr.events if e["event"] == "perceive" and e.get("balls")), None)
        perc_err = None
        if first:
            dets = np.array(first["balls"])
            perc_err = round(1e3 * float(np.min(np.linalg.norm(dets - gt0, axis=1))), 2)
        mon = {s: ex.monitors[s].summary() for s in ("left", "right")}
        row = {"trial": k, "seed": seed, "success": sc["gt_success"], "robot_says": bool(verdict.get("success")),
               "attempts": verdict.get("attempts"), "arm": verdict.get("arm", ""), "reason": verdict.get("reason", ""),
               "sim_s": round(ex.t - t_sim0, 2), "wall_s": round(time.monotonic() - t_wall, 1), "pick_perception_err_mm": perc_err,
               "gt_initial": np.round(gt0, 4).tolist(), **sc,
               "peak_torque_ratio": {s: max(mon[s]["peak_tau_ratio"]) for s in mon}, "monitor": mon,
               "episode": rec.get("episode_index"), "error": err, "events": tr.events}
        rows.append(row)
        (out / f"trial_{k:02d}.json").write_text(json.dumps(row, indent=1, default=float))
        log.info("TRIAL %d seed %d: success=%s robot_says=%s attempts=%s sim=%.1fs wall=%.0fs err_xy=%s mm reason=%s", k, seed, row["success"],
                 row["robot_says"], row["attempts"], row["sim_s"], row["wall_s"], row["gt_err_xy_mm"], row["reason"])
    summary = {"trials": len(rows), "successes": sum(r_["success"] for r_ in rows),
               "success_rate": sum(r_["success"] for r_ in rows) / max(1, len(rows)),
               "robot_verdict_agrees": sum(r_["success"] == r_["robot_says"] for r_ in rows),
               "mean_sim_s": round(float(np.mean([r_["sim_s"] for r_ in rows])), 2),
               "mean_attempts": round(float(np.mean([r_["attempts"] or 0 for r_ in rows])), 2),
               "config": a.config, "seed0": a.seed}
    (out / "metrics.json").write_text(json.dumps({"summary": summary, "trials": [{k_: v for k_, v in r_.items() if k_ != "events"} for r_ in rows]},
                                                 indent=1, default=float))
    keys = ["trial", "seed", "success", "robot_says", "attempts", "arm", "sim_s", "wall_s", "pick_perception_err_mm", "gt_err_xy_mm", "gt_err_z_mm", "reason"]
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = ["| trial | seed | success (GT) | robot verdict | attempts | arm | sim time s | pick perception err mm | final xy err mm | peak torque / peak capacity |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r_ in rows:
        md.append(f"| {r_['trial']} | {r_['seed']} | {'yes' if r_['success'] else 'no'} | {'success' if r_['robot_says'] else 'fail'} | {r_['attempts']} | "
                  f"{r_['arm']} | {r_['sim_s']} | {r_['pick_perception_err_mm']} | {r_['gt_err_xy_mm']} | "
                  f"{max(r_['peak_torque_ratio'].values()):.0%} |")
    md.append(f"\n{summary['successes']}/{summary['trials']} successes ({summary['success_rate']:.0%}); robot's own verdict agreed with ground truth in "
              f"{summary['robot_verdict_agrees']}/{summary['trials']}; mean {summary['mean_sim_s']} s simulated per trial, {summary['mean_attempts']} attempts.")
    (out / "metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    bench.close()
    return 0 if summary["successes"] == summary["trials"] else 1


if __name__ == "__main__":
    sys.exit(main())
