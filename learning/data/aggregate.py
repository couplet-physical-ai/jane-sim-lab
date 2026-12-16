"""Episode directories -> LeRobot v2.1 datasets for praxis-train (praxis-data thread).

    python learning/data/aggregate.py --eps <dir with episode dirs> [--eps ...] --out <root> --id t1_p4a_pilot_v1 [--min-frames 102]

writes <root>/<id>_success/ and <root>/<id>_failed/ (same schema; failures = robot or GT verdict false, a setup
collision, a crash or a recorder error). Every episode keeps its own seed / params / labels in meta/episodes.jsonl.

Layout (agreed with praxis-train, read by praxis-1-oss praxis/train/data.py):
    meta/info.json         codebase_version v2.1, fps 15, chunks_size 1000, data_path / video_path, features
    meta/episodes.jsonl    {"episode_index", "tasks": [prompt], "length", "seed", "phase", "stage", "repo_commit",
                            "success_robot", "success_gt", "start_q", "split", "level", "randomization", "source",
                            "chaos", "chaos_dr" (learning/data/chaos_dr.py draw), "perturbed", ...}
    meta/tasks.jsonl       {"task_index", "task"}
    meta/subtasks.jsonl    {"subtask_index", "caption"}
    meta/episodes_stats.jsonl, meta/stats.json   per-feature min/max/mean/std/count (vectors)
    meta/rig.json          arm base poses, stage_from_world, every camera's intrinsics + extrinsics (+ jitter per episode
                           in episodes.jsonl), state names
    data/chunk-000/episode_000000.parquet
    videos/chunk-000/observation.images.<cam>/episode_000000.mp4
Rows: one per 1/15 s of sim time; timestamp = i / 15 exactly; frame_index, episode_index, index, task_index,
observation.state[14], action[14], action.gripper_torque[2], observation.link6.left[7], observation.link6.right[7],
is_episode_successful, subtask_index.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FPS = 15
CHUNK = 1000
VIEWS = ["observation.images.praxis_top", "observation.images.praxis_wrist_l", "observation.images.praxis_wrist_r",
         "observation.images.top", "observation.images.wrist_l", "observation.images.wrist_r"]
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def frame_lag_rows(renders_per_row: int, rec: dict | None = None) -> dict:
    """Rows by which video frame i lags row i's state, per view. Recorder before the fix (1 render per row, pilot v1 and
    t1_p4a_r1_part001): measured by motion cross-correlation over 18 episodes, 1 row on top / wrist_* / praxis_wrist_*
    (10/10 and 8/8 episodes) and ~2 rows on praxis_top (2 in 8/10, fractional estimate 1.66). With 3 flush renders per
    row (19:33-20:25Z Nov 13, 17 episodes measured): still 1 row on top / wrist_* / praxis_wrist_*, praxis_top 1 (13/17
    episodes by its own argmax; relative to top 0 or +1 about evenly).

    From the praxrec fix (``rec.json`` ``capture`` "deferred" or "sync"): every frame is the one rendered at its row's sim
    time, checked per row with a frame-time annotator; ``frame_lag_ticks`` counts rows per lag in physics ticks (16 per
    row). Lag 0 when every row's frame matches; else the median, in rows."""
    rec = rec or {}
    if rec.get("capture") in ("deferred", "sync") and rec.get("frame_lag_ticks"):
        out = {}
        for v in VIEWS:
            h = {int(t): int(c) for t, c in (rec["frame_lag_ticks"].get(v) or {"0": 1}).items()}
            ticks = sorted(t for t, c in h.items() for _ in range(c))
            out[v] = int(round(ticks[len(ticks) // 2] / 16.0))
        return out
    if renders_per_row >= 3:
        return {v: 1 for v in VIEWS}
    return {v: (2 if v.endswith("praxis_top") else 1) for v in VIEWS}


def probe_frames(mp4: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                        "-of", "csv=p=0", str(mp4)], capture_output=True, text=True, timeout=120)
    return int(r.stdout.strip() or 0)


def load_episode(d: Path) -> dict | None:
    """An episode dir is usable when it has episode.json + rows.parquet + all six videos with one frame per row."""
    try:
        e = json.loads((d / "episode.json").read_text())
        rows = pq.read_table(d / "rows.parquet")
    except Exception:  # noqa: BLE001
        return None
    n = rows.num_rows
    vids = {v: d / "videos" / f"{v}.mp4" for v in VIEWS}
    if not all(p.is_file() for p in vids.values()):
        return None
    return {"dir": d, "meta": e, "rows": rows, "n": n, "videos": vids}


T1_BOUNDS = ("place_from_t", "back_from_t")  # T1 episodes: subtask 1 place, 2 move back


def subtask_index(t_rel: np.ndarray, e: dict) -> np.ndarray:
    """Per row: the subtask it belongs to. ``subtask_bounds`` holds the sim time each subtask after the first starts,
    in subtask order (record_ep.subtask_bounds; T1: place_from_t, back_from_t; T2 tasks: randomize.TASKS[task]
    ["subtask_bounds"]): subtask k+1 from its boundary on, a missing (None) boundary skipped."""
    b = e.get("subtask_bounds") or {}
    t0 = e.get("rec_t0") or 0.0
    s = np.zeros(len(t_rel), np.int32)
    keys = list(T1_BOUNDS) if set(b) <= set(T1_BOUNDS) else list(b)
    for i, k in enumerate(keys):
        if b.get(k) is not None:
            s[t_rel >= b[k] - t0 - 1e-6] = i + 1
    return s


def perturbed(e: dict) -> bool:
    """The episode ran under a chaos perturbation (v1 eval ``chaos`` or a chaos-DR draw); old episode.json: derived."""
    return bool(e["perturbed"]) if "perturbed" in e else bool(e.get("chaos") or e.get("chaos_dr"))


def episode_line(k: int, e: dict, n: int, source: str) -> dict:
    """meta/episodes.jsonl line for episode ``k`` (``e`` = its episode.json, ``n`` rows, ``source`` = its dir name)."""
    params = e.get("params", {})
    setup = e.get("setup", {})
    rec = e.get("rec") or {}
    rpr = int(rec.get("renders_per_row") or 1)
    return {"episode_index": k, "tasks": [e["prompt"]], "length": n, "renders_per_row": rpr, "capture": rec.get("capture", "legacy"),
            "frame_lag_rows": frame_lag_rows(rpr, rec), "late_frames": rec.get("late_frames"),
            "station_drift_mm": e.get("station_drift_mm"), "station_drift_max_mm": e.get("station_drift_max_mm"),
            "machine_ok": e.get("machine_ok"), "machine_shift_mm": e.get("machine_shift_mm"),
            "plan_time_scale": e.get("plan_time_scale", 1.0), "seed": e["seed"], "phase": e["phase"], "task_id": e["task"],
            "split": e.get("split"), "level": e.get("level"), "stage": e.get("stage"), "repo_commit": e.get("repo_commit"),
            "assets_dirty": e.get("assets_dirty"), "physx_device": e.get("physx_device"), "physx_hz": e.get("physx_hz"),
            "success_robot": e.get("success_robot"), "success_gt": e.get("success_gt"), "setup_ok": e.get("setup_ok"),
            "is_episode_successful": e.get("is_episode_successful"), "error": e.get("error") or None,
            "start_q": params.get("start"), "chaos": e.get("chaos"), "chaos_dr": e.get("chaos_dr"), "perturbed": perturbed(e),
            "randomization": params,
            "setup": setup, "subtask_bounds_s": {k_: (None if v_ is None else round(v_ - (e.get("rec_t0") or 0.0), 4))
                                                for k_, v_ in (e.get("subtask_bounds") or {}).items()},
            "gt": e.get("gt"), "verdict_reason": (e.get("verdict") or {}).get("reason"),
            "sim_s": e.get("sim_s"), "source": str(source), "host": e.get("host"),
            # BAKEOFF A20 sim arm-joint mode + the expert's nearest-turn goal rule (None on older episodes)
            "sim_joints": e.get("sim_joints"), "goal_turn_rule": e.get("goal_turn_rule"), "goal_turn_engaged": e.get("goal_turn_engaged")}


def refusal(e: dict, n: int, held: set, want: set | None, min_frames: int) -> str | None:
    """Why an episode is not taken into either dataset (None = taken: success -> _success, else -> _failed). Hold-out
    and dev seeds (split != train), chaos-DR episodes whose draw was not train_ok (a held-out scenario or the eval suite),
    and short episodes are refused; ``want`` (a seed set) only narrows the selection."""
    s = int(e["seed"])
    if want is not None and s not in want:
        return "not selected"
    if s in held or e.get("split") != "train":
        return f"split {e.get('split')}"
    from learning.data import seed_guard as SG  # noqa: PLC0415

    sg = SG.refusal(s, dev_ok=False)
    if sg:
        return sg
    if e.get("chaos_dr") is not None and e["chaos_dr"].get("train_ok") is not True:
        return "chaos_dr not train_ok"
    if n < min_frames:
        return f"{n} rows"
    return None


def vec_stats(a: np.ndarray) -> dict:
    a = np.asarray(a, np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(), "std": a.std(0).tolist(), "count": [int(a.shape[0])]}


def write_dataset(eps: list[dict], out: Path, ds_id: str, success: bool, verify_videos: bool) -> dict:
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    tasks = sorted({e["meta"]["prompt"] for e in eps})
    task_idx = {t: i for i, t in enumerate(tasks)}
    first = eps[0]["meta"] if eps else {}
    subtasks = first.get("subtasks") or []
    state_names = (first.get("rec") or {}).get("state_names") or []
    ep_lines, stat_lines = [], []
    index = 0
    all_vecs: dict[str, list] = {}
    for k, ep in enumerate(eps):
        e, rows, n = ep["meta"], ep["rows"], ep["n"]
        chunk = k // CHUNK
        t = np.asarray(rows.column("timestamp").to_numpy(), np.float32)
        if np.abs(t - np.arange(n) / FPS).max() > 1e-4:
            raise ValueError(f"{ep['dir']}: rows not on the i/15 grid")
        cols = {"timestamp": pa.array(np.arange(n, dtype=np.float32) / FPS), "frame_index": pa.array(np.arange(n, dtype=np.int64)),
                "episode_index": pa.array(np.full(n, k, np.int64)), "index": pa.array(np.arange(index, index + n, dtype=np.int64)),
                "task_index": pa.array(np.full(n, task_idx[e["prompt"]], np.int64))}
        vec_names = [c for c in rows.column_names if c.startswith(("observation.", "action"))]
        for c in vec_names:
            cols[c] = rows.column(c).combine_chunks()
            arr = np.stack(rows.column(c).to_pylist()).astype(np.float32)
            all_vecs.setdefault(c, []).append(arr)
        cols["is_episode_successful"] = pa.array(np.full(n, bool(e["is_episode_successful"])))
        cols["subtask_index"] = pa.array(subtask_index(np.arange(n) / FPS, e))
        p = out / DATA_PATH.format(episode_chunk=chunk, episode_index=k)
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), p)
        for v in VIEWS:
            dst = out / VIDEO_PATH.format(episode_chunk=chunk, video_key=v, episode_index=k)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ep["videos"][v], dst)
            if verify_videos:
                nf = probe_frames(dst)
                if nf != n:
                    raise ValueError(f"{ep['dir']} {v}: {nf} video frames for {n} rows")
        ep_lines.append(episode_line(k, e, n, ep["dir"].name))
        stat_lines.append({"episode_index": k, "stats": {c: vec_stats(np.stack(rows.column(c).to_pylist())) for c in vec_names}})
        index += n
    feats = {"timestamp": {"dtype": "float32", "shape": [1], "names": None},
             "frame_index": {"dtype": "int64", "shape": [1], "names": None},
             "episode_index": {"dtype": "int64", "shape": [1], "names": None},
             "index": {"dtype": "int64", "shape": [1], "names": None},
             "task_index": {"dtype": "int64", "shape": [1], "names": None},
             "observation.state": {"dtype": "float32", "shape": [len(state_names)], "names": state_names},
             "action": {"dtype": "float32", "shape": [len(state_names)], "names": state_names},
             "action.gripper_torque": {"dtype": "float32", "shape": [2], "names": ["left", "right"]},
             "observation.link6.left": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
             "observation.link6.right": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
             "is_episode_successful": {"dtype": "bool", "shape": [1], "names": None},
             "subtask_index": {"dtype": "int32", "shape": [1], "names": None}}
    for v in VIEWS:
        feats[v] = {"dtype": "video", "shape": [260, 416, 3], "names": ["height", "width", "channels"],
                    "info": {"video.fps": FPS, "video.height": 260, "video.width": 416, "video.channels": 3, "video.codec": "h264",
                             "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}}
    total = index
    info = {"codebase_version": "v2.1", "robot_type": "anvil_openyam_bimanual", "total_episodes": len(eps), "total_frames": total,
            "total_tasks": len(tasks), "total_videos": len(eps) * len(VIEWS), "total_chunks": (len(eps) + CHUNK - 1) // CHUNK if eps else 0,
            "chunks_size": CHUNK, "fps": FPS, "splits": {"train": f"0:{len(eps)}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
            "features": feats,
            "praxis_data": {"dataset_id": ds_id, "episodes": "success" if success else "failed", "hours": round(total / FPS / 3600, 4),
                            "perturbed_episodes": sum(1 for line in ep_lines if line["perturbed"]),
                            "generator": "learning/data (praxis-data thread)", "state_order_note":
                            "per arm finger_joint1 FIRST, then joint1..joint6 (BenchDescription.state_names), left then right",
                            "frames": "bench world frame (openyam_bench 'world' = the bracket origin; see meta/rig.json)"}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    with open(out / "meta/episodes.jsonl", "w") as f:
        for line in ep_lines:
            f.write(json.dumps(line, default=float) + "\n")
    with open(out / "meta/tasks.jsonl", "w") as f:
        for t_ in tasks:
            f.write(json.dumps({"task_index": task_idx[t_], "task": t_}) + "\n")
    with open(out / "meta/subtasks.jsonl", "w") as f:
        for i, c in enumerate(subtasks):
            f.write(json.dumps({"subtask_index": i, "caption": c}) + "\n")
    with open(out / "meta/episodes_stats.jsonl", "w") as f:
        for line in stat_lines:
            f.write(json.dumps(line) + "\n")
    (out / "meta/stats.json").write_text(json.dumps({c: vec_stats(np.concatenate(v)) for c, v in all_vecs.items()}, indent=1))
    rig = None
    for ep in eps:
        rp = ep["dir"] / "rig.json"
        if rp.is_file():
            rig = json.loads(rp.read_text())
            break
    if rig is not None:
        (out / "meta/rig.json").write_text(json.dumps(rig, indent=1))
    return {"id": ds_id, "episodes": len(eps), "frames": total, "hours": round(total / FPS / 3600, 4), "path": str(out)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", action="append", required=True, help="directory holding episode dirs (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--min-frames", type=int, default=102)
    ap.add_argument("--max-success", type=int, default=0)
    ap.add_argument("--no-verify-videos", action="store_true")
    ap.add_argument("--exclude-seeds-file", default="", help="hold-out JSON: refuse any of its seeds")
    ap.add_argument("--seeds", default="", help="only these seeds, e.g. 1000-1063")
    a = ap.parse_args()
    dirs = sorted(d for root in a.eps for d in Path(root).iterdir() if d.is_dir() and not d.name.startswith("_"))
    held = set()
    if a.exclude_seeds_file:
        held = {int(x["seed"]) for x in json.loads(Path(a.exclude_seeds_file).read_text())["episodes"]}
    want = None
    if a.seeds:
        want = set()
        for part in a.seeds.split(","):
            lo, _, hi = part.partition("-")
            want |= set(range(int(lo), int(hi or lo) + 1))
    good, bad, skipped = [], [], []
    for d in dirs:
        ep = load_episode(d)
        if ep is None:
            skipped.append(d.name)
            continue
        why = refusal(ep["meta"], ep["n"], held, want, a.min_frames)
        if why == "not selected":
            continue
        if why:
            skipped.append(f"{d.name} ({why})")
            continue
        (good if ep["meta"]["is_episode_successful"] else bad).append(ep)
    good.sort(key=lambda e: e["meta"]["seed"])
    bad.sort(key=lambda e: e["meta"]["seed"])
    if a.max_success:
        good = good[: a.max_success]
    out = Path(a.out)
    res = {"success": write_dataset(good, out / f"{a.id}_success", a.id, True, not a.no_verify_videos) if good else None,
           "failed": write_dataset(bad, out / f"{a.id}_failed", a.id, False, not a.no_verify_videos) if bad else None,
           "skipped": skipped}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
