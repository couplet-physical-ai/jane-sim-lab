"""Camera-frame lag vs robot state, measured from the data itself (motion cross-correlation).

For each view: im[k] = mean |frame[k+1] - frame[k]| (gray, 64x40) and jm[k] = sum |q[k+1] - q[k]| over the arm joints
(finger joints excluded). The lag L (rows) maximises corr(im[k], jm[k - L]). L = 1 means video frame i+1 shows the
state of row i. ``frac`` is the parabolic-fit peak (sub-row). Wrist views use their own arm's joints (ego-motion),
fixed views both arms; ``joint_motion_rad`` shows how much signal a view had (low = trust rel_lag instead). Pool several episodes: a single episode's curve is
broad, and the integer argmax of a weak view (little motion in view) can flip by one.

    # raw praxis-data episode dirs (rows.parquet + videos/<view>.mp4)
    python learning/data/lagcheck.py ep ~/praxis-data/eps/T1/T1_s1241_l1 ~/praxis-data/eps/T1/T1_s1242_l1
    # a LeRobot v2.1 dataset (episodes 0..9, or --episodes 3,7)
    python learning/data/lagcheck.py ds ~/praxis-data/ds/t1_p4a_r1_part001_success --n 10
    # from code: lag per view from arrays
    from learning.data.lagcheck import measure
    measure(state[T, D], {"praxis_top": frames[T, H, W] or [T, H, W, 3], ...}, joints=[1..6, 8..13])

Prints JSON: per view the mean corr curve over lags -3..+4, the pooled argmax, the per-episode argmax and the
fractional peak, plus the relative lag of each view vs the first. Needs numpy, pyarrow (ds/ep modes), ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

LAGS = list(range(-3, 5))
# observation.state order (BenchDescription.state_names): per arm finger_joint1 first, then joint1..6
ARM_JOINTS = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
LEFT, RIGHT = ARM_JOINTS[:6], ARM_JOINTS[6:]


def view_joints(view: str) -> list[int]:
    """Wrist views follow their own arm (ego-motion); fixed views both arms. A view whose arm barely moves in the task
    (e.g. wrist_r in P4a) gives a weak, unreliable absolute lag: use its rel_lag_vs_<ref> instead."""
    v = view.lower()
    if v.endswith("_l") or v.endswith("wrist_left"):
        return LEFT
    if v.endswith("_r") or v.endswith("wrist_right"):
        return RIGHT
    return ARM_JOINTS


def decode_gray(mp4: str | Path, w: int = 64, h: int = 40) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(mp4), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, timeout=300, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def _small_gray(frames: np.ndarray, w: int = 64, h: int = 40) -> np.ndarray:
    f = np.asarray(frames, np.float32)
    if f.ndim == 4:
        f = f[..., :3].mean(-1)
    if f.shape[1:] != (h, w):  # block-average down (nearest-size), no extra deps
        ys = np.linspace(0, f.shape[1], h + 1).astype(int)
        xs = np.linspace(0, f.shape[2], w + 1).astype(int)
        f = np.stack([[f[:, ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean((1, 2)) for j in range(w)] for i in range(h)], -1).transpose(1, 0, 2)
        f = f.reshape(len(frames), h, w)
    return f


def _curve(im: np.ndarray, jm: np.ndarray) -> list[float]:
    out = []
    for L in LAGS:  # im[k] vs jm[k - L]
        i0, i1 = max(0, L), min(len(im), len(jm) + L)
        x, y = im[i0:i1], jm[i0 - L:i1 - L]
        out.append(float(np.corrcoef(x, y)[0, 1]) if len(x) > 8 and x.std() > 0 and y.std() > 0 else float("nan"))
    return out


def _frac(c: np.ndarray) -> float:
    k = int(np.nanargmax(c))
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        off = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
        return round(LAGS[k] + float(off), 2)
    return float(LAGS[k])


def _rel(a: np.ndarray, b: np.ndarray) -> list[float]:
    """corr(b[k], a[k - L]) for L in -2..2: >0 = view b lags view a."""
    out = []
    for L in range(-2, 3):
        i0, i1 = max(0, L), min(len(b), len(a) + L)
        out.append(float(np.corrcoef(b[i0:i1], a[i0 - L:i1 - L])[0, 1]))
    return out


def episode_signals(state: np.ndarray, frames: dict[str, np.ndarray], joints=None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per view: (joint-motion signal, image-motion signal). ``joints`` overrides view_joints() for every view."""
    q = np.asarray(state, np.float64)
    jm = {v: np.abs(np.diff(q[:, joints if joints is not None else view_joints(v)], axis=0)).sum(1) for v in frames}
    ims = {}
    for v, f in frames.items():
        g = f if (f.ndim == 3 and f.shape[1:] == (40, 64)) else _small_gray(f)
        n = min(len(g), len(q))
        im = np.abs(np.diff(g[:n], axis=0)).mean((1, 2))
        ims[v] = im
    return jm, ims


def summarize(per_ep: list[tuple[np.ndarray, dict[str, np.ndarray]]]) -> dict:
    views = list(per_ep[0][1])
    res = {"episodes": len(per_ep), "lags": LAGS, "views": {}}
    for v in views:
        curves = np.array([_curve(ims[v], jm[v]) for jm, ims in per_ep])
        motion = float(np.mean([jm[v].sum() for jm, _ in per_ep]))
        m = np.nanmean(curves, 0)
        res["views"][v] = {"lag_rows": LAGS[int(np.nanargmax(m))], "frac": _frac(m), "corr": [round(x, 3) for x in m],
                           "joint_motion_rad": round(motion, 2),
                           "per_episode_argmax": [LAGS[int(np.nanargmax(c))] if np.isfinite(c).any() else None for c in curves]}
    ref = views[0]
    res["relative_to"] = ref
    for v in views[1:]:
        rc = np.array([_rel(ims[ref], ims[v]) for _, ims in per_ep])
        m = rc.mean(0)
        k = int(m.argmax())
        off = 0.0
        if 0 < k < 4:
            den = m[k - 1] - 2 * m[k] + m[k + 1]
            off = 0.5 * (m[k - 1] - m[k + 1]) / den if den != 0 else 0.0
        res["views"][v]["rel_lag_vs_" + ref] = {"lag_rows": k - 2, "frac": round(k - 2 + float(off), 2),
                                                "per_episode_argmax": [int(c.argmax()) - 2 for c in rc]}
    return res


def measure(state: np.ndarray, frames: dict[str, np.ndarray], joints=None) -> dict:
    """One episode from arrays: state [T, D] (rows), frames {view: [T, H, W] or [T, H, W, C]} (frame i = row i)."""
    return summarize([episode_signals(state, frames, joints)])


def _raw_episode(d: Path, views: list[str] | None):
    import pyarrow.parquet as pq

    st = np.array(pq.read_table(d / "rows.parquet", columns=["observation.state"]).column(0).to_pylist(), np.float64)
    vids = sorted((d / "videos").glob("*.mp4"))
    fr = {p.stem.replace("observation.images.", ""): decode_gray(p) for p in vids
          if views is None or p.stem.replace("observation.images.", "") in views}
    return st, fr


def _ds_episode(root: Path, k: int, views: list[str] | None):
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    chunk = k // int(info.get("chunks_size", 1000))
    t = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=k), columns=["observation.state"])
    st = np.array(t.column(0).to_pylist(), np.float64)
    fr = {}
    for key, f in info["features"].items():
        if f.get("dtype") != "video":
            continue
        v = key.replace("observation.images.", "")
        if views is None or v in views:
            fr[v] = decode_gray(root / info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=k))
    return st, fr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ep", "ds"])
    ap.add_argument("paths", nargs="+", help="ep: episode dirs; ds: one LeRobot dataset root")
    ap.add_argument("--episodes", default="", help="ds: comma list of episode indices")
    ap.add_argument("--n", type=int, default=10, help="ds: first N episodes when --episodes is not given")
    ap.add_argument("--views", default="", help="comma list (default: every video); the first one is the relative-lag reference")
    a = ap.parse_args()
    views = [v for v in a.views.split(",") if v] or None
    per = []
    if a.mode == "ep":
        for p in a.paths:
            st, fr = _raw_episode(Path(p).expanduser(), views)
            per.append(episode_signals(st, {v: fr[v] for v in (views or sorted(fr))}))
    else:
        root = Path(a.paths[0]).expanduser()
        idx = [int(x) for x in a.episodes.split(",") if x] or list(range(a.n))
        for k in idx:
            st, fr = _ds_episode(root, k, views)
            per.append(episode_signals(st, {v: fr[v] for v in (views or sorted(fr))}))
    print(json.dumps(summarize(per), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
