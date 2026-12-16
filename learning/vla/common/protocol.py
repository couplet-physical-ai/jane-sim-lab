"""vla-policy/1 wire format: constants, codec and validation shared by the bench client and every model server.

Spec: learning/vla/common/protocol.md. Pure numpy + msgpack (no torch, no sim), so a model box can import it alone:

    from learning.vla.common.protocol import pack, unpack, nd, from_nd, validate_result, PROTOCOL

Owner: vla-bench. Changes are additive; a breaking change is vla-policy/2.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = "vla-policy/1"
VIEWS = ("image.top", "image.wrist_left", "image.wrist_right")
# bench camera names behind each view (the cell's own cameras), centre-cropped to 16:10 and resized to IMAGE_SIZE
VIEW_CAMERAS = {"image.top": "top", "image.wrist_left": "wrist_l", "image.wrist_right": "wrist_r"}
IMAGE_SIZE = (416, 260)  # (width, height)
EXECUTOR_HZ = 30.0
STATE_KEYS = ("state.eef20", "state.joints14", "t")
EEF_DIM, JOINT_DIM = 20, 14
LATENCY_RATIO_MAX = 1.0 / 1.6  # p95 step round trip / executed chunk duration (BRIEF: 1.0 s per 1.6 s of control)
HEALTH_REQUIRED = ("protocol", "model", "checkpoint_id", "checkpoints", "code")


class ProtocolError(ValueError):
    """A message that breaks vla-policy/1 (shape, dtype, missing key)."""


class MalformedActions(ProtocolError):
    """A step reply whose actions are malformed (missing, wrong shape, non-finite). The bench re-runs the episode once;
    a second malformed reply on the same episode is scored as a policy exception (BAKEOFF.md §3, protocol.md)."""


# ---------------------------------------------------------------------------------------------------- codec
def nd(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"nd": str(a.dtype), "shape": list(a.shape), "data": a.tobytes()}


def from_nd(d: Any) -> np.ndarray:
    if isinstance(d, dict) and "nd" in d:
        return np.frombuffer(d["data"], dtype=np.dtype(d["nd"])).reshape(d["shape"])
    return np.asarray(d)


def encode(obj: Any) -> Any:
    """numpy arrays (anywhere in dicts/lists) -> nd maps; numpy scalars -> Python scalars."""
    if isinstance(obj, np.ndarray):
        return nd(obj)
    if isinstance(obj, dict):
        return {k: encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def decode(obj: Any) -> Any:
    """nd maps (anywhere) -> numpy arrays (read-only views of the message bytes)."""
    if isinstance(obj, dict):
        if "nd" in obj and "data" in obj and "shape" in obj:
            return from_nd(obj)
        return {k: decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode(v) for v in obj]
    return obj


def pack(msg: dict) -> bytes:
    import msgpack

    return msgpack.packb(encode(msg), use_bin_type=True)


def unpack(b: bytes) -> dict:
    import msgpack

    return decode(msgpack.unpackb(b, raw=False))


# ---------------------------------------------------------------------------------------------------- helpers
def divides_executor(hz: float) -> bool:
    """A rate the 30 Hz executor can run exactly (30, 15, 10, 7.5, 6, 5, ...)."""
    if hz <= 0:
        return False
    k = EXECUTOR_HZ / float(hz)
    return abs(k - round(k)) < 1e-6 and round(k) >= 1


def frames_per_row(hz: float) -> int:
    if not divides_executor(hz):
        raise ProtocolError(f"rate {hz} Hz does not divide the {EXECUTOR_HZ:g} Hz executor")
    return int(round(EXECUTOR_HZ / float(hz)))


def sha256_files(paths, n: int = 16) -> str:
    """Hash of the weights actually served (one file, or several in the given order: an index + its shards)."""
    h = hashlib.sha256()
    for p in [paths] if isinstance(paths, (str, Path)) else paths:
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
    return h.hexdigest()[:n]


def health_url(ws_url: str) -> str:
    """ws://host:port/ws[/<id>] -> http://host:port/health"""
    return ws_url.replace("wss://", "https://").replace("ws://", "http://").split("/ws", 1)[0] + "/health"


def checkpoint_of_url(ws_url: str) -> str | None:
    """The checkpoint id a ``/ws/<id>`` URL selects (None for the default ``/ws``)."""
    tail = ws_url.split("/ws", 1)[1] if "/ws" in ws_url else ""
    tail = tail.strip("/")
    return tail or None


# ---------------------------------------------------------------------------------------------------- validation
def validate_health(h: dict) -> list[str]:
    """Problems with a /health reply ([] = conformant)."""
    bad = [f"missing {k}" for k in HEALTH_REQUIRED if k not in h]
    if h.get("protocol") not in (None, PROTOCOL):
        bad.append(f"protocol {h.get('protocol')!r} != {PROTOCOL!r}")
    ck = h.get("checkpoints")
    if isinstance(ck, dict):
        if h.get("checkpoint_id") not in ck:
            bad.append("checkpoint_id not in checkpoints")
        for cid, info in ck.items():
            if not isinstance(info, dict) or not info.get("sha256"):
                bad.append(f"checkpoints[{cid!r}] has no sha256")
    elif "checkpoints" in h:
        bad.append("checkpoints must be a map {id: {sha256, ...}}")
    if isinstance(h.get("code"), dict) and not h["code"].get("commit"):
        bad.append("code.commit missing")
    return bad


def validate_opened(o: dict) -> dict:
    """Normalised session settings from an ``opened`` reply (raises ProtocolError)."""
    if not o.get("ok"):
        raise ProtocolError(f"open failed: {o.get('error')}")
    hist = int(o.get("history", 1))
    obs_hz = float(o.get("obs_hz", 15.0))
    act_hz = float(o.get("action_hz", 15.0))
    ex = int(o.get("execute_rows", 0) or 0)
    if hist < 1:
        raise ProtocolError(f"history {hist} < 1")
    frames_per_row(obs_hz)
    frames_per_row(act_hz)
    if ex < 0:
        raise ProtocolError(f"execute_rows {ex} < 0")
    return {"history": hist, "obs_hz": obs_hz, "action_hz": act_hz, "execute_rows": ex,
            "checkpoint_id": o.get("checkpoint_id"), "weights_sha256": o.get("weights_sha256"),
            "settings": o.get("settings") or {}}


def validate_result(r: dict, default_hz: float) -> tuple[str, np.ndarray, float]:
    """(action_space 'eef20' | 'joints14', rows float64 (N, D), action_hz) of a ``result`` reply (raises ProtocolError)."""
    if not r.get("ok"):
        raise ProtocolError(f"step failed: {r.get('error')}")
    if "actions" in r and r["actions"] is not None:
        space, a, d = "eef20", from_nd(r["actions"]), EEF_DIM
    elif "actions_joints14" in r and r["actions_joints14"] is not None:
        space, a, d = "joints14", from_nd(r["actions_joints14"]), JOINT_DIM
    else:
        raise MalformedActions("result has neither actions nor actions_joints14")
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != d or a.shape[0] < 1:
        raise MalformedActions(f"{space} rows must be (N>=1, {d}), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise MalformedActions(f"{space} rows contain non-finite values")
    hz = float(r.get("action_hz") or default_hz)
    frames_per_row(hz)
    return space, a, hz


def validate_obs(obs: dict, history: int) -> list[str]:
    """Problems with a step ``obs`` (used by the server skeleton to fail loudly on a bench bug)."""
    bad = []
    w, h = IMAGE_SIZE
    for k in VIEWS:
        a = obs.get(k)
        if a is None:
            bad.append(f"missing {k}")
        elif a.dtype != np.uint8 or a.shape != (history, h, w, 3):
            bad.append(f"{k} {a.dtype} {a.shape} != uint8 {(history, h, w, 3)}")
    for k, d in (("state.eef20", EEF_DIM), ("state.joints14", JOINT_DIM)):
        a = obs.get(k)
        if a is None or a.shape != (history, d):
            bad.append(f"{k} shape {None if a is None else a.shape} != {(history, d)}")
    return bad


def latency_ratio(rtt_s: list[float], execute_rows: int, action_hz: float, rows: int) -> dict:
    """The latency gate: p50/p95 round trip and p95 / executed chunk duration (<= LATENCY_RATIO_MAX passes)."""
    x = np.asarray(sorted(rtt_s), float)
    if not len(x):
        return {"n": 0}
    n_exec = execute_rows or rows
    dur = n_exec / float(action_hz)
    p95 = float(np.percentile(x, 95))
    return {"n": int(len(x)), "p50_s": round(float(np.percentile(x, 50)), 4), "p95_s": round(p95, 4),
            "max_s": round(float(x[-1]), 4), "executed_rows": int(n_exec), "chunk_s": round(dur, 4),
            "ratio_p95": round(p95 / dur, 4) if dur > 0 else math.inf,
            "pass": bool(dur > 0 and p95 / dur <= LATENCY_RATIO_MAX + 1e-9)}
