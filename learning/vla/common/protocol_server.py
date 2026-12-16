"""Server skeleton for vla-policy/1 (spec: learning/vla/common/protocol.md). A model thread subclasses ``Model`` and
calls ``serve``; this file owns the transport, /health, checkpoint routing, the GPU lock and error replies, so every
candidate speaks the protocol the same way.

    from learning.vla.common.protocol_server import Model, serve

    class MyModel(Model):
        model = "my-vla"; history = 1; obs_hz = 15.0; action_hz = 15.0; execute_rows = 0
        def load(self, args):            # weights -> GPU; fill self.checkpoints = {id: {"sha256": ..., "path": ...}}
            ...
        def activate(self, cid):          # optional: switch the served checkpoint (adapter bank)
            ...
        def open(self, msg):              # a new episode (msg: prompt, subtasks, seed, task_id, episode)
            ...
        def infer(self, obs, msg):        # obs: numpy arrays as in "step"; return {"actions": (N,20)} or
            ...                           # {"actions_joints14": (N,14)}, optional "subtask", "timing"

    serve(MyModel(), port=8000, checkpoint_id="my-r1", code={"repo": "...", "commit": "..."})

``python -m learning.vla.common.protocol_server --demo hold`` runs a reference server (holds the start pose; or
``--demo replay --episode <parquet>`` replays an episode's eef20 actions open-loop, aligned by time) used by the
bench's own harness checks and as a template.

Requires fastapi + uvicorn + msgpack (as learning/praxis/bridge.py). Session state lives in one ``Session`` object
per socket (``self.session`` inside ``open`` / ``infer``), so a model may keep per-episode memory there.
"""
# (no "from __future__ import annotations": FastAPI must resolve the WebSocket annotations of the local handlers)

import argparse
import asyncio
import os
import platform
import time
import traceback
from typing import Any

import numpy as np

from .protocol import PROTOCOL, ProtocolError, frames_per_row, pack, unpack, validate_obs


class Session:
    """Per-socket episode state (a model may stash anything on it)."""

    def __init__(self, cid: str):
        self.cid = cid
        self.open_msg: dict | None = None
        self.calls = 0
        self.data: dict = {}


class Model:
    """Override ``load``, ``open``, ``infer`` (and ``activate`` for several checkpoints)."""

    model = "unnamed"
    license = "unknown"
    history = 1
    obs_hz = 15.0
    action_hz = 15.0
    execute_rows = 0  # 0 = execute every returned row
    checkpoints: dict = {}
    settings: dict = {}

    def load(self, args) -> None:  # noqa: B027 - optional
        pass

    def activate(self, cid: str) -> None:
        if cid not in self.checkpoints:
            raise KeyError(f"unknown checkpoint {cid!r}; have {sorted(self.checkpoints)}")

    def open(self, msg: dict) -> dict | None:  # noqa: B027 - optional
        """Return optional overrides for the ``opened`` reply (history, obs_hz, action_hz, execute_rows, settings)."""
        return None

    def infer(self, obs: dict, msg: dict) -> dict:
        raise NotImplementedError

    # set by serve() before open/infer
    session: Session | None = None


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def build_app(m: Model, checkpoint_id: str, code: dict, extra_health: dict | None = None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    app = FastAPI()
    gpu = asyncio.Lock()
    state = {"busy": False, "calls": 0, "active": checkpoint_id, "t_start": time.time()}
    gpu_name = _gpu_name()

    def health() -> dict:
        ck = m.checkpoints
        return {"protocol": PROTOCOL, "model": m.model, "license": m.license, "checkpoint_id": checkpoint_id,
                "checkpoints": ck, "active": state["active"], "adapter_sha256": (ck.get(state["active"]) or {}).get("sha256"),
                "code": code, "gpu": gpu_name, "busy": state["busy"], "calls": state["calls"], "host": platform.node(),
                "history": m.history, "obs_hz": m.obs_hz, "action_hz": m.action_hz, "execute_rows": m.execute_rows,
                "settings": m.settings, "uptime_s": round(time.time() - state["t_start"], 1), **(extra_health or {})}

    @app.get("/health")
    async def _health():
        return JSONResponse(health())

    @app.websocket("/ws")
    async def ws_default(socket: WebSocket):
        await serve_socket(socket, checkpoint_id)

    @app.websocket("/ws/{cid}")
    async def ws_ckpt(socket: WebSocket, cid: str):
        await serve_socket(socket, cid)

    def _activate(cid: str) -> None:
        if state["active"] != cid:
            m.activate(cid)
            state["active"] = cid

    async def serve_socket(socket, cid: str):
        await socket.accept()
        loop = asyncio.get_running_loop()
        if cid not in m.checkpoints:  # answer the first message with the error, then close: never a fallback
            try:
                await socket.receive_bytes()
                await socket.send_bytes(pack({"ok": False, "error": f"KeyError: unknown checkpoint {cid!r}; have {sorted(m.checkpoints)}"}))
                await socket.close(code=1008)
            except WebSocketDisconnect:
                pass
            return
        sess = Session(cid)
        sha = (m.checkpoints.get(cid) or {}).get("sha256")
        try:
            while True:
                raw = await socket.receive_bytes()
                op = None
                try:
                    msg = unpack(raw)
                    op = msg.get("op")
                    if op == "open":
                        async with gpu:
                            def _open():
                                _activate(cid)
                                m.session = sess
                                return m.open(msg) or {}
                            ov = await loop.run_in_executor(None, _open)
                        sess.open_msg, sess.calls = msg, 0
                        out = {"ok": True, "op": "opened", "protocol": PROTOCOL, "checkpoint_id": cid, "weights_sha256": sha,
                               "history": int(ov.get("history", m.history)), "obs_hz": float(ov.get("obs_hz", m.obs_hz)),
                               "action_hz": float(ov.get("action_hz", m.action_hz)),
                               "execute_rows": int(ov.get("execute_rows", m.execute_rows)), "settings": ov.get("settings", m.settings)}
                        frames_per_row(out["obs_hz"])
                        frames_per_row(out["action_hz"])
                        sess.data["history"] = out["history"]
                    elif op == "step":
                        if sess.open_msg is None:
                            raise RuntimeError("open a session first")
                        obs = msg.get("obs") or {}
                        bad = validate_obs(obs, int(sess.data.get("history", m.history)))
                        if bad:
                            raise ProtocolError("; ".join(bad))
                        async with gpu:
                            state["busy"] = True
                            try:
                                def _infer():
                                    _activate(cid)
                                    m.session = sess
                                    t0 = time.perf_counter()
                                    r = m.infer(obs, msg) or {}
                                    return r, time.perf_counter() - t0
                                r, dt = await loop.run_in_executor(None, _infer)
                            finally:
                                state["busy"] = False
                        sess.calls += 1
                        state["calls"] += 1
                        out = {"ok": True, "op": "result", "checkpoint_id": cid, "weights_sha256": sha,
                               "action_hz": float(r.get("action_hz", m.action_hz)), "call": sess.calls}
                        for k in ("actions", "actions_joints14"):
                            if r.get(k) is not None:
                                out[k] = np.asarray(r[k], dtype=np.float32)
                        if r.get("subtask") is not None:
                            out["subtask"] = str(r["subtask"])
                        out["timing"] = {"infer_s": round(dt, 4), **(r.get("timing") or {})}
                        for k, v in r.items():  # model extras (e.g. "debug"), never overriding protocol keys
                            if k not in out and k not in ("actions", "actions_joints14"):
                                out[k] = v
                    elif op == "close":
                        out = {"ok": True, "op": "closed"}
                    elif op == "health":
                        out = {"ok": True, "op": "health", **health()}
                    else:
                        raise ValueError(f"unknown op {op!r}")
                except Exception as e:  # noqa: BLE001 - report, keep the socket
                    out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                    print(f"[vla-server] {op} error: {traceback.format_exc()[-2000:]}", flush=True)
                await socket.send_bytes(pack(out))
                if op == "close":
                    break
        except WebSocketDisconnect:
            pass

    return app


def serve(m: Model, *, port: int = 8000, host: str = "0.0.0.0", checkpoint_id: str | None = None, code: dict | None = None,
          extra_health: dict | None = None, args: Any = None) -> None:
    import uvicorn

    m.load(args)
    cid = checkpoint_id or next(iter(m.checkpoints), None)
    if cid is None or cid not in m.checkpoints:
        raise SystemExit(f"checkpoint_id {cid!r} not in model.checkpoints {sorted(m.checkpoints)}")
    m.activate(cid)
    app = build_app(m, cid, code or {"repo": None, "commit": os.environ.get("VLA_CODE_COMMIT")}, extra_health)
    print(f"[vla-server] {m.model} {cid} on {host}:{port} ({PROTOCOL})", flush=True)
    uvicorn.run(app, host=host, port=port, ws_max_size=512 * 1024 * 1024, log_level="warning")


# ---------------------------------------------------------------------------------------------------- reference models
class HoldModel(Model):
    """Holds the start pose: returns the newest observed eef20 (absolute) for ``rows`` rows. The bench's harness check
    and a floor baseline; identical to the old ``hold`` policy but through the protocol."""

    model = "hold"
    license = "n/a"

    def __init__(self, rows: int = 24, hz: float = 15.0, space: str = "eef20"):
        self.rows, self.action_hz, self.space = rows, hz, space
        self.checkpoints = {"hold": {"sha256": "0" * 16, "path": None}}

    def infer(self, obs, msg):
        if self.space == "joints14":
            q = np.asarray(obs["state.joints14"][-1], np.float32)
            return {"actions_joints14": np.tile(q, (self.rows, 1))}
        e = np.asarray(obs["state.eef20"][-1], np.float32)
        return {"actions": np.tile(e, (self.rows, 1)), "subtask": msg.get("subtask")}


class ReplayModel(Model):
    """Replays a recorded episode's commanded eef20 rows open-loop by the request's ``time_s`` (Gate-0 plumbing check:
    the replay must reproduce the demo when the sim matches; it is NOT a policy). ``--episode`` is a .npz with
    ``eef20`` (T,20) commanded rows at ``hz``."""

    model = "replay"
    license = "n/a"

    def __init__(self, path: str, hz: float = 15.0, rows: int = 24):
        z = np.load(path)
        self.rows_all = np.asarray(z["eef20"], np.float32)
        self.action_hz, self.rows = hz, rows
        self.checkpoints = {"replay": {"sha256": "1" * 16, "path": path}}

    def infer(self, obs, msg):
        k = int(round(float(msg.get("time_s", 0.0)) * self.action_hz))
        idx = np.clip(np.arange(k + 1, k + 1 + self.rows), 0, len(self.rows_all) - 1)
        return {"actions": self.rows_all[idx]}


class WindModel(Model):
    """Harness check (BAKEOFF A20): holds the first observed joints and winds one arm joint by ``time_s``: 0 -> 5 rad in
    the first 4 s, 5 -> 9 rad over the next 4 s (1 rad/s), holds 9 rad for 2 s, back to 5 rad over 4 s, then holds."""

    model = "wind"
    license = "n/a"

    def __init__(self, rows: int = 24, hz: float = 15.0, joint: int = 5):
        self.rows, self.action_hz, self.joint = rows, hz, joint
        self.checkpoints = {"wind": {"sha256": "2" * 16, "path": None}}
        self.q0 = None

    def open(self, msg):
        self.q0 = None

    @staticmethod
    def angle(t: float) -> float:
        if t < 4.0:
            return 5.0 * t / 4.0
        if t < 8.0:
            return 5.0 + (t - 4.0)
        if t < 10.0:
            return 9.0
        if t < 14.0:
            return 9.0 - (t - 10.0)
        return 5.0

    def infer(self, obs, msg):
        if self.q0 is None:
            self.q0 = np.asarray(obs["state.joints14"][-1], np.float32).copy()
        t0 = float(msg.get("time_s", 0.0))
        rows = np.tile(self.q0, (self.rows, 1))
        for i in range(self.rows):
            rows[i, self.joint] = self.q0[self.joint] + self.angle(t0 + (i + 1) / self.action_hz)
        return {"actions_joints14": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", choices=["hold", "replay", "wind"], default="hold")
    ap.add_argument("--space", choices=["eef20", "joints14"], default="eef20")
    ap.add_argument("--episode", default=None)
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--delay-s", type=float, default=0.0, help="sleep per step (latency-gate self test)")
    a = ap.parse_args()
    m = (HoldModel(a.rows, a.hz, a.space) if a.demo == "hold" else WindModel(a.rows, a.hz) if a.demo == "wind"
         else ReplayModel(a.episode, a.hz, a.rows))
    if a.delay_s:
        inner = m.infer

        def slow(obs, msg):
            time.sleep(a.delay_s)
            return inner(obs, msg)

        m.infer = slow
    serve(m, port=a.port, code={"repo": "physical-ai-lab", "commit": os.environ.get("VLA_CODE_COMMIT", "dev")})


if __name__ == "__main__":
    main()
