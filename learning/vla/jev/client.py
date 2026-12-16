"""TypeSafe Jev (System One) client for the Scripted + Jev paradigm: stdlib only (the Isaac python has no httpx).

One keep-alive HTTPS connection per client, JSON body with base64 image assets (docs.typesafe.ai/images: images need
the ``TypeSafe-Danger-Zone-Images: true`` header; each side 280..1568 px). The key comes from the environment
(``TYPESAFE_API_KEY``), never from disk in the repo, and is never logged. Any error or timeout fails OPEN: the caller
gets ``None`` and the mainline continues (a supervisor that cannot see must not stop the robot).

``AsyncJev`` runs one request at a time on a worker thread so the 30 Hz executor never blocks on the network.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import ssl
import threading
import time
import uuid

HOST = "api.typesafe.ai"
PATH = "/v1/systemone"
MODEL = os.environ.get("JEV_MODEL", "jev-latest")
TIMEOUT_S = float(os.environ.get("JEV_TIMEOUT_S", "4.0"))
MIN_SIDE, MAX_SIDE = 280, 1568


def jpeg_asset(rgb, *, max_side: int = 640, quality: int = 85) -> dict:
    """HxWx3 uint8 -> a System One image asset (JPEG, base64). Upscaled / padded to the API's 280 px minimum side."""
    import numpy as np
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3]).astype("uint8"))
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    if min(w, h) * s < MIN_SIDE:  # small camera (416x260): scale up so the short side is 280
        s = MIN_SIDE / min(w, h)
    if s != 1.0:
        im = im.resize((max(MIN_SIDE, int(round(w * s))), max(MIN_SIDE, int(round(h * s)))), Image.BILINEAR)
    b = io.BytesIO()
    im.convert("RGB").save(b, "JPEG", quality=quality)
    return {"type": "image", "format": "jpg", "data_base64": base64.b64encode(b.getvalue()).decode("ascii")}


def new_ref(name: str) -> str:
    return f"{uuid.uuid4().hex[:12]}-{name}"


class Jev:
    def __init__(self, api_key: str | None = None, model: str = MODEL, timeout_s: float = TIMEOUT_S):
        self.key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        self.model, self.timeout_s = model, timeout_s
        self._conn: http.client.HTTPSConnection | None = None
        self.calls, self.errors = 0, 0

    @property
    def configured(self) -> bool:
        return bool(self.key)

    def _c(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(HOST, timeout=self.timeout_s, context=ssl.create_default_context())
        return self._conn

    def ask(self, state: dict, questions: dict, assets: dict | None = None) -> dict:
        """-> {"ok", "answers", "latency_ms", "usage", "model", "error"}; never raises."""
        t0 = time.perf_counter()
        if not self.configured:
            return {"ok": False, "error": "not_configured", "latency_ms": 0.0}
        body = {"model": self.model, "state": state, "questions": questions}
        hdr = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "exowatt-vla-jev/0.1"}
        if assets:
            body["assets"] = assets
            hdr["TypeSafe-Danger-Zone-Images"] = "true"
        data = json.dumps(body).encode()
        self.calls += 1
        for attempt in (0, 1):  # one reconnect on a stale keep-alive socket
            try:
                c = self._c()
                c.request("POST", PATH, body=data, headers=hdr)
                r = c.getresponse()
                raw = r.read()
                lat = (time.perf_counter() - t0) * 1000.0
                if r.status != 200:
                    self.errors += 1
                    return {"ok": False, "error": f"http_{r.status}: {raw[:300].decode('utf-8', 'replace')}", "latency_ms": lat}
                p = json.loads(raw)
                return {"ok": True, "answers": p.get("answers") or {}, "usage": p.get("usage") or {}, "model": p.get("model"),
                        "latency_ms": lat}
            except Exception as e:  # noqa: BLE001 - fail open
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._conn = None
                if attempt == 1 or (time.perf_counter() - t0) > self.timeout_s:
                    self.errors += 1
                    return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "latency_ms": (time.perf_counter() - t0) * 1000.0}
        return {"ok": False, "error": "unreachable", "latency_ms": (time.perf_counter() - t0) * 1000.0}


class AsyncJev:
    """One in-flight request at a time on a daemon thread. submit() returns False if one is still running."""

    def __init__(self, jev: Jev):
        self.jev = jev
        self._lock = threading.Lock()
        self._busy = False
        self._done: list = []

    def busy(self) -> bool:
        return self._busy

    def submit(self, tag: dict, state: dict, questions: dict, assets: dict | None = None) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        def work():
            res = self.jev.ask(state, questions, assets)
            with self._lock:
                self._done.append((tag, res))
                self._busy = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def poll(self) -> list:
        with self._lock:
            out, self._done = self._done, []
        return out

    def wait(self, timeout_s: float) -> None:
        t_end = time.monotonic() + timeout_s
        while self._busy and time.monotonic() < t_end:
            time.sleep(0.01)
