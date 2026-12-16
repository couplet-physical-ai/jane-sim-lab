"""Era-2 render looks in the lanes' server (jane-hegemon D99, family 2; worker era2-p-kit): RENDER ONLY.

A kit task stage that pours a liquid asks for era2-p-look's canaried liquid surface (tools/isaac/era2_particles/
look_surface.LiquidSurface: a per-render GPU marching-cubes mesh of the PBD particles) by a root-layer key:

    customLayerData = { string "exowatt:era2_look" = "<the ERA2_LOOK JSON: points, mesh, surface settings, material>" }

Gate: without the key (every lineage-8 stage, every other kit stage) the plugin does nothing at all: no import of
look_surface, no prim, no op, no wrapper on backend.render. With it, the plugin is exactly serve_look.py's (the setup
the canary passed): it wraps backend.render and remeshes after physics stepped. Physics is untouched; nothing here
clamps or limits anything.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("lab_robots.era2_look")
KEY = "exowatt:era2_look"
TOOLS = Path(__file__).resolve().parents[2] / "tools" / "isaac" / "era2_particles"


def stage_look_cfg(stage) -> dict | None:
    """The look config a stage asks for (its root layer's customLayerData key), or None."""
    raw = stage.GetRootLayer().customLayerData.get(KEY)
    if not raw:
        return None
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


class Era2LookPlugin:
    """openyam-bench server plugin: LiquidSurface when the opened stage asks for it; a no-op otherwise."""

    def __init__(self):
        self.inner = None

    def start(self, server) -> None:
        try:
            stage = server.backend.stage
        except AttributeError:   # a non-Isaac backend: no stage, no look
            return
        cfg = stage_look_cfg(stage) if stage is not None else None
        if not cfg:
            return
        if str(TOOLS) not in sys.path:
            sys.path.insert(0, str(TOOLS))
        from look_surface import LiquidSurface, load_cfg   # noqa: PLC0415

        self.inner = LiquidSurface(load_cfg(json.dumps(cfg)))
        self.inner.start(server)
        log.info("era2 look: liquid surface on %s (%s)", cfg.get("points"), cfg.get("mesh"))

    def on_tick(self, server, state, commands) -> None:
        if self.inner is not None:
            self.inner.on_tick(server, state, commands)

    def close(self) -> None:
        if self.inner is not None and hasattr(self.inner, "close"):
            self.inner.close()
