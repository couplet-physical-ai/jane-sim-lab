"""chaos v2 server plugins, installed by learning/eval/serve_eval.py into every eval server (passive until called).

Each family keeps its ops in its own module ``ops_<family>.py`` exposing ``PLUGINS = [cls, ...]`` (an openyam-bench
server plugin: ``start(server)`` registers ``server.extra_ops["chaos.<op>"]``, ``on_tick(server, state, commands)``
runs every physics tick (240 Hz) - e.g. to drive a kinematic body along its trajectory - and ``close()``). This module
only collects them, so the family workers never edit the same file.

Rules: ops change the WORLD (props, lights, an external body, camera images at the source), never the robot model or
its controller limits (NO limits / clamps / damping added; BRIEF). Every op must be deterministic given its arguments.
"""
from __future__ import annotations

import importlib

FAMILY_OPS = ("ops_hand", "ops_sensing", "ops_scene", "ops_temporal")
PLUGINS: list = []

for _m in FAMILY_OPS:
    try:
        _mod = importlib.import_module(f"{__package__}.{_m}")
    except ModuleNotFoundError as _e:
        if _e.name != f"{__package__}.{_m}":
            raise
        continue
    PLUGINS.extend(getattr(_mod, "PLUGINS", []))
