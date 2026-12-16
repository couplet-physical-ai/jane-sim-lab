"""Render looks a lab server can be asked for (render only; jane-hegemon era2-render, D99 note 20).

A look is a fixed set of Kit render settings with a physical reason, applied by robots/tools/serve_lab.py right after
the stage's own renderSettings (and LAB_FSTOP). It is asked for by the episode, never on by default:

- env `LAB_RENDER_LOOK=<name>` (an episode's params.server.env: the P4a cells and their controls), or
- the stage root's customLayerData `"exowatt:render_look" = "<name>"` (a composed episode stage).

Neither set: nothing changes (the server renders exactly as before). An unknown name fails loudly.

Looks:
- `sensor-linear-v1`: the camera's response is the sensor's, not a film curve. lab-world's renderSettings tone-map
  every camera with Kit's ACES filmic operator (`rtx:post:tonemap:op` 6): it lifts middle grey by about 0.6 stop and
  rolls highlights off (scene-linear 1.0 -> 8-bit 233, 2.0 -> 247, 7 -> 255), so almost nothing ever clips. A CMOS
  sensor (the cameras' Sony IMX678: 12-bit linear ADC) is linear up to saturation and clips there; the camera's
  processing curve (sRGB, true black, hard white) is applied afterwards by the jane-hegemon camera model
  (veil/camera3.py). This look sets the tone operator to linear (op 1): the frame is the exposed scene-linear light,
  clipped at 1 and sRGB-encoded (checked on the lab's P4a stage: the 8-bit frame equals sRGB(clip(HdrColor)) within
  0.8 DN). Exposure, white point, light transport and everything else stay the stage's. Measured on real footage of
  the same camera kit: clipped pixels per near-white pixel 0.41-0.67 (top) against 0.15-0.25 on ACES renders
  (jane-hegemon lineages/lineage-10/render.md).
"""
from __future__ import annotations

import os

LOOKS: dict[str, dict[str, object]] = {
    "sensor-linear-v1": {"/rtx/post/tonemap/op": 1},
}
ENV = "LAB_RENDER_LOOK"
STAGE_KEY = "exowatt:render_look"


def requested(root_custom_layer_data: dict | None, environ: dict | None = None) -> str | None:
    """The look the episode asks for: the env first, else the stage root's customLayerData; None = no look."""
    env = os.environ if environ is None else environ
    name = (env.get(ENV) or "").strip() or str((root_custom_layer_data or {}).get(STAGE_KEY) or "").strip()
    return name or None


def settings(name: str | None) -> dict[str, object]:
    """Carb settings of a look ({} for none); an unknown look raises (never a silent default)."""
    if not name:
        return {}
    if name not in LOOKS:
        raise ValueError(f"unknown render look {name!r} (known: {sorted(LOOKS)})")
    return dict(LOOKS[name])
