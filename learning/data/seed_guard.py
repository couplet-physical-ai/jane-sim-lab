"""Recording-seed guard (vla-data, overseer 2026-11-15): no recording seed may coincide with a frozen eval seed.

Every recorder (``worker.py``, ``record_ep.py``, ``labday_rec``, ``dagger``, chaos-DR) and every dataset build
(``aggregate.py``, ``learning/vla/common/build_bakeoff.py``) calls :func:`check` / :func:`refusal`. Frozen eval seeds:

* the hold-out (``randomize.HOLDOUT_SEEDS`` 900000-900999 incl. ``learning/data/holdout/*.json`` 900000-900049 and
  chaos v2's validity dev seeds 900020-900049),
* chaos v2 suite 910000-910191, lab day 920000-920309, and the rest of vla-bench's reserved 900000-939999,
* any seed listed in ``learning/data/holdout/*.json`` (wherever it lies).

Recording seeds are 1000-899999 (production) or 0-999 (dev pipeline tests, never published: ``build_bakeoff`` refuses
them). Nothing here limits the robot or the sim; it only refuses seeds.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

HOLDOUT_DIR = Path(__file__).resolve().parent / "holdout"

#: (lo, hi, what): frozen eval ranges, all inside RESERVED
FROZEN_EVAL = (
    (900000, 900049, "hold-out sets + chaos v2 validity dev seeds"),
    (910000, 910191, "chaos v2 suite"),
    (920000, 920309, "lab day (frozen chains)"),
)
RESERVED = (900000, 939999)  # vla-bench: hold-out, chaos v2, lab day, spare / film
DEV = (0, 999)


@lru_cache(maxsize=1)
def holdout_file_seeds() -> frozenset[int]:
    s: set[int] = set()
    for p in sorted(HOLDOUT_DIR.glob("*.json")):
        s |= {int(e["seed"]) for e in json.loads(p.read_text())["episodes"]}
    return frozenset(s)


def refusal(seed: int, *, dev_ok: bool = True) -> str | None:
    """Why ``seed`` may not be recorded / published (None = allowed). ``dev_ok``: dev seeds 0-999 allowed (recorders'
    pipeline tests); dataset builds pass ``dev_ok=False``."""
    seed = int(seed)
    for lo, hi, what in FROZEN_EVAL:
        if lo <= seed <= hi:
            return f"seed {seed} is a frozen eval seed ({what}, {lo}-{hi})"
    if seed in holdout_file_seeds():
        return f"seed {seed} is in learning/data/holdout/*.json"
    if RESERVED[0] <= seed <= RESERVED[1]:
        return f"seed {seed} is in vla-bench's reserved {RESERVED[0]}-{RESERVED[1]}"
    if seed >= 900000:
        return f"seed {seed} >= 900000 (recording seeds are 1000-899999)"
    if seed < 0:
        return f"seed {seed} < 0"
    if DEV[0] <= seed <= DEV[1] and not dev_ok:
        return f"seed {seed} is a dev seed (0-999): never published"
    return None


def check(seed: int, *, dev_ok: bool = True) -> None:
    """Raise ``ValueError`` if ``seed`` may not be recorded (see :func:`refusal`)."""
    why = refusal(seed, dev_ok=dev_ok)
    if why:
        raise ValueError(f"REFUSED (seed_guard): {why}")
