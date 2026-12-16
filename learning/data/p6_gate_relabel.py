#!/usr/bin/env python3
"""P6 TC-reader gate, applied to P6 episodes recorded before it (2026-11-14 ~03:10Z, overseer: the reader is a station,
gated at 3 mm like the MP-1 and its bench). Such an episode carries the reader's shift in
``station_shift_info_mm.tc_reader``; this moves it into ``machine_shift_mm``, recomputes ``machine_ok`` and
``is_episode_successful`` with the same rule record_ep.py now uses, and notes the relabel in the episode. Episodes
already recorded with the gate (``tc_reader`` in ``machine_shift_mm``) are left alone. Idempotent.

    python learning/data/p6_gate_relabel.py ~/praxis-data/eps/P6 [--dry-run]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("eps", type=Path)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
for f in sorted(a.eps.expanduser().glob("P6_s*/episode.json")):
    e = json.loads(f.read_text())
    sh = dict(e.get("machine_shift_mm") or {})
    info = dict(e.get("station_shift_info_mm") or {})
    if "tc_reader" in sh or "tc_reader" not in info:
        continue
    mx = float(e.get("max_machine_shift_mm") or 3.0)
    sh["tc_reader"] = info.pop("tc_reader")
    machine_ok = all(v is not None and float(v) <= mx for v in sh.values())
    was = e["is_episode_successful"]
    now = bool(was and machine_ok)
    e["machine_shift_mm"], e["machine_ok"], e["is_episode_successful"] = sh, machine_ok, now
    if info:
        e["station_shift_info_mm"] = info
    else:
        e.pop("station_shift_info_mm", None)
    e["relabel"] = {"what": "P6 TC-reader gate (tc_reader moved into machine_shift_mm, <= max_machine_shift_mm)",
                    "when": "2026-11-14", "was_successful": was, "now_successful": now}
    print(f"{f.parent.name}: reader {sh['tc_reader']} mm -> machine_ok {machine_ok}, successful {was} -> {now}")
    if not a.dry_run:
        f.write_text(json.dumps(e, indent=1, default=float))
