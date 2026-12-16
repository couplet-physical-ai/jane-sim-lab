"""The one success rule every policy is scored on (BAKEOFF A8, overseer 2026-11-15): the referee's ground truth.

    from learning.eval import referee as RF
    RF.success(row), RF.strict(row), RF.self_check_miss(row), RF.failure_mode(row)

- success = GT success (P4a: the ball at rest in the boat; T2/T3: tasks.judge's GT AND setup_ok AND machine_ok) for
  every policy: candidates, Praxis and the scripted teacher alike. Whatever really happened in the episode (a retry, an
  abort, a worse station drift after the teacher's own miss) is already in the GT and the station drift.
- strict = success AND station_ok (the station drift gate), for every policy.
- The scripted routine's own verdict (``success_robot``) is never part of the score. When the teacher's self-check
  says no while GT says success, the row is a GT success and is counted in the disclosed column ``self_check_miss``
  (the old ``robot_verify_miss`` mode).

Rows written by episode.py since A8 carry ``success_referee`` / ``success_referee_strict``; older rows are recomputed
from their fields here (for learned rows that equals their ``success`` / ``success_strict`` by construction).
"""
from __future__ import annotations


def success(r: dict) -> bool:
    if "success_referee" in r:
        return bool(r["success_referee"])
    if r.get("policy") != "scripted":
        return bool(r.get("success"))
    return bool(r.get("success_gt") is True and r.get("setup_ok", True) is not False and r.get("machine_ok", True) is not False)


def strict(r: dict) -> bool:
    if "success_referee_strict" in r:
        return bool(r["success_referee_strict"])
    if r.get("policy") != "scripted":
        return bool(r.get("success_strict"))
    return success(r) and r.get("station_ok", True) is not False


def self_check_miss(r: dict) -> bool:
    """The scripted teacher's own verdict said no on a GT success (disclosed, never scored)."""
    return r.get("policy") == "scripted" and success(r) and r.get("success_robot") is False


def failure_mode(r: dict) -> str:
    if success(r):
        return "success" if strict(r) else "station_disturbed"
    return str(r.get("failure_mode") or "")


def fields(r: dict) -> dict:
    """The referee columns for a result row (episode.py writes them)."""
    return {"success_referee": success(r), "success_referee_strict": strict(r), "self_check_miss": self_check_miss(r),
            "failure_mode_referee": failure_mode(r)}
