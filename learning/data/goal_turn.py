"""The expert's nearest-turn goal rule, recorded per episode (record_ep, labday_rec, DAgger) like ``sim_joints``.

``goal_turn_rule``: lab_autonomy.planner.GOAL_TURN_RULE as the episode process runs it (None if its lab_autonomy has no
such rule). ``goal_turn_engaged``: how many of the scripted routine's joint goals the rule changed in this episode (0 on
a normal teacher run, > 0 after a take-over from a wound arm joint; None without the rule): the routine object's
``goal_turn_notes`` (every engagement, kept apart from its events, which run() resets: a DAgger take-over backs off
and then re-enters run()), else its ``goal_nearest_turn`` notes in ``events``. The aggregators carry both into the
datasets' episode meta."""
from __future__ import annotations

GOAL_TURN_EVENT = "goal_nearest_turn"  # lab_autonomy.planner.GOAL_TURN_EVENT


def goal_turn_fields(events, notes=None) -> dict:
    try:
        from lab_autonomy import planner as PL

        rule, ev = dict(PL.GOAL_TURN_RULE), getattr(PL, "GOAL_TURN_EVENT", GOAL_TURN_EVENT)
    except Exception:  # noqa: BLE001 - an older lab_autonomy: no rule
        return {"goal_turn_rule": None, "goal_turn_engaged": None}
    n = sum(1 for e in (events or []) if isinstance(e, dict) and e.get("event") == ev)
    return {"goal_turn_rule": rule, "goal_turn_engaged": n if notes is None else max(n, len(notes))}
