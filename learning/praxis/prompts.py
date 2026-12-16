"""Praxis-1 prompts per lab task (Runway caption form: "Pick up the X from Y, then place it in Z", no
trailing period). Training (convert/dataset) and serving (policy.py, praxis-eval) use THIS table.

Subtask captions follow praxis-data's ``meta/subtasks.jsonl`` (one instruction per step: the model
handles single steps better than multi-step prompts).
"""

PROMPTS: dict[str, str] = {
    # T1
    "P4a": "Pick up the white ball from the dish, then place the ball in the alumina boat",
    # T2 (agreed with praxis-data 2026-11-13; = learning/data randomize.TASKS)
    "P1": "Pick up a white ball from the carton, turn it in front of the other wrist camera, then place the ball in the dish",
    "P2": "Open the balance door, place the white ball from the dish on the balance pan, then put it back in the dish and close the door",
    "P7": "Open the balance door, place the white ball from the dish on the balance pan, then put it back in the dish and close the door",
    # T3
    "P4b": "Open the furnace door, then place the alumina boat in the furnace",
    "P4c": "Push the alumina boat into the furnace, close the furnace door, then switch the furnace on",
    "P5": "Open the furnace door, take the alumina boat out of the furnace, then place it on the bench",
    "P6": "Pick up the thermocouple probe, touch it to the white ball in the dish, then put the probe back",
}

SUBTASKS: dict[str, list[str]] = {
    "P4a": [
        "Pick up the white ball from the dish",
        "Place the ball in the alumina boat",
        "Move the arm back",
    ],
    "P1": ["Pick up a white ball from the carton", "Turn the ball in front of the other wrist camera",
           "Place the ball in the dish", "Move the arms back"],
    "P2": ["Open the door of the balance", "Pick up the white ball from the dish", "Place the ball on the balance pan",
           "Move the arms back", "Pick up the ball from the balance pan", "Place the ball in the dish",
           "Close the door of the balance", "Move the arms back"],
    "P4b": ["Open the furnace door", "Pick up the alumina boat", "Place the alumina boat in the furnace",
            "Move the arm back"],
    "P4c": ["Push the alumina boat into the furnace", "Close the furnace door", "Switch the furnace on",
            "Move the arms back"],
    "P5": ["Open the furnace door", "Pull the alumina boat to the front of the furnace", "Place the alumina boat on the bench",
           "Move the arm back"],
    "P6": ["Pick up the thermocouple probe", "Touch the probe to the white ball", "Put the probe back in its clip",
           "Move the arm back"],
}
SUBTASKS["P7"] = list(SUBTASKS["P2"])

TIERS: dict[str, list[str]] = {"T1": ["P4a"], "T2": ["P1", "P2", "P7"], "T3": ["P4b", "P4c", "P5", "P6", "P3"]}


def prompt(task: str) -> str:
    try:
        return PROMPTS[task]
    except KeyError:
        raise KeyError(f"no Praxis prompt for task {task!r} yet (have {sorted(PROMPTS)})") from None
