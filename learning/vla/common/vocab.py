"""Task prompts and the ONE subtask vocabulary shared by every bake-off model and dataset (vla-data).

* ``TASK_PROMPTS``: the episode-level instruction per task id, identical to ``learning/praxis/prompts.py`` and
  ``learning/data/randomize.TASKS[...]["prompt"]`` (the strings vla-bench serves). P2 and P7 share their prompt (same
  routine; P7 re-weighs).
* ``SUBTASK_VOCAB``: one global list of stage captions; the same caption has the same index in every task.
* ``TASK_SUBTASKS[task]``: the task's stages in order, as vocabulary indices; step k of a task = the teacher stage machine's
  k-th stage (``learning/data/record_ep.subtask_bounds``, from the scripted routine's own notes). The source datasets'
  per-task ``subtask_index`` (local step) maps through this list.

Changes against the per-task Praxis captions (randomize.TASKS "subtasks"), so equal captions mean equal stages:
"Open/Close the door of the balance" -> "Open/Close the balance door" (the task prompt's words); the retreat is always
"Move the arms back"; P2/P7's mid-task park while the balance settles is "Move the arms back and wait for the balance
reading" (it was "Move the arms back", the same caption as the final retreat, which made the next stage ambiguous).
"""

from __future__ import annotations

TASK_PROMPTS: dict[str, str] = {
    "P4a": "Pick up the white ball from the dish, then place the ball in the alumina boat",
    "P1": "Pick up a white ball from the carton, turn it in front of the other wrist camera, then place the ball in the dish",
    "P2": "Open the balance door, place the white ball from the dish on the balance pan, then put it back in the dish and close the door",
    "P7": "Open the balance door, place the white ball from the dish on the balance pan, then put it back in the dish and close the door",
    "P4b": "Open the furnace door, then place the alumina boat in the furnace",
    "P4c": "Push the alumina boat into the furnace, close the furnace door, then switch the furnace on",
    "P5": "Open the furnace door, take the alumina boat out of the furnace, then place it on the bench",
    "P6": "Pick up the thermocouple probe, touch it to the white ball in the dish, then put the probe back",
}
TASK_TIER = {"P4a": "T1", "P1": "T2", "P2": "T2", "P7": "T2", "P4b": "T3", "P4c": "T3", "P5": "T3", "P6": "T3"}

SUBTASK_VOCAB: list[str] = [
    "Pick up the white ball from the dish",  # 0
    "Place the ball in the alumina boat",  # 1
    "Move the arms back",  # 2
    "Pick up a white ball from the carton",  # 3
    "Turn the ball in front of the other wrist camera",  # 4
    "Place the ball in the dish",  # 5
    "Open the balance door",  # 6
    "Place the ball on the balance pan",  # 7
    "Move the arms back and wait for the balance reading",  # 8
    "Pick up the ball from the balance pan",  # 9
    "Close the balance door",  # 10
    "Open the furnace door",  # 11
    "Pick up the alumina boat",  # 12
    "Place the alumina boat in the furnace",  # 13
    "Push the alumina boat into the furnace",  # 14
    "Close the furnace door",  # 15
    "Switch the furnace on",  # 16
    "Pull the alumina boat to the front of the furnace",  # 17
    "Place the alumina boat on the bench",  # 18
    "Pick up the thermocouple probe",  # 19
    "Touch the probe to the white ball",  # 20
    "Put the probe back in its clip",  # 21
]

TASK_SUBTASKS: dict[str, list[int]] = {
    "P4a": [0, 1, 2],
    "P1": [3, 4, 5, 2],
    "P2": [6, 0, 7, 8, 9, 5, 10, 2],
    "P7": [6, 0, 7, 8, 9, 5, 10, 2],
    "P4b": [11, 12, 13, 2],
    "P4c": [14, 15, 16, 2],
    "P5": [11, 17, 18, 2],
    "P6": [19, 20, 21, 2],
}

# the source datasets' own per-task captions (randomize.TASKS), step by step, for the mapping check
SOURCE_SUBTASKS: dict[str, list[str]] = {
    "P4a": ["Pick up the white ball from the dish", "Place the ball in the alumina boat", "Move the arm back"],
    "P1": ["Pick up a white ball from the carton", "Turn the ball in front of the other wrist camera", "Place the ball in the dish",
           "Move the arms back"],
    "P2": ["Open the door of the balance", "Pick up the white ball from the dish", "Place the ball on the balance pan", "Move the arms back",
           "Pick up the ball from the balance pan", "Place the ball in the dish", "Close the door of the balance", "Move the arms back"],
    "P4b": ["Open the furnace door", "Pick up the alumina boat", "Place the alumina boat in the furnace", "Move the arm back"],
    "P4c": ["Push the alumina boat into the furnace", "Close the furnace door", "Switch the furnace on", "Move the arms back"],
    "P5": ["Open the furnace door", "Pull the alumina boat to the front of the furnace", "Place the alumina boat on the bench",
           "Move the arm back"],
    "P6": ["Pick up the thermocouple probe", "Touch the probe to the white ball", "Put the probe back in its clip", "Move the arm back"],
}
SOURCE_SUBTASKS["P7"] = list(SOURCE_SUBTASKS["P2"])


def subtask_caption(task: str, step: int) -> str:
    return SUBTASK_VOCAB[TASK_SUBTASKS[task][step]]


def vocab_records() -> list[dict]:
    """meta/subtasks.jsonl rows: {subtask_index, caption, tasks}."""
    return [{"subtask_index": i, "caption": c, "tasks": sorted(t for t, ix in TASK_SUBTASKS.items() if i in ix)}
            for i, c in enumerate(SUBTASK_VOCAB)]
