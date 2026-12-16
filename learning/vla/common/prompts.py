"""The bake-off prompt table (vla-data): ``prompt(task)`` and ``subtasks(task)`` are the training data's exact strings
(``vocab.TASK_PROMPTS`` / ``vocab.SUBTASK_VOCAB`` through ``vocab.TASK_SUBTASKS``). Imported by the bench client
(learning/eval/vla_client.task_prompts)."""

from __future__ import annotations

from learning.vla.common.vocab import SUBTASK_VOCAB, TASK_PROMPTS, TASK_SUBTASKS


def prompt(task: str) -> str:
    try:
        return TASK_PROMPTS[task]
    except KeyError:
        raise KeyError(f"no bake-off prompt for task {task!r} (have {sorted(TASK_PROMPTS)})") from None


def subtasks(task: str) -> list[str]:
    """The task's stage captions in order (step k = the k-th stage of the teacher's stage machine)."""
    try:
        return [SUBTASK_VOCAB[i] for i in TASK_SUBTASKS[task]]
    except KeyError:
        raise KeyError(f"no bake-off subtasks for task {task!r} (have {sorted(TASK_SUBTASKS)})") from None
