"""jane-hegemon D109 rule 2: the lane server's boot mode (learning/eval/batch.py boot_args, episode.py's record).

    python -m unittest learning.eval.test_boot_mode
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from learning.eval import batch as B


class _Proc:
    pid = -1  # never signalled: Server.stop is replaced in these tests

    def poll(self):
        return 1


class BootArgs(unittest.TestCase):
    def test_unset_is_the_default_command(self):
        self.assertEqual(B.boot_args({}), [])
        self.assertEqual(B.boot_args({"LAB_BOOT": ""}), [])

    def test_paused(self):
        self.assertEqual(B.boot_args({"LAB_BOOT": "paused"}), ["--mode", "paused"])

    def test_other_value_refused(self):
        for v in ("realtime", "fast", "Paused", "1"):
            with self.assertRaises(ValueError):
                B.boot_args({"LAB_BOOT": v})

    def _argv(self, lane_env: dict, spec_env: dict | None = None) -> list[str]:
        seen = []

        def popen(argv, **kw):
            seen.append(list(argv))
            return _Proc()

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, lane_env, clear=False), \
                mock.patch.object(B.subprocess, "Popen", popen), mock.patch.object(B, "gpu_free_mib", lambda: 10 ** 6), \
                mock.patch.object(B.time, "sleep", lambda s: None), mock.patch.object(B.Server, "stop", lambda self: None), \
                mock.patch.dict(os.environ, {"PRAXIS_EVAL_START_LOCK": str(Path(td) / "lock")}):
            if not lane_env:
                os.environ.pop("LAB_BOOT", None)
            B.Server(8790, Path(td)).start("stage.usda", spec_env or {}, tries=1)
        return seen[0]

    def test_server_command_unchanged_without_the_flag(self):
        argv = self._argv({})
        self.assertNotIn("--mode", argv)
        self.assertEqual(argv[-1], "--no-teleop")

    def test_server_command_paused_with_the_flag(self):
        self.assertEqual(self._argv({"LAB_BOOT": "paused"})[-3:], ["--no-teleop", "--mode", "paused"])
        self.assertEqual(self._argv({}, {"LAB_BOOT": "paused"})[-2:], ["--mode", "paused"])


if __name__ == "__main__":
    unittest.main()
