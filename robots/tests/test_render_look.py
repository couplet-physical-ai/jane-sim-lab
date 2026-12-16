"""lab_autonomy.render_look: looks are asked for, never on by default (jane-hegemon era2-render)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab_autonomy import render_look as R  # noqa: E402


class RenderLook(unittest.TestCase):
    def test_none_by_default(self):
        self.assertIsNone(R.requested({}, {}))
        self.assertIsNone(R.requested({"renderSettings": {"rtx:post:tonemap:op": 6}}, {}))
        self.assertEqual(R.settings(None), {})

    def test_env_and_stage(self):
        self.assertEqual(R.requested({}, {"LAB_RENDER_LOOK": "sensor-linear-v1"}), "sensor-linear-v1")
        self.assertEqual(R.requested({"exowatt:render_look": "sensor-linear-v1"}, {}), "sensor-linear-v1")
        self.assertEqual(R.requested({"exowatt:render_look": "x"}, {"LAB_RENDER_LOOK": "sensor-linear-v1"}),
                         "sensor-linear-v1")

    def test_linear_look(self):
        self.assertEqual(R.settings("sensor-linear-v1"), {"/rtx/post/tonemap/op": 1})

    def test_unknown_fails(self):
        with self.assertRaises(ValueError):
            R.settings("filmic-v9")

    def test_serve_lab_applies_after_stage_settings(self):
        src = (Path(__file__).resolve().parents[1] / "tools" / "serve_lab.py").read_text()
        i_rs, i_look = src.index("applied stage renderSettings"), src.index("render_look.requested(")
        self.assertLess(i_rs, i_look)


if __name__ == "__main__":
    unittest.main()
