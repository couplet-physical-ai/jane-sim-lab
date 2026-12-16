"""Per-run generated-stage dirs (learning/eval/batch.py gen_dir / run_tag; jane-hegemon jh-genstage, 2026-11-28).

Two batches whose --out dirs share a basename (two worktree bundles, one box, one lab tree) running the same task +
condition + seed at once used to write the same learning/eval/_gen/<out.name>/<cond>/ stage file, so one episode
loaded the other's setting. The stage dir is now _gen/<out.name>/<sha256(realpath(out))[:10]>/<cond>/.

    python -m unittest learning.eval.test_gen_dir
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from learning.eval import batch as B


def _task(bundle: str):
    """A task whose server_spec writes the episode stage naming its bundle (as a worktree bundle's setting would)."""

    def server_spec(params, out_dir, overrides=None):
        p = Path(out_dir) / f"ep_s{params['seed']}.usda"
        p.write_text(f"#usda 1.0\n# setting @/srv/jh/srcs/{bundle}/tasks/T901/isaac/setting.usda@\n")
        return {"stage": str(p), "env": {}}

    return types.SimpleNamespace(stage="default.usda", server_env={}, server_spec=server_spec)


class GenDir(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.repo = self.root / "lab"
        self.repo.mkdir()
        rz = types.SimpleNamespace(server_spec=lambda *a, **k: None)
        self.p = [mock.patch.object(B, "REPO", self.repo), mock.patch.object(B.T, "randomizer", lambda: rz)]
        for p in self.p:
            p.start()

    def tearDown(self):
        for p in self.p:
            p.stop()
        self.td.cleanup()

    def _stage(self, out: Path, bundle: str, seed: int = 960001, chaos=None) -> Path:
        s = {"task": "T901", "policy": "scripted", "seed": seed, "params": {"seed": seed}, "chaos": chaos}
        stage, _ = B.server_for(s, out, _task(bundle))
        return self.repo / stage if not os.path.isabs(stage) else Path(stage)

    def test_same_basename_different_realpath_two_stage_files(self):
        a, b = self.root / "wt-a" / "out", self.root / "wt-b" / "out"
        sa, sb = self._stage(a, "bundle-a"), self._stage(b, "bundle-b")
        self.assertNotEqual(sa.resolve(), sb.resolve())
        self.assertIn("srcs/bundle-a/", sa.read_text())   # neither run overwrote the other's stage
        self.assertIn("srcs/bundle-b/", sb.read_text())
        self.assertEqual(sa.parent.parent.parent, sb.parent.parent.parent)   # both under _gen/out/
        self.assertEqual(sa.parent.parent.parent, self.repo / "learning/eval/_gen/out")

    def test_layout_keeps_the_lane_top_dir(self):
        out = self.root / "runs" / "job" / "lane-001"
        st = self._stage(out, "b")
        tag = hashlib.sha256(os.path.realpath(str(out)).encode()).hexdigest()[:10]
        self.assertEqual(st.parent, self.repo / "learning/eval/_gen/lane-001" / tag / "nominal")
        self.assertEqual(B.gen_dir(out, "nominal"), Path("learning/eval/_gen/lane-001") / tag / "nominal")
        self.assertEqual(st.relative_to(self.repo).parts[:4], ("learning", "eval", "_gen", "lane-001"))

    def test_same_out_is_stable(self):
        out = self.root / "wt-a" / "out"
        s1 = self._stage(out, "b")
        out.mkdir(parents=True)   # existing or not, the same dir
        s2 = self._stage(out, "b")
        self.assertEqual(s1, s2)
        self.assertEqual(B.run_tag(out), B.run_tag(str(out) + "/"))
        cwd = os.getcwd()
        try:
            os.chdir(self.root / "wt-a")
            self.assertEqual(B.run_tag(Path("out")), B.run_tag(out))   # a relative --out: its realpath
        finally:
            os.chdir(cwd)

    def test_symlinked_out_is_the_same_run(self):
        real = self.root / "real" / "out"
        real.mkdir(parents=True)
        link = self.root / "link"
        link.symlink_to(self.root / "real")
        self.assertEqual(B.run_tag(link / "out"), B.run_tag(real))

    def test_condition_still_separates(self):
        out = self.root / "wt-a" / "out"
        self.assertEqual(self._stage(out, "b").parent.name, "nominal")
        self.assertEqual(B.gen_dir(out, "v2_hand").parent, B.gen_dir(out, "nominal").parent)
        self.assertNotEqual(B.gen_dir(out, "v2_hand"), B.gen_dir(out, "nominal"))


if __name__ == "__main__":
    unittest.main()
