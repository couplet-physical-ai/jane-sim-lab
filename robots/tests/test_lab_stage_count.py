"""Lineage-12 lab stage position count (jane-hegemon l12-world/p4fix.md): the furnace-bench lab stages (P4a
robots/stages/lab_boat_fill.usda, P4b / P4c / P5 lab_furnace_*.usda, built by robots/tools/build_lab_stage.py over the
composed lab stage) run min = max = 128 position iterations, the count the caster benches' assets author; every other
lab stage (balance P2 / P7, carton P1, thermal P6) keeps the composed lab stage's 64 / 64 (no PhysicsScene opinion), and
the composed lab stage itself (the PhysicsScene the task kit copies into every kit episode stage) keeps 64 / 64, byte for
byte.

Pure tests (no Isaac): the stage files' text, and (when pxr is importable, e.g. usd-core) the composed value.
unittest style: runs under pytest or `python -m unittest`.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[1]
REPO = ROBOTS.parent
LAB_STAGE = "../../scenes/stage/physical_ai_lab_stage.usda"
OVER = re.compile(r'(?ms)^    over "PhysicsScene"\n    \{\n(.*?)\n    \}\n')

try:
    from pxr import Usd, UsdPhysics  # noqa: E402
except Exception as e:  # noqa: BLE001 - no pxr on this host: the composition test skips
    Usd = None
    _NOPXR = f"pxr not importable here ({e})"
else:
    _NOPXR = ""


def lab_stages() -> list[Path]:
    return [f for f in sorted((ROBOTS / "stages").glob("*.usda")) if f"@{LAB_STAGE}@" in f.read_text()]


def counted(name: str) -> bool:
    return name == "lab_boat_fill.usda" or name.startswith("lab_furnace_")


PHASES = {"P4a": "lab_boat_fill.usda", "P4b": "lab_furnace_a.usda", "P4c": "lab_furnace_c.usda", "P5": "lab_furnace_unload_gpu.usda"}
KEEP_64 = {"P1": "lab_carton.usda", "P2": "lab_balance_weigh.usda", "P7": "lab_balance_reweigh.usda", "P6": "lab_thermal_tc.usda"}


class LabStageCount(unittest.TestCase):
    def test_phase_stages_split(self):
        names = {f.name for f in lab_stages()}
        for ph, n in {**PHASES, **KEEP_64}.items():
            with self.subTest(phase=ph):
                self.assertIn(n, names)
                self.assertEqual(counted(n), ph in PHASES)

    def test_other_lab_stages_keep_64(self):
        """No PhysicsScene opinion outside the furnace-bench stages: they compose the lab stage's 64 / 64 as before."""
        files = [f for f in lab_stages() if not counted(f.name)]
        self.assertGreaterEqual(len(files), 10)
        for f in files:
            with self.subTest(stage=f.name):
                t = f.read_text()
                self.assertNotIn("PhysicsScene", t)
                self.assertNotIn("PositionIterationCount", t)

    def test_furnace_bench_stages_author_128(self):
        files = [f for f in lab_stages() if counted(f.name)]
        self.assertGreaterEqual(len(files), 11)   # P4a, P4b, P4c, P5 and the other furnace-bench stages
        for f in files:
            with self.subTest(stage=f.name):
                m = OVER.search(f.read_text())
                self.assertIsNotNone(m, "no over PhysicsScene")
                body = m.group(1)
                self.assertIn("custom uint physxScene:maxPositionIterationCount = 128", body)
                self.assertIn("custom uint physxScene:minPositionIterationCount = 128", body)
                self.assertEqual(len([ln for ln in body.splitlines() if ln.strip()]), 2, "only the count, nothing else")

    def test_the_benches_author_128(self):
        """The count the lab stages run is the one the caster-bench assets author on every body."""
        for b in ("bench_mobile_1", "bench_mobile_2", "bench_mobile_3"):
            t = (REPO / "assets" / "equipment" / b / f"{b}.usda").read_text()
            vals = set(re.findall(r"physxRigidBody:solverPositionIterationCount = (\d+)", t))
            self.assertEqual(vals, {"128"}, b)

    def test_composed_lab_stage_keeps_64(self):
        """The kit copies this PhysicsScene into every kit episode stage: it stays 64 / 64."""
        t = (REPO / "scenes" / "stage" / "physical_ai_lab_stage.usda").read_text()
        i = t.index('def PhysicsScene "PhysicsScene"')
        s = t[i:t.index("}", i)]
        self.assertIn("custom uint physxScene:minPositionIterationCount = 64", s)
        self.assertIn("custom uint physxScene:maxPositionIterationCount = 64", s)

    def test_builder_agrees(self):
        src = (ROBOTS / "tools" / "build_lab_stage.py").read_text()
        self.assertRegex(src, r"(?m)^LAB_STAGE_POS_ITERS = 128$")
        self.assertIn("    if counted(OUT.name):\n        lab_stage_count(st.GetRootLayer())", src)
        self.assertIn('return name == "lab_boat_fill.usda" or (name.startswith("lab_furnace_") and name.endswith(".usda"))', src)
        for word in ("Damping", "damping", "friction", "Friction", "maxLinearVelocity", "maxAngularVelocity"):
            body = src[src.index("def lab_stage_count"):src.index("def _load_station_scenarios")]
            self.assertNotIn(word, body)


@unittest.skipIf(Usd is None, _NOPXR)
class LabStageComposed(unittest.TestCase):
    def test_composed_count(self):
        """Composition: the furnace-bench stages' root-layer over beats the sublayered composed stage's 64 (layer
        strength); the other phases' stages compose 64."""
        for name, want in [(n, 128) for n in PHASES.values()] + [(n, 64) for n in KEEP_64.values()]:
            with self.subTest(stage=name):
                lay_only = Usd.Stage.Open(str(ROBOTS / "stages" / name), Usd.Stage.LoadNone)
                sc = lay_only.GetPrimAtPath("/World/PhysicsScene")
                self.assertTrue(sc.IsA(UsdPhysics.Scene))
                self.assertEqual(sc.GetAttribute("physxScene:minPositionIterationCount").Get(), want)
                self.assertEqual(sc.GetAttribute("physxScene:maxPositionIterationCount").Get(), want)
                self.assertEqual(sc.GetAttribute("physxScene:timeStepsPerSecond").Get(), 480)


if __name__ == "__main__":
    sys.exit(unittest.main())
