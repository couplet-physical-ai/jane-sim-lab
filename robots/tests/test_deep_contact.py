"""Opt-in deep-contact audit (lab_autonomy/deep_contact.py; jane-hegemon R21, jh-l12-offsetfloor) and the L12 finger-pad
contact offset (robots/openyam_cell.usda overrides).

Pure tests (no Isaac): first-contact detection and depth on fake contact reports, the prop-pair filter, the cumulative
summary, the off switch, serve_lab's per-step hook calling the audit, and the cell's 24 pad overrides (text). The
audit's PhysX effect (bit-identical physics on/off, cost per tick) is measured on the box (jane-hegemon
l12-world/offsetfloor.md). unittest style.
"""
from __future__ import annotations

import os
import re
import sys
import types
import unittest
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[1]
REPO = ROBOTS.parent
sys.path.insert(0, str(ROBOTS))
sys.path.insert(0, str(REPO))
for p in (ROBOTS / "vendor" / "openyam-bench", ROBOTS / "tools"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lab_autonomy import deep_contact as DC  # noqa: E402


class _Pt:
    def __init__(self, sep):
        self.separation = sep


class _Hdr:
    def __init__(self, a0, a1, off, n):
        self.actor0, self.actor1 = a0, a1
        self.contact_data_offset, self.num_contact_data = off, n


LF = "/World/Bench/left_arm/Geometry/l0/hand/follower_l_left_finger"
RF = "/World/Bench/left_arm/Geometry/l0/hand/follower_l_right_finger"
RING = "/World/Setting/bottle/ring"
LOOP = "/World/Setting/bottle/loop"
TABLE = "/World/Setting/table/top"


def _audit():
    au = DC.DeepContactAudit(types.SimpleNamespace(now=lambda: 1.25), hz=480.0, robot={LF, RF}, props={RING, LOOP})
    return au


def _step(au, pairs):
    """pairs: [(a0, a1, [separations m])] -> one step's report."""
    hdr, pts = [], []
    for a0, a1, seps in pairs:
        hdr.append(_Hdr(a0, a1, len(pts), len(seps)))
        pts.extend(_Pt(s) for s in seps)
    au.add(hdr, pts, lambda x: x)


class FirstContact(unittest.TestCase):
    def test_first_depth_counts_once_and_persisting_contact_is_not_new(self):
        au = _audit()
        _step(au, [(RING, LOOP, [0.0004, -0.0027])])      # first report already 2.7 mm deep: deep
        _step(au, [(RING, LOOP, [-0.003])])               # persists: not a new first contact
        _step(au, [(LOOP, RING, [-0.001])])               # same pair, other order: still persisting
        s = au.summary()
        self.assertEqual((s["first_contacts"], s["deep"]), (1, 1))
        self.assertAlmostEqual(s["deepest_mm"], -2.7, places=4)
        self.assertEqual(s["deepest_pair"], ["bottle/loop", "bottle/ring"])
        self.assertEqual(len(s["events"]), 1)
        t, step, a, b, sep = s["events"][0]
        self.assertEqual((t, step, sep), (1.25, 1, -2.7))
        self.assertAlmostEqual(s["implied_mps_max"], 0.0027 * 480, places=3)

    def test_shallow_first_contact_is_not_deep_and_a_new_touch_after_a_gap_is_new(self):
        au = _audit()
        _step(au, [(RING, TABLE, [0.0001])])              # first seen inside the offset band: fine
        _step(au, [])                                     # separated
        _step(au, [(RING, TABLE, [-0.0004])])             # a new first contact, -0.4 mm: not below -0.5 mm
        _step(au, [])
        _step(au, [(RING, TABLE, [-0.0006])])             # -0.6 mm: deep
        s = au.summary()
        self.assertEqual((s["first_contacts"], s["deep"], s["steps"]), (3, 1, 5))
        self.assertEqual(s["by_pair"], {"bottle/ring|table/top": [1, -0.6, 0, 0.0]})
        self.assertEqual(s["by_kind"]["prop-setting"]["first"], 3)

    def test_later_deep_onsets_by_kind(self):
        """A pair in contact that crosses below -0.5 mm later (the edge-edge wrong-normal class): one onset per crossing,
        the deepest of all its deep steps; first-deep and later-deep are counted apart, by pair kind."""
        au = _audit()
        _step(au, [(RING, LOOP, [-0.0001]), (LF, RING, [0.0002])])   # both first contacts, shallow
        _step(au, [(RING, LOOP, [-0.0003]), (LF, RING, [-0.0004])])  # sinking, not deep yet
        _step(au, [(RING, LOOP, [-0.0027]), (LF, RING, [-0.0006])])  # onsets: prop-prop -2.7, robot-prop -0.6
        _step(au, [(RING, LOOP, [-0.0029]), (LF, RING, [-0.0004])])  # ring/loop stays deep (no new onset), finger back up
        _step(au, [(RING, LOOP, [-0.0001]), (LF, RING, [-0.0007])])  # finger crosses again: a second onset
        s = au.summary()
        self.assertEqual((s["first_contacts"], s["deep"], s["later_deep"]), (2, 0, 3))
        self.assertEqual(s["later_deepest_mm"], -2.9)
        self.assertEqual(s["later_deepest_pair"], ["bottle/loop", "bottle/ring"])
        k = s["by_kind"]
        self.assertEqual((k["prop-prop"]["later_deep"], k["prop-prop"]["later_deepest_mm"], k["prop-prop"]["deep_steps"]), (1, -2.9, 2))
        self.assertEqual((k["robot-prop"]["later_deep"], k["robot-prop"]["later_deepest_mm"]), (2, -0.7))
        self.assertEqual(len(s["later_events"]), 3)
        self.assertEqual(s["later_events"][0][2:], ["bottle/loop", "bottle/ring", -2.7, -0.3])
        self.assertEqual(s["by_pair"]["bottle/loop|bottle/ring"], [0, 0.0, 1, -2.9])

    def test_prop_pairs_only(self):
        au = _audit()
        _step(au, [(LF, RF, [-0.01]),                    # robot on robot: never a prop pair
                   (LF, TABLE, [-0.01]),                 # robot on the setting (a static collider): not a prop pair
                   (LF, RING, [-0.002]),                 # robot on a prop: counted
                   (RING, "/World/Setting/x", [], )])    # a lost-contact header (no points): ignored
        s = au.summary()
        self.assertEqual((s["first_contacts"], s["deep"]), (1, 1))
        self.assertEqual(s["deepest_pair"], ["hand/follower_l_left_finger", "bottle/ring"])

    def test_events_capped_counts_not(self):
        au = _audit()
        for i in range(DC.EVENTS_MAX + 7):
            _step(au, [(RING, LOOP, [-0.001])])
            _step(au, [])
        s = au.summary()
        self.assertEqual(s["deep"], DC.EVENTS_MAX + 7)
        self.assertEqual(len(s["events"]), DC.EVENTS_MAX)

    def test_summary_without_events_for_the_log_line(self):
        au = _audit()
        _step(au, [(RING, LOOP, [-0.001])])
        s = au.summary(events=False)
        self.assertNotIn("events", s)
        self.assertEqual(s["deep"], 1)


class _PtN:
    def __init__(self, sep, normal=(0.0, 0.0, 1.0), pos=(0.1, 0.2, 0.8)):
        self.separation, self.normal, self.position = sep, normal, pos


class _HdrC(_Hdr):
    def __init__(self, a0, a1, off, n, c0=None, c1=None):
        super().__init__(a0, a1, off, n)
        self.collider0, self.collider1 = c0 or a0, c1 or a1


def _stepn(au, pairs):
    """pairs: [(a0, a1, [separations m], normal)] -> one step's report with normals, points and colliders."""
    hdr, pts = [], []
    for a0, a1, seps, nrm in pairs:
        hdr.append(_HdrC(a0, a1, len(pts), len(seps)))
        pts.extend(_PtN(s, nrm) for s in seps)
    au.add(hdr, pts, lambda x: x)


class FlagRuleV3(unittest.TestCase):
    """v3 (jane-hegemon jh-l12-flagrule): the lane rule's two FLAG halves, uncapped, with the onsets' evidence."""

    def test_depth_half_one_onset_per_crossing_steps_uncapped(self):
        au = _audit()
        _stepn(au, [(RING, TABLE, [0.0001], (0, 0, 1))])
        _stepn(au, [(RING, TABLE, [-0.0049], (0, 0, 1))])   # -4.9 mm: not flagged; drop 5.0 mm: flagged (drop half)
        _stepn(au, [(RING, TABLE, [-0.0051], (0, 0, -1))])  # -5.1 mm: still flagged (depth): same onset
        _stepn(au, [(RING, TABLE, [-0.0001], (0, 0, 1))])   # back: no flag
        _stepn(au, [(RING, TABLE, [-0.006], (0, 0, -1))])   # depth again (and a 5.9 mm drop): a second onset
        s = au.summary()
        self.assertEqual(s["v"], 3)
        self.assertEqual((s["flags"], s["depth_steps"], s["drop_steps"]), (2, 2, 2))
        self.assertEqual(s["min_sep_mm"], -6.0)
        self.assertEqual(s["max_drop_mm"], 5.9)
        self.assertEqual(s["pair_min"], {"bottle/ring|table/top": [-6.0, 5.9]})
        e0, e1 = s["flag_events"]
        self.assertEqual((e0["why"], e0["sep_mm"], e0["prev_sep_mm"], e0["drop_mm"], e0["first"]), ("drop", -4.9, 0.1, 5.0, False))
        self.assertEqual((e1["why"], e1["normal"]), ("depth+drop", [0.0, 0.0, -1.0]))
        self.assertEqual((e0["a"], e0["b"], e0["kind"], e0["c0"], e0["c1"]), (RING, TABLE, "prop-setting", RING, TABLE))
        self.assertEqual(s["by_kind"]["prop-setting"]["flags"], 2)
        self.assertNotIn("flag_events", au.summary(events=False))
        self.assertEqual(au.summary(events=False)["flags"], 2)

    def test_clean_pairs_never_flag(self):
        """The clean corpus' maxima (-2.29 mm, a 1.92 mm one-step drop) and a pad squeeze: no flag, no event."""
        au = _audit()
        for seps in ([0.0], [-0.0005], [-0.00229], [-0.0003], [-0.00222], [0.0]):
            _stepn(au, [(LF, RING, seps, (1, 0, 0)), (RING, TABLE, [-0.0002], (0, 0, 1))])
        s = au.summary()
        self.assertEqual((s["flags"], s["depth_steps"], s["drop_steps"], s["flag_events"]), (0, 0, 0, []))
        self.assertEqual(s["min_sep_mm"], -2.29)
        self.assertEqual(s["max_drop_mm"], 1.92)

    def test_first_contact_deep_has_implied_speed_and_window(self):
        au = _audit()
        _stepn(au, [(LOOP, TABLE, [-0.0071], (0, 0, 1))])   # first seen 7.1 mm inside: depth, first contact
        for _ in range(60):
            _stepn(au, [(LOOP, TABLE, [-0.0002], (0, 0, 1))])
        e = au.summary()["flag_events"][0]
        self.assertTrue(e["first"])
        self.assertAlmostEqual(e["implied_mps"], 0.0071 * 480, places=3)
        w = e["win"]
        self.assertEqual((w["steps"], w["contact_steps"], w["end_sep_mm"], w["done"]), (48, 48, -0.2, True))
        self.assertEqual(w["min_sep_mm"], -7.1)

    def test_window_ends_without_contact_and_held_by(self):
        LF2 = "/World/Bench/right_arm/Geometry/l0/hand/follower_r_left_finger"
        RF2 = "/World/Bench/right_arm/Geometry/l0/hand/follower_r_right_finger"
        au = DC.DeepContactAudit(types.SimpleNamespace(now=lambda: 1.25), hz=480.0, robot={LF, RF, LF2, RF2},
                                 props={RING, LOOP})
        _stepn(au, [(RING, TABLE, [0.0], (0, 0, 1)), (LF2, RING, [0.0], (1, 0, 0)), (RF2, RING, [0.0], (-1, 0, 0))])
        _stepn(au, [(RING, TABLE, [-0.0388], (0, 0, -1)), (LF2, RING, [0.0], (1, 0, 0)), (RF2, RING, [0.0], (-1, 0, 0))])
        for _ in range(50):
            _stepn(au, [])
        e = au.summary()["flag_events"][0]
        self.assertEqual(e["held_by"], {RING: ["right"]})
        self.assertEqual(e["touch"][RING]["right"], ["follower_r_left_finger", "follower_r_right_finger"])
        self.assertIsNone(e["robot_side"])
        self.assertEqual((e["win"]["contact_steps"], e["win"]["end_sep_mm"], e["win"]["done"]), (0, None, True))

    def test_robot_pair_side(self):
        au = _audit()
        _stepn(au, [(LF, RING, [0.0], (1, 0, 0))])
        _stepn(au, [(LF, RING, [-0.0035], (1, 0, 0))])     # a 3.5 mm one-step drop of a finger pair: flagged
        e = au.summary()["flag_events"][0]
        self.assertEqual((e["why"], e["robot_side"], e["kind"]), ("drop", "left", "robot-prop"))

    def test_flag_events_capped_counts_not(self):
        au = _audit()
        for _ in range(DC.FLAG_EVENTS_MAX + 5):
            _stepn(au, [(RING, LOOP, [-0.006], (0, 0, 1))])
            _stepn(au, [])
        s = au.summary()
        self.assertEqual((s["flags"], len(s["flag_events"]), s["flag_events_kept"]),
                         (DC.FLAG_EVENTS_MAX + 5, DC.FLAG_EVENTS_MAX, DC.FLAG_EVENTS_MAX))

    def test_v2_fields_unchanged_by_v3(self):
        """The v2 counts on a v2 history are the same with v3's work added (first / later / by_pair)."""
        au = _audit()
        _stepn(au, [(RING, LOOP, [-0.0001], (0, 0, 1))])
        _stepn(au, [(RING, LOOP, [-0.0388], (0, 0, -1))])   # the yz559c signature: -0.1 -> -38.8 mm in one step
        _stepn(au, [(RING, LOOP, [0.0], (0, 0, 1))])
        s = au.summary()
        self.assertEqual((s["first_contacts"], s["deep"], s["later_deep"], s["later_deepest_mm"]), (1, 0, 1, -38.8))
        self.assertEqual(s["by_pair"], {"bottle/loop|bottle/ring": [0, 0.0, 1, -38.8]})
        self.assertEqual((s["flags"], s["flag_events"][0]["why"]), (1, "depth+drop"))


class GripperCommandReadout(unittest.TestCase):
    """v3 (Hegemon 08:15Z): the commanded gripper torque per arm from the server's per-tick commands (read only)."""

    def test_max_and_counts_over_3_and_7(self):
        au = _audit()
        C = types.SimpleNamespace
        for tq in (0.8, 0.8, 3.0, 3.2, 7.5, 0.8):
            au.grip_commands({"left": C(gripper_torque=tq), "right": C(gripper_torque=0.8)})
        g = au.summary(events=False)["gripper_cmd"]
        self.assertEqual((g["left"]["max_nm"], g["left"]["ticks"], g["left"]["ticks_over_3"], g["left"]["ticks_over_7"]),
                         (7.5, 6, 2, 1))
        self.assertEqual((g["right"]["max_nm"], g["right"]["ticks_over_3"], g["right"]["first_over_3_t"]), (0.8, 0, None))
        self.assertEqual(g["left"]["first_over_3_t"], 1.25)

    def test_plugin_on_tick_reads_only_with_the_audit(self):
        pl = DC.DeepContactPlugin()
        cmd = {"left": types.SimpleNamespace(gripper_torque=2.0)}
        pl.on_tick(types.SimpleNamespace(backend=types.SimpleNamespace()), None, cmd)   # audit off: nothing
        au = _audit()
        pl.on_tick(types.SimpleNamespace(backend=types.SimpleNamespace(_deep_audit=au)), None, cmd)
        self.assertEqual(au.summary()["gripper_cmd"]["left"]["max_nm"], 2.0)
        self.assertEqual(cmd["left"].gripper_torque, 2.0)   # the command is untouched


class OffSwitch(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(DC.enabled({}))
        self.assertFalse(DC.enabled({"LAB_DEEP_CONTACT_AUDIT": "0"}))
        self.assertTrue(DC.enabled({"LAB_DEEP_CONTACT_AUDIT": "1"}))
        old = os.environ.pop("LAB_DEEP_CONTACT_AUDIT", None)
        try:
            self.assertIsNone(DC.gate(types.SimpleNamespace()))
        finally:
            if old is not None:
                os.environ["LAB_DEEP_CONTACT_AUDIT"] = old

    def test_op_answers_off(self):
        import asyncio

        pl = DC.DeepContactPlugin()
        srv = types.SimpleNamespace(extra_ops={}, backend=types.SimpleNamespace())
        pl.start(srv)

        class _Net:
            async def _call(self, fn):
                return fn()

        self.assertEqual(asyncio.run(srv.extra_ops[DC.OP](_Net(), None)), {"on": False})


class ServerHook(unittest.TestCase):
    def test_after_step_steps_the_audit_and_survives_its_errors(self):
        try:
            import serve_lab  # noqa: PLC0415
        except ModuleNotFoundError as e:
            self.skipTest(f"serve_lab not importable here ({e})")
        calls = []

        class _A:
            errors = 0

            def step(self):
                calls.append(1)
                raise RuntimeError("boom")

        be = types.SimpleNamespace(_contact_trace=None, _deep_audit=_A())
        serve_lab.LabIsaacBackend._after_step(be)
        serve_lab.LabIsaacBackend._after_step(be)
        self.assertEqual((len(calls), be._deep_audit.errors), (2, 2))


class PadOffset(unittest.TestCase):
    def test_cell_overrides_every_pad_hull_to_3_mm(self):
        txt = (ROBOTS / "openyam_cell.usda").read_text()
        got = re.findall(r'over "(follower_[lr]_(?:left|right)_finger_c\d)"\s*\{\s*over "\1"\s*\{\s*float physxCollision:contactOffset = ([\d.]+)', txt)
        self.assertEqual(len(got), 24)                     # 2 arms x 2 fingers x hulls c0..c5
        self.assertEqual({v for _, v in got}, {"0.003"})
        self.assertEqual(len({n for n, _ in got}), 24)
        self.assertNotIn("physxCollision:restOffset", txt)  # rest offsets stay the asset's 0


if __name__ == "__main__":
    unittest.main()
