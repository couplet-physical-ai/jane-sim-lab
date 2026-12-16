"""Offline test of vla-policy/1 end to end: protocol_server skeleton <-> learning/eval/vla_client.VLAPolicy, no sim.

    PYTHONPATH=.:robots python -m learning.eval.test_vla_client

Checks: hold (eef20 through the bench IK) reproduces the measured joints; joints14 at 30 Hz with execute_rows;
history rows are spaced 1/obs_hz with the newest = the calling frame; the call schedule; the subtask echo; identity
fields; unknown checkpoint refused; the latency summary.
"""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from learning.vla.common.protocol_server import HoldModel, Model, build_app


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start(m: Model, cid: str) -> str:
    import uvicorn

    port = free_port()
    m.load(None)
    app = build_app(m, cid, {"repo": "test", "commit": "test"})
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws_max_size=512 << 20))
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    return f"ws://127.0.0.1:{port}/ws"


class Probe(Model):
    """Records each step's obs; replies with joints14 = newest joints + a small wave, 8 rows at 30 Hz, execute 5."""

    model, history, obs_hz, action_hz, execute_rows = "probe", 3, 15.0, 30.0, 5

    def __init__(self):
        self.checkpoints = {"probe-a": {"sha256": "abcdef0123456789"}}
        self.seen = []

    def infer(self, obs, msg):
        self.seen.append({"t": np.array(obs["t"]), "j": np.array(obs["state.joints14"]), "subtask": msg["subtask"],
                          "time_s": msg["time_s"], "shape": obs["image.top"].shape})
        q = np.asarray(obs["state.joints14"][-1], np.float64)
        rows = np.tile(q, (8, 1))
        rows[:, 0] += 0.01 * np.arange(1, 9)
        return {"actions_joints14": rows, "subtask": "subtask B" if len(self.seen) >= 2 else None}


def fake_obs(desc, q_bench, with_images: bool, rng):
    o = {"observation.state": np.asarray(q_bench, np.float32)}
    if with_images:
        for c in ("top", "wrist_l", "wrist_r"):
            o[f"observation.images.{c}"] = rng.integers(0, 255, (800, 1280, 3), dtype=np.uint8)
    return o


def main() -> int:
    from openyam_bench.description import default_description

    from learning.eval.vla_client import VLAPolicy

    desc = default_description()
    names = desc.state_names()
    q = np.zeros(len(names))
    for s in ("left", "right"):
        home = np.asarray(desc.arms[s].home, float)
        for i in range(6):
            q[names.index(f"{s}_joint{i + 1}")] = home[i]
        q[names.index(f"{s}_finger_joint1")] = 0.03
    rng = np.random.default_rng(0)

    # 1) hold through eef20 + bench IK: the targets equal the measured joints (FK -> IK round trip)
    url = start(HoldModel(rows=24, hz=15.0), "hold")
    pol = VLAPolicy(desc, task="P4a", url=url, checkpoint="hold")
    pol.reset(seed=1, episode="test/hold")
    imgs, acts = 0, []
    for _ in range(100):
        need = pol.needs_images()
        imgs += need
        acts.append(pol.select_action(fake_obs(desc, q, need, rng)))
    err = np.abs(np.asarray(acts) - q).max()
    sm = pol.summary()
    pol.close()
    assert err < 1e-4, f"hold round trip error {err}"
    assert sm["calls"] == 3 and imgs == 3, (sm["calls"], imgs)  # 100 frames / (24 rows x 2 frames) -> calls at 0, 48, 96
    assert sm["served"] == {"hold|0000000000000000": 3}, sm["served"]
    assert sm["ik_err_mm_max"] < 0.1, sm["ik_err_mm_max"]
    print(f"hold: max |target - measured| {err:.2e} rad, calls {sm['calls']}, image reads {imgs}, ik {sm['ik_err_mm_max']} mm")

    # 2) joints14 at 30 Hz, execute 5 of 8, history 3 at 15 Hz
    m = Probe()
    url = start(m, "probe-a")
    pol = VLAPolicy(desc, task="P2", url=url)
    pol.reset(seed=2, episode="test/probe")
    out = []
    qq = q.copy()
    for k in range(23):
        need = pol.needs_images()
        a = pol.select_action(fake_obs(desc, qq, need, rng))
        out.append(a)
        qq = a  # perfect tracking
    pol.close()
    calls = [c.tick for c in pol.chunks]
    assert calls == [0, 5, 10, 15, 20], calls
    s1 = m.seen[1]
    assert np.allclose(s1["t"], [5 / 30 - 4 / 30, 5 / 30 - 2 / 30, 5 / 30]) or np.allclose(s1["t"], [1 / 30, 3 / 30, 5 / 30]), s1["t"]
    assert np.allclose(m.seen[0]["t"], [0, 0, 0]), m.seen[0]["t"]  # the start repeats the first row
    assert s1["shape"] == (3, 260, 416, 3)
    assert m.seen[0]["subtask"] == pol.subtasks[0] and m.seen[1]["subtask"] == pol.subtasks[0] and m.seen[2]["subtask"] == "subtask B", \
        [x["subtask"] for x in m.seen]
    j1 = names.index("left_joint1")
    step = np.diff(np.asarray(out)[:, j1])
    assert np.allclose(step[:4], 0.01), step[:6]  # 30 Hz rows: one row per frame, +0.01 rad each
    print(f"probe: calls at ticks {calls}, history t {np.round(s1['t'], 4).tolist()}, subtasks {[x['subtask'] for x in m.seen]}")

    # 3) an unknown checkpoint is refused, never served by another
    try:
        bad = VLAPolicy(desc, task="P4a", url=url.replace("/ws", "/ws/nope"), checkpoint="nope")
        bad.reset()
        raise AssertionError("unknown checkpoint was served")
    except AssertionError:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"unknown checkpoint refused: {type(e).__name__}")
    # 4) BAKEOFF A10: a > 2pi excursion within a chunk on SOLVED rows = IKRunaway (infra); the same on rows out of the
    # arm's reach (large IK residual) = the policy's command, recorded in vla.unreachable and executed
    from learning.eval import vla_client as VC

    real_rates = VC.tool_rates
    for resid_mm, fast, expect in ((0.1, False, "raise"), (300.0, False, "unreachable"), (0.1, True, "fast")):
        expect_raise = expect == "raise"
        VC.tool_rates = (lambda e0, rows, hz: (np.full((len(rows), 2), 900.0), np.zeros((len(rows), 2)))) if fast else real_rates
        url = start(HoldModel(rows=24, hz=15.0), "hold")
        pol = VLAPolicy(desc, task="P4a", url=url, checkpoint="hold")
        real = pol.rig.eef20_to_bench_action

        def walk(rows, seed_bench, _real=real, _r=resid_mm, **kw):  # joint 2 walks 0.5 rad per row (12 rad per chunk)
            tg, err = _real(rows, seed_bench, **kw)
            tg = np.array(tg, float)
            k = names.index("left_joint3")
            tg[:, k] = np.asarray(seed_bench, float)[k] + 0.5 * np.arange(1, len(tg) + 1)
            return tg, np.full((len(tg), 2), _r)

        pol.rig.eef20_to_bench_action = walk
        pol.reset(seed=4, episode="test/a10")
        raised = False
        try:
            for _ in range(5):
                pol.select_action(fake_obs(desc, q, pol.needs_images(), rng))
        except VC.IKRunaway:
            raised = True
        sm = pol.summary()
        pol.close()
        assert raised == expect_raise, (resid_mm, raised)
        if expect == "raise":
            assert sm["ik_runaway"]["solved"] and sm["ik_runaway"]["row"] == 12 and sm["ik_runaway"]["eef20"], sm["ik_runaway"]
        elif expect == "unreachable":
            assert sm["unreachable_chunks"] == 1 and not sm["unreachable"][0]["solved"] and sm["ik_runaway"] is None, sm
        else:
            assert sm["fast_command_chunks"] == 1 and sm["fast_command"][0]["solved"] and not sm["fast_command"][0]["teacher_like"], sm
        print(f"A10 residual {resid_mm} mm, fast tool motion {fast}: {expect}")
    VC.tool_rates = real_rates

    # 5) A10 wind-up: 0.2 rad per row (4.8 rad per 24-row chunk, under 2pi) accumulates past 3pi over chunks: infra only if
    # every row so far was solved and teacher-like, else recorded in vla.abs_q_events
    for fast in (False, True):
        url = start(HoldModel(rows=24, hz=15.0), "hold")
        pol = VLAPolicy(desc, task="P4a", url=url, checkpoint="hold")
        real = pol.rig.eef20_to_bench_action

        def wind(rows, seed_bench, _real=real, **kw):
            tg, err = _real(rows, seed_bench, **kw)
            tg = np.array(tg, float)
            k = names.index("left_joint6")
            tg[:, k] = np.asarray(seed_bench, float)[k] + 0.2 * np.arange(1, len(tg) + 1)
            return tg, np.full((len(tg), 2), 0.1)

        pol.rig.eef20_to_bench_action = wind
        VC.tool_rates = (lambda e0, rows, hz: (np.full((len(rows), 2), 900.0), np.zeros((len(rows), 2)))) if fast else real_rates
        pol.reset(seed=5, episode="test/a10w")
        raised = False
        try:
            for _ in range(48 * 3):
                pol.select_action(fake_obs(desc, q, pol.needs_images(), rng))
        except VC.IKRunaway:
            raised = True
        sm = pol.summary()
        pol.close()
        VC.tool_rates = real_rates
        if not fast:
            assert raised and sm["ik_runaway"]["kind"] == "abs_q" and sm["ik_runaway"]["history_clean"], sm["ik_runaway"]
        else:
            assert not raised and sm["abs_q_events"] and not sm["abs_q_events"][0]["history_clean"], sm
        print(f"A10 wind-up, fast history {fast}: {'IKRunaway (infra)' if raised else 'recorded'}")
    print("test_vla_client: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
