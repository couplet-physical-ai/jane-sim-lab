"""The eval server: praxis-data's learning/data/serve_rec.py (= robots/tools/serve_lab.py unchanged + the PraxisRecorder
plugin with the chaos ops) + one read-only op for the referee:

    eval.read_cams(names=[...], flush=N) -> {"t": sim t, "frames": {name: rgb uint8}}

N renders (app.update), then every named camera read from the LAST render, without a render per camera. The client's
camera.read renders once per call, so reading three views cost three full renders of every render product; this op
gives the same images (the chaos camera effects apply, they patch backend.read_camera) at a third of the cost. No
physics step, no state change.

    python learning/eval/serve_eval.py serve --backend isaac --port 8790 --stage <stage.usda> --rosbridge-port 0 --no-teleop
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "learning" / "data"))
if str(ROOT) not in sys.path:  # learning.chaos.v2.server_ops
    sys.path.insert(0, str(ROOT))

import serve_rec  # noqa: E402,F401  (serve_lab patches + PraxisRecorder)
from learning.vla.common import sim_joints  # noqa: E402  (BAKEOFF A20: unwrapped arm joints)

sim_joints.install()
import openyam_bench.server.core as core  # noqa: E402


class EvalOps:
    def start(self, server) -> None:
        self.server = server
        server.extra_ops["eval.read_cams"] = self._op_read_cams

    def on_tick(self, server, state, commands) -> None:
        pass

    def close(self) -> None:
        pass

    # ---------------------------------------------------------------- exact frames (praxis-data CAMERA_LAG.md)
    # An RTX annotator hands over a render's frame only on a LATER app.update whose Fabric time differs (or 3-5 renders
    # later at an unchanged time). mode="sync": render at the current tick until every named camera's rpFabricTime
    # equals the current PhysX sim time (the row's instant), then read. No physics step. Reply carries the per-camera
    # frame lag in ticks (0 = exact) and the renders it took.
    _ft: dict = {}

    def _sim_time(self):
        sm = getattr(self.server.backend, "_sm", None)
        try:
            return float(sm.get_simulation_time()) if sm is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _ft_attach(self, names) -> bool:
        be = self.server.backend
        try:
            import omni.replicator.core as rep

            for cam in names:
                be._ensure_sensor(be._cams[cam])
                path = be._cams[cam].sensor.render_product.GetPath().pathString
                if cam in self._ft and self._ft[cam][0] == path:
                    continue
                ann = rep.AnnotatorRegistry.get_annotator("rpFabricTime")
                ann.attach(path)
                self._ft[cam] = (path, ann)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _frame_time(self, cam):
        try:
            d = self._ft[cam][1].get_data()
            if isinstance(d, dict) and "fabricFrameTimeNumerator" not in d and isinstance(d.get("data"), dict):
                d = d["data"]
            return float(d["fabricFrameTimeNumerator"]) / float(d["fabricFrameTimeDenominator"])
        except Exception:  # noqa: BLE001
            return None

    async def _op_read_cams(self, net, conn, names=(), flush: int = 1, mode: str = "sync", max_renders: int = 40, **_):
        def go():
            be = self.server.backend
            names_ = list(names)
            t_sim = self._sim_time()
            renders, ft = 0, {}
            if mode == "sync" and t_sim is not None and self._ft_attach(names_):
                while renders < int(max_renders):
                    be.render()
                    renders += 1
                    ft = {n: self._frame_time(n) for n in names_}
                    if all(v is not None and abs(v - t_sim) < 1e-6 for v in ft.values()):
                        break
            else:
                for _ in range(max(1, int(flush))):
                    be.render()
                    renders += 1
            lag = {n: (None if (ft.get(n) is None or t_sim is None) else int(round((t_sim - ft[n]) * 240))) for n in names_}
            return {"t": float(self.server.state.t), "sim_time": t_sim, "renders": renders, "lag_ticks": lag,
                    "frames": {n: be.read_camera(n).rgb for n in names_}}

        return await net._call(go)


_orig_init = core.BenchServer.__init__


def _chaos_plugins() -> list:
    """chaos v2 server plugins (learning/chaos/v2/server_ops.py: PLUGINS = [cls, ...]); none if the module is absent."""
    try:
        from learning.chaos.v2 import server_ops  # noqa: PLC0415
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith("learning.chaos.v2"):
            return []
        raise
    return [cls() for cls in getattr(server_ops, "PLUGINS", [])]


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.plugins.append(EvalOps())
    self.plugins.extend(_chaos_plugins())


core.BenchServer.__init__ = _init

if __name__ == "__main__":
    from openyam_bench.cli import main

    sys.exit(main(sys.argv[1:]))
