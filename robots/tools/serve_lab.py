"""openyam_bench Isaac server for the lab stages: `openyam_bench.cli serve` + the stage's camera exposure.

lab-world's composed stage carries its physical-camera exposure (ISO 1250, f/5, 1/50 s, whitepoint, histogram off)
as `customLayerData.renderSettings` (Kit carb keys with ':' for '/'). The openyam_bench server opens the stage
without applying them, so every camera (pole, wrists, hero) would render with Kit's default exposure. This wrapper
applies them right after the backend starts; nothing else changes (same CLI arguments as `openyam_bench.cli serve`).

    python -m openyam_bench... -> python robots/tools/serve_lab.py serve --backend isaac --stage ... (box.sh does it)

Physics rate (lineage-12 world, jane-hegemon L12 lab-rate change): the server tick stays self.dt (1/240 s, the clock
the controller, executor and episode count in) and runs n = dt x timeStepsPerSecond PhysX steps per tick, re-applying
the drive law before every step (LabIsaacBackend.tick). The lab stage authors 480 Hz (2 steps per tick); a stage that
authors 240 runs 1 step per tick, the stock openyam-bench path (every 240 Hz record unchanged), so 240 Hz stays
reachable for comparisons by authoring it. A rate that does not divide the tick is refused (a time-base error). The
scene's iteration clamps (physxScene:min/maxPositionIterationCount: the lab stage authors 64 / 64, which every body's
own position count is clamped to; velocity counts are not clamped) are recorded when the stage authors them.

Body rule (lineage-12 boundary, lab_autonomy/body_rules.py): a stage whose PhysicsScene authors
`exowatt:bodyMaxAngularVelocity` (the lab stage: 1e8 deg/s) gets that maxAngularVelocity on every rigid body and
articulation link before play, so PhysX's default 100 rad/s spin clip (a limit) is gone from every body; recorded as
physx.json `body_rule`. Contact trace (opt-in, LAB_CONTACT_TRACE=1; lab_autonomy/contact_trace.py): the robot links'
contacts read after every physics step, summarised per video frame by the op world.contacts; off = nothing touched.
Deep-contact audit (opt-in, LAB_DEEP_CONTACT_AUDIT=1; lab_autonomy/deep_contact.py; jane-hegemon R21): every prop pair's
contact depth after every physics step, counted per episode by pair kind (first contacts below -0.5 mm, and later
crossings below -0.5 mm of pairs already in contact), answered by the op world.deep_contacts and logged as
DEEP_CONTACT_AUDIT / DEEP_FIRST_CONTACT / DEEP_LATER_CONTACT lines; off = nothing touched.
"""
from __future__ import annotations

import logging
import os
import sys

from pathlib import Path

import openyam_bench.server.isaac as isaac


def _revision() -> dict:
    """The repo commit this server's tree came from + whether assets/stages/scenes had uncommitted changes:
    REVISION.json written by box.sh sync (the box copy has no .git), else git in a local checkout."""
    import json as _json
    import subprocess

    root = Path(__file__).resolve().parents[2]
    try:
        d = _json.loads((root / "REVISION.json").read_text())
        return {"repo_commit": d.get("repo_commit"), "assets_dirty": d.get("assets_dirty")}
    except Exception:  # noqa: BLE001
        pass
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "assets", "robots/stages", "scenes"], cwd=root,
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return {"repo_commit": c or None, "assets_dirty": bool(dirty) if c else None}
    except Exception:  # noqa: BLE001
        return {"repo_commit": None, "assets_dirty": None}

log = logging.getLogger("lab_robots.serve")


SCENE_KEYS = ("physxScene:enableGPUDynamics", "physxScene:broadphaseType", "physxScene:solverType", "physxScene:timeStepsPerSecond",
              "physxScene:enableStabilization", "physxScene:gpuMaxNumPartitions", "physxScene:enableCCD")
# the scene-wide iteration clamps: recorded only when the stage authors them (a stage without them: record unchanged)
ITER_KEYS = ("physxScene:minPositionIterationCount", "physxScene:maxPositionIterationCount",
             "physxScene:minVelocityIterationCount", "physxScene:maxVelocityIterationCount")


def _port() -> int:
    a = sys.argv
    return int(a[a.index("--port") + 1]) if "--port" in a else 0


class LabIsaacBackend(isaac.IsaacBackend):
    """LAB_GPU=1: PhysX on cuda:0 with the stage's authored PhysicsScene (lab-world's GPU-validated scene: GPU dynamics
    + GPU broadphase, TGS, stabilization off, gpuMaxNumPartitions 32). Isaac's SimulationManager rewrites the scene
    from its device setting; the authored attributes are put back right after setup (tools/isaac/check_stage.py
    pattern) and the effective scene is asserted, failing loudly. Without LAB_GPU the openyam_bench default
    (device cpu) runs. Either way the effective scene is logged and written to /tmp/labrobots_physx_<port>.json
    (phase.py copies it into every run.json)."""

    def __init__(self, *a, **kw):
        if os.environ.get("LAB_GPU") == "1":
            kw["device"] = "cuda:0"
        super().__init__(*a, **kw)

    def _scene_prim(self):
        return next((q for q in self.stage.Traverse() if q.IsA(self._UsdPhysics.Scene)), None)

    def _select_robot(self, *a, **kw):
        ps = self._scene_prim()
        self._authored_scene = {at.GetName(): at.Get() for at in ps.GetAttributes()
                                if at.GetName().startswith(("physxScene:", "physics:")) and at.HasAuthoredValue()} if ps else {}
        self._particle_gate()
        self._wipe_gate()
        from lab_autonomy import contact_trace as CT

        self._contact_trace = CT.gate(self)   # None unless LAB_CONTACT_TRACE=1 (nothing touched)
        from lab_autonomy import deep_contact as DC

        self._deep_audit = DC.gate(self)   # None unless LAB_DEEP_CONTACT_AUDIT=1 (nothing touched)
        return super()._select_robot(*a, **kw)

    def _wipe_gate(self) -> None:
        """Wipe scenes only (a wiper and a surface marked with customData exowatt:wipe; lab_autonomy/wipe_cover.py):
        world.wiped's contact-trace coverage. Any other stage: nothing is touched (no setting, no schema, no per-tick
        work)."""
        from lab_autonomy import wipe_cover as WC

        self._wipe_world = WC.gate(self)

    def _particle_gate(self) -> None:
        """Particle scenes only (a particle system / set or a deformable in the stage; lab_autonomy/particle_world.py):
        the particle USD write-back stays on after enable_fabric, and the floor check runs before play. Any other
        stage: nothing is touched (no carb setting, no prim, world.fluid unchanged)."""
        self._particle_world = None
        from lab_autonomy import particle_world as PW

        kind = PW.scene_kind(self.stage)
        if not PW.is_particle_scene(kind):
            return
        self._particle_world = PW.ParticleWorld(self, kind)
        self._particle_world.writeback = PW.install_particle_writeback()

    def world_fluid(self, container: str):
        """openyam-bench's yam-pour hook for its own pour scene (/World/Pour/water_particles); any other vessel prop of
        a particle scene: lab_autonomy.particle_world (the same vessel interior as world.particles)."""
        pw = getattr(self, "_particle_world", None)
        if pw is None or self.stage.GetPrimAtPath("/World/Pour/water_particles").IsValid():
            return super().world_fluid(container)
        try:
            return pw.fluid(container)
        except KeyError as e:
            raise isaac.Unsupported(str(e)) from e

    def _body_rule(self) -> dict | None:
        """Before play: the PhysicsScene's body rule (exowatt:bodyMaxAngularVelocity) on every rigid body; None (nothing
        touched) on a stage without it."""
        from lab_autonomy import body_rules as BR

        w = BR.scene_rule(self._scene_prim())
        if w is None:
            return None
        rec = BR.apply(self.stage, w)
        if rec["instance_proxies"]:
            log.warning("body rule: %d rigid bodies inside instance proxies keep their own value: %s",
                        len(rec["instance_proxies"]), rec["instance_proxies"][:5])
        log.info("body rule %s = %s deg/s: %s", BR.KEY, w, {k: v for k, v in rec.items() if k != "instance_proxies"})
        return rec

    def _prepare_arms(self, *a, **kw):
        body_rule = self._body_rule()   # before play, before anything else reads the bodies
        from lab_autonomy import arm_selfcol as ASC

        # dynamics cells only (exowatt:dyn_reflex / exowatt:arm_self_collision / LAB_ARM_SELFCOL=1): arm self-collision
        # on, link6 hull, finger-finger filtered; every other stage untouched (lab_autonomy/arm_selfcol.py)
        selfcol = ASC.apply(self.stage) if ASC.gate(self.stage) else None
        if selfcol is not None:
            log.info("arm self-collision ON (dynamics cell): %s", selfcol)
        if getattr(self, "_contact_trace", None) is not None:   # before play: the links' contact reports (reporting only)
            self._contact_trace.prepare()
        if getattr(self, "_deep_audit", None) is not None:   # before play: the props' contact reports (reporting only)
            self._deep_audit.prepare()
        if getattr(self, "_particle_world", None) is not None:   # before play: an added floor exists when PhysX attaches
            self._particle_world.prepare()
        if getattr(self, "_wipe_world", None) is not None:   # before play: the wiper's contact reports (reporting only)
            self._wipe_world.prepare()
        from lab_autonomy import wrist_sense as WS

        WS.prepare(self)   # before play: the hand subtrees' contact reports for the wrist F/T (reporting only; LAB_WRIST_FT=joint: nothing)
        ps = self._scene_prim()
        reverted = {}
        if self.device.startswith("cuda") and ps is not None:
            for k, v in self._authored_scene.items():
                now = ps.GetAttribute(k).Get()
                if now != v:
                    reverted[k] = {"authored": v, "isaac_set": now}
                    ps.GetAttribute(k).Set(v)
            import carb

            # cuda sets /physics/suppressReadback (poses stay on the GPU): the server reads prop/arm poses back
            carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
        eff = {k: (ps.GetAttribute(k).Get() if ps is not None and ps.GetAttribute(k) else None) for k in SCENE_KEYS}
        eff.update({k: ps.GetAttribute(k).Get() for k in ITER_KEYS
                    if ps is not None and ps.GetAttribute(k) and ps.GetAttribute(k).HasAuthoredValue()})
        self._physx = {"physx_device": self.device, "physx_hz": round(1.0 / self.dt), "scene_effective": {k: str(v) for k, v in eff.items()},
                       "isaac_rewrites_reverted": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in reverted.items()},
                       **_revision()}
        if selfcol is not None:   # dynamics cells only: every older record is unchanged
            self._physx["arm_self_collision"] = selfcol
        if body_rule is not None:   # a stage with the rule only: every older record is unchanged
            self._physx["body_rule"] = {k: (v if k != "instance_proxies" else len(v)) for k, v in body_rule.items()}
        if getattr(self, "_wrist_ft", None):   # world-l12-ftfix: the wrist F/T read-out (Newton on the hand subtree)
            self._physx["wrist_ft"] = {"mode": self._wrist_ft.get("mode"), "report_api_added": self._wrist_ft.get("report_api_added"),
                                      "grip_effort": WS.grip_mode()}
        if getattr(self, "_contact_trace", None) is not None:   # opt-in only
            self._physx["contact_trace"] = self._contact_trace.prepared
        if getattr(self, "_deep_audit", None) is not None:   # opt-in only
            self._physx["deep_contact_audit"] = self._deep_audit.prepared
        # One server tick must advance self.dt (1/physics_hz, the clock the controller, executor and episode read) of
        # physics. SimulationManager.step(steps=1) runs ONE PhysX step of 1/timeStepsPerSecond (it reads the scene's
        # attribute, which the revert above put back): a stage authoring 960 Hz under the 1/240 s tick ran 1/960 s of
        # physics per tick, i.e. physics at 1/4 of the clock (jh-grip-960). n = dt x timeStepsPerSecond steps per tick.
        self._time_base()
        if self._steps_per_tick != 1:   # an authored rate above the tick only: every 240 Hz record is unchanged
            self._physx["physics_steps_per_tick"] = self._steps_per_tick
            log.info("%d PhysX steps of %.6f s per %.6f s server tick", self._steps_per_tick, self._sm.get_physics_dt(), self.dt)
        if getattr(self, "_wipe_world", None) is not None:   # wipe scenes only: lineage 8's record is unchanged
            self._physx["wipe_scene"] = {"wipers": self._wipe_world.wiper_paths, **self._wipe_world.prepared}
        if getattr(self, "_particle_world", None) is not None:   # particle scenes only: lineage 8's record is unchanged
            pw = self._particle_world
            self._physx["particle_scene"] = {"writeback": pw.writeback, "floor": pw.floor,
                                            **{k: len(v) for k, v in pw.kind.items()}}
        log.info("PhysX effective scene: %s", self._physx)
        if self.device.startswith("cuda"):
            ok = bool(eff["physxScene:enableGPUDynamics"]) and str(eff["physxScene:broadphaseType"]) == "GPU" \
                and eff["physxScene:enableStabilization"] is False and int(eff["physxScene:gpuMaxNumPartitions"] or 0) >= 32
            if not ok:
                raise RuntimeError(f"LAB_GPU=1 but PhysX would NOT run the authored GPU scene: {eff}")
        import json

        Path(f"/tmp/labrobots_physx_{_port()}.json").write_text(json.dumps(self._physx, indent=1))
        return super()._prepare_arms(*a, **kw)

    def _time_base(self) -> None:
        """n PhysX steps per server tick (``_steps_per_tick``) and the physics step ``physics_dt`` = tick / n (s): the
        step one contact report's impulses cover (lab_autonomy/wipe_cover.py); = self.dt at one step per tick."""
        self._steps_per_tick = self._physics_steps_per_tick()
        self.physics_dt = self.dt / self._steps_per_tick

    def _physics_steps_per_tick(self) -> int:
        """Whole PhysX steps per server tick: the tick (self.dt) over the step SimulationManager.step takes (1 /
        the scene's timeStepsPerSecond). 1 when they agree (240 on 240). Fails loudly when the step does not divide
        the tick (a time base error, not a limit)."""
        h = self._sm.get_physics_dt()
        n_f = self.dt / h if h else 0.0
        n = int(round(n_f))
        if n < 1 or abs(n_f - n) > 1e-6:
            raise RuntimeError(f"PhysX step {h} s does not divide the server tick {self.dt} s: author a "
                               f"timeStepsPerSecond that is a whole multiple of {round(1.0 / self.dt)}")
        return n

    def tick(self) -> None:
        """One server tick = self.dt of physics. At 1 step per tick: openyam-bench's tick, unchanged. With n > 1 (a rate
        authored above the tick): n PhysX steps; the controller's command (targets, gripper torque) is held over the
        tick as a 1/dt controller holds it, and the drive law (the gripper's closing feed-forward and the gravity
        feed-forward, functions of the measured q) is re-applied before every step, as the motor driver's own loop
        would; the clock advances self.dt once."""
        n = getattr(self, "_steps_per_tick", 1)
        self._tick_seq = getattr(self, "_tick_seq", 0) + 1
        dyn = getattr(self, "_dyn", None)   # the per-tick reflex hook (lab_autonomy/dyn_reflex.py): dynamics cells only
        if n == 1 and dyn is None:
            super().tick()
            self._last_step = True
            self._after_step()
            return
        every = dyn.steps_between_calls(n, self.dt) if dyn is not None else 0
        h = self.dt / n
        for k in range(n):
            if dyn is not None and k % every == 0:   # P-3: 240 Hz = once per tick, 480 Hz = before every 480 Hz step
                dyn.tick(self._t + k * h, every * h)
            self._apply()
            self._sm.step(steps=1, update_fabric=self._fabric)
            self._last_step = k == n - 1
            self._after_step()
            if dyn is not None:
                dyn.after_step(self._t + (k + 1) * h)
        self._t += self.dt

    def _after_step(self) -> None:
        """After every PhysX step: the opt-in contact trace and the opt-in deep-contact audit read that step's report
        (read only). Off: nothing. FIRST, on a tick's last step, the wrist F/T's contact capture (lab_autonomy/wrist_sense.py
        ContactCapture: the step's first report read, so the friction anchors are in it; read only). Before all of it, on a
        stage whose balls author exowatt:c_rr: the rolling-resistance law (lab_autonomy/rolling_resistance.py; physics)."""
        rr = getattr(self, "_rolling", None)
        if rr is not None:
            rr.after_step()
        cap = getattr(self, "_wrist_capture", None)
        if cap is not None and getattr(self, "_last_step", True):
            try:
                cap.capture(self)
            except Exception:  # noqa: BLE001 - counted; a reading never stops the server
                cap.errors += 1
                if cap.errors <= 5:
                    log.exception("wrist contact capture failed")
        stp = getattr(self, "_wrist_steps", None)   # the wrist guard's qd of every physics step (lab_autonomy/wrist_guard.py; read only)
        if stp is not None:
            try:
                stp.step()
            except Exception:  # noqa: BLE001 - counted; a reading never stops the server
                stp.errors += 1
                if stp.errors <= 5:
                    log.exception("wrist guard step capture failed")
        for name in ("_contact_trace", "_deep_audit"):
            ct = getattr(self, name, None)
            if ct is None:
                continue
            try:
                ct.step()
            except Exception:  # noqa: BLE001 - counted in the answer; a reading never stops the server
                ct.errors += 1
                if ct.errors <= 5:
                    log.exception("%s step failed", name)

    def _init_arms(self, *a, **kw):
        """The arms as openyam-bench sets them up; then, only for a cell with actuators = recorded (a finite drive
        maxForce in the composed stage; jane-hegemon D103), the recorded torque ceilings (lab_autonomy/actuators.py).
        Any other stage: nothing is touched."""
        super()._init_arms(*a, **kw)
        from lab_autonomy import actuators as ACT

        self._actuators = ACT.gate(self)
        if self._actuators is not None:
            self._actuators.install()
            self._physx["actuators"] = self._actuators.info()   # recorded cells only: lineage 8's record is unchanged
            import json

            Path(f"/tmp/labrobots_physx_{_port()}.json").write_text(json.dumps(self._physx, indent=1))

    def _read(self):
        """openyam-bench's joint reading; the gripper effort (gripper_tau) from the motor law (lab_autonomy/wrist_sense.py
        GripEffort; jane-hegemon l12-world/ftfix.md) instead of the finger DOFs' projected joint forces, whose mimic
        follower term GPU PhysX drops in some solver states. LAB_GRIP_EFFORT=joint: openyam-bench's reading unchanged.
        Read-out only."""
        out = super()._read()
        from lab_autonomy import wrist_sense as WS

        out = self._read_arm_tau(out, WS)
        mode = WS.grip_mode()
        if mode == "joint":
            return out
        ge = getattr(self, "_grip_effort", None)
        if ge is None:
            ge = self._grip_effort = WS.GripEffort(self)
        import dataclasses

        for side, a in self._arms.items():
            if not a.grip_idx or side not in out:
                continue
            q = a.view.get_dof_positions().numpy().reshape(-1)
            dq = a.view.get_dof_velocities().numpy().reshape(-1)
            ge.last_joint[side] = out[side].gripper_tau
            ge.last_motor[side] = float(ge.effort(side, a, q, dq))
            if mode == "motor":   # shadow: computed, the old reading answered
                out[side] = dataclasses.replace(out[side], gripper_tau=ge.last_motor[side])
        return out

    def _read_arm_tau(self, out, WS):
        """JointReading.tau = the arm motors' torque by the driver's law (lab_autonomy/wrist_sense.py ArmTau; LAB_ARM_TAU=motor,
        the default): what the real arm's current-based driver reports and what the controls layer (capacity Monitor,
        check_trajectory's thermal seed) reads. LAB_ARM_TAU=shadow: computed and answered beside in wrist.read, the
        reading stays PhysX's projected joint force; =joint: not computed (the old read-out exactly). Read-out only."""
        mode = WS.arm_mode()
        if mode == "joint":
            return out
        import numpy as np

        at = getattr(self, "_arm_tau", None)
        if at is None:
            at = self._arm_tau = WS.ArmTau(self)
        import dataclasses

        for side, a in self._arms.items():
            if side not in out or not len(a.arm_idx):
                continue
            q = a.view.get_dof_positions().numpy().reshape(-1)
            dq = a.view.get_dof_velocities().numpy().reshape(-1)
            m = at.motor(side, a, q, dq)
            at.last[side] = {"t": round(float(self._t), 6), "motor": m, "joint": np.asarray(out[side].tau, float).copy()}
            if mode == "motor":
                out[side] = dataclasses.replace(out[side], tau=m.astype(np.asarray(out[side].tau).dtype))
        return out

    def _revalidate(self) -> None:
        self._grip_effort = None
        self._arm_tau = None
        self._arm_newton = None
        return self._revalidate_lab()

    def _apply(self) -> None:
        act = getattr(self, "_actuators", None)
        dyn = getattr(self, "_dyn", None)
        own = dyn is not None and dyn.command() is not None   # the reflex's command is in force on its arm
        saved = self._cmd
        if own:   # the routine's command is not written on the reflex's arm (one write per step, not two)
            self._cmd = {k: v for k, v in saved.items() if k != dyn.side}
        try:
            if act is None or act.envelope:   # no ceiling, or PhysX's envelope bounds drive + feed-forward: as openyam-bench
                super()._apply()
            else:
                act.apply()
        finally:
            self._cmd = saved
        if own:   # the reflex's command in force replaces the routine's on its arm (dynamics cells only)
            from lab_autonomy.dyn_reflex import apply_mit

            apply_mit(self, dyn)

    def reset(self, seed: int | None = None) -> None:
        er = getattr(self, "_episode_reset", None)   # full episode reset (lab_autonomy/episode_reset.py): dynamics cells
        if er is not None:
            self._last_episode_reset = er.reset()
            rr = getattr(self, "_rolling", None)
            if rr is not None:
                rr.views = {}
        super().reset(seed)
        dyn = getattr(self, "_dyn", None)
        if dyn is not None:   # new episode: the reflex's state, the tracker stream and the timing record start over
            dyn.reset(0 if seed is None else int(seed))

    def dyn_reflex_info(self) -> dict | None:
        """The hook's per-tick timing record (p50 / p99 / max / overruns / missed) for result.json ``dyn_reflex``."""
        dyn = getattr(self, "_dyn", None)
        return None if dyn is None else dyn.info()

    def _revalidate_lab(self) -> None:
        super()._revalidate()
        act = getattr(self, "_actuators", None)
        if act is not None:   # a rebuilt view: the ceilings again (the server's 1e9 is not re-set there either)
            act.install()

    def start(self) -> None:
        super().start()
        rs = dict(self.stage.GetRootLayer().customLayerData.get("renderSettings", {}))
        st = self._carb.settings.get_settings()
        for k, v in rs.items():
            key = "/" + k.replace(":", "/")
            val = [float(x) for x in v] if hasattr(v, "__len__") and not isinstance(v, str) else v
            st.set(key, val)
        # camera choice for a dim corner: open the aperture (LAB_FSTOP, e.g. 2.8) like a videographer would, keeping
        # lab-world's ISO and shutter. The real IMX678 wrist/pole cameras run auto-exposure, so they open up as well.
        if os.environ.get("LAB_FSTOP"):
            st.set("/rtx/post/tonemap/fNumber", float(os.environ["LAB_FSTOP"]))
        log.info("applied stage renderSettings: %s; fNumber now %s", {("/" + k.replace(":", "/")): str(v) for k, v in rs.items()},
                 st.get("/rtx/post/tonemap/fNumber"))
        # a render look the episode asks for (env LAB_RENDER_LOOK or the root's "exowatt:render_look"; none = unchanged)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from lab_autonomy import render_look

        look = render_look.requested(dict(self.stage.GetRootLayer().customLayerData))
        if look:
            for k, v in render_look.settings(look).items():
                st.set(k, v)
            log.info("render look %s: %s", look, render_look.settings(look))
        from lab_autonomy import dyn_reflex

        self._dyn = dyn_reflex.gate(self)   # None unless the stage authors exowatt:dyn_reflex (every record unchanged)
        if self._dyn is not None:
            self._dyn.reset(0)
            self._physx["dyn_reflex"] = {k: v for k, v in self._dyn.spec.items() if k != "config"}
            log.info("per-tick reflex hook: %s", self._physx["dyn_reflex"])
        q = _start_q()
        if q is not None:  # scenario start pose (see _start_q): put the arms there before the first physics step
            for side in ("left", "right"):
                self.set_joint_state(side, q, 0.0)
            log.info("arms start at %s (LAB_START_Q)", q.tolist())
        self._app.update()
        from lab_autonomy import episode_reset, rolling_resistance

        self._rolling = rolling_resistance.gate(self)   # None unless a body authors exowatt:c_rr
        if self._rolling is not None:
            self._physx["rolling_resistance"] = self._rolling.info()["bodies"]
        self._episode_reset = episode_reset.gate(self)   # None unless dynamics cell / LAB_EPISODE_RESET / exowatt:episode_reset
        if self._episode_reset is not None:
            self._episode_reset.take_snapshot()        # the boot state every later reset returns to
            self._physx["episode_reset"] = self._episode_reset.tier


def _start_q():
    """LAB_START_Q="j1,...,j6": the arms' pose when the scenario starts, instead of Anvil's home. For a cell rolled up
    to a machine with its arms tucked (the furnace scenario: at Anvil's home the grippers would sit inside the
    furnace's front, 0.38 m ahead of the bracket). Scenario setup only; the robot's motion is unchanged."""
    v = os.environ.get("LAB_START_Q")
    if not v:
        return None
    import numpy as np

    return np.array([float(x) for x in v.split(",")], float)


isaac.IsaacBackend = LabIsaacBackend  # cmd_serve imports it from the module at call time


def _install_machines() -> None:
    """Add the lab machines plugin (robots/lab_autonomy/machines.py) to every BenchServer this process creates."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import openyam_bench.server.core as core
    from lab_autonomy.machines import MachinesPlugin
    from lab_autonomy.era2_look import Era2LookPlugin
    from lab_autonomy.particle_world import ParticleWorldPlugin
    from lab_autonomy.wipe_cover import WipeCoverPlugin
    from lab_autonomy.wrist_sense import WristSensePlugin
    from lab_autonomy.contact_trace import ContactTracePlugin
    from lab_autonomy.deep_contact import DeepContactPlugin

    orig = core.BenchServer.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        self.backend._bench_server = self   # the full episode reset puts the routine controllers back too
        self.plugins.append(MachinesPlugin())
        # wrist force/torque reading (op wrist.read): measurement only, passive until the first read
        self.plugins.append(WristSensePlugin())
        # world.particles / world.deformable (particle scenes; empty answers elsewhere): measurement only, passive
        self.plugins.append(ParticleWorldPlugin())
        # Era-2 liquid look (render only): only when the stage's root layer asks for it (lab_autonomy/era2_look.py)
        self.plugins.append(Era2LookPlugin())
        # world.wiped (wipe scenes: coverage from the wiper's contact reports; empty answers elsewhere): measurement only
        self.plugins.append(WipeCoverPlugin())
        # world.contacts (opt-in LAB_CONTACT_TRACE=1: the robot links' per-frame contact summary; {"on": false} otherwise)
        self.plugins.append(ContactTracePlugin())
        # world.deep_contacts (opt-in LAB_DEEP_CONTACT_AUDIT=1: the props' deep first contacts; {"on": false} otherwise)
        self.plugins.append(DeepContactPlugin())
        q = _start_q()
        if q is not None:  # the arm controllers hold the scenario start pose, not Anvil's home
            for c in self.arms.values():
                c.q_target = q.copy()
                c.gripper_target = 0.0

    core.BenchServer.__init__ = init


_install_machines()

if __name__ == "__main__":
    from openyam_bench.cli import main

    sys.exit(main(sys.argv[1:]))
