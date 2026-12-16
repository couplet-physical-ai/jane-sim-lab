"""Behaviour of bench_scale_ne: Sartorius Entris II BCA1203I-1S (1220 g x 1 mg).

Pure Python + pxr. The reading comes from physics only: the real normal force on the pan (PhysX contact report on
the pan link, every contact with a body that is not part of the instrument: PanLoad below), gross_g = F / g * 1000.
(The pan's prismatic joint + drive is the force-restoration servo; its deflection k (q_zero - q) is only the
fallback when contact reports are unavailable: a 1 mg load moves a 7000 N/m pan by 1.4 nm, below float32 pose
resolution, which is why the deflection reading was 87 mg off.) The zero is captured at power-on (the balance
zeroes itself when switched on with an empty pan). The display shows the 1 s mean (stabilization <= 1.0 s per catalogue),
rounded to 1 mg, minus the tare. key_onoff toggles power, key_tare (or exowatt:cmd_tare) tares.
Draft-shield door rail friction: Coulomb stick-slip on each door slide's own drive (CoulombJoint, stepped every
physics step with the live joint position when a harness is attached; GPU PhysX ignores pure drive damping).
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from coulomb import CoulombJoint  # noqa: E402

DOORS = ("door_l_slide", "door_r_slide", "door_top_slide")

G = 9.81


class PanLoad:
    """Real normal force on the pan: PhysX contact report (PhysxContactReportAPI on the pan link, authored by the
    build) summed over every contact pair between the pan and a body that is not part of this instrument, vertical
    impulse / dt. This is the force the pan's force-restoration servo balances, i.e. what the real cell measures.
    Per shape pair the mean of its last 0.5 s of reported forces (a single step's impulse of a faceted ball rocking
    on its contact patch scatters by ~0.3 %, hence the mean). While a load is on the pan the pan is kept awake
    (wake_up every step), like the real servo that never stops measuring: a sleeping pair sends no reports, and
    PhysX sleeps a body ~0.4 s after it drops below its sleep threshold (still moving at up to ~1 cm/s), so a held
    pre-sleep mean froze the tail of the set-down (2026-11-14: +0.04..+0.13 g placed, +1.5 g dropped 5 mm, on a
    24.8 g densetone; awake: 24.800 g). With the pan empty the island sleeps as before. Falls back to the drive deflection k (q_zero - q) when
    omni.physx is not available (pure-USD runtimes)."""

    def __init__(self, root_path, pan="pan", stage=None):
        self.pan = f"{root_path}/{pan}"
        self.own = f"{root_path}/"
        self.iface = None
        self.wake = None
        try:
            import omni.physx  # noqa: PLC0415 (Isaac only; never at module level)
            from pxr import PhysicsSchemaTools  # noqa: PLC0415
            self.iface = omni.physx.get_physx_simulation_interface()
            self.i2p = PhysicsSchemaTools.intToSdfPath
            if stage is not None:  # wake_up(stage id, body path) keeps the loaded pan awake (see force_n)
                from pxr import Sdf, UsdUtils  # noqa: PLC0415
                sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
                pid = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(self.pan))
                self.wake = lambda: self.iface.wake_up(sid, pid)
        except Exception:  # noqa: BLE001
            self.iface = None
        self.pairs = {}

    def force_n(self, dt):
        """Vertical load (N) from the last physics step, or None if contact reports are unavailable."""
        if self.iface is None or dt <= 0:
            return None
        try:
            heads, data = self.iface.get_contact_report()
        except Exception:  # noqa: BLE001
            return None
        for h in heads:
            a0, a1 = str(self.i2p(h.actor0)), str(self.i2p(h.actor1))
            if a0 == self.pan:
                other = a1
            elif a1 == self.pan:
                other = a0
            else:
                continue
            if other.startswith(self.own):
                continue
            key = (int(h.collider0), int(h.collider1))
            if "LOST" in str(h.type).upper():
                self.pairs.pop(key, None)
                continue
            if h.num_contact_data <= 0:
                continue
            iz = sum(float(data[i].impulse[2]) for i in range(h.contact_data_offset,
                                                             h.contact_data_offset + h.num_contact_data))
            hist = self.pairs.setdefault(key, [])
            hist.append(abs(iz) / dt)
            if len(hist) > max(1, int(round(0.5 / dt))):
                del hist[0]
        # Keep the pan awake while it carries a load, as the real balance's force-restoration servo keeps measuring.
        # Left to itself PhysX puts the pan + load to sleep ~0.4 s after they drop below the sleep threshold
        # (mass-normalized energy 5e-5: still moving at up to ~1 cm/s); a sleeping pair sends no reports, so the held
        # 0.5 s mean froze the tail of the set-down (impact, bounces, rocking): +0.04..+0.13 g placed, +1.5 g dropped
        # 5 mm, on a 24.8 g densetone (praxis-data, 2026-11-14). Awake, the 0.5 s mean converges to the static load.
        if self.wake is not None and any(self.pairs.values()):
            try:
                self.wake()
            except Exception:  # noqa: BLE001
                self.wake = None
        f = sum(sum(h) / len(h) for h in self.pairs.values() if h)
        return self._guard(heads, f, dt)

    def _guard(self, heads, f, dt):
        """The live read-out guard (physical-ai-lab robots/lab_autonomy/wrist_guard.py PanGuard; jane-hegemon
        l12-world/wristguard-tolerance.md 2.1): the reading against |g| x the USD masses of the bodies resting on the
        pan alone; beyond the tolerance the reading is that estimate. Read-out only; without lab_autonomy: unchanged."""
        try:
            g = getattr(self, "_pan_guard", None)
            if g is None:
                from lab_autonomy import wrist_guard as WG  # noqa: PLC0415 (lab server only)
                import omni.usd  # noqa: PLC0415
                g = self._pan_guard = WG.PanGuard(omni.usd.get_context().get_stage(), self.pan, self.own, self.own.rstrip("/"))
            self._guard_t = getattr(self, "_guard_t", 0.0) + dt
            ready = bool(self.pairs) and all(len(h) >= max(1, int(round(0.5 / dt))) for h in self.pairs.values() if h)
            return g.check(heads, f, self._guard_t, ready)
        except Exception:  # noqa: BLE001 - no guard available: the reading as before
            self._pan_guard = False if getattr(self, "_pan_guard", None) is None else self._pan_guard
            return f


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = str(root_path)
        self.root = stage.GetPrimAtPath(self.root_path)
        self.harness = None
        g = dict((self.root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}) or {})
        self.k = float(g.get("pan_k", 7000.0))
        self.t = 0.0
        self.q_zero = None
        self.buf = deque()
        self.keys_prev = {}
        self.power_t = 0.0
        self.load = PanLoad(self.root_path, stage=stage)
        self.f_zero = None
        # door rail friction: Coulomb stick-slip on each slide's own drive (GPU ignores drive damping)
        self._door_fr = {j: CoulombJoint(stage, f"{self.root_path}/joints/{j}",
                                         float(self._get(f"{j}_friction_n", 0.0) or 0.0),
                                         float(self._get(f"{j}_presliding_m", 0.001) or 0.001),
                                         stick_damping=float(self._get(f"{j}_stick_damping_nsm", 0.0) or 0.0))
                         for j in DOORS}

    def _get(self, name, default=None):
        a = self.root.GetAttribute(f"exowatt:{name}")
        return a.Get() if a and a.HasValue() else default

    def _set(self, name, value):
        a = self.root.GetAttribute(f"exowatt:{name}")
        if a:
            a.Set(value)

    def joint_pos(self, name):
        if self.harness is None:
            raise RuntimeError("joint positions come from the harness / lab runtime (ctx.joint_pos)")
        return float(self.harness.joint_pos(name))

    def _pressed_edge(self, key):
        try:
            down = self.joint_pos(f"key_{key}") < -0.0003
        except Exception:  # noqa: BLE001
            return False
        prev = self.keys_prev.get(key, False)
        self.keys_prev[key] = down
        return down and not prev

    def step(self, dt):
        self.t += dt
        if self.harness is not None:            # live joint position only (USD poses are frozen under GPU dynamics)
            for j, fr in self._door_fr.items():
                try:
                    fr.step(self.joint_pos(j), dt)
                except Exception:  # noqa: BLE001
                    pass
        if self._pressed_edge("onoff"):
            self._set("power", not bool(self._get("power", True)))
            self.q_zero, self.f_zero, self.power_t = None, None, self.t
            self.buf.clear()
        try:
            q = self.joint_pos("pan_load")
            closed = all(self.joint_pos(j) > -0.003 for j in ("door_l_slide", "door_r_slide", "door_top_slide"))
            self._set("doors_closed", bool(closed))
        except Exception:  # noqa: BLE001
            return
        if not self._get("power", True):
            self._set("reading_g", 0.0)
            self._set("stable", False)
            return
        f = self.load.force_n(dt)
        if f is None:                           # fallback: drive deflection (coarse, see module doc)
            f = self.k * (self.q_zero - q) if self.q_zero is not None else 0.0
        if self.q_zero is None:                 # power-on zeroing after 0.3 s settling
            if self.t - self.power_t < 0.3:
                return
            self.q_zero, self.f_zero = q, f
            self.buf.clear()
        self.buf.append((self.t, f))
        while self.buf and self.t - self.buf[0][0] > 1.0:
            self.buf.popleft()
        fs = [b[1] for b in self.buf]
        recent = [b[1] for b in self.buf if self.t - b[0] <= 0.25]
        gross = (sum(fs) / len(fs) - self.f_zero) / G * 1000.0
        spread = abs(sum(recent) / len(recent) - sum(fs) / len(fs)) / G * 1000.0
        stable = spread < 0.005 and self.t - self.buf[0][0] > 0.9
        if self._pressed_edge("tare") or self._get("cmd_tare", False):
            self._tare_pending = True
            self._set("cmd_tare", False)
        if getattr(self, "_tare_pending", False) and stable:      # tare executes once the reading is stable
            self._set("tare_g", round(gross, 3))
            self._tare_pending = False
        self._set("gross_g", round(gross, 3))
        self._set("reading_g", round(gross - float(self._get("tare_g", 0.0)), 3))
        self._set("stable", bool(stable))


# ------------------------------------------------------------------------------ validation scenario
def _spawn_densetone(ctx, name, pos):
    from pathlib import Path
    from pxr import Gf, UsdGeom
    usd = Path(__file__).resolve().parents[1] / "densetone" / "densetone.usda"
    p = ctx.stage.DefinePrim(f"/World/{name}", "Xform")
    p.GetReferences().AddReference(str(usd))
    p.GetVariantSets().GetVariantSet("shape").SetVariantSelection("sphere")
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return p


def _ball_mass(p):
    from pxr import Usd, UsdPhysics
    for c in Usd.PrimRange(p):
        if c.HasAPI(UsdPhysics.MassAPI):
            a = UsdPhysics.MassAPI(c).GetMassAttr()
            if a.HasAuthoredValue() and a.Get() > 0:
                return float(a.Get())
    return None


def validation_scenario(ctx):
    from pxr import Gf, Usd, UsdGeom
    res = {}
    root = ctx.stage.GetPrimAtPath(ctx.root_path)
    g = dict((root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}))
    rw = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ctx.step(1.5)
    res["zero_empty"] = {"pass": abs(ctx.attr("reading_g")) <= 0.005, "reading_g": ctx.attr("reading_g")}
    # open the top door (robot pull on the handle), place a densetone on the pan, close the door
    r = ctx.press("top_handle", 3.0, 1.0)
    res["top_door_opens"] = {"pass": ctx.joint_pos("door_top_slide") < -0.08, "q": ctx.joint_pos("door_top_slide")}
    px, py = g["pan_xy"]
    w = rw.Transform(Gf.Vec3d(px, py, g["pan_top"] + 0.02))
    ball = _spawn_densetone(ctx, "dt_weigh", (w[0], w[1], w[2]))
    ctx.step(1.5)
    m = _ball_mass(ball)
    ctx.press("top_handle", -3.0, 1.2)
    ctx.step(1.5)
    rd = ctx.attr("reading_g")
    res["reads_densetone"] = {"pass": m is not None and abs(rd - m * 1000) <= 0.02, "reading_g": rd,
                              "true_g": None if m is None else round(m * 1000, 3), "stable": ctx.attr("stable"),
                              "doors_closed": ctx.attr("doors_closed"),
                              "q_doors": [round(ctx.joint_pos(j), 5) for j in ("door_l_slide", "door_r_slide",
                                                                                "door_top_slide")]}
    # tare with the key -> 0.000 g
    ctx.press("key_tare", 3.0, 0.3)
    ctx.step(2.5)                 # tare executes once stable (<= 1 s stabilization), then the 1 s mean follows
    res["tare_key"] = {"pass": abs(ctx.attr("reading_g")) <= 0.005, "reading_g": ctx.attr("reading_g"),
                       "tare_g": ctx.attr("tare_g")}
    ctx.log(f"densetone {res['reads_densetone']}")
    return res
