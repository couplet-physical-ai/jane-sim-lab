"""Behaviour of moisture_analyzer_white: halogen moisture analyzer (weighing as bench_scale_ne + drying program).

Pure Python + pxr. The reading comes from physics only: the real normal force on the pan (PhysX contact report on
the pan link, every contact with a body that is not part of the instrument: PanLoad below), gross_g = F / g * 1000.
(The pan's prismatic joint + drive is the force-restoration servo; its deflection k (q_zero - q) is only the
fallback when contact reports are unavailable: a 1 mg load moves a 7000 N/m pan by 1.4 nm, below float32 pose
resolution, which is why the deflection reading was 87 mg off.) The zero is captured at power-on (the balance
zeroes itself when switched on with an empty pan). The display shows the 1 s mean (stabilization <= 1.0 s per catalogue),
rounded to 1 mg, minus the tare. key_onoff toggles power, key_tare (or exowatt:cmd_tare) tares.
"""
from __future__ import annotations

from collections import deque

G = 9.81


class PanLoad:
    """Real normal force on the pan: PhysX contact report (PhysxContactReportAPI on the pan link, authored by the
    build) summed over every contact pair between the pan and a body that is not part of this instrument, vertical
    impulse / dt. This is the force the pan's force-restoration servo balances, i.e. what the real cell measures.
    Per shape pair the mean of its last 0.5 s of reported forces is kept until PhysX reports the pair LOST: a
    resting sample and the pan go to sleep together and a sleeping pair sends no reports, but nothing changes while
    asleep (anything touching them wakes them), so the held mean is the true load (a single step's impulse of a
    faceted ball rocking on its contact patch scatters by ~0.3 %, hence the mean, not the last sample). Falls back to the drive deflection k (q_zero - q) when
    omni.physx is not available (pure-USD runtimes)."""

    def __init__(self, root_path, pan="pan"):
        self.pan = f"{root_path}/{pan}"
        self.own = f"{root_path}/"
        self.iface = None
        try:
            import omni.physx  # noqa: PLC0415 (Isaac only; never at module level)
            from pxr import PhysicsSchemaTools  # noqa: PLC0415
            self.iface = omni.physx.get_physx_simulation_interface()
            self.i2p = PhysicsSchemaTools.intToSdfPath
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
        self.load = PanLoad(self.root_path)
        self.f_zero = None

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
        if self._pressed_edge("onoff"):
            self._set("power", not bool(self._get("power", True)))
            self.q_zero, self.f_zero, self.power_t = None, None, self.t
            self.buf.clear()
        try:
            q = self.joint_pos("pan_load")
            closed = self.joint_pos("hood_hinge") < 0.035
            self._set("hood_closed", bool(closed))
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
        net = gross - float(self._get("tare_g", 0.0))
        self._program(dt, net, stable, closed)
        loss = float(self._loss)
        self._set("reading_g", round(net - loss, 3))
        self._set("stable", bool(stable))

    _loss = 0.0
    _t_dry = 0.0

    def _program(self, dt, net, stable, closed):
        """Drying program: start (key/cmd) needs power, hood closed, a stable sample > 0.5 g. The chamber heats
        first-order to the setpoint (tau 40 s, estimate for a 400 W halogen); moisture leaves as
        m0 * frac * (1 - exp(-t / tau_dry)), tau_dry = 60 s at 105 C (estimate); done at program_time_s."""
        import math
        st = self._get("state", "idle")
        T = float(self._get("chamber_temp_c", 25.0))
        sp = float(self._get("setpoint_c", 105.0))
        if self._pressed_edge("start") or self._get("cmd_start", False):
            self._set("cmd_start", False)
            why = [w for w, ok in (("hood open", closed), ("no sample on the pan", net > 0.5),
                                   ("reading not stable", stable)) if not ok]
            if why:
                self._set("error", "; ".join(why))
                self._set("state", "error")
                return
            self._set("error", "")
            self._set("start_mass_g", round(net, 3))
            self._loss, self._t_dry = 0.0, 0.0
            self._set("state", "drying")
            st = "drying"
        if st == "drying":
            if not closed:
                self._set("state", "error")
                self._set("error", "hood opened during drying")
                return
            self._t_dry += dt
            T += (sp - T) * dt / 40.0
            m0 = float(self._get("start_mass_g", 0.0))
            frac = float(self._get("sample_moisture_frac", 0.0))
            self._loss = m0 * frac * (1.0 - math.exp(-self._t_dry / 60.0))
            self._set("elapsed_s", float(self._t_dry))
            self._set("moisture_pct", float(100.0 * self._loss / m0) if m0 > 0 else 0.0)
            if self._t_dry >= float(self._get("program_time_s", 600.0)):
                self._set("state", "done")
        else:
            T += (25.0 - T) * dt / 120.0
            if st == "idle":
                self._loss = 0.0
        self._set("chamber_temp_c", float(T))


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
    ctx.set_attr("program_time_s", 6.0)
    ctx.set_attr("sample_moisture_frac", 0.002)
    ctx.step(1.5)
    res["zero_empty"] = {"pass": abs(ctx.attr("reading_g")) <= 0.005, "reading_g": ctx.attr("reading_g")}
    ctx.set_attr("cmd_start", True)
    ctx.step(0.1)
    res["start_refused_empty"] = {"pass": ctx.attr("state") == "error", "error": ctx.attr("error")}
    # open the hood by its lip, place a densetone on the pan, close the hood
    ctx.press("hood_lip", 7.0, 1.0)
    ctx.press("hood_lip", 4.0, 0.5)
    q = ctx.joint_pos("hood_hinge")
    res["hood_opens"] = {"pass": q > 0.85, "q": q}
    px, py = g["pan_xy"]
    w = rw.Transform(Gf.Vec3d(px, py, g["pan_top"] + 0.02))
    ball = _spawn_densetone(ctx, "dt_dry", (w[0], w[1], w[2]))
    ctx.step(1.0)
    ctx.press("hood_lip", -0.5, 1.5)
    ctx.step(1.5)
    m = _ball_mass(ball)
    rd = ctx.attr("reading_g")
    res["reads_densetone"] = {"pass": m is not None and abs(rd - m * 1000) <= 0.02 and bool(ctx.attr("hood_closed")),
                              "reading_g": rd, "true_g": None if m is None else round(m * 1000, 3),
                              "hood_q": ctx.joint_pos("hood_hinge")}
    # start the drying program with the Start key
    ctx.set_attr("state", "idle")
    ctx.press("key_start", 3.0, 0.3)
    ctx.step(0.5)
    res["drying_starts"] = {"pass": ctx.attr("state") == "drying", "state": ctx.attr("state"), "error": ctx.attr("error")}
    ctx.step(6.5)
    res["drying_done"] = {"pass": ctx.attr("state") == "done" and ctx.attr("chamber_temp_c") > 30.0,
                          "state": ctx.attr("state"), "moisture_pct": ctx.attr("moisture_pct"),
                          "chamber_temp_c": ctx.attr("chamber_temp_c"), "reading_g": ctx.attr("reading_g")}
    ctx.log(f"moisture: {res['drying_done']}")
    return res
