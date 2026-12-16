"""Behaviour of furnace_tube_carbolite (Carbolite TS1 12/60/150 split tube furnace + Thermtest STF-1000 stage).
Pure Python (pxr only, no Isaac import at module level). Behavior(stage, root_path).step(dt) reads the rocker,
the 3 controller keys, the lid hinge, the two latches and the carrier slide (from the harness when present,
else from the USD link transforms relative to <root>/body vs. the authored pose) and runs:

Thermal model (one lumped node = heating chamber + work tube; the sample lags it):
    C dT/dt = P - G (T - T_amb)
    P_max = 750 W (data sheet). Heat-up 99 min to 1100 C (data sheet, 100 C below max, empty quartz tube) and a
    full-power steady state of 1250 C (the 1200 C furnace with ~50 C headroom: estimate) give
    G = 750 / 1225 = 0.612 W/K and tau = 99 min / ln(1225 / 150) = 47.1 min -> C = 1.73 kJ/K.
    Lid open: G x 8 (the open split body radiates; estimate). Sample: first-order lag, tau 3 min (estimate,
    a 25 mm ceramic sphere in the 44 mm tube).
Controller: PID-like proportional band 20 C + integral (estimates); setpoint 25-1000 C (STF-1000 limit).
    Keys: Page toggles home (tube temperature) <-> SP; Up / Down +-1 C on SP while SP is shown (held 1 s:
    repeat 10/s). Simulation shortcut: write exowatt:setpoint_c.
Interlocks (heater_on false -> element power 0):
    - power off (rocker);
    - lid open (> 2 deg) or either latch not closed (> 10 deg): the split body's safety switch (estimate:
      Carbolite fits door/lid switches to opening furnaces; TS data sheet does not state it);
    - coolant: exowatt:coolant_ok (input, wire it to chiller_cw5200 exowatt:supply_ok) false while powered ->
      exowatt:coolant_trip latches, heater off, state 'coolant_trip', until command 'reset' with coolant ok
      (Thermtest: the STF requires chilled water 10-20 C).
Vacuum (STF rotary pump, estimates): carrier seated + pump on + gas valve closed: p -> 0.02 mbar with
    tau 20 s; gas valve open: p -> 1013 mbar (backfill) tau 5 s; pump off and valve closed: leak +0.01 mbar/s;
    carrier not seated: 1013 mbar.
heat_to_coolant_w = 0.08 x element power + 15 W x (T - amb)/1000 (water-cooled flange: estimate) -> feed
    chiller_cw5200 exowatt:heat_load_w.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from coulomb import CoulombJoint  # noqa: E402

P_MAX = 750.0
T_SS = 1250.0
G_LOSS = P_MAX / (T_SS - 25.0)
TAU = 99.0 * 60.0 / math.log((T_SS - 25.0) / (T_SS - 1100.0))
C_TH = G_LOSS * TAU
LID_G_FACTOR = 8.0
TAU_SAMPLE = 180.0
SP_MIN, SP_MAX = 25.0, 1000.0
XP, TI = 20.0, 300.0
KEYS = ("page", "down", "up")
KEY_DOWN_M = -0.00025         # contact closes at half stroke (estimate)
KEY_SNAP_M = -0.00008          # tactile dome collapses past its force peak (0.08 mm, estimate)
KEY_RESET_M = -0.00004         # ... and re-forms on the way back (hysteresis, estimate)
KEY_PRE_SNAPPED = 0.004        # drive target after the collapse: 0.9 N bottomed vs 1.6-1.7 N peak (snap ratio ~0.55)
LID_OPEN_RAD = math.radians(2.0)
LATCH_OPEN_RAD = math.radians(10.0)
CARRIER_SEATED_M = 0.002
SNAP_OFF = 1.0
LATCH_SNAP_OFF = 0.5


class TubeFurnaceModel:
    def __init__(self, T=25.0, amb=25.0, sp=25.0):
        self.T = self.Ts = float(T)
        self.amb, self.sp = float(amb), float(sp)
        self.enabled = False
        self.lid_open = False
        self.integ = 0.0
        self.out = 0.0
        self.p = 1013.0

    def step(self, dt):
        if self.enabled:
            e = self.sp - self.T
            self.integ = min(max(self.integ + dt * e / TI, -XP), XP)
            self.out = min(max((e + self.integ) / XP, 0.0), 1.0)
        else:
            self.out, self.integ = 0.0, 0.0
        P = self.out * P_MAX
        g = G_LOSS * (LID_G_FACTOR if self.lid_open else 1.0)
        n = max(1, int(dt / 5.0) + 1)
        h = dt / n
        for _ in range(n):
            self.T += h * (P - g * (self.T - self.amb)) / C_TH
            self.Ts += (self.T - self.Ts) * (1.0 - math.exp(-h / TAU_SAMPLE))
        return P

    def vac_step(self, dt, seated, pump, valve):
        if not seated:
            self.p = 1013.0
        elif valve:
            self.p += (1013.0 - self.p) * (1.0 - math.exp(-dt / 5.0))
        elif pump:
            self.p = 0.02 + (self.p - 0.02) * math.exp(-dt / 20.0)
        else:
            self.p = min(1013.0, self.p + 0.01 * dt)


def _pxr():
    from pxr import Usd, UsdGeom, UsdPhysics
    return Usd, UsdGeom, UsdPhysics


LINKS = ("rocker", "key_page", "key_down", "key_up", "lid", "latch_l", "latch_r", "carrier")


class Behavior:
    def __init__(self, stage, root_path):
        self.stage, self.rp = stage, str(root_path)
        self.root = stage.GetPrimAtPath(self.rp)
        self.harness = None
        meta = self.root.GetCustomDataByKey("exowatt") or {}
        self.stop_on = float(meta.get("rocker_stop_on_rad", -0.43))
        self.latch_open = float(meta.get("latch_open_rad", 0.77))
        g = self._get
        self.m = TubeFurnaceModel(T=g("tube_temp_c", 25.0), amb=g("ambient_c", 25.0), sp=g("setpoint_c", 25.0))
        self.keys = {k: dict(down=False, t=0.0, rep=0.0) for k in KEYS}
        self.show_sp = False
        self.trip = False
        self._written = {}
        self._rel0 = {ln: self._rel(ln) for ln in LINKS}
        self._drv, self._tgt = {}, {}
        self.t = 0.0
        # carrier O-ring / rail friction: Coulomb stick-slip on carrier_slide's own drive (GPU ignores drive damping)
        self._carrier_fr = CoulombJoint(stage, f"{self.rp}/joints/carrier_slide", float(g("carrier_friction_n", 0.0)),
                                        float(g("carrier_presliding_m", 0.001)))

    def _get(self, n, d=None):
        a = self.root.GetAttribute(f"exowatt:{n}")
        v = a.Get() if a and a.IsValid() else None
        return d if v is None else v

    def _set(self, n, v):
        if self._written.get(n) == v:
            return
        a = self.root.GetAttribute(f"exowatt:{n}")
        if a and a.IsValid():
            a.Set(v)
            self._written[n] = v

    def _rel(self, link):
        Usd, UsdGeom, _ = _pxr()
        p = self.stage.GetPrimAtPath(f"{self.rp}/{link}")
        b = self.stage.GetPrimAtPath(f"{self.rp}/body")
        if not p or not b:
            return None
        w = lambda q: UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default())  # noqa: E731
        return w(p) * w(b).GetInverse()

    def _q(self, joint, link, kind, axis):
        h = self.harness
        if h is not None:
            try:
                return float(h.joint_pos(joint))
            except Exception:  # noqa: BLE001
                pass
        r, r0 = self._rel(link), self._rel0.get(link)
        if r is None or r0 is None:
            return 0.0
        if kind == "lin":
            return float((r.ExtractTranslation() - r0.ExtractTranslation())[axis])
        rr = (r0.GetInverse() * r).ExtractRotation()
        ang = math.radians(rr.GetAngle()) * (1.0 if rr.GetAxis()[axis] >= 0 else -1.0)
        return math.atan2(math.sin(ang), math.cos(ang))

    def _snap(self, joint, q, lo_side_tgt, hi_side_tgt, mid):
        if joint not in self._drv:
            _, _, UsdPhysics = _pxr()
            self._drv[joint] = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(f"{self.rp}/joints/{joint}"), "angular")
        tgt = lo_side_tgt if q < mid else hi_side_tgt
        d = self._drv[joint]
        if self._tgt.get(joint) != tgt and d.GetTargetPositionAttr():
            d.GetTargetPositionAttr().Set(math.degrees(tgt))
            self._tgt[joint] = tgt

    def _key_dome(self, k, q):
        """tactile dome: the key's spring target drops after the force peak (snap) and is restored when the key
        comes back up (real dome force curve: peak -> collapse -> bottom; return at the lower force)."""
        j = f"key_{k}"
        if j not in self._drv:
            _, _, UsdPhysics = _pxr()
            d = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(f"{self.rp}/joints/{j}"), "linear")
            self._drv[j] = d
            self._tgt[j + "_pre"] = float(d.GetTargetPositionAttr().Get()) if d.GetTargetPositionAttr() else 0.008
            self._tgt[j] = self._tgt[j + "_pre"]
        snapped = self._tgt[j] != self._tgt[j + "_pre"]
        tgt = self._tgt[j]
        if not snapped and q < KEY_SNAP_M:
            tgt = KEY_PRE_SNAPPED
        elif snapped and q > KEY_RESET_M:
            tgt = self._tgt[j + "_pre"]
        if tgt != self._tgt[j] and self._drv[j].GetTargetPositionAttr():
            self._drv[j].GetTargetPositionAttr().Set(tgt)
            self._tgt[j] = tgt

    def _keys(self, dt):
        qk = {k: self._q(f"key_{k}", f"key_{k}", "lin", 0) for k in KEYS}
        for k in KEYS:
            self._key_dome(k, qk[k])
        down = {k: qk[k] < KEY_DOWN_M for k in KEYS}
        for k, st in self.keys.items():
            if down[k] and not st["down"]:
                st.update(down=True, t=0.0, rep=0.0)
                self._press(k)
            elif down[k]:
                st["t"] += dt
                if st["t"] >= 1.0 and k != "page":
                    st["rep"] += dt
                    while st["rep"] >= 0.1:
                        st["rep"] -= 0.1
                        self._press(k)
            else:
                st["down"] = False

    def _press(self, k):
        m = self.m
        if not self._power:
            return
        if k == "page":
            self.show_sp = not self.show_sp
        elif self.show_sp:
            m.sp = min(SP_MAX, max(SP_MIN, m.sp + (1.0 if k == "up" else -1.0)))
            self._set("setpoint_c", float(m.sp))

    def step(self, dt):
        m = self.m
        self.t += dt
        for n, attr in (("setpoint_c", "sp"), ("ambient_c", "amb")):
            v = self._get(n)
            if v is not None and self._written.get(n) != v:
                setattr(m, attr, min(SP_MAX, max(SP_MIN, float(v))) if n == "setpoint_c" else float(v))
                self._written[n] = v
        ts = float(self._get("time_scale", 1.0))
        qr = self._q("rocker_pivot", "rocker", "ang", 1)
        self._snap("rocker_pivot", qr, self.stop_on - SNAP_OFF, SNAP_OFF, self.stop_on / 2)
        self._power = qr < self.stop_on * 0.5
        ql = self._q("lid_hinge", "lid", "ang", 1)
        lat = {}
        for s in ("l", "r"):
            q = self._q(f"latch_{s}_pivot", f"latch_{s}", "ang", 1)
            self._snap(f"latch_{s}_pivot", q, -LATCH_SNAP_OFF, self.latch_open + LATCH_SNAP_OFF, self.latch_open / 2)
            lat[s] = q
        qc = self._q("carrier_slide", "carrier", "lin", 1)
        if self.harness is not None:            # live joint position only (USD poses are frozen under GPU dynamics)
            self._carrier_fr.step(qc, dt)
        lid_open = ql < -LID_OPEN_RAD
        latched = all(v < LATCH_OPEN_RAD for v in lat.values())
        seated = qc < CARRIER_SEATED_M
        cool = bool(self._get("coolant_ok", True))
        cmd = str(self._get("command", "") or "")
        if cmd:
            if cmd == "reset" and cool:
                self.trip = False
            self._set("command", "")
            a = self.root.GetAttribute("exowatt:command")
            if a:
                a.Set("")
        if self._power and not cool:
            self.trip = True
        self._keys(dt)
        m.lid_open = lid_open
        m.enabled = self._power and not lid_open and latched and not self.trip and cool
        P = m.step(dt * ts)
        m.vac_step(dt * ts, seated, bool(self._get("vacuum_pump_on", False)), bool(self._get("gas_valve_open", False)))
        if not self._power:
            state = "off"
        elif self.trip:
            state = "coolant_trip"
        elif lid_open or not latched:
            state = "interlock"
        elif m.sp > m.T + 5.0:
            state = "heating"
        elif abs(m.sp - m.T) <= 5.0 and m.sp > m.amb + 5.0:
            state = "holding"
        else:
            state = "idle"
        self._set("power", self._power)
        self._set("heater_on", m.enabled)
        self._set("element_power_w", float(round(P, 3)))
        self._set("output_pct", float(round(100.0 * m.out, 2)))
        self._set("tube_temp_c", float(round(m.T, 3)))
        self._set("sample_temp_c", float(round(m.Ts, 3)))
        self._set("lid_open", lid_open)
        self._set("latched", latched)
        self._set("carrier_inserted", seated)
        self._set("coolant_trip", self.trip)
        self._set("heat_to_coolant_w", float(round(0.08 * P + 15.0 * (m.T - m.amb) / 1000.0, 3)))
        self._set("vacuum_mbar", float(round(m.p, 4)))
        self._set("state", state)
        disp = "" if not self._power else ("CooL" if self.trip else (f"SP {m.sp:.0f}" if self.show_sp else f"{m.T:.0f}"))
        self._set("display", disp)


# ------------------------------------------------------------------------------------ validation scenario
def validation_scenario(ctx):
    res = {}
    ctx.set_attr("time_scale", 1.0)
    ctx.step(0.3)
    res["off_at_start"] = {"pass": ctx.attr("power") is False and ctx.attr("heater_on") is False,
                           "latched": ctx.attr("latched"), "carrier_inserted": ctx.attr("carrier_inserted")}
    r = ctx.press("rocker/aff_on", 10.0, 0.4)
    ctx.step(0.3)
    res["switch_on"] = {"pass": ctx.attr("power") is True and ctx.attr("heater_on") is True, "press": r,
                        "state": ctx.attr("state")}
    ctx.press("key_page/aff_page", 4.0, 0.2)
    ctx.step(0.2)
    sp0 = ctx.attr("setpoint_c")
    for _ in range(2):
        ctx.press("key_up/aff_up", 4.0, 0.2)
        ctx.step(0.2)
    sp1 = ctx.attr("setpoint_c")
    ctx.press("key_down/aff_down", 4.0, 0.2)
    ctx.step(0.2)
    sp2 = ctx.attr("setpoint_c")
    res["keys_change_setpoint"] = {"pass": abs(sp1 - sp0 - 2) < 1e-6 and abs(sp2 - sp1 + 1) < 1e-6,
                                   "sp0": sp0, "after_2_up": sp1, "after_down": sp2, "display": ctx.attr("display")}
    ctx.set_attr("setpoint_c", 1000.0)
    ctx.set_attr("time_scale", 600.0)          # 1 s = 10 min
    T0, t0 = ctx.attr("tube_temp_c"), ctx.behavior.t
    ctx.step(1.0)
    T1 = ctx.attr("tube_temp_c")
    res["heats_up"] = {"pass": ctx.attr("state") == "heating" and T1 > T0 + 100.0, "T0": T0, "T_10min": T1,
                       "power_w": ctx.attr("element_power_w")}
    ctx.step(14.0)
    T2 = ctx.attr("tube_temp_c")
    res["holds_setpoint"] = {"pass": abs(T2 - 1000.0) < 10.0 and ctx.attr("state") == "holding", "T": T2,
                             "output_pct": ctx.attr("output_pct"), "sample_c": ctx.attr("sample_temp_c")}
    ctx.set_attr("time_scale", 60.0)
    ctx.set_attr("vacuum_pump_on", True)
    ctx.step(3.0)                              # 3 min of pumping (tau 20 s)
    ctx.set_attr("time_scale", 10.0)
    res["vacuum_pumps_down"] = {"pass": ctx.attr("vacuum_mbar") < 5.0, "mbar": ctx.attr("vacuum_mbar")}
    ctx.set_attr("vacuum_pump_on", False)
    ctx.set_attr("coolant_ok", False)
    ctx.step(0.3)
    res["coolant_loss_trips"] = {"pass": ctx.attr("coolant_trip") is True and ctx.attr("heater_on") is False
                                 and ctx.attr("element_power_w") == 0.0, "state": ctx.attr("state")}
    ctx.set_attr("coolant_ok", True)
    ctx.step(0.2)
    still = ctx.attr("coolant_trip")
    ctx.set_attr("command", "reset")
    ctx.step(0.3)
    res["trip_latches_until_reset"] = {"pass": still is True and ctx.attr("coolant_trip") is False
                                       and ctx.attr("heater_on") is True}
    # open the split body through PhysX: release both latches, then lift the handle
    ctx.set_attr("time_scale", 1.0)
    rl = ctx.press("latch_l/aff_release", 3.0, 0.6)
    rr = ctx.press("latch_r/aff_release", 3.0, 0.6)
    ctx.step(0.3)
    res["latches_release"] = {"pass": ctx.attr("latched") is False and ctx.attr("heater_on") is False,
                              "l": ctx.joint_pos("latch_l_pivot"), "r": ctx.joint_pos("latch_r_pivot"),
                              "press_l": rl, "press_r": rr, "state": ctx.attr("state")}
    rh = ctx.press("lid/aff_handle", 25.0, 1.5)
    ctx.step(1.5)
    q = ctx.joint_pos("lid_hinge")
    res["lid_opens_and_stays"] = {"pass": q < -1.0 and ctx.attr("lid_open") is True, "lid_rad": q, "press": rh}
    rc = ctx.press("carrier/aff_handle", 20.0, 2.0)
    ctx.step(0.5)
    qc = ctx.joint_pos("carrier_slide")
    res["carrier_withdraws"] = {"pass": qc > 0.25 and ctx.attr("carrier_inserted") is False
                                and ctx.attr("vacuum_mbar") > 1000.0, "carrier_m": qc, "press": rc}
    r = ctx.press("rocker/aff_off", 10.0, 0.4)
    ctx.step(0.3)
    res["switch_off"] = {"pass": ctx.attr("power") is False and ctx.attr("heater_on") is False}
    return res


if __name__ == "__main__":       # model self-test (no USD)
    m = TubeFurnaceModel()
    m.enabled, m.sp = True, 1200.0
    t, hit = 0.0, {}
    while t < 4 * 3600:
        m.step(10.0)
        t += 10.0
        for lvl in (500, 1000, 1100):
            if lvl not in hit and m.T >= lvl:
                hit[lvl] = round(t / 60, 1)
    print(f"C {C_TH:.0f} J/K G {G_LOSS:.3f} W/K tau {TAU/60:.1f} min; reach (min) {hit}; T(4h) {m.T:.1f} out {m.out:.2f}")
