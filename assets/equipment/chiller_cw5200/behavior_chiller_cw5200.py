"""Behaviour of chiller_cw5200 (S&A / TEYU CW-5200 recirculating water chiller, T-503 controller).

Pure Python (pxr only, no Isaac import at module level). Behavior(stage, root_path).step(dt) reads the I/O
rocker and the two T-503 key joints and runs a lumped water-tank model; state goes to exowatt:* attrs on /<id>.

  ChillerModel  controller + thermal physics, no USD (unit test: `python behavior_chiller_cw5200.py`)
  Behavior      joints -> model -> attrs

Thermal model (one lumped node: the 6 L tank + the water in the loop):
    C dT/dt = Q_load + Q_pump + UA (T_amb - T) - Q_cool
    C       = 6 kg x 4186 J/kg K + 2.5 kJ/K (evaporator coil, tank wall, pump: estimate) = 27.6 kJ/K
    Q_cool  = 1430 W while the compressor runs (CW-5200 nominal cooling capacity, datasheet; held constant:
              TEYU does not publish the capacity curve vs water / room temperature)
    Q_pump  = 50 W (CW-5200DH pump power 0.05 kW: all of it ends in the water)
    UA      = 4 W/K (tank, hoses and loop gaining heat from the room: estimate)
    Q_load  = exowatt:heat_load_w (written by the tube furnace / STF-1000; W)
Controller T-503 (TEYU product page: +-0.3 C precision, two modes "constant temperature" and "intelligent"):
    on/off compressor with a +-0.3 C band about the target (target = setpoint_c in constant mode, room - 2 C in
    intelligent mode, the factory default being intelligent). No compressor restart delay is modelled: with a
    3 min delay the 300 W case drifts 2.3 C, which contradicts the datasheet's +-0.3 C stability. Keys: UP / DOWN = +-0.1 C per press on the constant
    setpoint (5-35 C range), held 1 s -> repeat 10 / s; display shows the setpoint for 3 s after a key, else
    the water temperature. UP + DOWN held 5 s toggles the mode (estimate of the T-503 key map).
    Alarms (T-503 alarm list): E1 room temperature ultrahigh (> 45 C here), E2 water temperature ultrahigh
    (> 40 C here; thresholds are estimates), 'flow' = flow alarm (blocked loop or low tank level). The ALARM
    lamp lights; the chiller keeps running (TEYU: the alarm output signals the load equipment).
Pump: rated 8 L/min when powered, 0 if exowatt:flow_blocked or not exowatt:water_level_ok.
supply_ok = flow_ok and 10 <= water_temp_c <= 20 (the Thermtest STF-1000 requirement; Carbolite TS1 12/60/150 + Thermtest STF-1000 (public data sheets)).
"""
from __future__ import annotations

CP_W = 4186.0
C_TH = 6.0 * CP_W + 2500.0
Q_COOL = 1430.0
Q_PUMP = 50.0
UA = 4.0
BAND = 0.3
RESTART_S = 0.0                # no anti-short-cycle delay modelled (see docstring)
FLOW_RATED = 8.0
SP_MIN, SP_MAX = 5.0, 35.0
KEYS = ("up", "down")
KEY_DOWN_M = -0.0003           # key travel counted as pressed (stroke 0.5 mm, build script)
ROCKER_STOP_ON = None          # read from the root customData (rocker_stop_on_rad)
ROCKER_ON_FRAC = 0.5           # past half travel the contacts close
SNAP_OFF = 1.0
E1_C, E2_C = 45.0, 40.0


class ChillerModel:
    def __init__(self, water=25.0, ambient=25.0, setpoint=15.0, mode="constant"):
        self.T, self.amb, self.sp, self.mode = float(water), float(ambient), float(setpoint), mode
        self.power = False
        self.comp = False
        self.off_t = RESTART_S          # time since the compressor stopped (starts ready)
        self.load = 0.0
        self.blocked, self.level_ok = False, True

    def target(self):
        return self.amb - 2.0 if self.mode == "intelligent" else self.sp

    def step(self, dt):
        if self.power:
            tg = self.target()
            if self.comp and self.T < tg - BAND:
                self.comp, self.off_t = False, 0.0
            elif not self.comp and self.T > tg + BAND and self.off_t >= RESTART_S:
                self.comp = True
        else:
            if self.comp:
                self.off_t = 0.0
            self.comp = False
        if not self.comp:
            self.off_t += dt
        q_cool = Q_COOL if self.comp else 0.0
        q_pump = Q_PUMP if self.power else 0.0
        load = self.load if self.flow_lpm() > 0 else 0.0     # no flow: the load's heat does not reach the tank
        self.T += dt * (load + q_pump + UA * (self.amb - self.T) - q_cool) / C_TH
        return q_cool

    def flow_lpm(self):
        return FLOW_RATED if (self.power and not self.blocked and self.level_ok) else 0.0

    def alarm(self):
        if not self.power:
            return ""
        if self.flow_lpm() <= 0:
            return "flow"
        if self.T > E2_C:
            return "E2"
        if self.amb > E1_C:
            return "E1"
        return ""


def _pxr():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    return Gf, Usd, UsdGeom, UsdPhysics


class Behavior:
    def __init__(self, stage, root_path):
        self.stage, self.rp = stage, str(root_path)
        self.root = stage.GetPrimAtPath(self.rp)
        self.harness = None
        g = self._get
        self.m = ChillerModel(water=g("water_temp_c", 25.0), ambient=g("ambient_c", 25.0),
                              setpoint=g("setpoint_c", 15.0), mode=g("mode", "constant"))
        meta = self.root.GetCustomDataByKey("exowatt") or {}
        self.stop_on = float(meta.get("rocker_stop_on_rad", -0.4126))
        self.keys = {k: dict(down=False, t=0.0, rep=0.0) for k in KEYS}
        self.chord_t = 0.0
        self.show_sp_t = 0.0
        self._written = {}
        self._rel0 = {ln: self._rel(ln) for ln in ("rocker", "key_up", "key_down")}
        self._snap_drive, self._snap_tgt = None, SNAP_OFF
        self.t = 0.0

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
        _, Usd, UsdGeom, _ = _pxr()
        p = self.stage.GetPrimAtPath(f"{self.rp}/{link}")
        b = self.stage.GetPrimAtPath(f"{self.rp}/body")
        if not p or not b:
            return None
        w = lambda q: UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default())  # noqa: E731
        return w(p) * w(b).GetInverse()

    def _q(self, joint, link, kind, axis):
        import math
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
        rr = (r * r0.GetInverse()).ExtractRotation()
        ang = math.radians(rr.GetAngle()) * (1.0 if rr.GetAxis()[axis] >= 0 else -1.0)
        return math.atan2(math.sin(ang), math.cos(ang))

    def _snap(self, q):
        import math
        if self._snap_drive is None:
            _, _, _, UsdPhysics = _pxr()
            self._snap_drive = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(f"{self.rp}/joints/rocker_pivot"), "angular")
        tgt = self.stop_on - SNAP_OFF if q < self.stop_on / 2 else SNAP_OFF
        if tgt != self._snap_tgt and self._snap_drive.GetTargetPositionAttr():
            self._snap_drive.GetTargetPositionAttr().Set(math.degrees(tgt))
            self._snap_tgt = tgt

    def _keys(self, dt):
        m = self.m
        down = {k: self._q(f"key_{k}", f"key_{k}", "lin", 0) < KEY_DOWN_M for k in KEYS}
        if down["up"] and down["down"]:
            self.chord_t += dt
            if self.chord_t >= 5.0:
                m.mode = "intelligent" if m.mode == "constant" else "constant"
                self.chord_t = -1e9                 # once per hold
            for k in KEYS:
                self.keys[k].update(down=True)
            return
        self.chord_t = 0.0
        for k, st in self.keys.items():
            if down[k] and not st["down"]:
                st.update(down=True, t=0.0, rep=0.0)
                self._bump(k)
            elif down[k]:
                st["t"] += dt
                if st["t"] >= 1.0:
                    st["rep"] += dt
                    while st["rep"] >= 0.1:
                        st["rep"] -= 0.1
                        self._bump(k)
            else:
                st["down"] = False

    def _bump(self, k):
        if not self.m.power:
            return
        d = 0.1 if k == "up" else -0.1
        self.m.sp = round(min(SP_MAX, max(SP_MIN, self.m.sp + d)), 1)
        self.show_sp_t = 3.0

    def step(self, dt):
        m = self.m
        self.t += dt
        # inputs written from outside
        for n, attr in (("setpoint_c", "sp"), ("ambient_c", "amb")):
            v = self._get(n)
            if v is not None and self._written.get(n) != v:
                setattr(m, attr, float(v))
                self._written[n] = v
        m.mode = str(self._get("mode", m.mode)) if self._written.get("mode") != self._get("mode") else m.mode
        m.load = float(self._get("heat_load_w", 0.0))
        m.blocked = bool(self._get("flow_blocked", False))
        m.level_ok = bool(self._get("water_level_ok", True))
        ts = float(self._get("time_scale", 1.0))
        q = self._q("rocker_pivot", "rocker", "ang", 1)
        self._snap(q)
        m.power = q < self.stop_on * ROCKER_ON_FRAC
        self._keys(dt)
        self.show_sp_t = max(0.0, self.show_sp_t - dt)
        q_cool = m.step(dt * ts)
        al = m.alarm()
        flow = m.flow_lpm()
        self._set("power", m.power)
        self._set("mode", m.mode)
        self._set("setpoint_c", float(m.sp))
        self._set("water_temp_c", float(round(m.T, 3)))
        self._set("compressor_on", m.comp)
        self._set("cooling_w", float(q_cool))
        self._set("flow_lpm", float(flow))
        self._set("flow_ok", flow > 0)
        self._set("supply_ok", flow > 0 and 10.0 <= m.T <= 20.0)
        self._set("alarm", al != "")
        self._set("alarm_code", al)
        disp = "" if not m.power else (al if al else (f"{m.sp:.1f}" if self.show_sp_t > 0 else f"{m.T:.1f}"))
        self._set("display", disp)


# ------------------------------------------------------------------------------------ validation scenario
def validation_scenario(ctx):
    res = {}
    ctx.set_attr("time_scale", 1.0)
    ctx.set_attr("water_temp_c", 25.0)
    ctx.step(0.2)
    res["off_at_start"] = {"pass": ctx.attr("power") is False, "power": ctx.attr("power")}
    r = ctx.press("rocker/aff_on", 8.0, 0.6)
    ctx.step(0.5)
    res["switch_on"] = {"pass": bool(ctx.attr("power")) and bool(ctx.attr("flow_ok")), "q": r.get("q1"),
                        "flow_lpm": ctx.attr("flow_lpm")}
    sp0 = float(ctx.attr("setpoint_c"))
    ctx.press("key_up/aff_up", 6.0, 0.3)
    ctx.step(0.4)
    sp1 = float(ctx.attr("setpoint_c"))
    ctx.press("key_down/aff_down", 6.0, 0.3)
    ctx.step(0.3)
    ctx.press("key_down/aff_down", 6.0, 0.3)
    ctx.step(0.4)
    sp2 = float(ctx.attr("setpoint_c"))
    res["keys_setpoint"] = {"pass": abs(sp1 - sp0 - 0.1) < 1e-6 and abs(sp2 - sp0 + 0.1) < 1e-6,
                            "sp0": sp0, "after_up": sp1, "after_2_down": sp2}
    # pull down from 25 C to 15 C with a 300 W load (fast-forward: 60 thermal s per physics s)
    ctx.set_attr("setpoint_c", 15.0)
    ctx.set_attr("heat_load_w", 300.0)
    ctx.set_attr("time_scale", 60.0)
    ctx.step(15.0)                                  # 15 min thermal
    T = float(ctx.attr("water_temp_c"))
    res["pulls_down_to_setpoint"] = {"pass": 14.4 <= T <= 15.6 and bool(ctx.attr("supply_ok")), "water_c": T,
                                     "supply_ok": ctx.attr("supply_ok")}
    # load above capacity: 2000 W > 1430 W -> water warms, supply leaves 10-20 C
    ctx.set_attr("heat_load_w", 2000.0)
    ctx.step(5.0)                                   # 5 min thermal
    T2 = float(ctx.attr("water_temp_c"))
    res["overload_warms"] = {"pass": T2 > 20.0 and not ctx.attr("supply_ok"), "water_c": T2}
    ctx.set_attr("heat_load_w", 300.0)
    ctx.set_attr("flow_blocked", True)
    ctx.step(0.2)
    res["flow_alarm"] = {"pass": ctx.attr("alarm") is True and ctx.attr("alarm_code") == "flow"
                         and ctx.attr("flow_ok") is False, "code": ctx.attr("alarm_code")}
    ctx.set_attr("flow_blocked", False)
    ctx.set_attr("time_scale", 1.0)
    r = ctx.press("rocker/aff_off", 8.0, 0.6)
    ctx.step(0.5)
    res["switch_off"] = {"pass": ctx.attr("power") is False and ctx.attr("flow_ok") is False}
    return res


if __name__ == "__main__":       # model self-test (no USD)
    m = ChillerModel(water=25.0, ambient=25.0, setpoint=15.0)
    m.power, m.load = True, 300.0
    t = 0.0
    while t < 1800:
        m.step(1.0)
        t += 1.0
        if t in (60, 300, 600, 900, 1800):
            print(f"t {t:5.0f} s  water {m.T:6.2f} C  comp {m.comp}")
    m.load = 2000.0
    for _ in range(300):
        m.step(1.0)
    print(f"2 kW load 5 min: water {m.T:.2f} C (net +570 W -> {570/C_TH*60:.2f} C/min)")
