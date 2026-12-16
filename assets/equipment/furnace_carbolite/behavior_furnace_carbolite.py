"""Behaviour of furnace_carbolite (Carbolite Gero CWF 13/65 + Carbolite 301 controller + 132 over-temperature).

Pure Python (pxr only, no Isaac import). The harness / lab runtime creates Behavior(stage, root_path) and
calls step(dt) every physics step. It does NOT need the harness: joint positions are read from the USD
body transforms (link pose relative to /<id>/body vs the authored pose) unless a `harness` object with
joint_pos() is attached. Two layers:

  FurnaceModel   controller + thermal physics, no USD (unit-testable: `python behavior_furnace_carbolite.py`)
  Behavior       reads the switch / key / door joints, runs the model, writes the exowatt:* state attrs

Thermal model (one lumped chamber node, fitted to the CWF 13/65 data sheet):
    C dT/dt = P_el - G (T - T_amb) - Q_door
    P_el    = output% * P_MAX, 0 when the door safety switch is open, the instrument switch is off, the 301
              is in HOLd / timer End, or the 132 over-temperature controller has tripped (CWF 13/65 manual
              MEN-CWF1365: 1.1 instrument switch energises the control circuit; 4.1 "the product will heat
              up according to the controller setpoint"; 5.3 "the safety switch will isolate all live
              conductors within the heating element circuit(s) when the door is opened")
    P_MAX   = 14 000 W (data sheet, 240 V)
    G       = 3.66 W/K: steady loss 4.3 kW at 1200 C (estimate: holding power of the 65 L is not published;
              the 23 L holds 2250 W at 1200 C, scaled by external surface 4.53 / 2.38 m2)
    C       = 32.9 kJ/K: fitted so that full power takes the empty chamber from 25 C to 1200 C in 55 min
              (data sheet heat-up time). Initial rate 25.5 C/min. Cooling, door closed: tau = C/G = 2.5 h
    Q_door  = eps sigma A_open F (T^4 - T_amb^4), A_open = 0.388 x 0.278 m (chamber mouth), eps*F = 0.6
Controller: Carbolite 301 (manual MEN-301 "301 Controller", Carbolite Gero):
    PID (Xp 15 C, Ti 400 s, Td 60 s: estimates, the factory tuning is not published), output 0-100 %
    capped at OP.Hi. Power on -> controls to SP"C immediately (no run key). Home menu (Page key):
    home (PV) -> SP"C -> SPrr (C/min, 0 = OFF = as fast as possible) -> timer time (min). Up/Down change
    the shown parameter by 1 (held: +1 / 0.2 s after 0.6 s, x10 after 3 s: estimate of "keep pressed");
    from the home display a single Up/Down press shows SP for 3 s. Up+Down held 1.5 s = enter/exit
    HOLd (output off). Timer key: press = start the timer (also exits HOLd), held 1.5 s = pause /
    reset (rSt). Timer types t1..t5 (exowatt:timer_type): t1 waits for SP (- t.bnd) then counts down
    and switches the elements off at the end (End); t2 counts at once then off; t3 delays heating;
    t4 / t5 = t1 / t2 but keep controlling after End.
    132 over-temperature controller (manual MEN-132): trips when the chamber exceeds its setpoint
    (exowatt:ot_setpoint_c), isolates the elements and latches until reset (hold its Return key; here
    exowatt:command = "ot_reset") once the temperature is below the setpoint.
Sample (densetone balls; alumina-silica ceramic, cp 880 J/kg K est.):
    m cp dTs/dt = (h_r + h_c) A (T_env - Ts),  h_r = 4 eps sigma Tm^3 (eps 0.8), h_c = 8 W/m2K,
    A = 4 pi r^2, internal resistance r/(5 k) added to 1/h (k 1.5 W/m K estimate). T_env = chamber
    temperature inside the chamber, ambient elsewhere. Every rigid body whose prim name starts with
    "densetone" is tracked; its temperature is written to exowatt:temp_c on that prim.

State attrs on /<id> (exowatt:...): power, setpoint_c, working_setpoint_c, ramp_rate_c_per_min,
timer_min, timer_type, timer_state (idle|wait|count|paused|end), timer_left_min, chamber_temp_c,
output_pct, element_power_w, heating, door_open, program_state (off|control|hold|end|ot_trip), running,
ot_setpoint_c, ot_tripped, ambient_c, time_scale, sample_temp_c, sample_count, display, command.
Writable from outside: setpoint_c, ramp_rate_c_per_min, timer_min, timer_type, ot_setpoint_c, ambient_c,
time_scale, command ("hold" | "run" (exit hold) | "timer_start" | "timer_reset" | "ot_reset"; cleared when
handled). power follows the instrument switch joint; door_open follows the door joint.
"""
from __future__ import annotations

import math

SIGMA = 5.670374e-8
P_MAX = 14000.0
G_LOSS = 4300.0 / 1175.0
HEAT_UP_S, T_HEAT_UP = 55 * 60.0, 1200.0
T0 = 25.0
C_TH = HEAT_UP_S * G_LOSS / math.log(P_MAX / (P_MAX - G_LOSS * (T_HEAT_UP - T0)))
A_OPEN, EPSF = 0.388 * 0.278, 0.6
XP, TI, TD = 15.0, 400.0, 60.0
SP_MAX, SP_MIN = 1300.0, 0.0
DOOR_OPEN_M = 0.005              # door lift that opens the door switch
KEY_DOWN_M = -0.0009             # key travel that counts as pressed (stroke 1.5 mm)
KEYS = ("page", "timer", "down", "up")    # 301 keys modelled as joints key_<name>
ROCKER_STOP_ON = -0.4344         # rocker stops 0 (OFF) / -0.434 rad (ON), build script
ROCKER_ON_RAD = -0.20            # rocker angle past which the switch contacts are closed
SNAP_OFF = 1.0                   # snap spring aims this far beyond the stop (build script)
BALL_M, BALL_CP, BALL_R, BALL_EPS, BALL_HC, BALL_K = 0.026, 880.0, 0.014, 0.8, 8.0, 1.5   # 28.0 mm 26.0 g default densetone (measured)
CHAMBER = dict(x=(-0.240, 0.355), y=(-0.194, 0.194), z=(0.355, 0.638))   # asset frame (build script)
PARAMS = ("home", "setpoint_c", "ramp_rate_c_per_min", "timer_min")     # 301 home menu (Page key)
LABEL = {"home": "", "setpoint_c": "SP\"C", "ramp_rate_c_per_min": "SPrr", "timer_min": "t"}
HOLD_S = 1.5                     # 301: Up+Down / Timer / Page held 1.5 s
OP_HI = 100.0                    # 301 setup OP.Hi (%), Carbolite sets it per model; 100 % assumed


class FurnaceModel:
    """301 controller + 132 over-temperature + lumped thermal physics. Times in seconds of *thermal* time."""

    def __init__(self, ambient=25.0):
        self.T = ambient
        self.amb = ambient
        self.sp, self.rate = ambient, 0.0
        self.timer_min, self.timer_type, self.t_bnd = 0.0, "t1", 0.0
        self.timer_state, self.timer_left = "idle", 0.0
        self.wsp = ambient
        self.state = "off"               # off | control | hold | end | ot_trip
        self.power = False
        self.door_open = False
        self.ot_sp = 1315.0
        self.ot_tripped = False
        self.out = 0.0
        self.p_el = 0.0
        self.integ = 0.0
        self.prev_pv = None
        self.dfilt = 0.0
        self.t = 0.0

    # --- 301 commands
    def _restart_ramp(self):
        self.wsp, self.integ, self.prev_pv = self.T, 0.0, None

    def toggle_hold(self):
        if self.timer_state in ("wait", "count"):
            return                         # manual 1.2.5: Hold disabled while the timer operates
        if self.state == "control":
            self.state = "hold"
        elif self.state in ("hold", "end"):
            self.state = "control"
            self._restart_ramp()           # 1.4.2: leaving Hold resets the ramp start

    def exit_hold(self):
        if self.state in ("hold", "end"):
            self.state = "control"
            self._restart_ramp()

    def timer_start(self):
        if not self.power or self.timer_min <= 0:
            return
        if self.timer_state == "paused":
            self.timer_state = "count"
            return
        if self.timer_state in ("idle", "end"):
            self.exit_hold()               # 1.5.1: Timer key exits Hold
            self.timer_left = self.timer_min * 60.0
            self.timer_state = "wait" if self.timer_type in ("t1", "t4") else "count"
            if self.timer_type == "t3":
                self.state = "hold"        # t3: heating off during the countdown

    def timer_hold_key(self):
        """Timer key held 1.5 s: pause a running countdown, reset an ended / paused one."""
        if self.timer_state == "count":
            self.timer_state = "paused"
        elif self.timer_state in ("paused", "end", "wait"):
            self.timer_state, self.timer_left = "idle", 0.0
            if self.state == "end":
                self.state = "control"
                self._restart_ramp()

    def ot_reset(self):
        if self.ot_tripped and self.T < self.ot_sp:
            self.ot_tripped = False
            if self.state == "ot_trip":
                self.state = "control"
                self._restart_ramp()

    def set_power(self, on):
        if on and not self.power:
            self.state = "control"         # MEN-CWF1365 4.1: heats according to the setpoint at switch-on
            self.timer_state, self.timer_left = "idle", 0.0
            self._restart_ramp()
        if not on:
            self.state = "off"
        self.power = on

    # --- physics + control step
    def step(self, dt):
        self.t += dt
        if self.power and self.T > self.ot_sp:
            self.ot_tripped = True
        if self.power and self.ot_tripped:
            self.state = "ot_trip"
        if self.state == "control":
            if self.rate > 0:
                d = self.rate / 60.0 * dt
                self.wsp = min(self.sp, self.wsp + d) if self.wsp < self.sp else max(self.sp, self.wsp - d)
            else:
                self.wsp = self.sp
        # timer
        if self.timer_state == "wait" and self.T >= self.sp - max(self.t_bnd, 0.5):
            self.timer_state = "count"
        if self.timer_state == "count":
            self.timer_left -= dt
            if self.timer_left <= 0:
                self.timer_left, self.timer_state = 0.0, "end"
                if self.timer_type in ("t1", "t2"):
                    self.state = "end"
                elif self.timer_type == "t3" and self.state == "hold":
                    self.state = "control"
                    self._restart_ramp()
        if self.state == "control":
            err = self.wsp - self.T
            dpv = 0.0 if self.prev_pv is None or dt <= 0 else (self.T - self.prev_pv) / dt
            self.prev_pv = self.T
            self.dfilt += (dpv - self.dfilt) * dt / (dt + TD / 8.0)
            u = (err - TD * self.dfilt) / XP * 100.0 + self.integ
            if 0.0 < u < OP_HI or (u >= OP_HI and err < 0) or (u <= 0.0 and err > 0):
                self.integ += err / XP * 100.0 * dt / TI          # conditional integration (anti-windup)
            self.out = max(0.0, min(OP_HI, u))
        else:
            self.out, self.integ, self.prev_pv, self.dfilt = 0.0, 0.0, None, 0.0
        live = self.power and not self.door_open and self.state == "control"
        self.p_el = P_MAX * self.out / 100.0 if live else 0.0
        Tk, Ta = self.T + 273.15, self.amb + 273.15
        q_door = EPSF * SIGMA * A_OPEN * (Tk ** 4 - Ta ** 4) if self.door_open else 0.0
        self.T += dt * (self.p_el - G_LOSS * (self.T - self.amb) - q_door) / C_TH

    @staticmethod
    def sample_step(Ts, T_env, dt):
        Tm = (Ts + T_env) / 2 + 273.15
        h = 4 * BALL_EPS * SIGMA * Tm ** 3 + BALL_HC
        h = 1.0 / (1.0 / h + BALL_R / (5.0 * BALL_K))      # internal conduction (sphere, Bi correction)
        tau = BALL_M * BALL_CP / (h * 4 * math.pi * BALL_R ** 2)
        return T_env + (Ts - T_env) * math.exp(-dt / tau)


# ======================================================================================= USD layer
def _pxr():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: F401
    return Gf, Usd, UsdGeom, UsdPhysics


class Behavior:
    def __init__(self, stage, root_path):
        Gf, Usd, UsdGeom, UsdPhysics = _pxr()
        self.stage, self.rp = stage, str(root_path)
        self.root = stage.GetPrimAtPath(self.rp)
        self.harness = None
        self.m = FurnaceModel(ambient=float(self._get("ambient_c", 25.0)))
        self.m.T = float(self._get("chamber_temp_c", self.m.amb))
        self.m.sp = float(self._get("setpoint_c", self.m.amb))
        self.sel = 0                       # 301 home menu position (PARAMS)
        self.keys = {k: dict(down=False, t=0.0, fired=False, rep=0.0, long=False) for k in KEYS}
        self.chord_t = None
        self.chord_used = False
        self.show_sp_t = 0.0
        self.samples = {}                  # prim path -> temp C
        self._scan_t = 1e9
        self.t = 0.0
        self.t_reach = {}                  # thermal time the chamber first reached a temperature (validation)
        self._rel0 = {}
        self._body_in_root = None
        self._written = {}
        self._snap_drive, self._snap_tgt = None, SNAP_OFF
        # door hold: Coulomb stick-slip friction on door_lift's own drive (counterbalance spring + friction spring to
        # a dragged anchor); authored counterbalance read once
        jd = self.stage.GetPrimAtPath(f"{self.rp}/joints/door_lift")
        self._dk = jd.GetAttribute("drive:linear:physics:stiffness") if jd else None
        self._dt_attr = jd.GetAttribute("drive:linear:physics:targetPosition") if jd else None
        self._k_cb = float(self._dk.Get() or 0.0) if self._dk else 0.0
        self._t_cb = float(self._dt_attr.Get() or 0.0) if self._dt_attr else 0.0
        self._hold_f = float(self._get("door_hold_force_n", 0.0))
        self._hold_d = max(1e-6, float(self._get("door_hold_presliding_m", 0.001)))
        self._anchor = None
        self.m_dt = 1.0 / 240
        for ln in ("door", "rocker") + tuple(f"key_{k}" for k in KEYS):
            self._rel0[ln] = self._rel(ln)

    # --- attrs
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

    # --- joint readback: harness (PhysX) when present, else USD body transforms
    def _rel(self, link):
        Gf, Usd, UsdGeom, _ = _pxr()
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
            d = r.ExtractTranslation() - r0.ExtractTranslation()
            return float(d[axis])
        rr = (r * r0.GetInverse()).ExtractRotation()
        ax = rr.GetAxis()
        ang = math.radians(rr.GetAngle()) * (1.0 if ax[axis] >= 0 else -1.0)
        return math.atan2(math.sin(ang), math.cos(ang))

    # --- rocker over-centre snap spring (drive target on the paddle's current side)
    def _snap(self, q):
        if self._snap_drive is None:
            from pxr import UsdPhysics
            self._snap_drive = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(f"{self.rp}/joints/rocker_pivot"), "angular")
        tgt = ROCKER_STOP_ON - SNAP_OFF if q < ROCKER_STOP_ON / 2 else SNAP_OFF
        if tgt != self._snap_tgt and self._snap_drive.GetTargetPositionAttr():
            self._snap_drive.GetTargetPositionAttr().Set(math.degrees(tgt))
            self._snap_tgt = tgt

    # --- 301 keys
    def _keys(self, dt):
        down = {k: self._q(f"key_{k}", f"key_{k}", "lin", 0) < KEY_DOWN_M for k in self.keys}
        m = self.m
        chord = down["up"] and down["down"]
        if chord:                                     # Up+Down held 1.5 s = HOLd toggle
            self.chord_t = (self.chord_t or 0.0) + dt
            self.chord_used = True
            if self.chord_t >= HOLD_S and self.chord_t - dt < HOLD_S and m.power:
                m.toggle_hold()
        elif not (down["up"] or down["down"]):
            self.chord_t = None
            self.chord_used = False
        for k, st in self.keys.items():
            if down[k] and not st["down"]:
                st.update(down=True, t=0.0, fired=False, rep=0.0, long=False)
                continue
            if down[k]:
                st["t"] += dt
            if not m.power:
                st["down"] = down[k]
                continue
            if k in ("up", "down") and st["down"] and not self.chord_used:
                if PARAMS[self.sel] == "home":
                    if not down[k]:
                        self.show_sp_t = 3.0          # single press on the home display: show SP 3 s
                else:
                    if not st["fired"] and (st["t"] >= 0.25 or not down[k]):
                        self._nudge(+1 if k == "up" else -1)
                        st["fired"] = True
                    if down[k] and st["t"] >= 0.6:
                        st["rep"] += dt
                        while st["rep"] >= 0.2:
                            st["rep"] -= 0.2
                            self._nudge((+1 if k == "up" else -1) * (10 if st["t"] > 3.0 else 1))
            elif k == "page" and st["down"]:
                if down[k] and st["t"] >= HOLD_S and not st["long"]:
                    st["long"] = True
                    self.sel = 0                      # (setup menu not modelled) -> back to home
                elif not down[k] and not st["long"]:
                    self.sel = (self.sel + 1) % len(PARAMS)
            elif k == "timer" and st["down"]:
                if down[k] and st["t"] >= HOLD_S and not st["long"]:
                    st["long"] = True
                    m.timer_hold_key()
                elif not down[k] and not st["long"]:
                    m.timer_start()
            if not down[k]:
                st["down"] = False

    def _nudge(self, d):
        m, p = self.m, PARAMS[self.sel]
        if p == "setpoint_c":
            m.sp = max(SP_MIN, min(SP_MAX, round(m.sp) + d))
            self._set("setpoint_c", float(m.sp))
        elif p == "ramp_rate_c_per_min":
            m.rate = max(0.0, m.rate + d)
            m._restart_ramp()                         # 1.4.2: changing SPrr resets the ramp start
            self._set("ramp_rate_c_per_min", float(m.rate))
        elif p == "timer_min":
            m.timer_min = max(0.0, m.timer_min + d)
            self._set("timer_min", float(m.timer_min))

    # --- samples
    def _scan_samples(self):
        Gf, Usd, UsdGeom, UsdPhysics = _pxr()
        for p in self.stage.Traverse():
            if p.GetName().startswith("densetone") and p.HasAPI(UsdPhysics.RigidBodyAPI):
                self.samples.setdefault(str(p.GetPath()), float(self.m.amb))

    def _live_world(self, path):
        """world matrix of a prim: the harness' live PhysX pose (correct under GPU dynamics, where USD keeps the
        authored pose) when attached and it knows the body, else USD"""
        Gf, Usd, UsdGeom, _ = _pxr()
        h = self.harness
        if h is not None:
            try:
                pos, q = h.body_pose(path)                 # q = (x, y, z, w)
                m = Gf.Matrix4d(1.0)
                m.SetTransform(Gf.Rotation(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2]))),
                               Gf.Vec3d(*[float(v) for v in pos]))
                return m
            except Exception:  # noqa: BLE001 - not a body the harness knows: USD
                pass
        p = self.stage.GetPrimAtPath(path)
        return UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) if p else None

    def _door_hold(self, q):
        """Coulomb stick-slip hold of the door (friction pads, see the build): the door sticks within the presliding
        distance of an anchor and slides at the hold force beyond it. Drive force = K_cb (T_cb - q) + k_f (a - q),
        written as one spring: stiffness K_cb + k_f aimed at (K_cb T_cb + k_f a) / (K_cb + k_f)."""
        if self._dk is None or self._hold_f <= 0.0:
            return
        if self._anchor is None:
            self._anchor, self._q_prev, self._v = q, q, 0.0
        # the drive is solved implicitly at the END of the coming step: aim at where the door will be then (q + v dt),
        # else a sliding door would stretch the stiff friction spring by v dt every step (a k dt viscous drag on top)
        dt = max(self.m_dt, 1e-6)
        self._v = 0.5 * self._v + 0.5 * (q - self._q_prev) / dt
        self._q_prev = q
        qp = q + self._v * dt
        d = qp - self._anchor
        if abs(d) > self._hold_d:
            self._anchor = qp - math.copysign(self._hold_d, d)
        kf = self._hold_f / self._hold_d
        k = self._k_cb + kf
        tgt = (self._k_cb * self._t_cb + kf * self._anchor) / k
        if self._written.get("_door_k") != k:
            self._dk.Set(float(k))
            self._written["_door_k"] = k
        if abs((self._written.get("_door_t") or 1e9) - tgt) > 1e-8:
            self._dt_attr.Set(float(tgt))
            self._written["_door_t"] = tgt

    def _in_chamber(self, path):
        Gf, Usd, UsdGeom, _ = _pxr()
        if not self.stage.GetPrimAtPath(path):
            return False
        w = self._live_world(path).ExtractTranslation()
        # chamber bounds are in the asset frame; the furnace body can move (it stands free on its bench), so the
        # frame is the live body pose times the body's authored offset from the root
        if self._body_in_root is None:
            b = self.stage.GetPrimAtPath(f"{self.rp}/body")
            rw = UsdGeom.Xformable(self.root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            self._body_in_root = (UsdGeom.Xformable(b).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                                  * rw.GetInverse()) if b else Gf.Matrix4d(1.0)
        r = self._body_in_root.GetInverse() * self._live_world(f"{self.rp}/body")
        q = r.GetInverse().Transform(w)
        return all(CHAMBER[a][0] <= q[i] <= CHAMBER[a][1] for i, a in enumerate("xyz"))

    # --- main
    def step(self, dt):
        m = self.m
        self.t += dt
        ts = max(0.0, float(self._get("time_scale", 1.0)))
        # external writes (remote setpoint / comms)
        for n, attr in (("sp", "setpoint_c"), ("rate", "ramp_rate_c_per_min"), ("timer_min", "timer_min"),
                        ("timer_type", "timer_type"), ("ot_sp", "ot_setpoint_c"), ("amb", "ambient_c")):
            v = self._get(attr)
            if v is not None and self._written.get(attr) != v:
                setattr(m, n, v if attr == "timer_type" else float(v))
                self._written[attr] = v
        m.sp = max(SP_MIN, min(SP_MAX, m.sp))
        cmd = self._get("command", "")
        if cmd:
            if cmd == "hold" and m.state == "control":
                m.toggle_hold()
            elif cmd == "run":
                m.exit_hold()
            elif cmd == "timer_start":
                m.timer_start()
            elif cmd == "timer_reset":
                if m.timer_state == "count":
                    m.timer_hold_key()                # pause, then reset
                m.timer_hold_key()
            elif cmd == "ot_reset":
                m.ot_reset()
            self.root.GetAttribute("exowatt:command").Set("")
        q_rk = self._q("rocker_pivot", "rocker", "rot", 1)
        self._snap(q_rk)
        m.set_power(q_rk < ROCKER_ON_RAD)
        self.m_dt = dt
        q_door = self._q("door_lift", "door", "lin", 2)
        m.door_open = q_door > DOOR_OPEN_M
        self._door_hold(q_door)
        self._keys(dt)
        T_prev = m.T
        m.step(dt * ts)
        for lvl in (100.0, 500.0, 1000.0, 1100.0, 1200.0):
            if T_prev < lvl <= m.T and lvl not in self.t_reach:
                self.t_reach[lvl] = m.t - dt * ts * (m.T - lvl) / max(1e-9, m.T - T_prev)
        # samples (scan at 1 Hz sim time)
        self._scan_t += dt
        if self._scan_t >= 1.0:
            self._scan_t = 0.0
            self._scan_samples()
        hottest, n_in = None, 0
        for path, Ts in list(self.samples.items()):
            inside = self._in_chamber(path)
            env = m.T if inside else m.amb
            Ts = FurnaceModel.sample_step(Ts, env, dt * ts)
            self.samples[path] = Ts
            pr = self.stage.GetPrimAtPath(path)
            if pr:
                from pxr import Sdf
                a = pr.GetAttribute("exowatt:temp_c") or pr.CreateAttribute("exowatt:temp_c", Sdf.ValueTypeNames.Double)
                a.Set(float(Ts))
            if inside:
                n_in += 1
                hottest = Ts if hottest is None else max(hottest, Ts)
        # outputs
        self._set("power", bool(m.power))
        self._set("door_open", bool(m.door_open))
        self._set("running", bool(m.state == "control"))
        self._set("timer_state", m.timer_state)
        self._set("timer_left_min", float(m.timer_left / 60.0))
        self._set("ot_tripped", bool(m.ot_tripped))
        self._set("program_state", m.state)
        self._set("chamber_temp_c", float(m.T))
        self._set("working_setpoint_c", float(m.wsp))
        self._set("output_pct", float(m.out))
        self._set("element_power_w", float(m.p_el))
        self._set("heating", bool(m.p_el > 0))
        self._set("sample_count", int(n_in))
        self._set("sample_temp_c", float(hottest if hottest is not None else m.amb))
        self.show_sp_t = max(0.0, self.show_sp_t - dt)
        if not m.power:
            disp = ""
        elif m.state == "ot_trip":
            disp = "Ott"
        elif PARAMS[self.sel] != "home":
            p = PARAMS[self.sel]
            v = {"setpoint_c": m.sp, "ramp_rate_c_per_min": m.rate, "timer_min": m.timer_min}[p]
            disp = f"{LABEL[p]} {'OFF' if p != 'setpoint_c' and v == 0 else f'{v:.0f}'}"
        elif self.show_sp_t > 0:
            disp = f"{m.sp:.0f}"
        else:
            disp = f"{m.T:.0f}" + (" HOLd" if m.state == "hold" else " End" if m.state == "end" else "")
        self._set("display", disp)


# ======================================================================================= validation
def _press_two(ctx, aff_a, joint_b, seconds):
    """Press joint_b's key by moving its spring's target behind the bezel (a second finger holding it),
    while ctx.press pushes aff_a; then release both."""
    from pxr import UsdPhysics
    d = UsdPhysics.DriveAPI(ctx.stage.GetPrimAtPath(f"{ctx.root_path}/joints/{joint_b}"), "linear")
    t0 = d.GetTargetPositionAttr().Get()
    d.GetTargetPositionAttr().Set(-0.004)            # 1500 N/m * 5.5 mm = 8 N finger
    ctx.step(0.05)
    r = ctx.press(aff_a, 8.0, seconds)
    d.GetTargetPositionAttr().Set(t0)
    ctx.step(0.2)
    return r


ONE_CORNER_FMAX = 60.0   # N, straight up (+Z) on door/aff_handle_l only (lab-robots' arm pinches handle_l)


def _one_corner_lift(ctx, target=0.30, tol=0.005, hold_s=5.0):
    """lab-robots case: lift the closed door by ONE corner (handle_l, +Z) like a force-limited arm (<= 60 N): a speed
    servo F = 25 N + 400 N s/m x (v_cmd - v), v_cmd 0.15 m/s, slowing to 0.04 m/s for the last 30 mm; stop pushing as
    soon as door_lift reaches `target`, release, wait `hold_s`: the door must stay at target +- tol (counterbalance +
    friction pads). Reports the force used."""
    q_start = ctx.joint_pos("door_lift")
    t, q, qp, forces = 0.0, q_start, q_start, []
    while q < target and t < 12.0:
        v = (q - qp) / DT_PRESS
        vc = 0.15 if q < target - 0.03 else 0.04
        f = min(ONE_CORNER_FMAX, max(0.0, 25.0 + 400.0 * (vc - v)))
        forces.append(f)
        ctx.press("door/aff_handle_l", f, DT_PRESS)
        t += DT_PRESS
        qp, q = q, ctx.joint_pos("door_lift")
    q_rel, v_rel = q, (q - qp) / DT_PRESS
    ctx.step(0.25)
    q_025 = ctx.joint_pos("door_lift")
    ctx.step(hold_s - 0.25)
    q_end = ctx.joint_pos("door_lift")
    fa = forces or [0.0]
    return {"pass": q_rel >= target and abs(q_end - target) <= tol, "press_s": round(t, 3),
            "force_max_n": round(max(fa), 2), "force_mean_n": round(sum(fa) / len(fa), 2), "force_at_release_n": round(fa[-1], 2),
            "door_lift_start_m": q_start, "door_lift_at_release_m": q_rel, "v_at_release_mps": round(v_rel, 4),
            "door_lift_0p25s_m": q_025, "door_lift_end_m": q_end, "drift_after_release_mm": round((q_end - q_rel) * 1000.0, 2),
            "err_vs_target_mm": round((q_end - target) * 1000.0, 2)}


DT_PRESS = 1.0 / 240.0


def validation_scenario(ctx):
    out = {}
    ctx.step(0.5)
    out["idle_off"] = {"pass": ctx.attr("power") is False and ctx.attr("program_state") == "off"
                       and ctx.attr("heating") is False, "state": ctx.attr("program_state")}
    r = ctx.press("rocker/aff_on", 10.0, 0.4)
    ctx.step(0.3)
    out["switch_on"] = {"pass": ctx.attr("power") is True and ctx.attr("program_state") == "control"
                        and abs(ctx.joint_pos("rocker_pivot") - ROCKER_STOP_ON) < 0.03,
                        "rocker_rad": ctx.joint_pos("rocker_pivot"), "press": r, "display": ctx.attr("display")}
    ctx.step(0.5)
    out["switch_stays_on"] = {"pass": ctx.attr("power") is True, "rocker_rad": ctx.joint_pos("rocker_pivot")}
    # Page -> SP"C, Up x3, Down x1 (301 manual 1.2.7)
    ctx.press("key_page/aff_page", 8.0, 0.15)
    ctx.step(0.15)
    sp0 = ctx.attr("setpoint_c")
    for _ in range(3):
        ctx.press("key_up/aff_up", 8.0, 0.15)
        ctx.step(0.15)
    sp1 = ctx.attr("setpoint_c")
    ctx.press("key_down/aff_down", 8.0, 0.15)
    ctx.step(0.15)
    sp2 = ctx.attr("setpoint_c")
    out["keys_change_setpoint"] = {"pass": abs(sp1 - sp0 - 3) < 1e-6 and abs(sp2 - sp1 + 1) < 1e-6,
                                   "sp0": sp0, "sp_after_page_3_up": sp1, "sp_after_down": sp2,
                                   "display": ctx.attr("display"), "key_up_rest_m": ctx.joint_pos("key_up")}
    # 1300 C by key would take ~25 s of key holding: write the setpoint attribute (simulation shortcut)
    ctx.set_attr("setpoint_c", 1300.0)
    ctx.step(0.2)
    out["heats_at_setpoint_above_pv"] = {"pass": ctx.attr("program_state") == "control" and ctx.attr("heating") is True
                                         and ctx.attr("element_power_w") > 0.9 * P_MAX,
                                         "state": ctx.attr("program_state"), "power_w": ctx.attr("element_power_w")}
    _press_two(ctx, "key_up/aff_up", "key_down", 1.8)
    out["up_down_hold_1p5s_enters_hold"] = {"pass": ctx.attr("program_state") == "hold" and ctx.attr("heating") is False,
                                            "state": ctx.attr("program_state"), "display": ctx.attr("display")}
    _press_two(ctx, "key_up/aff_up", "key_down", 1.8)
    out["up_down_hold_again_resumes"] = {"pass": ctx.attr("program_state") == "control" and ctx.attr("heating") is True,
                                         "state": ctx.attr("program_state")}
    beh = ctx.behavior
    T0_, t0_ = ctx.attr("chamber_temp_c"), beh.m.t
    ctx.set_attr("time_scale", 600.0)            # 1 s sim = 10 min furnace time
    ctx.step(0.5)
    rate0 = (ctx.attr("chamber_temp_c") - T0_) / ((beh.m.t - t0_) / 60.0)
    ctx.step(6.0)
    t1200 = beh.t_reach.get(1200.0)
    t_min = None if t1200 is None else (t1200 - t0_) / 60.0
    out["heat_up_rate_matches_datasheet"] = {
        "pass": t_min is not None and 50.0 <= t_min <= 60.0 and 23.0 <= rate0 <= 28.0,
        "minutes_to_1200": t_min, "datasheet_min": 55.0, "initial_rate_c_per_min": rate0,
        "expected_initial_rate": P_MAX / C_TH * 60.0}
    ctx.step(4.0)
    T_hold = ctx.attr("chamber_temp_c")
    out["controls_at_setpoint"] = {"pass": abs(T_hold - 1300.0) < 5.0 and 20.0 < ctx.attr("output_pct") < 45.0,
                                   "chamber_c": T_hold, "output_pct": ctx.attr("output_pct")}
    ctx.set_attr("time_scale", 10.0)
    r = ctx.press("door/aff_handle_l", 60.0, 2.0)
    ctx.step(0.2)
    Ta = ctx.attr("chamber_temp_c")
    ctx.step(1.0)
    Tb = ctx.attr("chamber_temp_c")
    q = ctx.joint_pos("door_lift")
    out["door_open_cuts_heating"] = {"pass": q > 0.30 and ctx.attr("door_open") is True and ctx.attr("heating") is False
                                     and ctx.attr("element_power_w") == 0.0 and Tb < Ta,
                                     "door_lift_m": q, "press": r, "chamber_c": [Ta, Tb],
                                     "state": ctx.attr("program_state")}
    ctx.step(1.0)
    out["door_stays_open"] = {"pass": abs(ctx.joint_pos("door_lift") - q) < 0.005, "door_lift_m": ctx.joint_pos("door_lift")}
    trace = []
    for _ in range(5):                      # same 50 N x 2.5 s push, sampled every 0.5 s (diagnostic trace)
        r = ctx.press("door/aff_close_push", 50.0, 0.5)
        trace.append(round(ctx.joint_pos("door_lift"), 4))
    ctx.step(0.5)
    out["door_closed_heating_resumes"] = {"pass": ctx.joint_pos("door_lift") < 0.002 and ctx.attr("door_open") is False
                                          and ctx.attr("heating") is True, "door_lift_m": ctx.joint_pos("door_lift"),
                                          "press": r, "trace_m": trace,
                                          "power_w": ctx.attr("element_power_w")}
    ctx.press("rocker/aff_off", 10.0, 0.4)
    ctx.step(0.3)
    out["switch_off"] = {"pass": ctx.attr("power") is False and ctx.attr("heating") is False
                         and ctx.attr("program_state") == "off", "rocker_rad": ctx.joint_pos("rocker_pivot")}
    out["door_one_corner_lift_holds_at_0_30"] = _one_corner_lift(ctx)
    ctx.log(f"furnace: C {C_TH/1000:.1f} kJ/K, G {G_LOSS:.2f} W/K, heat-up to 1200 C {t_min} min, "
            f"initial {rate0:.1f} C/min, hold {T_hold:.1f} C at {out['controls_at_setpoint']['output_pct']:.1f} %")
    return out


if __name__ == "__main__":       # offline check of the thermal/controller model
    m = FurnaceModel()
    m.set_power(True)
    m.sp = 1300.0
    dt, t, hit, peak = 1.0, 0.0, {}, 0.0
    while t < 4 * 3600:
        m.step(dt)
        t += dt
        peak = max(peak, m.T)
        for lvl in (500, 1000, 1200, 1290):
            if lvl not in hit and m.T >= lvl:
                hit[lvl] = round(t / 60, 1)
    print(f"C={C_TH:.0f} J/K G={G_LOSS:.3f} W/K tau={C_TH/G_LOSS/3600:.2f} h; reach (min): {hit}; "
          f"T(4h)={m.T:.1f} out={m.out:.1f}% peak {peak:.1f} C")
    m.timer_min, m.timer_type = 30.0, "t1"
    m.timer_start()
    for _ in range(31 * 60):
        m.step(1.0)
    print(f"t1 30 min at SP: timer {m.timer_state}, state {m.state}, out {m.out}")
    Ts, t = 25.0, 0.0
    while Ts < 1290:
        Ts = FurnaceModel.sample_step(Ts, 1300.0, 1.0)
        t += 1
    print(f"ball 25->1290 C in a 1300 C chamber: {t/60:.1f} min")
