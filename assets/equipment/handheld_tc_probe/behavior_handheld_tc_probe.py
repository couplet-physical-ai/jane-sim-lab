"""Behaviour of handheld_tc_probe: handheld type-K thermocouple reader + pen-style surface probe.

Pure Python + pxr (no Isaac import at module level). The lab runtime / validation harness creates
Behavior(stage, root_path) and calls step(dt) every physics step (harness API: time, body poses).

reading_c (what the LCD shows, 0.1 C) = the probe junction temperature T_p, a first-order lag of the temperature of
whatever the probe TIP touches:
    dT_p/dt = (T_obj - T_p) / tau_s          tau_s = 3 s (ESTIMATE, pen-style surface probe on a ceramic surface)
T_obj comes from the PhysX contact report on the probe link, counting only contacts of the tip collider
(`probe/collision/tip`): the touched body's temperature if it carries one (below), else the lab air (ambient_c)
(a body without a thermal state is taken to be at room temperature, as is the probe in air).

Touched-body temperature: a prim with `exowatt:temperature_c` (T0, C) and `exowatt:temperature_t0` (the sim time
at which it had T0, s; same clock as this behaviour's exowatt:time_s) is a hot sample that cools in the lab air by
the LUMPED-CAPACITANCE model (Bi = h r/3 / k = 0.02 for the 28 mm Denstone 57 ball: < 0.1, valid):
    m cp dT/dt = - h_c(T) A (T - T_inf) - eps sigma A (T^4 - T_inf^4)
  m  = the prim's physics:mass (densetone d25: 26.0 g), A = pi d^2 (d = exowatt:diameter_m, 28 mm)
  cp = exowatt:cp_j_kgk if authored, else 880 J/kg/K (ESTIMATE: porcelain / mullite-quartz ceramics 0.84-0.92
       kJ/kg/K, the same value lab-equip uses for the MP-1 result; Denstone 57 is a fired aluminosilicate)
  eps = exowatt:emissivity if authored, else 0.9 (ESTIMATE: oxide ceramics 0.85-0.95 at 300-500 K)
  h_c = free convection around a sphere, Churchill (1983): Nu = 2 + 0.589 Ra^1/4 / [1 + (0.469/Pr)^(9/16)]^(4/9),
       air properties at the film temperature (k, nu power-law fits to the Incropera Table A.4 values, Pr 0.70)
  Conduction into the dish through the point contact is neglected (small; says README).
The model is integrated from t0 (RK4, <= 0.5 s steps) whenever the touched body's attributes or the clock change.

State (exowatt:* on the root): reading_c, tip_contact, object_temp_c, time_s, probe_in_clip; inputs ambient_c, tau_s.
"""
from __future__ import annotations

import math

from pxr import Gf, Usd, UsdGeom, UsdPhysics

SIGMA = 5.670374419e-8
G = 9.81


def air_props(T_k: float):
    """k (W/m/K), nu (m2/s), Pr of dry air at T (K): power-law fits through Incropera Table A.4 (250-500 K, <2 %)."""
    k = 0.0263 * (T_k / 300.0) ** 0.81
    nu = 15.89e-6 * (T_k / 300.0) ** 1.72
    return k, nu, 0.70


def h_conv_sphere(T_s: float, T_inf: float, d: float) -> float:
    """Free-convection coefficient (W/m2/K) of a sphere of diameter d at T_s in still air at T_inf (K): Churchill 1983."""
    Tf = 0.5 * (T_s + T_inf)
    k, nu, pr = air_props(Tf)
    dT = abs(T_s - T_inf)
    ra = G * (1.0 / Tf) * dT * d ** 3 / (nu * nu / pr)
    nu_d = 2.0 + 0.589 * ra ** 0.25 / (1.0 + (0.469 / pr) ** (9.0 / 16.0)) ** (4.0 / 9.0)
    return nu_d * k / d


def cooling_rate(T_k: float, T_inf: float, m: float, cp: float, d: float, eps: float) -> float:
    """dT/dt (K/s) of a lumped sphere."""
    A = math.pi * d * d
    q = h_conv_sphere(T_k, T_inf, d) * A * (T_k - T_inf) + eps * SIGMA * A * (T_k ** 4 - T_inf ** 4)
    return -q / (m * cp)


def lumped_temperature(T0_c: float, dt_s: float, T_inf_c: float, m: float, cp: float, d: float, eps: float, h_max: float = 0.5) -> float:
    """Temperature (C) of the sphere dt_s seconds after it was at T0_c (RK4)."""
    T, Ti = T0_c + 273.15, T_inf_c + 273.15
    if dt_s <= 0:
        return T0_c
    n = max(1, int(math.ceil(dt_s / h_max)))
    h = dt_s / n
    f = lambda x: cooling_rate(x, Ti, m, cp, d, eps)  # noqa: E731
    for _ in range(n):
        k1 = f(T)
        k2 = f(T + 0.5 * h * k1)
        k3 = f(T + 0.5 * h * k2)
        k4 = f(T + h * k3)
        T += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return T - 273.15


def _get(prim, name, default=None):
    a = prim.GetAttribute(f"exowatt:{name}")
    if a and a.HasValue():
        return a.Get()
    return default


class TipContacts:
    """Bodies touching the probe TIP collider: PhysX contact report on the probe link (FOUND/PERSIST add a pair,
    LOST removes it; a resting pair that falls asleep sends nothing but stays in the set)."""

    def __init__(self, probe_path: str, tip_token: str = "/collision/tip"):
        self.probe = probe_path
        self.tip = probe_path + tip_token
        self.pairs: dict[tuple, str] = {}
        self.iface = None
        try:
            import omni.physx  # noqa: PLC0415 (Isaac only)
            from pxr import PhysicsSchemaTools  # noqa: PLC0415
            self.iface = omni.physx.get_physx_simulation_interface()
            self.i2p = PhysicsSchemaTools.intToSdfPath
        except Exception:  # noqa: BLE001
            self.iface = None

    def update(self) -> set:
        if self.iface is None:
            return set()
        try:
            heads, _ = self.iface.get_contact_report()
        except Exception:  # noqa: BLE001
            return set(self.pairs.values())
        for h in heads:
            a0, a1 = str(self.i2p(h.actor0)), str(self.i2p(h.actor1))
            c0, c1 = str(self.i2p(h.collider0)), str(self.i2p(h.collider1))
            if a0 == self.probe:
                mine, other = c0, a1
            elif a1 == self.probe:
                mine, other = c1, a0
            else:
                continue
            key = (int(h.collider0), int(h.collider1))
            if "LOST" in str(h.type).upper():
                self.pairs.pop(key, None)
            elif mine.startswith(self.tip):
                self.pairs[key] = other
        return set(self.pairs.values())


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = str(root_path)
        self.root = stage.GetPrimAtPath(self.root_path)
        self.harness = None
        g = dict((self.root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}) or {})
        self.g = g
        self.t = 0.0
        self.Tp = None
        self.contacts = TipContacts(f"{self.root_path}/probe")
        self._cache = {}

    def _set(self, name, value):
        a = self.root.GetAttribute(f"exowatt:{name}")
        if a:
            a.Set(value)

    def _now(self, dt):
        h = self.harness
        if h is not None:
            try:
                return float(h.time)
            except Exception:  # noqa: BLE001
                pass
        return self.t + dt

    def body_temperature(self, path: str, amb: float, now: float) -> float:
        """Temperature (C) of the body at ``path`` now: its lumped cooling from (temperature_c, temperature_t0) if it
        carries them (on the body prim or an ancestor), else room temperature."""
        p = self.stage.GetPrimAtPath(path)
        while p and p.IsValid() and not p.HasAttribute("exowatt:temperature_c"):
            p = p.GetParent()
        if not p or not p.IsValid() or p.IsPseudoRoot():
            return amb
        T0 = float(_get(p, "temperature_c", amb))
        t0 = float(_get(p, "temperature_t0", now))
        d = float(_get(p, "diameter_m", 0.028))
        mass = UsdPhysics.MassAPI(p).GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        m = float(mass) if mass else 2264.0 * math.pi / 6 * d ** 3
        cp = float(_get(p, "cp_j_kgk", 880.0))
        eps = float(_get(p, "emissivity", 0.9))
        key = (str(p.GetPath()), T0, t0, amb, m, cp, d, eps)
        c = self._cache.get(key[0])
        if c is not None and c[0] == key and c[1] <= now and now - c[1] < 5.0:
            T = lumped_temperature(c[2], now - c[1], amb, m, cp, d, eps)   # continue from the cached point
        else:
            T = lumped_temperature(T0, now - t0, amb, m, cp, d, eps)
        self._cache[key[0]] = (key, now, T)
        return T

    def _link_T(self, link: str, xc):
        """World transform (Gf, row-vector convention) of a link: from the harness's live PhysX pose when there is a
        harness (under GPU dynamics PhysX writes rigid-body poses to Fabric only, so the USD transform of a simulated
        body keeps its start value: the probe would read 'in clip' for ever), else from USD (CPU / offline)."""
        h = self.harness
        if h is not None and hasattr(h, "body_pose"):
            try:
                p, q = h.body_pose(link)          # (pos[3], quat xyzw[4])
                m = Gf.Matrix4d(1.0)
                m.SetRotateOnly(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
                m.SetTranslateOnly(Gf.Vec3d(*(float(v) for v in p)))
                return m
            except Exception:  # noqa: BLE001
                pass
        return xc.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"{self.root_path}/{link}"))

    def _in_clip(self) -> bool:
        try:
            xc = UsdGeom.XformCache(Usd.TimeCode.Default())
            pb = self._link_T("body", xc)
            pp = self._link_T("probe", xc)
            rel = pp * pb.GetInverse()
            t = rel.ExtractTranslation()
            return (abs(t[1] - self.g.get("clip_y", 0.0)) < 0.006 and abs(t[0]) < 0.006
                    and abs(t[2] - self.g.get("clip_top_z", 0.0)) < 0.006)
        except Exception:  # noqa: BLE001
            return False

    def step(self, dt):
        if not self.root:
            return
        now = self._now(dt)
        self.t = now
        amb = float(_get(self.root, "ambient_c", 23.0))
        tau = max(1e-3, float(_get(self.root, "tau_s", 3.0)))
        touched = sorted(self.contacts.update())
        T_obj, who = amb, ""
        for path in touched:
            T = self.body_temperature(path, amb, now)
            if not who or abs(T - amb) > abs(T_obj - amb):
                T_obj, who = T, path
        if self.Tp is None:
            self.Tp = amb
        a = min(1.0, dt / tau)
        self.Tp += (T_obj - self.Tp) * (1.0 - math.exp(-dt / tau)) if dt > 0 else 0.0
        del a
        on = bool(_get(self.root, "power", True))
        self._set("time_s", float(now))
        self._set("tip_contact", who)
        self._set("object_temp_c", float(round(T_obj, 3)))
        self._set("reading_c", float(round(self.Tp, 1)) if on else 0.0)
        if int(now / max(dt, 1e-6)) % 30 == 0:
            self._set("probe_in_clip", bool(self._in_clip()))


# ------------------------------------------------------------------------------ validation scenario
def _spawn_ball(ctx, name, pos, T0_c, t0):
    """A 28 mm densetone (d25 sphere) held kinematic (as in a gripper) at ``pos``, carrying a hot-sample state."""
    from pathlib import Path

    from pxr import Gf, PhysxSchema, Sdf

    usd = Path(__file__).resolve().parents[1] / "densetone" / "densetone.usda"
    path = f"/World/{name}"
    p = ctx.stage.DefinePrim(path, "Xform")
    p.GetReferences().AddReference(str(usd))
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
    rb.CreateEnableCCDAttr(False)
    UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(True)
    p.CreateAttribute("exowatt:temperature_c", Sdf.ValueTypeNames.Double).Set(float(T0_c))
    p.CreateAttribute("exowatt:temperature_t0", Sdf.ValueTypeNames.Double).Set(float(t0))
    return path, [op for op in x.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]


def validation_scenario(ctx):
    from pxr import Gf

    res = {}
    root = ctx.stage.GetPrimAtPath(ctx.root_path)
    g = dict((root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}) or {})
    ctx.step(1.0)
    amb = float(ctx.attr("ambient_c"))
    res["reads_ambient_at_rest"] = {"pass": abs(ctx.attr("reading_c") - amb) <= 0.2, "reading_c": ctx.attr("reading_c"),
                                    "probe_in_clip": ctx.attr("probe_in_clip")}
    # the tip in world: the probe link's aff_tip
    tip = ctx.aff_world("probe/aff_tip")
    t_now = float(ctx.attr("time_s"))
    T0 = 200.0
    ball, xop = _spawn_ball(ctx, "dt_hot", (tip[0], tip[1], tip[2] - 0.014 - 0.010), T0, t_now)   # 10 mm under the tip
    ctx.step(0.2)
    # raise it (a gripper holding the ball up to the tip) at 4 mm/s until the probe reports the tip contact
    z = tip[2] - 0.014 - 0.010
    touched_at = None
    for _ in range(int(0.014 / (0.004 * ctx.dt))):
        z += 0.004 * ctx.dt
        xop.Set(Gf.Vec3d(tip[0], tip[1], z))
        ctx.step(ctx.dt)
        if ctx.attr("tip_contact"):
            touched_at = z
            break
    res["tip_contact_detected"] = {"pass": touched_at is not None and ctx.attr("tip_contact").endswith("dt_hot"),
                                   "tip_contact": ctx.attr("tip_contact"),
                                   "ball_top_minus_tip_mm": None if touched_at is None else round(1e3 * (touched_at + 0.014 - tip[2]), 2)}
    r0 = ctx.attr("reading_c")
    tau = float(ctx.attr("tau_s"))
    ctx.step(tau)
    r_tau = ctx.attr("reading_c")
    obj_tau = ctx.attr("object_temp_c")
    frac = (r_tau - r0) / max(1e-6, obj_tau - r0)
    res["first_order_lag"] = {"pass": 0.55 <= frac <= 0.70, "reading_after_tau_c": r_tau, "object_c": obj_tau,
                              "fraction_of_step": round(frac, 3), "expected": "1 - 1/e = 0.632 (+- cooling during the step)"}
    ctx.step(4 * tau)
    r_end, obj_end = ctx.attr("reading_c"), ctx.attr("object_temp_c")
    t_el = float(ctx.attr("time_s")) - t_now
    # independent check of the cooling model: first-order Euler with 10 ms steps from T0
    m = 0.026
    T, Ti = T0 + 273.15, amb + 273.15
    for _ in range(int(round(t_el / 0.01))):
        T += 0.01 * cooling_rate(T, Ti, m, 880.0, 0.028, 0.9)
    res["ball_cools_lumped"] = {"pass": abs(obj_end - (T - 273.15)) < 0.3 and obj_end < T0, "object_c": obj_end,
                                "euler_check_c": round(T - 273.15, 3), "elapsed_s": round(t_el, 2),
                                "rate_at_200C_K_per_s": round(cooling_rate(473.15, Ti, m, 880.0, 0.028, 0.9), 4),
                                "h_conv_at_200C": round(h_conv_sphere(473.15, Ti, 0.028), 2)}
    res["reading_settles_on_ball"] = {"pass": abs(r_end - obj_end) < 2.0, "reading_c": r_end, "object_c": obj_end}
    # take the ball away: the reading falls back toward the air
    xop.Set(Gf.Vec3d(tip[0], tip[1], z - 0.02))
    ctx.step(3 * tau)
    r_away = ctx.attr("reading_c")
    res["contact_lost_reading_decays"] = {"pass": ctx.attr("tip_contact") == "" and r_away < r_end - 0.8 * (r_end - amb),
                                          "reading_c": r_away, "tip_contact": ctx.attr("tip_contact")}
    ctx.log(f"tc probe: touch at {res['tip_contact_detected']}, after tau {r_tau} C, settled {r_end} C (ball {obj_end} C), away {r_away} C")
    del g
    return res
