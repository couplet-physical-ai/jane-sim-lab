"""Behaviour of thermal_analyzer_gray: Thermtest MP-1 TPS test on two densetone hemispheres.

Pure Python + pxr (no Isaac import at module level). The validation harness / lab stage creates
Behavior(stage, root_path) and calls step(dt) every physics step; poses are read from USD (Isaac writes
rigid-body poses back with /physics/updateToUsd; the harness also sets behavior.harness = ctx).

Process (two-sided TPS, ISO 22007-2, as Thermtest ran Exowatt's spheres "cut in half, high points sanded"):
  1. sensor arm flipped up (joint sensor_hinge < -0.5 rad)
  2. lower hemisphere DOME DOWN in the cup ring: flat face centred on the axis at z_flat
  3. sensor arm down, sensor resting on that flat face (|sensor_hinge| < 2 deg)
  4. upper hemisphere FLAT FACE DOWN on the sensor, centred
  5. dead-weight head resting on the upper dome (head above its no-sample rest by > 5 mm, not moving)
  6. start: exowatt:cmd_start = true (= Start soft key on the touchscreen / MP-1 DAQ software)
  -> state "measuring" for test_time_s: progress 0..1, temp_rise_k follows the TPS heating curve;
     then "done" with result_k_w_mk / result_alpha_mm2_s / result_cp_mj_m3k. If a precondition breaks
     during the test (head lifted, sample moved) -> "error".
Densetones are found as prims carrying exowatt:diameter_m (assets/equipment/densetone); a hemisphere
is one whose `shape` variant is "hemisphere" (origin = flat-face centre, local +Z = dome direction).
Head rod bushing friction: Coulomb stick-slip on head_slide's own drive (CoulombJoint, exowatt:head_slide_friction_n,
stepped every physics step with the live joint position when a harness is attached; GPU PhysX ignores pure drive
damping, which modelled it until 2026-11-13).
"""
from __future__ import annotations

import math
import os
import sys
import weakref
from pathlib import Path

from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from coulomb import CoulombJoint  # noqa: E402

# Denstone 57 thermal properties used as the simulated measurement result:
#   k   1.09 W/m/K  MEASURED: Thermtest lab report, Sphere C at 23 C, TPS sensor
#                   3336M (6.4 mm), 10 s at 0.127 W, two halves of a 25 mm sphere (measured)
#   rho 2264 kg/m3  MEASURED geometric density, third-party lab characterization (measured)
#   cp  880 J/kg/K  ESTIMATE (porcelain / mullite-quartz ceramics 0.84-0.92 kJ/kg/K, handbook class value)
K_EST, RHO, CP_EST = 1.09, 2264.0, 880.0
SENSOR_R = 0.0064          # TPS double-spiral radius (m) of the sensor on the arm (Thermtest 6.4 mm class)
# shadow mode (lab-robots robots/lab_autonomy/machines.py): every step also scans the stage and compares with the cached
# densetone list; counts in Behavior.verify_counts
VERIFY = os.environ.get("LAB_MACHINES_VERIFY", "") not in ("", "0")


def _attr(prim, name, default=None):
    a = prim.GetAttribute(f"exowatt:{name}")
    if a and a.HasValue():
        return a.Get()
    return default


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = str(root_path)
        self.root = stage.GetPrimAtPath(self.root_path)
        self.harness = None
        meta = self.root.GetCustomDataByKey("exowatt") or {}
        g = dict(meta.get("geometry", {}) or {})
        self.g = g
        self.t_test = 0.0
        self.last_head_z = None
        self.head_still_t = 0.0
        self._xc = None
        self.head_mass = None
        self._det_attr = None
        self._det_on = True        # authored drive = detent engaged (arm on its 'in' stop)
        self._dt_list = None       # cached densetone scan (see _densetones), None = rescan
        self._dt_gen = 0
        self._dt_listener = None
        self.verify_counts = {"densetones": [0, 0]} if VERIFY else None
        # head rod bushing friction: Coulomb stick-slip on head_slide's own drive (GPU ignores drive damping)
        self._head_fr = CoulombJoint(stage, f"{self.root_path}/joints/head_slide",
                                     float(_attr(self.root, "head_slide_friction_n", 0.0) or 0.0),
                                     float(_attr(self.root, "head_slide_presliding_m", 0.001) or 0.001),
                                     stick_damping=float(_attr(self.root, "head_slide_stick_damping_nsm", 0.0) or 0.0))
        try:
            m = self._link_local("sensor") * self._link_local("sensor_arm").GetInverse()
            self._rest_float = m.ExtractTranslation()[2]
        except Exception:  # noqa: BLE001
            self._rest_float = 0.0

    # ------------------------------------------------------------------ helpers
    def _world(self, path):
        """world matrix: the harness' live PhysX pose when attached and it knows the body (under GPU dynamics USD
        keeps the authored pose: links and the sample halves would never seem to move), else USD"""
        prim = self.stage.GetPrimAtPath(path)
        if not prim:
            return None
        h = self.harness
        if h is not None and path != self.root_path:
            try:
                pos, q = h.body_pose(path)                 # q = (x, y, z, w)
                m = Gf.Matrix4d(1.0)
                m.SetTransform(Gf.Rotation(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2]))),
                               Gf.Vec3d(*[float(v) for v in pos]))
                return m
            except Exception:  # noqa: BLE001 - not a body the harness knows: USD
                pass
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return m

    def _local(self, m_world):
        """world matrix -> asset-root frame matrix"""
        rw = self._world(self.root_path)
        return m_world * rw.GetInverse()

    def _set(self, name, value):
        a = self.root.GetAttribute(f"exowatt:{name}")
        if a:
            a.Set(value)

    def _link_local(self, link):
        m = self._world(f"{self.root_path}/{link}")
        return self._local(m)

    def joint_pos(self, name):
        h = self.harness
        if h is not None:
            try:
                return float(h.joint_pos(name))
            except Exception:
                pass
        if name == "sensor_hinge":
            m = self._link_local("sensor_arm") * self._link_local("holder").GetInverse()
            y = m.TransformDir(Gf.Vec3d(0, -1, 0))        # arm direction (pivot -> sensor)
            return math.atan2(y[0], -y[1])                 # 0 = pointing -y, negative = swung out to -x
        if name == "sensor_float":
            m = self._link_local("sensor") * self._link_local("sensor_arm").GetInverse()
            return m.ExtractTranslation()[2] - self._rest_float
        if name == "head_slide":
            m = self._link_local("head") * self._link_local("holder").GetInverse()
            return m.ExtractTranslation()[2] - (self.g.get("head_rest_z", 0) - self.g.get("mp1_dims", [0, 0, 0.25])[2])
        raise KeyError(name)

    def _densetones(self):
        """densetone prims (rigid bodies carrying exowatt:diameter_m) with their shape variant, in stage traversal order.
        A full stage scan only when the stage's prims may have changed: the cache is dropped on any USD ObjectsChanged
        notice that resyncs a path (prims or properties added / removed, variant, reference, activation edits) or edits
        a prim's metadata (e.g. an applied API schema); attribute value edits keep it. A densetone spawned at runtime is
        seen on the very next step."""
        if self._dt_listener is None:
            ref = weakref.ref(self)

            def changed(notice, sender):
                s = ref()
                if s is not None and (notice.GetResyncedPaths() or any(
                        p.IsPrimPath() or p.IsAbsoluteRootPath() for p in notice.GetChangedInfoOnlyPaths())):
                    s._dt_list = None
                    s._dt_gen += 1

            self._dt_cb = changed                  # Tf keeps only a weak reference to the callback
            self._dt_listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)
        lst = self._dt_list
        if lst is None:
            g = self._dt_gen
            lst = self._densetones_scan()
            if g == self._dt_gen:          # no change notice during the scan
                self._dt_list = lst
        out = list(lst)
        if self.verify_counts is not None:
            c = self.verify_counts["densetones"]
            c[0] += 1
            if [(str(p.GetPath()), s) for p, s in out] != [(str(p.GetPath()), s) for p, s in self._densetones_scan()]:
                c[1] += 1
        return out

    def _densetones_scan(self):
        out = []
        for p in self.stage.Traverse():
            if p.HasAttribute("exowatt:diameter_m") and p.HasAPI(UsdPhysics.RigidBodyAPI):
                vs = p.GetVariantSets()
                shape = vs.GetVariantSet("shape").GetVariantSelection() if vs.HasVariantSet("shape") else "sphere"
                out.append((p, shape))
        return out

    # ------------------------------------------------------------------ state
    def _sense(self):
        g = self.g
        mh = self._link_local("holder")
        axis = mh.ExtractTranslation()
        dz_hold = axis[2] - g["mp1_dims"][2]                 # holder sitting height change (~0)
        z_flat = g["z_flat"] + dz_hold
        ms = self._link_local("sensor")
        sb = ms.ExtractTranslation()                           # sensor bottom centre
        st = g.get("sensor_t", 0.0012)
        lower = upper = None
        lower_z = None
        for p, shape in self._densetones():
            if shape != "hemisphere":
                continue
            m = self._local(self._world(str(p.GetPath())))
            t = m.ExtractTranslation()
            zax = m.TransformDir(Gf.Vec3d(0, 0, 1))
            r = math.hypot(t[0] - axis[0], t[1] - axis[1])
            if r < 0.004 and abs(t[2] - z_flat) < 0.003 and zax[2] < -0.95:
                lower, lower_z = str(p.GetPath()), t[2]
            elif (r < 0.005 and abs(t[2] - (sb[2] + st)) < 0.0015 and zax[2] > 0.95
                  and math.hypot(sb[0] - axis[0], sb[1] - axis[1]) < 0.003):
                upper = str(p.GetPath())
        arm = self.joint_pos("sensor_hinge")
        fl = self.joint_pos("sensor_float")
        # sensor lies on the lower flat face: arm in, sensor bottom within 1 mm of the flat-face centre
        # (it floats up onto the face; under the 7 N head load PhysX lets the 3 g sensor sink ~0.5 mm)
        seated = (lower is not None and abs(arm) < math.radians(2.0) and abs(sb[2] - lower_z) < 0.001)
        head = self.joint_pos("head_slide")
        if self.head_mass is None:
            hp = self.stage.GetPrimAtPath(f"{self.root_path}/head")
            self.head_mass = float(UsdPhysics.MassAPI(hp).GetMassAttr().Get() or 0.0)
        return lower, upper, arm, seated, head

    def _detent(self):
        """'in' detent of the sensor arm (spring ball plunger in a V-notch, see build): the hinge drive (target =
        the notch, q = 0) has its stiffness only within detent_zone_rad of the notch, zero elsewhere, so the arm
        clicks into the 'in' position and otherwise stays where it is swung to."""
        g = self.g
        if "detent_k_nm_per_rad" not in g:
            return
        if self._det_attr is None:
            jp = self.stage.GetPrimAtPath(self.root_path + "/joints/sensor_hinge")
            self._det_attr = jp.GetAttribute("drive:angular:physics:stiffness") if jp else False
        if not self._det_attr:
            return
        try:
            q = self.joint_pos("sensor_hinge")
        except Exception:  # noqa: BLE001
            return
        on = abs(q - float(g.get("detent_center_rad", 0.0))) < float(g["detent_zone_rad"])
        if on != self._det_on:
            self._det_on = on
            self._det_attr.Set(float(g["detent_k_nm_per_rad"]) * math.pi / 180.0 if on else 0.0)

    def step(self, dt):
        if not self.root:
            return
        self._detent()
        if self.harness is not None:            # live joint position only (USD poses are frozen under GPU dynamics)
            try:
                self._head_fr.step(float(self.harness.joint_pos("head_slide")), dt)
            except Exception:  # noqa: BLE001 - never break the sim loop
                pass
        try:
            lower, upper, arm, seated, head = self._sense()
        except Exception as e:  # noqa: BLE001 - never break the sim loop
            self._set("error", f"sense failed: {e}")
            return
        # head stillness
        if self.last_head_z is not None and abs(head - self.last_head_z) < 2e-4 * max(dt, 1e-6) * 240:
            self.head_still_t += dt
        else:
            self.head_still_t = 0.0
        self.last_head_z = head
        on_sample = upper is not None and head > 0.005 and self.head_still_t > 0.2
        force = self.head_mass * 9.81 if on_sample else 0.0
        self._set("sample_lower", lower or "")
        self._set("sample_upper", upper or "")
        self._set("sensor_seated", bool(seated))
        self._set("clamp_force_n", float(force))
        ready = bool(_attr(self.root, "power", True)) and lower and upper and seated and on_sample
        state = _attr(self.root, "state", "idle")
        if state == "measuring":
            if not ready:
                self._set("state", "error")
                self._set("error", "sample stack disturbed during the test")
                return
            self.t_test += dt
            T = float(_attr(self.root, "test_time_s", 20.0))
            P = float(_attr(self.root, "heating_power_w", 0.1))
            alpha = K_EST / (RHO * CP_EST)
            tau = math.sqrt(alpha * self.t_test) / SENSOR_R
            D = tau * (1.0 - 0.36 * tau) if tau < 1.0 else 0.64 + 0.0 * tau     # coarse D(tau), illustrative
            self._set("temp_rise_k", float(P / (math.pi ** 1.5 * SENSOR_R * K_EST) * D))
            self._set("progress", float(min(1.0, self.t_test / T)))
            if self.t_test >= T:
                self._set("state", "done")
                self._set("result_k_w_mk", K_EST)
                self._set("result_alpha_mm2_s", alpha * 1e6)
                self._set("result_cp_mj_m3k", RHO * CP_EST / 1e6)
                self._set("tests_completed", int(_attr(self.root, "tests_completed", 0)) + 1)
            return
        # not measuring
        # "done" holds (results readable) until the stack is unloaded; then idle / ready again
        new_state = ("done" if state == "done" and (lower or upper) else ("ready" if ready else "idle"))
        if state == "error" and not _attr(self.root, "cmd_start", False):
            new_state = "error"
        if _attr(self.root, "cmd_start", False):
            self._set("cmd_start", False)
            if ready:
                self.t_test = 0.0
                self._set("error", "")
                self._set("progress", 0.0)
                self._set("temp_rise_k", 0.0)
                new_state = "measuring"
            else:
                why = [w for w, ok in (("no lower hemisphere dome-down in the seat", lower),
                                       ("sensor not resting on the lower flat face", seated),
                                       ("no upper hemisphere flat-face-down on the sensor", upper),
                                       ("head not resting on the upper sample", on_sample)) if not ok]
                self._set("error", "; ".join(why))
                new_state = "error"
        self._set("state", new_state)


# ------------------------------------------------------------------------------ validation scenario
def _spawn_hemisphere(ctx, name, pos, flip):
    from pathlib import Path
    from pxr import Sdf
    st = ctx.stage
    usd = Path(__file__).resolve().parents[1] / "densetone" / "densetone.usda"
    path = f"/World/{name}"
    p = st.DefinePrim(path, "Xform")
    p.GetReferences().AddReference(str(usd))
    vs = p.GetVariantSets()
    vs.GetVariantSet("size").SetVariantSelection("d25")
    vs.GetVariantSet("shape").SetVariantSelection("hemisphere")
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    q = Gf.Quatf(0.0, 1.0, 0.0, 0.0) if flip else Gf.Quatf(1.0, 0.0, 0.0, 0.0)   # 180 deg about X
    x.AddOrientOp().Set(q)
    return path


def _place_lowered(ctx, path, xy, z_start, z_contact, step, speed=0.004, f_touch=0.05, max_below=0.0003):
    """Place a spawned densetone the way a robot does: held (kinematic, i.e. in a stiff gripper) from z_start, lowered
    at `speed` (m/s) until the contact report on it shows > f_touch N (the gripper's force sensing), then released
    there. Safety net if no contact report arrives: release once its flat face is max_below under the expected
    contact height z_contact (geometry). Returns a dict for the log."""
    from pxr import PhysxSchema, PhysicsSchemaTools
    prim = ctx.stage.GetPrimAtPath(path)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    ccd_attr = rb.GetEnableCCDAttr()
    ccd = bool(ccd_attr.Get()) if ccd_attr and ccd_attr.HasAuthoredValue() else None
    rb.CreateEnableCCDAttr(False)              # PhysX: no CCD on kinematic bodies (it would log an error and ignore it)
    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    cr = PhysxSchema.PhysxContactReportAPI.Apply(prim)
    cr.CreateThresholdAttr(0.0)
    xop = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]
    try:
        from omni.physx import get_physx_simulation_interface
        sim_if = get_physx_simulation_interface()
    except Exception:  # noqa: BLE001
        sim_if = None

    def touch_force():
        if sim_if is None:
            return 0.0
        try:
            heads, data = sim_if.get_contact_report()
        except Exception:  # noqa: BLE001
            return 0.0
        f = 0.0
        for h in heads:
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if path not in (a0, a1):
                continue
            imp = Gf.Vec3d(0, 0, 0)
            for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                i3 = data[k].impulse
                imp += Gf.Vec3d(float(i3.x), float(i3.y), float(i3.z)) if hasattr(i3, "x") else Gf.Vec3d(*i3)
            f += imp.GetLength() / ctx.dt
        return f

    z, f, how = z_start, 0.0, "geometry (no contact report)"
    step()
    touch_force()                                    # drain reports of earlier steps
    for _ in range(int((z_start - z_contact + max_below) / (speed * ctx.dt)) + 2):
        z -= speed * ctx.dt
        xop.Set(Gf.Vec3d(xy[0], xy[1], z))
        step()
        f = touch_force()
        if f > f_touch:
            how = "contact report"
            break
        if z < z_contact - max_below:
            break
    UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(False)    # open the gripper
    step()
    if ccd is not None:
        rb.GetEnableCCDAttr().Set(ccd)         # the densetone's own CCD setting back once it is a free body
        step()
    return {"released_at_mm_over_contact": round((z - z_contact) * 1000, 3), "touch_force_n": round(f, 3),
            "detected_by": how, "lowered_mm": round((z_start - z) * 1000, 2), "speed_mm_s": speed * 1000}


def _log_dt(ctx, tag):
    for nm in ("dt_lower", "dt_upper"):
        p = ctx.stage.GetPrimAtPath(f"/World/{nm}")
        if p:
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            z = m.TransformDir(Gf.Vec3d(0, 0, 1))
            ctx.log(f"{tag}: {nm} at ({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}) +Z->({z[0]:.2f},{z[1]:.2f},{z[2]:.2f})")
    ctx.log(f"{tag}: head {ctx.joint_pos('head_slide')*1000:.1f} mm arm {ctx.joint_pos('sensor_hinge'):.3f} rad "
            f"float {ctx.joint_pos('sensor_float')*1000:.2f} mm")


def validation_scenario(ctx):
    res = {}
    root = ctx.stage.GetPrimAtPath(ctx.root_path)
    g = dict((root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}))
    rw = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    hx, hy = g["holder_xy"]

    def W(x, y, z):
        v = rw.Transform(Gf.Vec3d(x, y, z))
        return (v[0], v[1], v[2])

    ctx.set_attr("test_time_s", 5.0)
    ctx.step(0.5)
    # refused start with nothing loaded
    ctx.set_attr("cmd_start", True)
    ctx.step(0.1)
    res["start_refused_empty"] = {"pass": ctx.attr("state") == "error", "error": ctx.attr("error")}
    # 1. swing the sensor arm out (to the back)
    ctx.press("sensor_tab", 0.5, 1.2)      # click out of the detent (1.0 mN m) and swing
    q_out = ctx.joint_pos("sensor_hinge")
    res["arm_swings_out"] = {"pass": q_out < -1.4, "q": q_out}
    # 2. lower hemisphere dome down into the seat (released 2 mm above its seated pose)
    _spawn_hemisphere(ctx, "dt_lower", W(hx, hy, g["z_flat"] + 0.0003), flip=True)
    _log_dt(ctx, 'ctx.step(1.0)\n    # ')
    ctx.step(1.0)
    _log_dt(ctx, "lower settled")
    # 3. swing the arm back in over the lower flat face (against the 'in' stop), by the swing lever's knob (30 mm
    # arm; added 2026-11-13 for operability): 0.1 N = 3 mN m, twice the old 0.25 N on the 6 mm tab, which since the
    # lever came stopped ~5 deg short while the disc rode up onto the flat face (tilting the lower half ~2 deg)
    ctx.press("sensor_lever", -0.1, 2.0)
    ctx.step(0.5)
    _log_dt(ctx, 'q_in = ctx.joint_pos')
    q_in = ctx.joint_pos("sensor_hinge")
    res["arm_in_over_lower_sample"] = {"pass": abs(q_in) < math.radians(2.0) and bool(ctx.attr("sensor_seated")), "q": q_in,
                                       "float_mm": ctx.joint_pos("sensor_float") * 1000,
                                       "lower_detected": ctx.attr("sample_lower")}
    # 4. lift the head, place the upper hemisphere flat face down on the sensor, lower the head
    hm = float(UsdPhysics.MassAPI(ctx.stage.GetPrimAtPath(f"{ctx.root_path}/head")).GetMassAttr().Get())
    wgt = hm * 9.81
    f_fr = float(ctx.attr("head_slide_friction_n") or 0.0)     # rod bushing Coulomb friction
    # (lift / lower forces: the old 12 % / 3 % net of the weight, now on top of the rod friction, which a push
    # below it does not overcome; they were set against the old 3 N s/m damping)
    ctx.press("knob", 1.12 * wgt + f_fr, 0.35)   # gentle lift (robot-like)
    ctx.press("knob", 1.00 * wgt, 0.5)       # ... coast up and hold (friction holds it where it stops)
    res["head_lifts"] = {"pass": ctx.joint_pos("head_slide") > 0.03, "q": ctx.joint_pos("head_slide")}
    _log_dt(ctx, '_spawn_hemisphere(ct')
    sp, _ = ctx.body_pose("sensor")
    # held 3 mm over the sensor (outside every contact offset), lowered at 4 mm/s until it touches, released there
    # (was: a free body spawned 0.5 mm over the sensor, inside the contact offsets, which GPU PhysX kicked 4.6 mm
    # up on its first step; a free drop from 1.5-3 mm lands off-axis on CPU)
    z_touch = sp[2] + g["sensor_t"]
    up_path = _spawn_hemisphere(ctx, "dt_upper", (sp[0], sp[1], z_touch + 0.003), flip=False)
    place = _place_lowered(ctx, up_path, (sp[0], sp[1]), z_touch + 0.003, z_touch,
                           step=lambda: ctx.press("knob", 1.00 * wgt, ctx.dt))     # the other hand holds the head up
    ctx.log(f"upper placed: {place}")
    ctx.press("knob", 1.00 * wgt, 0.6)      # hold the head up while the sample settles
    _log_dt(ctx, 'ctx.press("knob", hm')
    # lower gently: a hand servoing the knob to 30 mm/s down (with the old 3 N s/m damping a 3 %-of-weight net push
    # settled at ~70 mm/s; with Coulomb friction a constant net force accelerates all the way down and knocked the
    # upper half off the sensor at ~0.2 m/s)
    q_prev = ctx.joint_pos("head_slide")
    for _ in range(int(round(3.0 / ctx.dt))):
        q_now = ctx.joint_pos("head_slide")
        v = (q_now - q_prev) / ctx.dt
        q_prev = q_now
        ctx.press("knob", max(0.0, wgt - f_fr + 6.0 * (-0.03 - v)), ctx.dt)
    ctx.step(1.0)
    _log_dt(ctx, 'qh = ctx.joint_pos("')
    qh = ctx.joint_pos("head_slide")
    res["head_rests_on_dome"] = {"pass": 0.005 < qh < 0.02, "q": qh,
                                 "clamp_force_n": ctx.attr("clamp_force_n")}
    res["stack_detected"] = {"pass": bool(ctx.attr("sample_lower")) and bool(ctx.attr("sample_upper"))
                             and bool(ctx.attr("sensor_seated")), "state": ctx.attr("state"),
                             "lower": ctx.attr("sample_lower"), "upper": ctx.attr("sample_upper")}
    # 5. run the test
    ctx.set_attr("cmd_start", True)
    ctx.step(0.5)
    res["measuring"] = {"pass": ctx.attr("state") == "measuring", "state": ctx.attr("state"),
                        "error": ctx.attr("error")}
    ctx.step(5.0)
    res["test_done"] = {"pass": ctx.attr("state") == "done", "state": ctx.attr("state"),
                        "k": ctx.attr("result_k_w_mk"), "alpha": ctx.attr("result_alpha_mm2_s"),
                        "temp_rise_k": ctx.attr("temp_rise_k")}
    return res
