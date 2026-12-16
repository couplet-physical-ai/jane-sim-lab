#!/usr/bin/env python3
"""cloth_trial.py - can the lab coat be a REAL cloth (Isaac Sim 6.1 surface deformable) headless on lab-sim?

Time-boxed experiment (35 min) for assets/equipment/lab_coat. Not part of the asset. Run on lab-sim:

    flock -w 900 /tmp/lab-equip-validate.lock timeout 600 /opt/IsaacSim/python.sh cloth_trial.py OUTDIR

Stage: Z-up metres, PhysX scene with GPU dynamics (surface deformables need it), 240 Hz, a static bar = the hook /
top-deck front wire at z 2.10, a static strip = the deck fronts the coat leans on, a static floor. The coat = a
0.45 m wide x 2.15 m long triangle-mesh sheet folded over the bar (front + back panel, ~ the hanging length of a
size M coat, 38 3/8 in back length) with OmniPhysicsSurfaceDeformableSimAPI + a surface-deformable material
(areal density from the Uline 0.73 lb mass over the sheet area, thickness 0.5 mm, Young's modulus 5 MPa,
friction 0.6/0.5). Steps 4 s, reads the simulation nodal positions through omni.physics.tensors and writes
cloth_trial.json: mass, settled (max nodal speed), stays on the bar, min z, NaN check, wall time.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "cloth_trial_out")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()

from isaacsim import SimulationApp  # noqa: E402

APP = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx.scripts import deformableUtils  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

res = {"ok": False, "errors": []}
try:
    s = carb.settings.get_settings()
    s.set("/physics/updateToUsd", True)
    ctx = omni.usd.get_context()
    ctx.new_stage()
    st = ctx.get_stage()
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")
    sc = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
    sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    sc.CreateGravityMagnitudeAttr(9.81)
    ps = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
    ps.CreateEnableGPUDynamicsAttr(True)
    ps.CreateBroadphaseTypeAttr("GPU")
    ps.CreateTimeStepsPerSecondAttr(240)

    def static_box(path, lo, hi):
        c = UsdGeom.Cube.Define(st, path)
        c.CreateSizeAttr(1.0)
        lo, hi = np.array(lo), np.array(hi)
        c.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2).tolist()))
        c.AddScaleOp().Set(Gf.Vec3f(*(hi - lo).tolist()))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return c

    BAR_Z = 2.10
    static_box("/World/floor", (-2, -2, -0.1), (2, 2, 0.0))
    static_box("/World/bar", (-0.015, -0.30, BAR_Z - 0.008), (0.015, 0.30, BAR_Z + 0.008))      # hook / deck wire
    static_box("/World/deck_fronts", (-0.30, -0.30, 1.30), (-0.03, 0.30, 1.80))                  # shelf face behind

    # coat sheet folded over the bar: path s along (front hem -> over the bar -> back hem)
    W, NU = 0.45, 10
    L_PANEL = 1.05
    R_TOP = 0.02
    pts_path = []
    nv_panel = 30
    for i in range(nv_panel):                      # front panel, x = +R_TOP, from hem up
        pts_path.append((R_TOP + 0.002, BAR_Z - L_PANEL + L_PANEL * i / nv_panel))
    for k in range(7):                             # over the bar
        a = math.pi * k / 6
        pts_path.append(((R_TOP + 0.002) * math.cos(a), BAR_Z + 0.008 + 0.004 + (R_TOP - 0.008) * math.sin(a)))
    for i in range(1, nv_panel + 1):               # back panel down
        pts_path.append((-(R_TOP + 0.002), BAR_Z - L_PANEL * i / nv_panel))
    V = []
    for (x, z) in pts_path:
        for j in range(NU + 1):
            V.append((x, -W / 2 + W * j / NU, z))
    F = []
    nr = len(pts_path)
    for r in range(nr - 1):
        for j in range(NU):
            a, b = r * (NU + 1) + j, r * (NU + 1) + j + 1
            c, d = a + NU + 1, b + NU + 1
            F += [a, b, d, a, d, c]
    mesh = UsdGeom.Mesh.Define(st, "/World/coat")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in V])
    mesh.CreateFaceVertexCountsAttr([3] * (len(F) // 3))
    mesh.CreateFaceVertexIndicesAttr(F)
    area = 0.0
    P = np.array(V)
    T = np.array(F).reshape(-1, 3)
    area = float(0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum())
    COAT_KG = 0.73 * 0.45359237
    THICK = 0.0005
    rho = COAT_KG / (area * THICK)
    ok = deformableUtils.set_physics_surface_deformable_body(st, mesh.GetPath())
    res["set_surface_deformable"] = bool(ok)
    UsdShade.Material.Define(st, "/World/Looks/cloth")
    okm = deformableUtils.add_surface_deformable_material(st, "/World/Looks/cloth", density=rho, static_friction=0.6,
                                                          dynamic_friction=0.5, youngs_modulus=5.0e6,
                                                          poissons_ratio=0.3, surface_thickness=THICK)
    res["material"] = bool(okm)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(st.GetPrimAtPath("/World/Looks/cloth")),
                                                           UsdShade.Tokens.weakerThanDescendants, "physics")
    res.update(vertices=len(V), triangles=len(F) // 3, area_m2=round(area, 3), density=round(rho, 1), mass_kg=COAT_KG)
    for _ in range(5):
        APP.update()
    SIMI = omni.physx.get_physx_simulation_interface()
    ok = SIMI.attach_stage(ctx.get_stage_id())
    res["attach"] = bool(ok)
    import omni.physics.tensors as tensors
    view = None
    DT = 1.0 / 240
    hist, usd_hist = [], []
    t_sim0 = time.time()
    for i in range(int(4.0 / DT)):
        SIMI.simulate(DT, i * DT)
        SIMI.fetch_results()
        if i == 2:
            sv = tensors.create_simulation_view("warp")
            try:
                view = sv.create_surface_deformable_body_view("/World/coat")
                res["view_count"] = int(view.count)
            except Exception as e:  # noqa: BLE001
                res["errors"].append(f"view: {e}")
        if view is not None and i % 24 == 0:
            try:
                p = view.get_simulation_nodal_positions().numpy().reshape(-1, 3)
                v = view.get_simulation_nodal_velocities().numpy().reshape(-1, 3)
                hist.append(dict(t=round(i * DT, 3), zmin=float(p[:, 2].min()), zmax=float(p[:, 2].max()),
                                 xmin=float(p[:, 0].min()), xmax=float(p[:, 0].max()),
                                 vmax=float(np.linalg.norm(v, axis=1).max()), nan=bool(np.isnan(p).any())))
            except Exception as e:  # noqa: BLE001
                res["errors"].append(f"read t={i*DT:.2f}: {e}")
                view = None
        if i % 24 == 0:          # also the USD mesh points (/physics/updateToUsd)
            pts = np.array(UsdGeom.Mesh(st.GetPrimAtPath("/World/coat")).GetPointsAttr().Get())
            usd_hist.append(dict(t=round(i * DT, 3), zmin=float(pts[:, 2].min()), zmax=float(pts[:, 2].max()),
                                 xmin=float(pts[:, 0].min()), xmax=float(pts[:, 0].max()), p=pts))
    res["sim_wall_s"] = round(time.time() - t_sim0, 2)
    res["history"] = hist
    for k in range(1, len(usd_hist)):
        dt_ = usd_hist[k]["t"] - usd_hist[k - 1]["t"]
        usd_hist[k]["vmax_fd"] = float(np.linalg.norm(usd_hist[k]["p"] - usd_hist[k - 1]["p"], axis=1).max() / dt_)
    res["usd_history"] = [{k: v for k, v in h.items() if k != "p"} for h in usd_hist]
    if usd_hist:
        np.save(OUT / "coat_points_final.npy", usd_hist[-1]["p"])
    if not hist:   # fallback: USD points (updateToUsd)
        pts = np.array(UsdGeom.Mesh(st.GetPrimAtPath("/World/coat")).GetPointsAttr().Get())
        res["usd_points_zmin_zmax"] = [float(pts[:, 2].min()), float(pts[:, 2].max())] if len(pts) else None
    if hist:
        last = hist[-1]
        res["settled"] = last["vmax"] < 0.02
        res["on_bar"] = last["zmax"] > BAR_Z - 0.02 and last["zmin"] > 0.5
        res["ok"] = bool(res["settled"] and res["on_bar"] and not any(h["nan"] for h in hist))
except Exception as e:  # noqa: BLE001
    import traceback
    res["errors"].append(traceback.format_exc())
res["wall_s"] = round(time.time() - T0, 1)
(OUT / "cloth_trial.json").write_text(json.dumps(res, indent=1))
print("CLOTH_TRIAL", json.dumps({k: v for k, v in res.items() if k not in ("history", "usd_history")}))
for h in res.get("usd_history", [])[::4]:
    print("  usd", h)
if res.get("history"):
    for h in res["history"][::4] + res["history"][-1:]:
        print("  ", h)
APP.close()
