#!/usr/bin/env python3
"""Build densetone.usda: one Denstone(R) 57 ceramic ball (Exowatt's packed-bed TES storage media).

Single rigid body at the defaultPrim /densetone (a prop, so the root itself is the body), Z-up, metres.
ONE parameter switches the size: variantSet "size" (d10 d13 d16 d19 d25 d32 = nominal 3/8" 1/2" 5/8"
3/4" 1" 1-1/4", the Saint-Gobain NorPro catalogue sizes; d25 = 1 in nominal is 28.0 mm as
measured, d19 = 3/4 in is 19.02 mm as measured by a third-party lab). Nested variantSet "shape":
"sphere" (whole ball, origin at the ball centre) or "hemisphere" (Thermtest TPS sample: ball cut in
half and sanded flat, origin at the centre of the flat face, flat face down on z = 0, dome +Z).
Default: size=d25 (28.0 mm, 26.0 g), shape=sphere.

Collision: the whole ball is a convex hull of 56 quasi-uniform points (108 faces), NOT a sphere. Real balls
are not round (third-party lab: sphericity 0.936) and resist rolling until a tilt of tan 0.216 +/- 0.106. PhysX
has no rolling friction, and velocity damping cannot hold a ball still on a slope. The facet count was
fitted IN PhysX (Isaac 6.1 tilt test, behavior_densetone.validation_scenario): 42 points gave tan
0.34-0.35 although their geometry predicts 0.21, 56 points give 0.25 +/- 0.14, 64 points 0.28 +/- 0.12;
PhysX tips a small hull later than its geometry says. <= 64 points keeps the hull GPU-compatible.

  uv run python assets/equipment/densetone/build_densetone.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, _to_vt, matrix_to_quatf  # noqa: E402

INCH = 0.0254
SIZES = {  # variant: (nominal label, diameter m, evidence)
    "d10": ('3/8" (10 mm)', 0.375 * INCH, "nominal; NorPro catalogue size"),
    "d13": ('1/2" (13 mm)', 0.5 * INCH, "nominal; NorPro catalogue size"),
    "d16": ('5/8" (16 mm)', 0.625 * INCH, "nominal; NorPro catalogue size"),
    "d19": ('3/4" (19 mm)', 0.01902, "measured 19.02 +/- 0.41 mm (third-party lab); on site"),
    "d25": ('1" (25 mm)', 0.0280, "measured 27-29 mm in the scan, NorPro 1 in range 23.6-29.2 mm; "
                                 "leftover stock; the balls in the room"),
    "d32": ('1-1/4" (32 mm)', 1.25 * INCH, "nominal; NorPro catalogue size"),
}
CONTACT_OFFSET = 0.001       # m
COOK_SCALE = 10.0
HULL_VERTEX_LIMIT = 63       # >= FACET_N; NOT 64: Isaac Sim 6.2 segfaults at stage load on hullVertexLimit 64
                             # (lab-robots bisected it; 63/56/32 load fine; 6.1 is fine with either)
FACET_N = 56                 # hull points (see module doc); circumradius / mean-width radius below
DEFAULT_SIZE, DEFAULT_SHAPE = "d25", "sphere"
CRUSH_MIN_N = {"d10": 200 * 4.448, "d13": 370 * 4.448, "d16": 500 * 4.448, "d19": 950 * 4.448,
               "d25": 1400 * 4.448, "d32": 2000 * 4.448}  # NorPro Denstone 57 table, min crush (lbf)
MAT = M.get("denstone57")
RHO = MAT["density"]
ANG_DAMP = 0.02  # 1/s; small: rolling resistance comes from the faceted collider (facet impacts)


def _fib(n):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def _faces(P):
    from scipy.spatial import ConvexHull
    h = ConvexHull(P)
    groups = {}
    for k, e in enumerate(np.round(h.equations, 9)):
        groups.setdefault(tuple(e), []).append(k)
    out = []
    for e, ks in groups.items():
        n, off = np.array(e[:3]), -e[3]
        V = P[np.unique(h.simplices[ks].ravel())]
        u = np.cross(n, [0.3, 0.5, 0.8]); u /= np.linalg.norm(u); v = np.cross(n, u)
        q = np.c_[(V - n * off) @ u, (V - n * off) @ v]
        poly = q[ConvexHull(q).vertices] if len(q) > 3 else q
        m = len(poly)
        def _cr(a, b):
            return float(a[0] * b[1] - a[1] * b[0])
        s = [_cr(poly[(i + 1) % m] - poly[i], -poly[i]) for i in range(m)]
        stable = all(x > 0 for x in s) or all(x < 0 for x in s)
        tips = []
        if stable:
            for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
                d, best = np.array([np.cos(ang), np.sin(ang)]), np.inf
                for i in range(m):
                    a, b = poly[i], poly[(i + 1) % m]
                    M2 = np.c_[d, -(b - a)]
                    if abs(np.linalg.det(M2)) > 1e-12:
                        t, ss = np.linalg.solve(M2, a)
                        if t > 0 and -1e-9 <= ss <= 1 + 1e-9:
                            best = min(best, t)
                tips.append(best / off)
        out.append(dict(n=n, off=off, stable=stable, tips=np.array(tips)))
    return h, out


def faceted_ball():
    """Unit-circumradius 42-point hull, rotated so a typical stable face points down (-Z).
    Returns (points, faces, stats). Radius scale: mean caliper width = the nominal diameter."""
    P = _fib(FACET_N)
    h, F = _faces(P)
    st = [f for f in F if f["stable"]]
    alltips = np.concatenate([f["tips"] for f in st])
    med = float(np.median(alltips))
    # resting face: stable, its minimum tipping tan >= 0.15 (holds on a small tilt), median close to overall
    floor_tip = min(0.15, 0.8 * float(np.median([f["tips"].min() for f in st])))
    cand = sorted([f for f in st if f["tips"].min() >= floor_tip], key=lambda f: abs(np.median(f["tips"]) - med))
    down = cand[0]
    # rotation taking down["n"] to -Z
    a, b = down["n"], np.array([0.0, 0.0, -1.0])
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    Q = P @ R.T
    offs = np.array([f["off"] for f in st])
    width = float(1.0 + offs.mean())          # mean caliper width / circumradius (approx: R + mean inradius)
    stats = dict(n_points=FACET_N, n_faces=len(F), n_stable=len(st), tip_tan_mean=float(alltips.mean()),
                 tip_tan_std=float(alltips.std()), tip_tan_median=med, inradius_mean=float(offs.mean()),
                 inradius_min=float(offs.min()), rest_face_inradius=float(down["off"]),
                 rest_face_tip_tan_min=float(down["tips"].min()), rest_face_tip_tan_median=float(np.median(down["tips"])),
                 circumradius_per_mean_width_radius=2.0 / width)
    return Q, h.simplices, stats


def hemisphere_mesh(r, n_lat=8, n_lon=24):
    """Watertight hemisphere: flat face on z=0, dome to z=r (UV dome + fan cap)."""
    V = [(0.0, 0.0, r)]                                     # pole
    for i in range(1, n_lat + 1):                           # rings from pole down to equator
        th = (math.pi / 2) * i / n_lat
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            V.append((r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), r * math.cos(th)))
    V.append((0.0, 0.0, 0.0))                               # cap centre
    F = []
    ring = lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)
    for j in range(n_lon):
        F.append((0, ring(1, j), ring(1, j + 1)))
    for i in range(1, n_lat):
        for j in range(n_lon):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            F += [(a, c, d), (a, d, b)]
    cc = len(V) - 1
    for j in range(n_lon):
        F.append((cc, ring(n_lat, j + 1), ring(n_lat, j)))
    V, F = np.array(V), np.array(F)
    import trimesh
    tm = trimesh.Trimesh(V, F, process=False)
    assert tm.is_watertight and tm.volume > 0, "hemisphere mesh not watertight / inverted"
    return V, F


FP, FF, FSTATS = faceted_ball()


def main():
    a = Asset("densetone", name="Denstone 57 ceramic ball (densetone)", make="Saint-Gobain NorPro",
              model="Denstone(R) 57 inert ceramic support media", identified="confirmed",
              custom_or_off_the_shelf="custom",
              sources=["NorPro catalogue: 120 CF each of 3/8in, 1/2in, 5/8in, 3/4in, 25 mm",
                       "NorPro Denstone support media brochure, Denstone 57 typical properties",
                       "Norton Denstone 57 data sheet (1971): specific gravity 2.4, Mohs 6.5",
                       "Denstone 57 = packed-bed storage media; "
                       "Thermtest TPS sample: sphere cut in half, high points sanded",
                       "Scaniverse scan 2026-11-11: loose balls on table_centre measure 27-29 mm (texture)",
                       "NorPro Denstone 57 data sheet: 1 in = 23.6-29.2 mm; lab stock: 12 CF 1 in "
                       "Denstone 57 in 1 CF cartons",
                       "third-party lab characterization: geometric density 2264 kg/m3, friction 0.361 ball-ball / "
                       "0.407 ball-steel, restitution 0.839 / 0.569, rolling onset tan 0.216 +/- 0.106, "
                       "sphericity 0.936, d19 balls 19.02 +/- 0.41 mm"],
              notes="prop: the root prim is the rigid body (single body)")
    st = a.stage
    root = a.root
    mat = a.material("denstone57")
    # rigid body on the root
    UsdPhysics.RigidBodyAPI.Apply(root)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(ANG_DAMP)
    root.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(0.0)
    root.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    root.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    mapi = UsdPhysics.MassAPI.Apply(root)
    da = root.CreateAttribute("exowatt:diameter_m", Sdf.ValueTypeNames.Double)
    da.SetDocumentation("ball diameter (m), set by variantSet 'size'")
    sa = root.CreateAttribute("exowatt:nominal_size", Sdf.ValueTypeNames.String)
    ca = root.CreateAttribute("exowatt:crush_strength_min_n", Sdf.ValueTypeNames.Double)
    ca.SetDocumentation("NorPro minimum single-ball crush strength (N) for this size")
    ra = root.CreateAttribute("exowatt:rest_height_m", Sdf.ValueTypeNames.Double)
    ra.SetDocumentation("height of the origin above a flat support when resting at the authored orientation "
                        "(sphere: the faceted collider's down face; hemisphere: 0)")

    vsize = root.GetVariantSets().AddVariantSet("size")
    for key, (label, d, evid) in SIZES.items():
        r = d / 2
        vsize.AddVariant(key)
        vsize.SetVariantSelection(key)
        with vsize.GetVariantEditContext():
            da.Set(float(d)); sa.Set(f"{label} Denstone 57 ({evid})"); ca.Set(float(CRUSH_MIN_N[key]))
            vshape = root.GetVariantSets().AddVariantSet("shape")
            for shape in ("sphere", "hemisphere"):
                vshape.AddVariant(shape)
                vshape.SetVariantSelection(shape)
                with vshape.GetVariantEditContext():
                    if shape == "sphere":
                        m = RHO * 4 / 3 * math.pi * r**3
                        I = 0.4 * m * r * r
                        vis = UsdGeom.Sphere.Define(st, "/densetone/visual")
                        vis.CreateRadiusAttr(r)
                        vis.CreateExtentAttr([(-r, -r, -r), (r, r, r)])
                        Rc = r * FSTATS["circumradius_per_mean_width_radius"]
                        col = UsdGeom.Mesh.Define(st, "/densetone/collision")
                        # points authored at COOK_SCALE x size with a 1/COOK_SCALE scale op: PhysX cooks the
                        # hull in local space (scale applied as a mesh scale) and drops points closer than
                        # its plane tolerance (~0.7 mm) to the hull, which would coarsen a 28 mm ball
                        col.CreatePointsAttr([Gf.Vec3f(*v) for v in (FP * Rc * COOK_SCALE).tolist()])
                        UsdGeom.Xformable(col).AddScaleOp().Set(Gf.Vec3f(1 / COOK_SCALE, 1 / COOK_SCALE, 1 / COOK_SCALE))
                        col.CreateFaceVertexCountsAttr([3] * len(FF))
                        col.CreateFaceVertexIndicesAttr(FF.flatten().tolist())
                        col.CreateSubdivisionSchemeAttr("none")
                        Rk = Rc * COOK_SCALE
                        col.CreateExtentAttr([Gf.Vec3f(-Rk, -Rk, -Rk), Gf.Vec3f(Rk, Rk, Rk)])
                        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
                        col.GetPrim().CreateAttribute("physxConvexHullCollision:hullVertexLimit",
                                                      Sdf.ValueTypeNames.Int).Set(HULL_VERTEX_LIMIT)
                        rest_h = Rc * FSTATS["rest_face_inradius"]
                        com, diag = (0, 0, 0), (I, I, I)
                        aff_pos, gw, gd = (0, 0, 0), d, d
                        ra.Set(float(rest_h))
                    else:
                        V, F = hemisphere_mesh(r)
                        m = RHO * 2 / 3 * math.pi * r**3
                        zc = 3 * r / 8
                        Ixy = 83 / 320 * m * r * r
                        Iz = 0.4 * m * r * r
                        for nm in ("visual", "collision"):
                            g = UsdGeom.Mesh.Define(st, f"/densetone/{nm}")
                            g.CreatePointsAttr([Gf.Vec3f(*v) for v in V.tolist()])
                            g.CreateFaceVertexCountsAttr([3] * len(F))
                            g.CreateFaceVertexIndicesAttr(F.flatten().tolist())
                            g.CreateSubdivisionSchemeAttr("none")
                            g.CreateExtentAttr([Gf.Vec3f(-r, -r, 0), Gf.Vec3f(r, r, r)])
                            if nm == "collision":
                                UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
                        rest_h = 0.0
                        com, diag = (0, 0, zc), (Ixy, Ixy, Iz)
                        aff_pos, gw, gd = (0, 0, r / 2), d, r
                    ra.Set(float(rest_h))
                    mapi.CreateMassAttr(float(m))
                    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
                    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, diag)))
                    mapi.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
                    aff = UsdGeom.Xform.Define(st, "/densetone/aff_grasp")
                    aff.AddTranslateOp().Set(Gf.Vec3d(*aff_pos))
                    # +Z approach = straight down (-Z asset), +Y closing: x = y cross z
                    R = np.column_stack([np.cross([0, 1, 0], [0, 0, -1]), [0, 1, 0], [0, 0, -1]])
                    aff.AddOrientOp().Set(matrix_to_quatf(R))
                    aff.GetPrim().SetCustomDataByKey("affordance", _to_vt(dict(
                        type="grasp", joint="", action_dir=[0, 0, 1], travel=[], open_at=-1.0,
                        force_n=float(m * 9.81), grip_width_m=float(gw), grip_depth_m=float(gd),
                        notes=("hard ball (visual sphere, faceted collider): any approach works; top-down shown. Max safe squeeze "
                               f">> gripper force (min crush {CRUSH_MIN_N[key]:.0f} N). Mass {m*1000:.1f} g. "
                               "Rolls only on slopes steeper than ~tan 0.22 (measured); stays where placed on flat surfaces"),
                        frame="+Z approach (gripper into feature), +Y finger closing axis, +X = Y x Z")))
            vshape.SetVariantSelection(DEFAULT_SHAPE)
    vsize.SetVariantSelection(DEFAULT_SIZE)

    # bindings + collision API (outside variants: same prim paths in every variant)
    for nm in ("visual", "collision"):
        over = st.OverridePrim(f"/densetone/{nm}")
        if nm == "collision":
            UsdPhysics.CollisionAPI.Apply(over)
            over.CreateAttribute("purpose", Sdf.ValueTypeNames.Token).Set("guide")
            UsdShade.MaterialBindingAPI.Apply(over).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
            # contact offset small vs the facets (~6 mm): PhysX's default (2 cm) puts neighbouring-facet
            # vertices into the contact manifold and widens the support polygon
            over.AddAppliedSchema("PhysxCollisionAPI")
            over.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(CONTACT_OFFSET)
            over.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
        else:
            UsdShade.MaterialBindingAPI.Apply(over).Bind(mat)
    a.affordances.append("aff_grasp")
    meta = dict(a.meta)
    d = SIZES[DEFAULT_SIZE][1]
    meta.update(dims_m=[d, d, d], mass_kg=round(RHO * 4 / 3 * math.pi * (d / 2) ** 3, 5),
                density_kg_m3=RHO, collider="faceted convex hull (rolling onset)", facets=json.dumps(
                    {k: (round(v, 5) if isinstance(v, float) else v) for k, v in FSTATS.items()}),
                rest_height_m=round(d / 2 * FSTATS["circumradius_per_mean_width_radius"] * FSTATS["rest_face_inradius"], 6), variants="size: d10 d13 d16 d19 d25 d32 (default d25); shape: sphere "
                "(origin = ball centre) | hemisphere (origin = flat-face centre, flat face on z=0)",
                joints=[], affordances=["aff_grasp"], angular_damping=ANG_DAMP,
                conventions="assets/equipment/CONVENTIONS.md (single-body prop: root is the rigid body)")
    root.SetCustomDataByKey("exowatt", _to_vt(meta))
    st.GetRootLayer().documentation = ("Denstone 57 ball (densetone) - Physical AI R&D Lab twin. Generated by "
                                       "build_densetone.py; do not hand-edit.")
    st.GetRootLayer().Export(str(a.path))
    print("  facets:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in FSTATS.items()})
    for k, (lab, dd, _) in SIZES.items():
        print(f"  {k}: d={dd*1000:.2f} mm  sphere {RHO*4/3*math.pi*(dd/2)**3*1000:.2f} g  "
              f"hemisphere {RHO*2/3*math.pi*(dd/2)**3*1000:.2f} g")
    print("[densetone] wrote", a.path)


if __name__ == "__main__":
    main()
