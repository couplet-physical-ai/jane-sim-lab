#!/usr/bin/env python3
"""Build lab_coat.usda: Uline S-15377W-M women's lab coat, white, size M, hung on the wire shelf.

RIGID fallback of a cloth item (see README: Isaac 6.1 cloth was tried, see `cloth_trial/`): a draped-coat
shell (one rigid body, 0.33 kg) hung by its COLLAR LOOP on a steel S-hook that sits on the front wire of the
wire_shelf top deck. The loop is real collision geometry (4 capsules around the hook's lower bar), so the coat
hangs by contact and can be lifted off the hook. Its back leans on the front edges of the shelf decks below
(z 1.76 / 1.36 m lab), as the scanned coat does.

Frame: origin = the hook's seat on the top-deck front wire (z = 0 = the deck top, lab z 2.150), +X = away
from the shelf (the coat's outside, toward the room), +Y along the shelf front, +Z up. Placement yaw 180
(the wire_shelf front faces lab -X).

Links: `hook` (S-hook; in the lab fixed to wire_shelf/body by placement.json `mount`; standalone fixed to
the world by a joint under /lab_coat/standalone_only), `coat` (the shell + collar loop, free).
Standalone-only scaffolding: the world fix of the hook and two static strips = the front edges of the
wire_shelf decks at 1.76 / 1.36 m that the coat leans on (lab-world deactivates /lab_coat/standalone_only;
the real wire_shelf provides them).

  uv run python assets/equipment/lab_coat/build_lab_coat.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset, box_inertia  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

ID = "lab_coat"
COAT_KG = 0.73 * 0.45359237      # Uline S-15377W-M unit weight 0.73 lb (official; includes the poly bag)
BACK_LEN = 38.375 * 0.0254       # back length 38 3/8 in (official)
SHOULDER = 17.75 * 0.0254        # shoulder width 17 3/4 in (official)
HOOK_KG = 0.010                  # 4 mm zinc-plated steel S-hook, ~100 mm of wire: computed 9.9 g
DECK_TOP_LAB = 2.150             # wire_shelf top deck (wire_shelf/README.md, measured-from-scan)
DECKS_LAB = (1.760, 1.360)       # decks the coat back leans on
R_WIRE, R_LOOP = 0.002, 0.0015
BAR_Z = -0.035                   # hook lower bar centre (z below the deck top)
BAR_X0, BAR_X1 = 0.010, 0.030    # bar runs along X (away from the shelf)
LOOP_X = 0.020
LOOP_W = 0.016                   # collar hanging loop (fabric tape) inner width (estimate)
LOOP_TOP = BAR_Z + R_WIRE + R_LOOP
LOOP_BOT = LOOP_TOP - 0.026
GAP_BACK = 0.0005                # coat back 0.5 mm off the deck front plane (x = 0)
# hanging coat cross-sections (z, width y, thickness x) measured from the scan (coat z 1.028..2.092,
# y 1.243..1.635 = 0.39 wide, 0.15-0.17 thick in front of the shelf front plane x = 2.548)
SECTIONS = [(LOOP_BOT - 0.002, 0.10, 0.040), (-0.12, 0.38, 0.10), (-0.60, 0.39, 0.15),
            (-(DECK_TOP_LAB - 1.028), 0.39, 0.17)]


def superellipse_ring(z, w, t, x_back, n=28, p=4.0):
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        c, s = np.cos(a), np.sin(a)
        x = np.sign(c) * abs(c) ** (2 / p) * t / 2
        y = np.sign(s) * abs(s) ** (2 / p) * w / 2
        out.append((x_back + t / 2 + x, y, z))
    return out


def loft(sections, x_back):
    V, F = [], []
    n = 28
    for z, w, t in sections:
        V += superellipse_ring(z, w, t, x_back, n)
    nr = len(sections)
    # rings run counter-clockwise seen from +Z and go top -> bottom, so (a, d, b) / (a, c, d) wind outward
    # (positive volume). Review A003: the old (a, b, d) order was inside-out (negative volume, normals
    # pointing in: single-sided shading/culling showed the shell's inside). Collider hull and mass unchanged.
    for r in range(nr - 1):
        for k in range(n):
            a, b = r * n + k, r * n + (k + 1) % n
            c, d = a + n, b + n
            F += [(a, d, b), (a, c, d)]
    top, bot = len(V), len(V) + 1
    zt, zb = sections[0][0], sections[-1][0]
    xt = x_back + sections[0][2] / 2
    xb = x_back + sections[-1][2] / 2
    V += [(xt, 0.0, zt), (xb, 0.0, zb)]
    for k in range(n):
        F.append((top, k, (k + 1) % n))
        F.append((bot, (nr - 1) * n + (k + 1) % n, (nr - 1) * n + k))
    return np.array(V, float), np.array(F, int)


# VISUAL drape (review: the collider loft rendered as a flat white cut-out slab with square shoulders 55 mm below
# the hook). Sections from the scan's white faces per 5 cm slice (lab x/y/z, x = 2.551 - local x): the hung coat
# is a teardrop, ~0.17-0.21 m wide down to z 1.8 (shoulders folded down from the collar loop), 0.30 at 1.7,
# 0.39-0.40 from 1.4 to the hem; its front comes out from x 2.50 (z 2.05) to 2.36 (z 1.2). Kept symmetric
# about the hook (the scan's top sits ~0.1 m south of it: the asset's hook position is the placement's).
# (local z, width y, thickness x, front-fold amplitude); the collider keeps SECTIONS (physics unchanged).
DRAPE = [(LOOP_BOT - 0.002, 0.090, 0.040, 0.000), (-0.085, 0.150, 0.062, 0.002), (-0.13, 0.185, 0.072, 0.003),
         (-0.22, 0.215, 0.082, 0.004), (-0.33, 0.250, 0.095, 0.005), (-0.45, 0.305, 0.112, 0.006),
         (-0.58, 0.345, 0.135, 0.007), (-0.72, 0.380, 0.152, 0.008), (-0.86, 0.390, 0.162, 0.008),
         (-1.00, 0.388, 0.168, 0.008), (-1.085, 0.384, 0.170, 0.007), (-(DECK_TOP_LAB - 1.028), 0.380, 0.170, 0.006)]
N_DRAPE = 48


def drape_ring(z, w, t, amp, x_back, n=N_DRAPE, p=2.6, folds=5):
    """Soft superellipse section; the front half carries vertical fold ripples, the back stays on x_back."""
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        c, s = np.cos(a), np.sin(a)
        x = np.sign(c) * abs(c) ** (2 / p) * t / 2
        y = np.sign(s) * abs(s) ** (2 / p) * w / 2
        if c > 0:      # front: ripples fade out towards the sides
            x += amp * np.sin(folds * np.pi * (y / (w / 2) + 1) / 2) ** 2 * c
        out.append((x_back + t / 2 + x, y, z))
    return out


def drape_mesh(x_back):
    """Watertight, outward-wound drape shell with smooth vertex normals (separate crisp hem / collar caps)."""
    n = N_DRAPE
    V, F = [], []
    for z, w, t, amp in DRAPE:
        V += drape_ring(z, w, t, amp, x_back, n)
    nr = len(DRAPE)
    for r in range(nr - 1):
        for k in range(n):
            a, b = r * n + k, r * n + (k + 1) % n
            c, d = a + n, b + n
            F += [(a, d, b), (a, c, d)]
    V = np.array(V, float)
    import trimesh
    side = trimesh.Trimesh(V, np.array(F, int), process=False)
    N = np.array(side.vertex_normals)
    # caps with their own vertices (flat normals): collar top +Z, hem bottom -Z
    top_ring, bot_ring = V[:n], V[(nr - 1) * n:]
    base = len(V)
    Vc = [top_ring, top_ring.mean(0)[None], bot_ring, bot_ring.mean(0)[None]]
    ti, tc, bi, bc = base, base + n, base + n + 1, base + 2 * n + 1
    for k in range(n):
        F.append((tc, ti + k, ti + (k + 1) % n))
        F.append((bc, bi + (k + 1) % n, bi + k))
    V = np.vstack([V] + Vc)
    N = np.vstack([N, np.tile((0, 0, 1.0), (n + 1, 1)), np.tile((0, 0, -1.0), (n + 1, 1))])
    return V, np.array(F, int), N


def sleeve_mesh(sgn, n=16):
    """A sleeve hanging down the side of the coat (tapered tube along a bent centreline), visual only."""
    pts = np.array([(0.060, sgn * 0.085, -0.15), (0.072, sgn * 0.150, -0.36), (0.080, sgn * 0.180, -0.60),
                    (0.085, sgn * 0.188, -0.82), (0.088, sgn * 0.186, -0.95)])
    rad = np.array([0.026, 0.040, 0.043, 0.041, 0.038])
    V, F = [], []
    for i, (c, r) in enumerate(zip(pts, rad)):
        tng = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        tng /= np.linalg.norm(tng)
        u = np.cross(tng, (1.0, 0, 0)); u /= np.linalg.norm(u)
        v = np.cross(tng, u)
        for k in range(n):
            a = 2 * np.pi * k / n
            V.append(c + r * (np.cos(a) * u + 0.85 * np.sin(a) * v))
    for i in range(len(pts) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            F += [(a, b + n, b), (a, a + n, b + n)]
    V += [pts[0], pts[-1]]
    t0, t1 = len(V) - 2, len(V) - 1
    for k in range(n):
        F.append((t0, k, (k + 1) % n))
        F.append((t1, (len(pts) - 1) * n + (k + 1) % n, (len(pts) - 1) * n + k))
    import trimesh
    m = trimesh.Trimesh(np.array(V), np.array(F, int), process=False)
    if m.volume < 0:
        m.invert()
    return np.array(m.vertices), np.array(m.faces), np.array(m.vertex_normals)


def drape_front(y, z, p=2.6, folds=5):
    """x of the drape's front surface at (local y, z): same parametrisation as drape_ring."""
    zs = [d[0] for d in DRAPE][::-1]
    w, t, amp = (float(np.interp(z, zs, [d[i] for d in DRAPE][::-1])) for i in (1, 2, 3))
    s_ = np.clip(abs(y) / (w / 2), 0, 1) ** (p / 2) * np.sign(y)          # invert y = sign(s)|s|^(2/p) w/2
    c = np.sqrt(max(0.0, 1 - s_ * s_))
    x = c ** (2 / p) * t / 2 + amp * np.sin(folds * np.pi * (y / (w / 2) + 1) / 2) ** 2 * c
    return GAP_BACK + t / 2 + x


def pocket_mesh(yc, zc, w=0.13, h=0.16, proud=0.0015, n=12):
    """Patch pocket following the drape's folds: a thin slab whose outer face sits `proud` off the front."""
    ys, zs = np.linspace(yc - w / 2, yc + w / 2, n), np.linspace(zc - h / 2, zc + h / 2, 4)
    front = [(drape_front(y, z) + proud, y, z) for z in zs for y in ys]
    back = [(drape_front(y, z) - 0.003, y, z) for z in zs for y in ys]
    V = np.array(front + back)
    F, m = [], len(front)
    idx = lambda j, i: j * n + i  # noqa: E731
    for j in range(len(zs) - 1):
        for i in range(n - 1):
            a, b, c, d = idx(j, i), idx(j, i + 1), idx(j + 1, i), idx(j + 1, i + 1)
            F += [(a, b, d), (a, d, c), (m + a, m + d, m + b), (m + a, m + c, m + d)]
    ring = [idx(0, i) for i in range(n)] + [idx(j, n - 1) for j in range(1, len(zs))] + \
           [idx(len(zs) - 1, i) for i in range(n - 2, -1, -1)] + [idx(j, 0) for j in range(len(zs) - 2, 0, -1)]
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        F += [(a, m + a, m + b), (a, m + b, b)]
    import trimesh
    tm = trimesh.Trimesh(V, np.array(F, int), process=False)
    if tm.volume < 0:
        tm.invert()
    return np.array(tm.vertices), np.array(tm.faces)


def main():
    a = Asset(ID, name="White lab coat, women's size M, hung on the wire shelf (rigid draped shell)",
              make="Uline", model="S-15377W-M Women's Lab Coat - White, Medium", identified="confirmed",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Uline S-15377W-M product page (uline.com/Product/Detail/S-15377W-M, fetched 2026-11-12): white, "
                       "size M, chest 35 1/2-37 1/2 in, shoulder 17 3/4 in, back length 38 3/8 in, sleeve 31 1/2 in, "
                       "80/20 poly/cotton, button front, 3 pockets, unit weight 0.73 lb",
                       "catalogue part S-15377W-M; the lab coat in the scan hangs on the wire shelf",
                       "scan 2026-11-11: coat z 1.028-2.092, y 1.243-1.635, front of the wire_shelf top deck north end "
                       "(tools/scanmeasure.py, evidence/ crops)",
                       "wire_shelf/README.md: top deck z 2.150, decks 1.760 / 1.360, front plane x 2.548 (lab)"],
              notes="rigid shell stand-in for a cloth item: drape shape frozen from the scan; hangs by contact "
                    "(collar loop on an S-hook), leans on the deck edges. Replaces lab-world's lab_coat_on_wire_shelf")
    M.MATERIALS["polycotton"] = dict(
        density=300.0, mu_s=0.55, mu_d=0.45, e=0.05, fcomb="average", rcomb="min",
        color=(0.93, 0.93, 0.95), rough=0.9, metal=0.0, src=["EST"],
        notes="80/20 poly/cotton twill garment: friction textile on steel/plastics 0.4-0.6 (EST), dead restitution. "
              "Density unused (explicit mass)")
    a.material("polycotton", as_name="coat_fabric", color=(0.92, 0.92, 0.94))
    a.material("steel_bare", as_name="hook_steel")
    a.material("steel_bare", as_name="deck_proxy")

    hook = a.link("hook")
    # S-hook: top bend over the deck wire (visual), shank down in front of the deck truss, lower bar, upturned tip
    hook.capsule("top_bend", R_WIRE, 0.012, (0.002, 0, 0.004), "hook_steel", axis="X", collision=False, mass=False)
    hook.capsule("shank", R_WIRE, abs(BAR_Z), (BAR_X0 - 0.002, 0, BAR_Z / 2), "hook_steel", axis="Z", mass=False)
    hook.capsule("bar", R_WIRE, BAR_X1 - BAR_X0, ((BAR_X0 + BAR_X1) / 2, 0, BAR_Z), "hook_steel", axis="X", mass=False)
    hook.capsule("tip", R_WIRE, 0.016, (BAR_X1 + 0.002, 0, BAR_Z + 0.008), "hook_steel", axis="Z", mass=False)
    hook.mass_part("s_hook", HOOK_KG, (0.018, 0, BAR_Z / 2), size=(0.03, 0.004, 0.045))

    coat = a.link("coat")
    # collar hanging loop: 4 capsules in the Y-Z plane around the hook bar
    coat.capsule("loop_top", R_LOOP, LOOP_W, (LOOP_X, 0, LOOP_TOP), "coat_fabric", axis="Y", mass=False)
    coat.capsule("loop_bot", R_LOOP, LOOP_W, (LOOP_X, 0, LOOP_BOT), "coat_fabric", axis="Y", mass=False)
    for s in (-1, 1):
        coat.capsule(f"loop_{'l' if s > 0 else 'r'}", R_LOOP, LOOP_TOP - LOOP_BOT, (LOOP_X, s * LOOP_W / 2,
                     (LOOP_TOP + LOOP_BOT) / 2), "coat_fabric", axis="Z", mass=False)
    V, F = loft(SECTIONS, GAP_BACK)
    # collider: the original convex loft (physics unchanged); visual: the scan-shaped drape (smooth normals)
    coat.mesh("shell", V, F, "coat_fabric", approx="convexHull", mass=False, visual=False)
    Vd, Fd, Nd = drape_mesh(GAP_BACK)
    coat.mesh("shell", Vd, Fd, "coat_fabric", mass=False, collision=False, normals=Nd)
    # visual details: sleeves hanging down the sides, patch pockets on the front
    for s in (-1, 1):
        Vs, Fs, Ns = sleeve_mesh(s)
        coat.mesh(f"sleeve_{'l' if s > 0 else 'r'}", Vs, Fs, "coat_fabric", collision=False, mass=False, normals=Ns)
        Vp, Fp = pocket_mesh(s * 0.095, -0.80)
        coat.mesh(f"pocket_{'l' if s > 0 else 'r'}", Vp, Fp, "coat_fabric", collision=False, mass=False)
    # mass: uniform over the shell volume -> centroid / inertia of the lofted shell, scaled to the catalogue mass
    import trimesh
    tm = trimesh.Trimesh(V, F, process=True)
    if not tm.is_volume:
        tm.fix_normals()
    mp = tm.mass_properties
    com = np.asarray(mp["center_mass"])
    I = np.asarray(mp["inertia"]) * COAT_KG / max(mp["mass"], 1e-9)
    coat.mass_part("coat", COAT_KG, com, inertia=I)
    coat.prim.GetAttribute("physxRigidBody:angularDamping").Set(0.5)   # fabric/air: a hung coat does not swing
    coat.prim.GetAttribute("physxRigidBody:linearDamping").Set(0.3)
    print(f"[{ID}] shell CoM {np.round(com, 3)} (loop on the bar at x {LOOP_X})")

    a.affordance(coat, "collar", pos=(LOOP_X, 0, LOOP_BOT - 0.015), approach=(-1, 0, 0), close=(0, 1, 0), type="grasp",
                 grip_width_m=0.03, grip_depth_m=0.03,
                 notes="pinch the bunched collar just below the hanging loop, lift +Z by >= 30 mm and pull +X to take "
                       "the coat off the hook; reverse to hang it (loop over the hook's lower bar, x 10-30 mm)")
    a.affordance(coat, "front", pos=(0.16, 0.0, -0.55), approach=(-1, 0, 0), close=(0, 0, 1), type="grasp",
                 grip_width_m=0.01, grip_depth_m=0.02,
                 notes="pinch a fold of the coat front (fabric) - the rigid stand-in has no real fold, use the collar "
                       "for lifting")
    # standalone-only: world fix of the hook + the two deck front edges the coat leans on
    sa = f"/{ID}/standalone_only"
    UsdGeom.Scope.Define(a.stage, sa)
    anc = UsdGeom.Xform.Define(a.stage, sa + "/world_anchor")
    anc.GetPrim().SetCustomDataByKey("exowatt", {"role": "static world frame for standalone_only/hook_fix "
                                                 "(in the lab the hook is mounted to wire_shelf/body by placement.json)"})
    j = UsdPhysics.FixedJoint.Define(a.stage, sa + "/hook_fix")
    j.CreateBody0Rel().SetTargets([anc.GetPath()])
    j.CreateBody1Rel().SetTargets([hook.path])
    j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateCollisionEnabledAttr(False)
    for i, zl in enumerate(DECKS_LAB):
        a.standalone_box(f"deck_front_{i}", (0.05, 0.6, 0.032), (-0.025, 0, zl - DECK_TOP_LAB - 0.016), mat="deck_proxy",
                         notes=f"front truss of the wire_shelf deck at lab z {zl} (31.75 mm truss): the coat leans on it")
    res = a.save(dims_m=(0.17, 0.39, DECK_TOP_LAB - 1.028),
                 extra=dict(geometry=dict(back_length_m=BACK_LEN, shoulder_m=SHOULDER, hook_bar_z=BAR_Z,
                                          rigid_stand_in_for_cloth=True)))
    st = Usd.Stage.Open(str(a.path))
    for pr in st.Traverse():
        if "/collision/" in str(pr.GetPath()) and pr.HasAPI(UsdPhysics.CollisionAPI):
            pr.AddAppliedSchema("PhysxCollisionAPI")
            pr.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
            pr.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    st.GetRootLayer().Save()
    print(f"[{ID}] mass {res['mass']:.3f} kg {res['per_link']}")


if __name__ == "__main__":
    main()
