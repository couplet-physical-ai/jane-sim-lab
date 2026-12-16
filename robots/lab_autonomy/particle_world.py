"""Particle scenes in the lab server (jane-hegemon D99 Era 2, families 2 and 4; build stream A): MEASUREMENT ONLY.
Nothing here clamps, bounds or limits anything; it reads particle positions and counts grams.

Gate. Everything below is active only when the opened stage has a particle system, a particle set or a deformable body
(``scene_kind``). A stage without them (lineage 8's stages) runs exactly as before: no carb setting is touched, no prim
is added, ``world.fluid`` is openyam-bench's own. ``robots/tools/serve_lab.py`` (LabIsaacBackend) runs the gate right
after the stage opens:

1. Particle write-back. Isaac 6.2's ``SimulationManager.setup_simulation`` calls ``enable_fabric(True)``, which turns
   ``/physics/updateParticlesToUsd`` off; ``omni.physx.fabric`` does not carry particle positions, so particles render
   frozen at their authored points and USD reads stay at the start state. In a particle scene ``enable_fabric`` is
   wrapped so the particle write-back is switched on again right after every call (rigid bodies stay on Fabric). The
   fix and its cost (not measurable) are from tools/isaac/era2_particles/serve_era2.py.
2. Thick floor. Spilled particles tunnel through a thin or triangle-mesh floor (era2-particles saw z = -32 m). The
   check finds the floor under the particles (the largest static collider below them); if it is not a solid collider
   at least FLOOR_MIN_THICK thick, an invisible solid box collider (``/World/FloorSolid``, purpose guide) is added with
   its top flush with that floor's top and the floor's physics material, so a spill lands and stays countable.

Ops (``ParticleWorldPlugin``, installed by serve_lab for every stage; on a stage without particles they answer empty):

    world.particles(sets=None, regions=None, below_z=None, full=False)
        -> {t, frame: "world", n, mass_g, finite, writeback, floor, sets: [{path, n, fluid, particle_mass_g, mass_g,
            finite, bbox}], regions: {name: {n, g, fraction}}, outside_g, outside_n, below_g, below_n, lost_n,
            points?, particle_mass_g?}
      Positions are in the bench world frame (the frame of world.list / arm poses). ``regions``: {name: spec} with spec
        {"vessel": <prop name | stage path>}            particles inside the vessel's interior (its own frame, so a
                                                        tilted or carried vessel is read where it is)
        {"on": <prop name | stage path>, "above": 0.05} particles on a pan / plate: its footprint, up to `above` m
                                                        over its top (a balance pan, a weigh boat without walls)
        {"box": [[x0, y0, z0], [x1, y1, z1]]}           an axis-aligned box in the bench world frame
      ``outside_*``: particles in none of the regions (the spill); ``below_*``: particles with world z < below_z;
      ``lost_n``: particles more than 5 cm under the floor's top (should stay 0). ``full``: the points themselves.
    world.deformable(paths=None, full=False)
        -> the cloth / deformable nodal read. A hook: ``lab_autonomy.deformable_read.read`` (worker era2-p-cloth
           owns it; today it answers {"supported": false, ...}).

``world.fluid(container)`` (openyam-bench's yam-pour op) is extended by serve_lab to any vessel prop in a particle
scene: the yam-pour cup and pitcher keep their own hook, any other container is read with the same vessel interior as
``world.particles``.

Vessel interior, in the vessel's own frame: authored hints on the vessel prim win (``exowatt:vessel:shape`` "round" |
"box", ``exowatt:vessel:radius``, ``exowatt:vessel:halfExtents`` (x, y), ``exowatt:vessel:center`` (x, y),
``exowatt:vessel:floorZ``, ``exowatt:vessel:rimZ``); else they come from its colliders: the outer footprint (round when
it is square and built of rotated staves or a round/mesh collider, else a box) between the top of its bottom slab and
its rim. The outer footprint is exact for counting: a particle cannot sit inside a wall.

GT kinds (pure helpers on a ``world.particles`` reply, for the task kit's gt.py; Era-2 thresholds need a margin,
particles are not bit-for-bit reproducible): ``mass_in_vessel``, ``mass_delivered``, ``spill_below``.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np

log = logging.getLogger("lab_robots.particle_world")

FLOOR_MIN_THICK = 0.05        # m: a solid floor collider at least this thick keeps a spill on the floor
FLOOR_ADD_THICK = 0.5         # m: thickness of the solid floor added under a thin / triangle-mesh floor
FLOOR_BELOW = 0.25            # m: the floor is at least this far under the particles' (median) start height
LOST_BELOW = 0.05             # m: a particle this far under the floor's top fell through it
EDGE_R, EDGE_Z = 0.001, 0.002  # m: counting margin at the vessel's wall and rim / floor (yam-pour's count_in_vessel)
SOLID_TYPES = ("Cube", "Sphere", "Capsule", "Cylinder", "Cone", "Plane")
CONVEX_APPROX = ("convexHull", "convexDecomposition", "boundingCube", "boundingSphere", "sdf", "sphereFill")
FLOOR_PATH = "/World/FloorSolid"


# ------------------------------------------------------------------------------------------------ the gate
def _schemas(prim) -> list[str]:
    """Applied API schemas, the authored apiSchemas list included (an unregistered schema still counts)."""
    out = [str(s) for s in prim.GetAppliedSchemas()]
    lo = prim.GetMetadata("apiSchemas")
    if lo is not None:
        out += [str(s) for s in lo.GetAddedOrExplicitItems()]
    return out


def scene_kind(stage) -> dict:
    """{particle_systems, particle_sets, deformables}: prim paths. Empty lists = not a particle scene."""
    out = {"particle_systems": [], "particle_sets": [], "deformables": []}
    for prim in stage.Traverse():
        t = prim.GetTypeName()
        sch = _schemas(prim)
        if t == "PhysxParticleSystem":
            out["particle_systems"].append(prim.GetPath().pathString)
        if any("ParticleSetAPI" in s for s in sch):
            out["particle_sets"].append(prim.GetPath().pathString)
        if any(("Deformable" in s and ("Body" in s or "Sim" in s)) or "ParticleClothAPI" in s for s in sch):
            out["deformables"].append(prim.GetPath().pathString)
    return out


def is_particle_scene(kind: dict) -> bool:
    return bool(kind["particle_systems"] or kind["particle_sets"] or kind["deformables"])


def install_particle_writeback() -> bool:
    """Wrap SimulationManager.enable_fabric: the particle USD write-back is on again right after every call. Call it
    only for a particle scene, before setup_simulation. Returns True once installed (idempotent)."""
    from isaacsim.core.simulation_manager import SimulationManager

    if getattr(SimulationManager, "_lab_particles_to_usd", False):
        return True
    orig = SimulationManager.enable_fabric.__func__

    def enable_fabric(cls, enable):
        orig(cls, enable)
        import carb

        carb.settings.get_settings().set_bool("/physics/updateParticlesToUsd", True)

    SimulationManager.enable_fabric = classmethod(enable_fabric)
    SimulationManager._lab_particles_to_usd = True
    import carb   # in case Fabric is already on: switch the write-back on now as well

    carb.settings.get_settings().set_bool("/physics/updateParticlesToUsd", True)
    return True


# ------------------------------------------------------------------------------------------------ USD helpers
def _M(prim) -> np.ndarray:
    """prim local-to-stage matrix, column-vector convention."""
    from pxr import Usd, UsdGeom

    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def _xf(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:3, :3].T + M[:3, 3]


def _bbox_cache():
    from pxr import Usd, UsdGeom

    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy,
                                                      UsdGeom.Tokens.guide], useExtentsHint=False)


def _range(r) -> tuple[np.ndarray, np.ndarray] | None:
    if r.IsEmpty():
        return None
    return np.array(r.GetMin(), float), np.array(r.GetMax(), float)


def _rigid_under(prim) -> bool:
    from pxr import UsdPhysics

    p = prim
    while p and p.IsValid() and p.GetPath().pathString != "/":
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            en = p.GetAttribute("physics:rigidBodyEnabled")
            if not en or en.Get() is not False:
                return True
        p = p.GetParent()
    return False


def _colliders(root):
    from pxr import Usd, UsdPhysics

    return [q for q in Usd.PrimRange(root) if q.HasAPI(UsdPhysics.CollisionAPI)]


def _solid(prim) -> bool:
    if prim.GetTypeName() in SOLID_TYPES:
        return True
    a = prim.GetAttribute("physics:approximation")
    return bool(a and a.Get() in CONVEX_APPROX)


def particle_points(prim) -> np.ndarray:
    """A particle set's positions in its prim's local frame."""
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.PointInstancer):
        v = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
    else:
        v = UsdGeom.PointBased(prim).GetPointsAttr().Get()
    return np.zeros((0, 3)) if v is None else np.asarray(v, np.float64).reshape(-1, 3)


def particle_mass_kg(stage, prim, n: int) -> float | None:
    """Mass of one particle: the set's physics:mass / n (particleUtils.configure_particle_set authors it), else its
    physics:density x spacing^3 (spacing = 2 x the system's fluid/solid rest offset), else None."""
    m = prim.GetAttribute("physics:mass")
    if m and m.Get() and float(m.Get()) > 0 and n:
        return float(m.Get()) / n
    d = prim.GetAttribute("physics:density")
    rel = prim.GetRelationship("physxParticle:particleSystem")
    tg = rel.GetTargets() if rel else []
    if not (d and d.Get() and float(d.Get()) > 0 and tg):
        return None
    sysp = stage.GetPrimAtPath(tg[0])
    fl = prim.GetAttribute("physxParticle:fluid")
    names = ("physxParticleSystem:fluidRestOffset", "physxParticle:fluidRestOffset") if fl and fl.Get() else \
        ("physxParticleSystem:solidRestOffset", "physxParticle:solidRestOffset")
    for nm in (*names, "physxParticleSystem:restOffset"):
        a = sysp.GetAttribute(nm)
        if a and a.Get() and float(a.Get()) > 0:
            return float(d.Get()) * (2.0 * float(a.Get())) ** 3
    return None


# ------------------------------------------------------------------------------------------------ vessel interiors
def interior_from_parts(parts: list[dict]) -> dict:
    """Vessel interior (its own frame) from its collider parts: [{lo, hi, rotated, round}] (local AABBs; rotated = not
    axis-aligned about z; round = a round or mesh collider). -> {shape, center, radius | half, z0, z1}."""
    lo = np.min([p["lo"] for p in parts], 0)
    hi = np.max([p["hi"] for p in parts], 0)
    c = (lo[:2] + hi[:2]) / 2
    half = (hi[:2] - lo[:2]) / 2
    zmid = (lo[2] + hi[2]) / 2
    floors = [p for p in parts if p["lo"][0] <= c[0] <= p["hi"][0] and p["lo"][1] <= c[1] <= p["hi"][1] and p["hi"][2] < zmid]
    z0 = max((p["hi"][2] for p in floors), default=lo[2])
    square = abs(half[0] - half[1]) <= 0.1 * max(half.max(), 1e-9)
    rnd = square and any(p.get("rotated") or p.get("round") for p in parts)
    out = {"shape": "round" if rnd else "box", "center": c.tolist(), "z0": float(z0), "z1": float(hi[2])}
    if rnd:
        out["radius"] = float(half.min())
    else:
        out["half"] = half.tolist()
    return out


def inside(L: np.ndarray, it: dict) -> np.ndarray:
    """Mask of points L (vessel frame) inside the interior ``it``."""
    c = np.asarray(it["center"], float)
    zok = (L[:, 2] > it["z0"] - EDGE_Z) & (L[:, 2] < it["z1"] + EDGE_Z)
    d = L[:, :2] - c
    if it["shape"] == "round":
        return zok & (np.hypot(d[:, 0], d[:, 1]) < it["radius"] + EDGE_R)
    h = np.asarray(it["half"], float)
    return zok & (np.abs(d[:, 0]) < h[0] + EDGE_R) & (np.abs(d[:, 1]) < h[1] + EDGE_R)


def on_region(parts: list[dict], above: float) -> dict:
    lo = np.min([p["lo"] for p in parts], 0)
    hi = np.max([p["hi"] for p in parts], 0)
    return {"shape": "box", "center": ((lo[:2] + hi[:2]) / 2).tolist(), "half": ((hi[:2] - lo[:2]) / 2).tolist(),
            "z0": float(hi[2]), "z1": float(hi[2] + above)}


def _hints(prim) -> dict | None:
    g = {k: prim.GetAttribute(f"exowatt:vessel:{k}") for k in ("shape", "radius", "halfExtents", "center", "floorZ", "rimZ")}
    v = {k: (a.Get() if a and a.HasAuthoredValue() else None) for k, a in g.items()}
    if v["shape"] is None:
        return None
    out = {"shape": str(v["shape"]), "center": list(v["center"] or (0.0, 0.0)), "z0": float(v["floorZ"] or 0.0),
           "z1": float(v["rimZ"] or 0.0), "source": "authored"}
    if out["shape"] == "round":
        out["radius"] = float(v["radius"])
    else:
        out["half"] = [float(x) for x in v["halfExtents"]]
    return out


def collider_parts(root) -> list[dict]:
    """Local AABBs (in ``root``'s frame) of root's colliders; falls back to root's whole bound."""
    from pxr import UsdGeom

    bc = _bbox_cache()
    Mr = np.linalg.inv(_M(root))
    parts = []
    for q in _colliders(root) or [root]:
        r = _range(bc.ComputeRelativeBound(q, root).ComputeAlignedRange())
        if r is None:
            continue
        R = (Mr @ _M(q))[:3, :3]
        R = R / np.maximum(np.linalg.norm(R, axis=0), 1e-12)
        ang = np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 90.0
        parts.append({"lo": r[0], "hi": r[1], "rotated": bool(min(ang, 90.0 - ang) > 1.0),
                      "round": q.GetTypeName() in ("Cylinder", "Cone", "Sphere", "Capsule") or q.IsA(UsdGeom.Mesh)})
    return parts


# ------------------------------------------------------------------------------------------------ the floor
def floor_check(stage, p_min_stage: float, xy: np.ndarray, add: bool = True) -> dict:
    """Is there a solid floor collider >= FLOOR_MIN_THICK under the particles? If not (and add), add one flush with the
    floor's top. p_min_stage: the particles' start height (stage frame; the median, so a stray start point on the
    floor does not hide it); xy: their median xy. -> report dict."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    bc = _bbox_cache()
    cands = []
    for q in stage.Traverse():
        if not q.HasAPI(UsdPhysics.CollisionAPI) or _rigid_under(q):
            continue
        r = _range(bc.ComputeWorldBound(q).ComputeAlignedRange())
        if r is None:
            continue
        lo, hi = r
        if hi[2] > p_min_stage - FLOOR_BELOW or not (lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]):
            continue
        cands.append({"path": q.GetPath().pathString, "lo": lo, "hi": hi, "solid": _solid(q),
                      "area": float((hi[0] - lo[0]) * (hi[1] - lo[1])), "thick": float(hi[2] - lo[2])})
    big = max(cands, key=lambda c: c["area"], default=None)
    rep: dict[str, Any] = {"checked": True, "floor": None, "ok": False, "added": None}
    if big is not None:
        rep["floor"] = {"path": big["path"], "top_z": round(float(big["hi"][2]), 4), "solid": big["solid"],
                        "thick": round(big["thick"], 4)}
        rep["ok"] = bool(big["solid"] and big["thick"] >= FLOOR_MIN_THICK)
        top = float(big["hi"][2])
        lo, hi = big["lo"][:2] - 1.0, big["hi"][:2] + 1.0
    else:
        top = 0.0   # lab frame: floor z = 0 (scenes/stage/physical_ai_lab_stage.usda)
        lo, hi = xy - 5.0, xy + 5.0
    rep["top_z"] = round(top, 4)
    if rep["ok"] or not add:
        return rep
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(FLOOR_PATH))
    cube.CreateSizeAttr(1.0)
    c = ((lo + hi) / 2).tolist()
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], top - FLOOR_ADD_THICK / 2))
    xf.AddScaleOp().Set(Gf.Vec3f(float(hi[0] - lo[0]), float(hi[1] - lo[1]), FLOOR_ADD_THICK))
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if big is not None:   # the floor's own physics material (lab: concrete_sealed)
        src = stage.GetPrimAtPath(big["path"]).GetRelationship("material:binding:physics")
        if src and src.GetTargets():
            from pxr import UsdShade

            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
            cube.GetPrim().CreateRelationship("material:binding:physics").SetTargets(src.GetTargets())
    rep["added"] = {"path": FLOOR_PATH, "top_z": round(top, 4), "thick": FLOOR_ADD_THICK,
                    "xy": [[round(float(lo[0]), 3), round(float(lo[1]), 3)], [round(float(hi[0]), 3), round(float(hi[1]), 3)]]}
    rep["ok"] = True
    return rep


# ------------------------------------------------------------------------------------------------ the world reader
class ParticleWorld:
    """Per-backend particle reader (created by the gate for a particle scene only)."""

    def __init__(self, backend, kind: dict):
        self.be = backend
        self.stage = backend.stage
        self.kind = kind
        self.writeback = False
        self.floor: dict = {"checked": False}
        self._interiors: dict[str, dict] = {}
        self._views: dict[str, Any] = {}

    # ---- before play
    def prepare(self) -> None:
        """Floor check (before play: an added collider must exist when PhysX attaches the stage)."""
        if not self.kind["particle_sets"]:
            return
        P = self.points_stage()[0]
        if len(P):
            self.floor = floor_check(self.stage, float(np.median(P[:, 2])), np.median(P[:, :2], 0))
        log.info("particle scene: %s; floor %s", {k: len(v) for k, v in self.kind.items()}, self.floor)

    # ---- reads
    def points_stage(self, sets=None):
        """(P (N,3) stage frame, per-particle mass kg (N,) or None, per-set info)."""
        Ps, ms, info = [], [], []
        mass_known = True
        for pth in sets or self.kind["particle_sets"]:
            prim = self.stage.GetPrimAtPath(pth)
            if not prim or not prim.IsValid():
                continue
            P = _xf(_M(prim), particle_points(prim))
            pm = particle_mass_kg(self.stage, prim, len(P))
            fl = prim.GetAttribute("physxParticle:fluid")
            info.append({"path": pth, "n": int(len(P)), "fluid": bool(fl and fl.Get()),
                         "particle_mass_g": None if pm is None else pm * 1e3})
            Ps.append(P)
            if pm is None:
                mass_known = False
            ms.append(np.full(len(P), pm or 0.0))
        P = np.concatenate(Ps, 0) if Ps else np.zeros((0, 3))
        m = np.concatenate(ms, 0) if (ms and mass_known) else None
        return P, m, info

    def _prop(self, name: str):
        props = getattr(self.be, "_props", {})
        if name in props:
            return props[name], props[name].path
        return None, name

    def vessel_M(self, name: str) -> np.ndarray:
        """Stage-frame matrix of a vessel (live pose for a rigid prop, USD for a static prim; its USD scale kept)."""
        p, path = self._prop(name)
        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise KeyError(f"no prop or prim {name!r}")
        M = _M(prim)
        if p is not None:
            try:
                pos, quat = (x.numpy().reshape(-1) for x in self.be._prop_view(p).get_world_poses())
                w, x, y, z = (float(v) for v in quat)
                R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                              [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                              [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                S = np.linalg.norm(M[:3, :3], axis=0)
                M = np.eye(4)
                M[:3, :3] = R * S[None, :]
                M[:3, 3] = pos
            except LookupError:   # a static prop: its USD pose is its pose
                pass
        return M

    def interior(self, name: str, kind: str = "vessel", above: float = 0.05) -> dict:
        key = f"{kind}:{name}:{above}"
        if key not in self._interiors:
            _, path = self._prop(name)
            prim = self.stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                raise KeyError(f"no prop or prim {name!r}")
            h = _hints(prim) if kind == "vessel" else None
            parts = collider_parts(prim)
            if h is None and not parts:
                raise KeyError(f"{name!r} has no geometry to read an interior from")
            self._interiors[key] = h or (interior_from_parts(parts) if kind == "vessel" else on_region(parts, above))
        return self._interiors[key]

    def region_mask(self, spec: dict, P_stage: np.ndarray, P_world: np.ndarray) -> np.ndarray:
        if "box" in spec:
            lo, hi = (np.asarray(v, float) for v in spec["box"])
            return np.all((P_world >= lo) & (P_world <= hi), 1)
        kind = "vessel" if "vessel" in spec else "on"
        name = spec[kind]
        it = self.interior(name, kind, float(spec.get("above", 0.05)))
        Minv = np.linalg.inv(self.vessel_M(name))
        return inside(_xf(Minv, P_stage), it)

    def read(self, sets=None, regions=None, below_z=None, full=False) -> dict:
        P, m, info = self.points_stage(sets)
        T = getattr(self.be, "_world_T_stage", np.eye(4))
        W = _xf(T, P)
        g = (m * 1e3) if m is not None else None

        def grams(mask):
            return None if g is None else round(float(g[mask].sum()), 4)

        out: dict[str, Any] = {"t": float(self.be.now()) if hasattr(self.be, "now") else None, "frame": "world",
                               "n": int(len(P)), "mass_g": grams(np.ones(len(P), bool)), "finite": bool(np.isfinite(P).all()),
                               "writeback": self.writeback, "floor": self.floor, "sets": []}
        off = 0
        for s in info:
            sl = slice(off, off + s["n"])
            off += s["n"]
            Ws = W[sl]
            s.update(mass_g=None if g is None else round(float(g[sl].sum()), 4), finite=bool(np.isfinite(Ws).all()),
                     bbox=[Ws.min(0).round(4).tolist(), Ws.max(0).round(4).tolist()] if len(Ws) else None)
            out["sets"].append(s)
        anyr = np.zeros(len(P), bool)
        out["regions"] = {}
        tot = float(g.sum()) if g is not None else float(len(P))
        for name, spec in (regions or {}).items():
            mk = self.region_mask(spec, P, W)
            anyr |= mk
            gg = grams(mk)
            out["regions"][name] = {"n": int(mk.sum()), "g": gg,
                                    "fraction": round((gg if gg is not None else float(mk.sum())) / tot, 5) if tot else 0.0}
        out["outside_n"], out["outside_g"] = int((~anyr).sum()), grams(~anyr)
        if below_z is not None:
            bm = W[:, 2] < float(below_z)
            out["below_n"], out["below_g"] = int(bm.sum()), grams(bm)
        if self.floor.get("top_z") is not None:
            out["lost_n"] = int((P[:, 2] < float(self.floor["top_z"]) - LOST_BELOW).sum())
        out["points_hash"] = hashlib.sha256(np.ascontiguousarray(P, np.float32).tobytes()).hexdigest()[:16]
        if full:
            out["points"] = W.astype(np.float32).round(5).tolist()
            out["particle_mass_g"] = None if g is None else g.astype(np.float32).tolist()
        return out

    def fluid(self, container: str) -> dict:
        """world.fluid for any vessel prop: the fluid sets (all sets when none is marked fluid)."""
        P, m, info = self.points_stage()
        fl = [s["path"] for s in info if s["fluid"]] or [s["path"] for s in info]
        P, m, _ = self.points_stage(fl)
        mk = self.region_mask({"vessel": container}, P, _xf(getattr(self.be, "_world_T_stage", np.eye(4)), P))
        g = m * 1e3 if m is not None else None
        tot_g = float(g.sum()) if g is not None else None
        in_g = float(g[mk].sum()) if g is not None else None
        # millilitres: water-like media (1 g = 1 mL); `g` is the mass the GT reads
        return {"container": container, "inside": int(mk.sum()), "ml": in_g if in_g is not None else 0.0,
                "total_ml": tot_g if tot_g is not None else 0.0, "g": in_g, "total_g": tot_g,
                "fraction": (in_g / tot_g) if tot_g else (float(mk.sum()) / len(P) if len(P) else 0.0)}


# ------------------------------------------------------------------------------------------------ the plugin
class ParticleWorldPlugin:
    """Ops world.particles + world.deformable. Passive (no per-tick work)."""

    def __init__(self):
        self.server = None

    def start(self, server) -> None:
        self.server = server
        server.extra_ops["world.particles"] = self._op_particles
        server.extra_ops["world.deformable"] = self._op_deformable

    def on_tick(self, server, state, commands) -> None:
        pass

    def close(self) -> None:
        pass

    def _pw(self):
        return getattr(self.server.backend, "_particle_world", None)

    async def _op_particles(self, net, conn, sets=None, regions=None, below_z=None, full=False, **_):
        def go():
            pw = self._pw()
            if pw is None:
                return {"t": float(self.server.backend.now()), "frame": "world", "n": 0, "mass_g": 0.0, "sets": [],
                        "regions": {}, "particle_scene": False}
            return pw.read(sets, regions, below_z, bool(full))

        return await net._call(go)

    async def _op_deformable(self, net, conn, paths=None, full=False, **_):
        from lab_autonomy import deformable_read

        return await net._call(lambda: deformable_read.read(self.server, paths, bool(full)))


# ------------------------------------------------------------------------------------------------ GT kinds (pure)
def mass_in_vessel(reply: dict, region: str) -> float:
    """Grams inside a {"vessel": ...} region of a world.particles reply."""
    return float(reply["regions"][region]["g"])


def mass_delivered(reply: dict, region: str) -> float:
    """Grams in a delivery region ({"vessel"}, {"on": pan} or {"box"})."""
    return float(reply["regions"][region]["g"])


def spill_below(reply: dict) -> float:
    """Grams spilled: outside every region asked for (the reply's `outside_g`)."""
    return float(reply["outside_g"])


def query(bench, **kw) -> dict:
    """Client side: one world.particles call through an openyam_bench client (the wrist.read pattern)."""
    return bench._l.run(bench.aio._t.request("world.particles", **kw))
