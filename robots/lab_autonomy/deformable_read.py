"""Cloth / deformable nodal read for the lab server (jane-hegemon D99 Era 2, family 4; build stream A): MEASUREMENT ONLY.
Nothing here clamps, bounds or limits anything, and nothing here writes to the simulation, USD or Fabric.

``world.deformable(paths=None, full=False)`` (``particle_world.ParticleWorldPlugin`` routes the op here) answers the
nodal positions of the stage's deformable bodies (PhysX 5 surface deformables: cloth) in the bench world frame:

    -> {t, frame: "world", supported, method, n, finite, deformables: [{path, kind, n, finite, bbox, points_hash,
        points? rest? (full: (n, 3) lists; rest = the authored rest shape, the USD points under Fabric)}], why?}

Gate: nothing happens until the op is called; on a stage without a deformable body it answers supported=false and
touches nothing (no usdrt, no selection, no carb setting).

The read (Isaac Sim 6.2, GPU dynamics, Fabric on, as the lanes run it): **a read-only Fabric selection** ("fabric_ro").
usdrt ``SelectPrims(require_applied_schemas=["OmniPhysicsDeformableBodyAPI"], require_attrs=[(Point3fArray, "points",
Access.Read)], device="cuda:0")`` + ``wp.fabricarrayarray`` and a copy kernel: the points PhysX writes into Fabric for
the renderer (for a single-mesh surface deformable these are the simulation nodes), read on the GPU without taking
them for writing. That is how Isaac Lab's own PhysX scene-data backend publishes deformable points.

Evidence (era2-p-cloth, Nov 23, lanes' server on T421, the probe.py cloth fold, fold GT at t = 14 s, corners /
mirror-vertex error in mm):
- no read until the end:                     14.9/22.7, 17.0/20.8, 15.5/25.4  mirror 19.2, 19.6, 23.2
- fabric_ro polled every 1 s (14 reads):     13.4/21.0, 13.8/21.0, 14.2/22.3  mirror 18.7, 19.4, 19.8
- fabric_ro polled every frame (420 reads):  17.3/20.9                        mirror 20.5
- usdrt ``Attribute("points").Get()`` 1 s:   68.2/39.4, 68.1/49.2             mirror 45.0, 36.5 (crumpled, 50-60 mm high)
So the read-only selection does not perturb the cloth (inside the run-to-run spread; cloth is not bit-for-bit
reproducible on the GPU), while a plain usdrt Get does (era2-particles bench v8 saw the same). At the end of a run all
reads agree bit for bit (same points hash).

What does not work here, for the record:
- the USD ``points`` stay at the rest shape (``set_device("cuda")`` turns ``/physics/suppressReadback`` on and Fabric
  turns the USD write-back off; ``/physics/updateToUsd`` on alone writes nothing back);
- the PhysX tensor views (the server's warp view, a new warp or torch view): ``create_surface_deformable_body_view``
  matches the body (count 1) but reports ``max_simulation_nodes_per_body`` 0 and ``check()`` False, and
  ``get_simulation_nodal_positions`` fails ("Failed to get deformable body simulation mesh nodal positions from
  backend"), with or without ``fetch_results`` first.
Without Fabric (CPU physics, standalone scripts that write back) the read is the USD points ("usd").

Cables (rigid capsule chains on D6 joints, family 4's wire harness): every chain of >= 5 jointed capsule rigid bodies
is reported under ``chains`` ({name, n, finite, bbox, points? links? (full)}: link centres in chain order, bench world
frame), read from the server's PhysX tensor rigid-body view (rigid bodies live on Fabric, USD xforms are stale).

GT kinds (pure, for the task kit's gt.py): ``fold(points, rest, ...)``: corner distance and mirror-vertex error of a
half fold; ``cable_seated(points, lo, hi)``: chain links in a slot box.
"""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import numpy as np

log = logging.getLogger("lab_robots.deformable_read")

# The read: "fabric_ro" under Fabric (the lanes: GPU dynamics), "usd" without Fabric (the USD points are written back
# then). LAB_DEFORMABLE_READ (comma list of method names) overrides, for experiments only.
METHODS_FABRIC = ("fabric_ro",)
METHODS_USD = ("usd",)


def _fabric_on() -> bool:
    try:
        from isaacsim.core.simulation_manager import SimulationManager

        return bool(SimulationManager.is_fabric_enabled())
    except Exception:  # noqa: BLE001
        return False


def _schemas(prim) -> list[str]:
    return [str(s) for s in prim.GetAppliedSchemas()]


def deformable_bodies(stage) -> list[dict]:
    """[{path, kind: surface|volume}] for every deformable body root (the prim with the deformable body API)."""
    out = []
    for prim in stage.Traverse():
        sch = _schemas(prim)
        if "OmniPhysicsDeformableBodyAPI" in sch or any(s.startswith("PhysxDeformableBodyAPI") for s in sch):
            kind = "surface" if (prim.GetTypeName() == "Mesh" or any("Surface" in s for s in sch)) else "volume"
            for q in prim.GetChildren():   # hierarchical body: the sim mesh child decides
                qs = _schemas(q)
                if any("SurfaceDeformableSim" in s for s in qs):
                    kind = "surface"
                elif any("VolumeDeformableSim" in s for s in qs):
                    kind = "volume"
            out.append({"path": prim.GetPath().pathString, "kind": kind})
    return out


def rigid_chains(stage, min_links: int = 5) -> list[dict]:
    """Cables modelled as chains of rigid capsules joined end to end ({name, links: [paths in chain order]}): every
    connected component of >= `min_links` capsule rigid bodies linked by joints."""
    from pxr import UsdGeom, UsdPhysics

    caps = set()
    adj: dict[str, set] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Capsule) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            caps.add(prim.GetPath().pathString)
    if len(caps) < min_links:
        return []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            if b0 and b1 and b0[0] in caps and b1[0] in caps:
                adj.setdefault(b0[0], set()).add(b1[0])
                adj.setdefault(b1[0], set()).add(b0[0])
    seen, out = set(), []
    for s in sorted(adj):
        if s in seen:
            continue
        comp, todo = [], [s]
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            todo += list(adj.get(x, ()))
        if len(comp) < min_links:
            continue
        ends = [x for x in comp if len(adj[x]) == 1]
        order, prev, cur = [], None, (sorted(ends)[0] if ends else sorted(comp)[0])
        while cur is not None and cur not in order:
            order.append(cur)
            nxt = [y for y in adj[cur] if y != prev and y not in order]
            prev, cur = cur, (nxt[0] if nxt else None)
        name = str(stage.GetPrimAtPath(order[0]).GetParent().GetPath())
        out.append({"name": name, "links": order if len(order) == len(comp) else sorted(comp)})
    return out


def _M(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom

    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def _xf(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:3, :3].T + M[:3, 3]


def rest_points(stage, path: str) -> np.ndarray:
    """The body's authored points (its rest shape) in the stage frame."""
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    pts = UsdGeom.PointBased(prim).GetPointsAttr().Get() if prim.IsA(UsdGeom.PointBased) else None
    if pts is None:
        for q in prim.GetChildren():
            if q.IsA(UsdGeom.PointBased) and any("DeformableSim" in s for s in _schemas(q)):
                prim, pts = q, UsdGeom.PointBased(q).GetPointsAttr().Get()
                break
    if pts is None:
        return np.zeros((0, 3))
    return _xf(_M(prim), np.asarray(pts, np.float64))


_copy_points = None


def _kernels():
    global _copy_points
    if _copy_points is None:
        import warp as wp

        @wp.kernel
        def copy_points(src: wp.fabricarrayarray(dtype=wp.vec3f), dst: wp.array(dtype=wp.vec3f), k: int):
            i = wp.tid()
            dst[i] = src[k][i]

        _copy_points = copy_points
    return _copy_points


class DeformableReader:
    """Per-server reader: one tensor view per body, created lazily on the first read (after play)."""

    def __init__(self, backend):
        self.be = backend
        self.stage = backend.stage
        self.bodies = deformable_bodies(self.stage)
        self.chains = rigid_chains(self.stage)
        self._sv = {}
        self._views: dict[tuple, Any] = {}
        self._rest: dict[str, np.ndarray] = {}
        self.diag: dict[str, Any] = {}

    # ---- methods (each returns (N,3) stage-frame positions of one body, or raises)
    def _sim_view(self, which: str):
        if which not in self._sv:
            if which == "server":
                from isaacsim.core.simulation_manager import SimulationManager

                self._sv[which] = SimulationManager.get_physics_simulation_view()
            else:
                import omni.physics.tensors as T
                import omni.usd

                sid = omni.usd.get_context().get_stage_id()
                sv = T.create_simulation_view(which, stage_id=sid)
                sv.set_subspace_roots("/")
                self._sv[which] = sv
        return self._sv[which]

    def _tensor(self, body: dict, which: str = "server", fetch: bool = False) -> np.ndarray:
        if fetch:
            import omni.physx

            omni.physx.get_physx_simulation_interface().fetch_results()
        key = (which, body["path"])
        v = self._views.get(key)
        if v is None:
            sv = self._sim_view(which)
            mk = sv.create_surface_deformable_body_view if body["kind"] == "surface" else sv.create_volume_deformable_body_view
            v = self._views[key] = mk(body["path"])
            self.diag[f"view:{which}:{body['path']}"] = {"count": int(v.count), "max_nodes": int(v.max_simulation_nodes_per_body),
                                                          "check": bool(v.check())}
        x = v.get_simulation_nodal_positions()
        if hasattr(x, "numpy"):
            x = x.numpy()
        elif hasattr(x, "cpu"):
            x = x.cpu().numpy()
        x = np.asarray(x, np.float64).reshape(-1, 3)
        n = len(self.rest(body["path"]))
        return x[:n] if n and len(x) >= n else x

    def _fabric(self, body: dict) -> np.ndarray:
        """usdrt ``Attribute("points").Get()`` on the body: right numbers, but polled during an episode it PERTURBS the
        cloth (the folded towel crumpled: corners 68/39 and 68/49 mm instead of 13-25 mm). Evidence arm only."""
        import omni.usd
        import usdrt

        rs = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        p = rs.GetPrimAtPath(body["path"])
        a = p.GetAttribute("points")
        x = np.asarray(a.Get(), np.float64).reshape(-1, 3)
        return _xf(_M(self.stage.GetPrimAtPath(body["path"])), x)

    def _fabric_ro(self, body: dict, device: str = "cuda:0") -> np.ndarray:
        """Read-only Fabric selection of the deformables' render points (usdrt SelectPrims, Access.Read: the way Isaac
        Lab's PhysX scene-data backend publishes deformable points), copied out by a warp kernel; stage frame."""
        import omni.usd
        import usdrt
        import warp as wp

        key = ("fsel", device)
        if key not in self._sv:
            rs = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
            self._sv[key] = rs.SelectPrims(require_applied_schemas=["OmniPhysicsDeformableBodyAPI"],
                                           require_attrs=[(usdrt.Sdf.ValueTypeNames.Point3fArray, "points", usdrt.Usd.Access.Read)],
                                           device=device, want_paths=True)
        sel = self._sv[key]
        sel.PrepareForReuse()
        try:
            paths = [str(p) for p in sel.GetPaths()]
        except Exception:  # noqa: BLE001
            paths = []
        self.diag["fabric_ro_paths"] = paths[:8]
        k = paths.index(body["path"]) if body["path"] in paths else 0
        fa = wp.fabricarrayarray(data=sel, attrib="points", dtype=wp.vec3f)
        n = len(self.rest(body["path"]))
        dst = wp.zeros(n, dtype=wp.vec3f, device=device)
        wp.launch(_kernels(), dim=n, inputs=[fa, dst, k], device=device)
        x = dst.numpy().astype(np.float64)
        return _xf(_M(self.stage.GetPrimAtPath(body["path"])), x)

    def _usd(self, body: dict) -> np.ndarray:
        """The USD points as they are now (equal to the rest shape unless something writes the cloth back to USD)."""
        return rest_points(self.stage, body["path"])

    def _chain_points(self, chain: dict) -> np.ndarray:
        """Link centres of a rigid capsule chain (stage frame, chain order): the server's PhysX tensor rigid-body view
        (rigid bodies live on Fabric in the lanes, so their USD xforms are stale)."""
        key = ("chain", chain["name"])
        v = self._views.get(key)
        if v is None:
            v = self._views[key] = self._sim_view("server").create_rigid_body_view(chain["links"])
            order = {p: i for i, p in enumerate(v.prim_paths)}
            self._views[key + ("order",)] = np.array([order[p] for p in chain["links"]])
        x = v.get_transforms()
        x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
        x = np.asarray(x, np.float64).reshape(-1, 7)[:, :3]
        return x[self._views[key + ("order",)]]

    def method(self, name: str, body: dict) -> np.ndarray:
        if name == "tensor":
            return self._tensor(body, "server")
        if name == "tensor_fetch":
            return self._tensor(body, "server", fetch=True)
        if name in ("tensor_warp", "tensor_torch", "tensor_numpy"):
            return self._tensor(body, name.split("_", 1)[1])
        if name == "fabric_get":   # PERTURBS the cloth (evidence only, never a default): see the module docstring
            return self._fabric(body)
        if name == "fabric_ro":
            return self._fabric_ro(body)
        if name == "fabric_ro_cpu":
            return self._fabric_ro(body, "cpu")
        if name == "usd":
            return self._usd(body)
        raise ValueError(name)

    def rest(self, path: str) -> np.ndarray:
        if path not in self._rest:
            self._rest[path] = rest_points(self.stage, path)
        return self._rest[path]

    def read(self, paths=None, full: bool = False, methods=None, probe: bool = False) -> dict:
        methods = list(methods or [m for m in os.environ.get("LAB_DEFORMABLE_READ", "").split(",") if m]
                       or (METHODS_FABRIC if _fabric_on() else METHODS_USD))
        T = getattr(self.be, "_world_T_stage", np.eye(4))
        bodies = [b for b in self.bodies if not paths or b["path"] in paths]
        chains = [c for c in self.chains if not paths or c["name"] in paths]
        out: dict[str, Any] = {"t": float(self.be.now()) if hasattr(self.be, "now") else None, "frame": "world",
                               "supported": bool(bodies or chains), "method": None, "deformables": [], "errors": {}}
        if not bodies and not chains:
            out["why"] = ("no deformable body or rigid capsule chain in the stage" if not (self.bodies or self.chains)
                          else f"none of {paths} is a deformable body or chain")
        if chains:
            out["chains"] = []
        for c in chains:
            try:
                W = _xf(T, self._chain_points(c))
                d = {"name": c["name"], "n": int(len(W)), "finite": bool(np.isfinite(W).all()),
                     "bbox": [W.min(0).round(4).tolist(), W.max(0).round(4).tolist()]}
                if full:
                    d["points"] = W.astype(np.float32).round(5).tolist()
                    d["links"] = c["links"]
            except Exception as e:  # noqa: BLE001
                out["errors"][f"chain:{c['name']}"] = repr(e)[:240]
                d = {"name": c["name"], "n": 0, "finite": False}
            out["chains"].append(d)
        for b in bodies:
            P = None
            for m in methods:
                try:
                    X = self.method(m, b)
                    if probe:
                        R0 = self.rest(b["path"])
                        out.setdefault("probe", {})[f"{m}:{b['path']}"] = {
                            "n": int(len(X)), "hash": hashlib.sha256(np.ascontiguousarray(X, np.float32).tobytes()).hexdigest()[:16],
                            "moved_mm": round(float(np.abs(X - R0).max() * 1e3), 2) if X.shape == R0.shape else None}
                    if P is None:
                        P, out["method"] = X, m
                        if not probe:
                            break
                except Exception as e:  # noqa: BLE001
                    out["errors"][f"{m}:{b['path']}"] = repr(e)[:240]
            if P is None:
                out["deformables"].append({"path": b["path"], "kind": b["kind"], "n": 0, "finite": False})
                continue
            W = _xf(T, P)
            d = {"path": b["path"], "kind": b["kind"], "n": int(len(W)), "finite": bool(np.isfinite(W).all()),
                 "bbox": [W.min(0).round(4).tolist(), W.max(0).round(4).tolist()] if len(W) else None,
                 "points_hash": hashlib.sha256(np.ascontiguousarray(W, np.float32).tobytes()).hexdigest()[:16]}
            if full:
                d["points"] = W.astype(np.float32).round(5).tolist()
                d["rest"] = _xf(T, self.rest(b["path"])).astype(np.float32).round(5).tolist()
            out["deformables"].append(d)
        out["n"] = int(sum(d["n"] for d in out["deformables"]))
        out["finite"] = bool(all(d["finite"] for d in out["deformables"] + out.get("chains", [])))
        if bodies and out["method"] is None:
            out["supported"] = False
            out["why"] = "no read method worked: " + "; ".join(f"{k}: {v}" for k, v in out["errors"].items())[:600]
        if self.diag:
            out["diag"] = self.diag
        if not out["errors"]:
            out.pop("errors")
        return out


def reader(server) -> DeformableReader:
    be = server.backend
    r = getattr(be, "_deformable_reader", None)
    if r is None:
        r = be._deformable_reader = DeformableReader(be)
    return r


def read(server, paths=None, full: bool = False, **kw) -> dict:
    """The world.deformable op body (runs on the control thread, between ticks).

    -> {supported, frame: "world", t, method, n, finite, deformables: [{path, kind, n, finite, bbox, points_hash,
        points? rest? (full)}], why?, errors?}"""
    return reader(server).read(paths, full, **kw)


# ------------------------------------------------------------------------------------------------ GT kind (pure)
def fold(points, rest, direction=(0.0, 1.0), overlap_mm: float = 15.0) -> dict:
    """Half fold of a flat rectangular cloth: the half on the -`direction` side of the fold line (through the rest
    centroid, across `direction`, in the bench plane xy) is folded onto the other half.

    -> {corner_dist_mm: [the two moved corners to their mirror corners, 3D], mirror_err_mm_mean (xy distance of every
        moved-half vertex to its mirror vertex, mean), mirror_err_mm_p90, overlap_frac (moved vertices within
        `overlap_mm` of their mirror in xy), z_max_mm (over the rest plane), n_moved}

    Mirror vertex: the rest vertex nearest to the moved vertex's rest position reflected across the fold line, so it
    works for any flat mesh (on a regular grid it is the exact mirror). Corners: the two rest vertices of the moved
    half furthest along -direction and furthest along +-perpendicular."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    R = np.asarray(rest, np.float64).reshape(-1, 3)
    d = np.asarray(direction, np.float64)[:2]
    d = d / np.linalg.norm(d)
    q = np.array([-d[1], d[0]])
    c = R[:, :2].mean(0)
    s = (R[:, :2] - c) @ d           # signed distance from the fold line
    u = (R[:, :2] - c) @ q
    moved = np.where(s < -1e-6)[0]
    refl = R[moved, :2] - 2.0 * s[moved, None] * d[None, :]
    D = ((refl[:, None, :] - R[None, :, :2]) ** 2).sum(-1)
    mirror = D.argmin(1)
    e = np.linalg.norm(P[moved, :2] - P[mirror, :2], axis=1)
    corners = []
    for sgn in (-1.0, 1.0):
        score = -s[moved] + sgn * u[moved]
        i = int(moved[np.argmax(score)])
        j = int(mirror[np.argmax(score)])
        corners.append(float(np.linalg.norm(P[i] - P[j])))
    return {"corner_dist_mm": [round(1e3 * v, 1) for v in corners], "mirror_err_mm_mean": round(1e3 * float(e.mean()), 1),
            "mirror_err_mm_p90": round(1e3 * float(np.percentile(e, 90)), 1),
            "overlap_frac": round(float((e < overlap_mm * 1e-3).mean()), 3),
            "z_max_mm": round(1e3 * float(P[:, 2].max() - R[:, 2].mean()), 1), "n_moved": int(len(moved))}


def cable_seated(points, lo, hi, min_links: int = 2) -> dict:
    """Cable GT (a rigid capsule chain from world.deformable's ``chains``): links whose centres lie in the slot box
    [lo, hi] (bench world frame). The task's gt.py reads it after the release and again >= 2 s later (held)."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    m = np.all((P >= lo) & (P <= hi), axis=1)
    return {"links_in_slot": int(m.sum()), "seated": bool(m.sum() >= min_links), "idx": np.where(m)[0].tolist()}


def query(bench, **kw) -> dict:
    """Client side: one world.deformable call through an openyam_bench client."""
    return bench._l.run(bench.aio._t.request("world.deformable", **kw))
