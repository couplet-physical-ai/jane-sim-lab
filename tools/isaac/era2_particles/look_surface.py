"""Era-2 liquid look: a per-frame surface mesh of the PBD particles, built in the lanes' server for the renderer only.

PhysX simulates the particles exactly as before (nothing here touches physics: no particle, rigid or solver attribute is
read-modified-written; the points prim is only made invisible). Before every render (the server's `backend.render`,
which every camera read goes through) the plugin:

1. reads the particle positions the server already writes back to USD (serve_era2's `updateParticlesToUsd` fix);
2. splats them into a grid on the GPU (warp; kernel w = (1 - d^2/R^2)^3 per particle): mode "zb" (default) builds Zhu &
   Bridson's implicit surface phi = |x - xbar| - r (smooth, not inflated; a lone drop stays a drop of radius r), mode
   "density" the summed kernel density;
3. runs warp's GPU marching cubes (zb at 0, density at the iso level), takes vertex normals from the field's gradient;
4. writes the mesh (points, triangles, normals) to one UsdGeom.Mesh that carries the liquid's render material.

The PhysX isosurface is not used: in the lanes' server it never reaches the renderer and costs 2.5x the physics.

Config: env ERA2_LOOK = JSON (or a path to a JSON file):
    {"points": "/World/water", "mesh": "/World/Era2Look/liquid", "voxel": 0.0015, "radius": 0.0065, "iso": 0.55,
     "max_dim": 192, "roi": [[x0,y0,z0],[x1,y1,z1]] (stage frame; particles outside are not meshed),
     "material": {"kind": "glass"|"pbr", ...inputs}, "hide_points": true}

Op `era2.look` -> {"updates", "ms_mean", "ms_p95", "ms_max", "tris_last", "verts_last", "h_last", "renders", "ticks"}.
Nothing here limits anything.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

DEFAULT = {"points": "/World/water", "mesh": "/World/Era2Look/liquid", "voxel": 0.0012, "radius": 0.006, "iso": 0.5,
           "mode": "zb", "r_particle": 0.0018,
           "max_dim": 192, "roi": None, "hide_points": True,
           "material": {"kind": "glass", "glass_color": [0.80, 0.52, 0.24], "glass_ior": 1.333, "depth": 0.02}}


def load_cfg(raw: str | None = None) -> dict:
    raw = raw if raw is not None else os.environ.get("ERA2_LOOK", "")
    if not raw:
        return {}
    if not raw.lstrip().startswith("{"):
        raw = Path(raw).read_text()
    c = {**DEFAULT, **json.loads(raw)}
    c["material"] = {**DEFAULT["material"], **(json.loads(raw).get("material") or {})}
    return c


# ----------------------------------------------------------------------------------------------- the mesher (warp)
_WP = None


def _warp():
    """The warp kernels, built once (warp ships with Isaac Sim)."""
    global _WP
    if _WP is not None:
        return _WP
    import warp as wp

    wp.init()

    @wp.kernel
    def splat(P: wp.array(dtype=wp.vec3), origin: wp.vec3, h: float, R: float, nx: int, ny: int, nz: int,
              field: wp.array3d(dtype=float)):
        i = wp.tid()
        p = P[i]
        g = (p - origin) / h
        r = int(wp.ceil(R / h))
        ci = int(wp.floor(g[0]))
        cj = int(wp.floor(g[1]))
        ck = int(wp.floor(g[2]))
        inv = 1.0 / (R * R)
        for di in range(-r, r + 2):
            x = ci + di
            if x < 0 or x >= nx:
                continue
            for dj in range(-r, r + 2):
                y = cj + dj
                if y < 0 or y >= ny:
                    continue
                for dk in range(-r, r + 2):
                    z = ck + dk
                    if z < 0 or z >= nz:
                        continue
                    q = origin + wp.vec3(float(x), float(y), float(z)) * h
                    d2 = wp.length_sq(q - p) * inv
                    if d2 < 1.0:
                        s = 1.0 - d2
                        wp.atomic_add(field, x, y, z, s * s * s)

    @wp.kernel
    def splat_zb(P: wp.array(dtype=wp.vec3), origin: wp.vec3, h: float, R: float, nx: int, ny: int, nz: int,
                 W: wp.array3d(dtype=float), X: wp.array3d(dtype=wp.vec3)):
        i = wp.tid()
        p = P[i]
        g = (p - origin) / h
        r = int(wp.ceil(R / h))
        ci = int(wp.floor(g[0]))
        cj = int(wp.floor(g[1]))
        ck = int(wp.floor(g[2]))
        inv = 1.0 / (R * R)
        for di in range(-r, r + 2):
            x = ci + di
            if x < 0 or x >= nx:
                continue
            for dj in range(-r, r + 2):
                y = cj + dj
                if y < 0 or y >= ny:
                    continue
                for dk in range(-r, r + 2):
                    z = ck + dk
                    if z < 0 or z >= nz:
                        continue
                    q = origin + wp.vec3(float(x), float(y), float(z)) * h
                    d2 = wp.length_sq(q - p) * inv
                    if d2 < 1.0:
                        s = 1.0 - d2
                        w = s * s * s
                        wp.atomic_add(W, x, y, z, w)
                        wp.atomic_add(X, x, y, z, p * w)

    @wp.kernel
    def zb_field(W: wp.array3d(dtype=float), X: wp.array3d(dtype=wp.vec3), origin: wp.vec3, h: float, r: float,
                 far: float, field: wp.array3d(dtype=float)):
        # Zhu & Bridson 2005: phi = |x - xbar| - r (xbar = the kernel-weighted mean of the nearby particles); the field
        # is -phi so the liquid is where field > 0 (marching cubes at 0)
        x, y, z = wp.tid()
        w = W[x, y, z]
        if w <= 1.0e-9:
            field[x, y, z] = -far
        else:
            q = origin + wp.vec3(float(x), float(y), float(z)) * h
            field[x, y, z] = r - wp.length(q - X[x, y, z] / w)

    @wp.func
    def at(field: wp.array3d(dtype=float), x: int, y: int, z: int, nx: int, ny: int, nz: int):
        return field[wp.clamp(x, 0, nx - 1), wp.clamp(y, 0, ny - 1), wp.clamp(z, 0, nz - 1)]

    @wp.func
    def tri(field: wp.array3d(dtype=float), v: wp.vec3, nx: int, ny: int, nz: int):
        x0 = int(wp.floor(v[0]))
        y0 = int(wp.floor(v[1]))
        z0 = int(wp.floor(v[2]))
        fx = v[0] - float(x0)
        fy = v[1] - float(y0)
        fz = v[2] - float(z0)
        c00 = at(field, x0, y0, z0, nx, ny, nz) * (1.0 - fx) + at(field, x0 + 1, y0, z0, nx, ny, nz) * fx
        c10 = at(field, x0, y0 + 1, z0, nx, ny, nz) * (1.0 - fx) + at(field, x0 + 1, y0 + 1, z0, nx, ny, nz) * fx
        c01 = at(field, x0, y0, z0 + 1, nx, ny, nz) * (1.0 - fx) + at(field, x0 + 1, y0, z0 + 1, nx, ny, nz) * fx
        c11 = at(field, x0, y0 + 1, z0 + 1, nx, ny, nz) * (1.0 - fx) + at(field, x0 + 1, y0 + 1, z0 + 1, nx, ny, nz) * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        return c0 * (1.0 - fz) + c1 * fz

    @wp.kernel
    def normals(V: wp.array(dtype=wp.vec3), field: wp.array3d(dtype=float), nx: int, ny: int, nz: int,
                N: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        v = V[i]
        e = 0.75
        gx = tri(field, v + wp.vec3(e, 0.0, 0.0), nx, ny, nz) - tri(field, v - wp.vec3(e, 0.0, 0.0), nx, ny, nz)
        gy = tri(field, v + wp.vec3(0.0, e, 0.0), nx, ny, nz) - tri(field, v - wp.vec3(0.0, e, 0.0), nx, ny, nz)
        gz = tri(field, v + wp.vec3(0.0, 0.0, e), nx, ny, nz) - tri(field, v - wp.vec3(0.0, 0.0, e), nx, ny, nz)
        g = wp.vec3(gx, gy, gz)
        ln = wp.length(g)
        if ln > 1.0e-12:
            N[i] = -g / ln
        else:
            N[i] = wp.vec3(0.0, 0.0, 1.0)

    _WP = {"wp": wp, "splat": splat, "normals": normals, "splat_zb": splat_zb, "zb_field": zb_field}
    return _WP


class Mesher:
    """Particles (n, 3) -> (verts (m, 3), tris (k, 3) int32, normals (m, 3)) in the particles' frame, on the GPU."""

    def __init__(self, voxel: float, radius: float, iso: float, max_dim: int = 192, device: str = "cuda:0",
                 mode: str = "zb", r_particle: float = 0.0018):
        self.h0, self.R, self.iso, self.N, self.device = float(voxel), float(radius), float(iso), int(max_dim), device
        self.mode, self.rp = mode, float(r_particle)
        W = _warp()
        wp = W["wp"]
        self.wp = wp
        self.field = wp.zeros((self.N, self.N, self.N), dtype=float, device=device)
        if mode == "zb":
            self.W = wp.zeros((self.N, self.N, self.N), dtype=float, device=device)
            self.X = wp.zeros((self.N, self.N, self.N), dtype=wp.vec3, device=device)
            self.iso = 0.0
        self.mc = wp.MarchingCubes(self.N, self.N, self.N, 4_000_000, 8_000_000, device=device)
        self.h_last = self.h0

    def window(self, P: np.ndarray, q: float = 0.5):
        """The grid box: the particles' robust bounds (q-th / (100-q)-th percentiles) + the kernel pad, cut to at most
        max_dim voxels of `voxel` around the particles' median (the bulk: cup, stream, vessel); particles outside it are
        drawn as points of the drop radius (the same look a lone particle gets from the mesh)."""
        pad = self.R * 1.25
        lo = np.percentile(P, q, axis=0) - pad
        hi = np.percentile(P, 100 - q, axis=0) + pad
        full = self.h0 * (self.N - 1)
        c = np.median(P, axis=0)                   # the bulk (cup, stream, vessel) holds most of the particles
        return np.maximum(lo, c - 0.5 * full), np.minimum(hi, c + 0.5 * full)

    def __call__(self, P: np.ndarray, box=None):
        wp, W = self.wp, _warp()
        if len(P) == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32)
        if box is None:
            pad = self.R * 1.25
            lo, hi = P.min(0) - pad, P.max(0) + pad
        else:
            lo, hi = (np.asarray(x, np.float64) for x in box)
        ext = float((hi - lo).max())
        h = max(self.h0, ext / (self.N - 1))
        self.h_last = h
        dims = np.minimum(np.ceil((hi - lo) / h).astype(int) + 1, self.N)
        nx, ny, nz = (int(x) for x in dims)
        Pw = wp.array(np.ascontiguousarray(P, np.float32), dtype=wp.vec3, device=self.device)
        o = wp.vec3(*lo.astype(np.float32))
        if self.mode == "zb":
            self.W.zero_()
            self.X.zero_()
            wp.launch(W["splat_zb"], dim=len(P), inputs=[Pw, o, float(h), self.R, nx, ny, nz, self.W, self.X],
                      device=self.device)
            wp.launch(W["zb_field"], dim=(self.N, self.N, self.N), inputs=[self.W, self.X, o, float(h), self.rp, self.R,
                                                                            self.field], device=self.device)
        else:
            self.field.zero_()
            wp.launch(W["splat"], dim=len(P), inputs=[Pw, o, float(h), self.R, nx, ny, nz, self.field], device=self.device)
        # the cells beyond (nx, ny, nz) stay 0: marching cubes over the fixed grid finds nothing there
        self.mc.surface(self.field, self.iso)
        nv = int(self.mc.verts.shape[0])
        if nv == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32)
        Nn = wp.zeros(nv, dtype=wp.vec3, device=self.device)
        wp.launch(W["normals"], dim=nv, inputs=[self.mc.verts, self.field, self.N, self.N, self.N, Nn], device=self.device)
        V = self.mc.verts.numpy().astype(np.float32)
        T = self.mc.indices.numpy().astype(np.int32).reshape(-1, 3)
        Nh = Nn.numpy().astype(np.float32)
        V = lo.astype(np.float32) + V * np.float32(h)
        # winding: make the triangles face along the field normal (outward), whatever the MC table's convention
        if len(T):
            k = min(len(T), 2000)
            c = np.cross(V[T[:k, 1]] - V[T[:k, 0]], V[T[:k, 2]] - V[T[:k, 0]])
            if float((c * Nh[T[:k, 0]]).sum()) < 0:
                T = T[:, [0, 2, 1]]
        return V, T, Nh


# ----------------------------------------------------------------------------------------------- materials (render only)
def make_material(stage, path: str, spec: dict):
    """A render material for the liquid surface: kind "glass" (OmniGlass: a tinted, refracting liquid), "pbr"
    (OmniPBR: an opaque glossy liquid such as coffee or juice) or "preview" (UsdPreviewSurface)."""
    from pxr import Gf, Sdf, UsdShade

    kind = spec.get("kind", "glass")
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    if kind == "preview":
        sh.CreateIdAttr("UsdPreviewSurface")
        for k, v in spec.items():
            if k == "kind":
                continue
            if isinstance(v, (list, tuple)):
                sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
            else:
                sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat
    mdl_file, sub = {"glass": ("OmniGlass.mdl", "OmniGlass"), "pbr": ("OmniPBR.mdl", "OmniPBR"),
                     "surface": ("OmniSurface.mdl", "OmniSurface")}[kind]
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(mdl_file), "mdl")
    sh.SetSourceAssetSubIdentifier(sub, "mdl")
    for k, v in spec.items():
        if k == "kind":
            continue
        if isinstance(v, bool):
            sh.CreateInput(k, Sdf.ValueTypeNames.Bool).Set(v)
        elif isinstance(v, (tuple, list)):
            sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
        elif isinstance(v, str):
            sh.CreateInput(k, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(v))
        else:
            sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
    mat.CreateVolumeOutput("mdl").ConnectToSource(out)
    mat.CreateDisplacementOutput("mdl").ConnectToSource(out)
    return mat


# ----------------------------------------------------------------------------------------------- the server plugin
class LiquidSurface:
    """openyam-bench server plugin: remesh the particles before each render (render-only; physics untouched)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ms: list[float] = []
        self.ticks = 0
        self.renders = 0
        self.updates = 0
        self._last_tick_meshed = -1
        self.tris_last = self.verts_last = 0
        self.err = None
        self._widths = self._allP = self._roi_mask = None

    def start(self, server) -> None:
        from pxr import UsdGeom, UsdShade

        self.server = server
        self.stage = st = server.backend.stage
        c = self.cfg
        pts = st.GetPrimAtPath(c["points"])
        if not pts:
            self.err = f"no points prim {c['points']}"
            print("era2.look:", self.err, flush=True)
            return
        self.pts = UsdGeom.Points(pts)
        parent = str(Path(c["mesh"]).parent)
        UsdGeom.Xform.Define(st, parent)
        self.mesh = UsdGeom.Mesh.Define(st, c["mesh"])
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(False)
        self.mesh.CreateOrientationAttr("rightHanded")
        mat = make_material(st, parent + "/LiquidMat", c["material"])
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        # the mesh lives in the points' parent frame: copy the points prim's local-to-world as the mesh's transform
        from pxr import Gf
        M = UsdGeom.Xformable(pts).ComputeLocalToWorldTransform(0)
        Mp = UsdGeom.Xformable(st.GetPrimAtPath(parent)).ComputeLocalToWorldTransform(0)
        xf = UsdGeom.Xformable(self.mesh.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(M * Mp.GetInverse()))
        self._widths = None
        if c.get("window", True):   # stray drops outside the mesh grid stay visible as drop-sized points, same material
            UsdShade.MaterialBindingAPI.Apply(pts).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
            self._widths = self.pts.GetWidthsAttr()
        elif c.get("hide_points", True):
            UsdGeom.Imageable(pts).MakeInvisible()
        self.mesher = Mesher(c["voxel"], c["radius"], c["iso"], c.get("max_dim", 192), mode=c.get("mode", "zb"),
                             r_particle=c.get("r_particle", 0.0018))
        be = server.backend
        orig = be.render

        def render(_orig=orig):
            self.renders += 1
            if self.ticks != self._last_tick_meshed:
                self.update()
                self._last_tick_meshed = self.ticks
            _orig()

        be.render = render
        server.extra_ops["era2.look"] = self._op
        print("era2.look: liquid surface on", c["points"], "->", c["mesh"], json.dumps(c["material"]), flush=True)

    def update(self) -> None:
        from pxr import Vt

        try:
            t0 = time.perf_counter()
            P = np.asarray(self.pts.GetPointsAttr().Get(), np.float32)
            self._allP, self._roi_mask = P, None
            roi = self.cfg.get("roi")
            if roi is not None and len(P):
                lo, hi = np.asarray(roi[0], np.float32), np.asarray(roi[1], np.float32)
                self._roi_mask = np.all((P >= lo) & (P <= hi), axis=1)
                P = P[self._roi_mask]
            inside = None
            if self.cfg.get("window", True) and len(P):
                lo, hi = self.mesher.window(P)
                inside = np.all((P >= lo + self.mesher.R) & (P <= hi - self.mesher.R), axis=1)   # fully in the field
                V, T, Nn = self.mesher(P[np.all((P >= lo) & (P <= hi), axis=1)], box=(lo, hi))
            else:
                V, T, Nn = self.mesher(P)
            if self._widths is not None:   # outside the grid: drawn as points of the drop radius; inside: width 0
                w = np.full(len(self._allP), 0.0, np.float32)
                out = np.ones(len(self._allP), bool)
                if self._roi_mask is not None:
                    idx = np.nonzero(self._roi_mask)[0]
                    if inside is not None:
                        out[idx[inside]] = False
                elif inside is not None:
                    out[inside] = False
                w[out] = 2.0 * float(self.cfg.get("r_particle", 0.0018))
                self._widths.Set(Vt.FloatArray.FromNumpy(w))
            m = self.mesh
            m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(V))
            m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(T), 3, np.int32)))
            m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(T.reshape(-1)))
            m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(Nn))
            m.SetNormalsInterpolation("vertex")
            if len(V):
                m.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([V.min(0), V.max(0)])))
            self.ms.append(1e3 * (time.perf_counter() - t0))
            self.updates += 1
            self.tris_last, self.verts_last = int(len(T)), int(len(V))
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)
            print("era2.look: update failed:", repr(e), flush=True)

    def on_tick(self, server, state, commands) -> None:
        self.ticks += 1

    def close(self) -> None:
        pass

    async def _op(self, net, conn, **_):
        ms = np.asarray(self.ms or [float("nan")])
        return {"updates": self.updates, "renders": self.renders, "ticks": self.ticks,
                "ms_mean": round(float(ms.mean()), 2), "ms_p95": round(float(np.percentile(ms, 95)), 2),
                "ms_max": round(float(ms.max()), 2), "tris_last": self.tris_last, "verts_last": self.verts_last,
                "h_last": round(float(getattr(getattr(self, "mesher", None), "h_last", 0.0)), 5), "error": self.err}
