"""Exact (non-convex) mesh interpenetration check for one state: are vertices of body A's visual meshes inside body
B's visual meshes? Convex hulls / hull decompositions over-cover concave links, so a hull overlap between links is
confirmed or refuted here on the drawn meshes (MuJoCo stores the original triangles). Point-in-mesh by ray parity
(+x and +y rays, Moller-Trumbore, numpy); depth ~ distance from inside vertices to B's nearest surface vertex."""
from __future__ import annotations
import numpy as np, mujoco


def body_meshes(m, d, body, group=None):
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if group is not None and m.geom_group[g] != group:
            continue
        mid = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        V = m.mesh_vert[v0:v0 + nv].astype(float)
        F = m.mesh_face[f0:f0 + nf].astype(int)
        R = d.geom_xmat[g].reshape(3, 3)
        out.append((V @ R.T + d.geom_xpos[g], F))
    return out


def _hits(P, tri, direction):
    # count ray hits from every point P along direction against triangles tri (n,3,3); parity -> inside
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-12
    e1, e2, h, a, t0 = e1[ok], e2[ok], h[ok], a[ok], tri[ok, 0]
    f = 1.0 / a
    cnt = np.zeros(len(P), int)
    for i0 in range(0, len(P), 256):
        p = P[i0:i0 + 256, None, :]
        s = p - t0[None]
        u = f[None] * np.einsum("pij,ij->pi", s, h)
        q = np.cross(s, e1[None])
        v = f[None] * np.einsum("k,pik->pi", direction, q)
        t = f[None] * np.einsum("ij,pij->pi", e2, q)
        cnt[i0:i0 + 256] = ((u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-9)).sum(1)
    return cnt


def inside(m, d, body_a, body_b, group=2, max_pts=4000):
    A = body_meshes(m, d, body_a, group)
    B = body_meshes(m, d, body_b, group)
    if not A or not B:
        return dict(n=0, inside=0, depth_mm=0.0)
    P = np.concatenate([v for v, _ in A])
    if len(P) > max_pts:
        P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    BV = np.concatenate([v for v, _ in B])
    lo, hi = BV.min(0) - 1e-3, BV.max(0) + 1e-3
    cand = np.all((P >= lo) & (P <= hi), axis=1)
    Pc = P[cand]
    if not len(Pc):
        return dict(n=len(P), inside=0, depth_mm=0.0)
    tri = np.concatenate([v[f] for v, f in B])
    c1 = _hits(Pc, tri, np.array([1.0, 0.0, 0.0])) % 2
    c2 = _hits(Pc, tri, np.array([0.0, 1.0, 0.37])) % 2
    ins = (c1 == 1) & (c2 == 1)   # both rays agree: robust to open seams
    depth = 0.0
    if ins.any():
        from scipy.spatial import cKDTree
        depth = float(cKDTree(BV).query(Pc[ins])[0].max()) * 1000
    return dict(n=len(P), inside=int(ins.sum()), depth_mm=round(depth, 1))
