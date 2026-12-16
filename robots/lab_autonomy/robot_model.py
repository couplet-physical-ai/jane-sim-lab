"""Full-tree OpenYAM arm model for planning: batched FK, collision spheres, gravity torques.

What
    :class:`ArmModel` parses the single-arm OpenYAM URDF (``link0`` -> ``link1..link6`` ->
    ``hand`` -> ``left_finger`` / ``right_finger`` / ``hand_tcp``) and provides

    - :meth:`ArmModel.fk` / :meth:`ArmModel.link_transforms`: forward kinematics of *every* link
      (numpy-vectorized over a batch of configurations), as 4x4 transforms in the bench ``world``;
    - collision spheres per link fitted to the URDF collision meshes (cached JSON), and
      :meth:`ArmModel.spheres_world` / :meth:`ArmModel.spheres_world_batch` to place them;
    - :meth:`ArmModel.gravity_torques`: static joint torques that hold the arm (+ payload) against
      gravity, from the URDF inertials.

Units and frames
    SI throughout (m, rad, kg, N, N m). ``q`` is the (6,) vector of ``joint1..joint6`` (rad).
    ``finger_q`` is the per-finger prismatic travel (m, 0 = closed, ~0.05 = open) of
    ``finger_joint1``; the other finger follows through the URDF ``<mimic>``. Everything returned
    is in the bench frame ``world`` (z up); ``base_pose`` is the pose of ``link0`` in ``world``.

No limits
    No joint limits are read, stored or enforced (CONTRACT: limits live in the controls layer).
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from openyam_bench.geometry import Pose, rpy_to_matrix

__all__ = ["ArmModel", "JointInfo", "SPHERE_FIT_VERSION", "sample_triangles", "fit_spheres"]

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
FINGER_JOINT = "finger_joint1"
SPHERE_FIT_VERSION = 4  # bump to invalidate cached sphere fits
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Per-link maximum sphere count for the greedy fit (the smallest protrusion that fits the budget wins).
_FIT_BUDGET = {
    "link0": 8,  # fixed base: never moves, not checked against the environment
    "link1": 8,
    "link2": 16,
    "link3": 16,
    "link4": 14,
    "link5": 10,
    "hand": 20,
    "left_finger": 8,
    "right_finger": 8,
}
_FIT_DEFAULT = 8


# ---------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------
def _origin(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def _floats(s: str | None, default: str) -> list[float]:
    return [float(v) for v in (s or default).split()]


def _xml_origin(el: ET.Element | None) -> np.ndarray:
    o = None if el is None else el.find("origin")
    return _origin(
        _floats(o.attrib.get("xyz") if o is not None else None, "0 0 0"),
        _floats(o.attrib.get("rpy") if o is not None else None, "0 0 0"),
    )


def _rodrigues_batch(axis: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(M,3,3) rotations about the unit ``axis`` by angles ``q`` (M,)."""
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s = np.sin(q)[:, None, None]
    c = np.cos(q)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1.0 - c) * (K @ K)[None]


def sample_triangles(tris: np.ndarray, spacing: float, chunk_points: int = 4_000_000):
    """Deterministic dense surface samples of triangles ``tris`` (T,3,3).

    Each triangle is subdivided into a barycentric grid with ``n = ceil(longest_edge / spacing)``
    divisions, so neighbouring samples are at most ``spacing`` apart. Yields (K,3) arrays (chunked
    to bound memory) - concatenate or consume incrementally.
    """
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    if len(tris) == 0:
        return
    e = np.stack(
        [
            np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1),
            np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1),
            np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1),
        ],
        axis=1,
    ).max(axis=1)
    n_div = np.maximum(1, np.ceil(e / spacing)).astype(np.int64)
    for n in np.unique(n_div):
        sel = np.nonzero(n_div == n)[0]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (i + j) <= n
        u = (i[m] / n).astype(np.float64)
        v = (j[m] / n).astype(np.float64)
        per = len(u)
        step = max(1, chunk_points // per)
        for s in range(0, len(sel), step):
            t = tris[sel[s : s + step]]
            a = t[:, 0][:, None, :]
            ab = (t[:, 1] - t[:, 0])[:, None, :]
            ac = (t[:, 2] - t[:, 0])[:, None, :]
            yield (a + u[None, :, None] * ab + v[None, :, None] * ac).reshape(-1, 3)


def _hull_interior_grid(points: np.ndarray, spacing: float) -> np.ndarray:
    """Regular grid points strictly inside the convex hull of ``points``."""
    try:
        hull = ConvexHull(points)
    except Exception:  # degenerate (flat) piece: surface samples cover it
        return np.zeros((0, 3))
    lo, hi = points.min(0), points.max(0)
    axes = [np.arange(lo[k] + 0.5 * spacing, hi[k], spacing) for k in range(3)]
    if any(len(a) == 0 for a in axes):
        return np.zeros((0, 3))
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.all(g @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0.0, axis=1)
    return g[inside]


def _greedy_cover(P: np.ndarray, cand: np.ndarray, cand_r: np.ndarray):
    """Greedy set cover of points ``P`` by candidate balls ``(cand, cand_r)``; returns chosen indices
    (deterministic: ties broken by the lowest index) or None if some point is uncoverable."""
    from scipy import sparse

    tree = cKDTree(P)
    rows, cols = [], []
    for i, nb in enumerate(tree.query_ball_point(cand, cand_r)):
        rows.append(np.full(len(nb), i, dtype=np.int64))
        cols.append(np.asarray(nb, dtype=np.int64))
    A = sparse.csr_matrix((np.ones(sum(len(c) for c in cols), dtype=np.float32), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cand), len(P)))
    unc = np.ones(len(P), dtype=np.float32)
    chosen = []
    while unc.any():
        gain = A @ unc
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            return None
        chosen.append(j)
        unc[A.indices[A.indptr[j] : A.indptr[j + 1]]] = 0.0
    return chosen


def _voxel_downsample(P: np.ndarray, cell: float) -> np.ndarray:
    """One point (the first, deterministic) per ``cell``-sized voxel."""
    keep = np.unique(np.floor(P / cell).astype(np.int64), axis=0, return_index=True)[1]
    return P[np.sort(keep)]


def fit_spheres(
    meshes: list[tuple[np.ndarray, np.ndarray]],
    k_max: int = 12,
    deltas: Sequence[float] = (0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.01, 0.012, 0.015, 0.02, 0.025, 0.03, 0.04),
    surface_spacing: float = 0.0015,
    cover_cell: float = 0.003,
    interior_spacing: float = 0.005,
    candidate_cell: float = 0.005,
):
    """Fit a sphere set covering the union of convex ``meshes`` [(vertices (V,3), faces (F,3))].

    Deterministic greedy set cover: candidate centres are interior/surface samples, each with radius
    ``d + delta`` where ``d`` is its distance to the nearest surface sample (an inscribed ball grown by
    ``delta``, so it protrudes about ``delta`` beyond the solid). The smallest ``delta`` whose cover of
    a ``cover_cell``-downsampled cloud needs at most ``k_max`` spheres wins. Final radii come from the
    *dense* cloud (surface samples every ``surface_spacing`` + interior grid): each sample is owned by
    the sphere it is deepest in and every radius grows/shrinks to its farthest owned sample, plus
    ``surface_spacing`` so the continuous surface between samples is covered too.

    Returns ``(centers (K,3), radii (K,), info dict)``.
    """
    surf = []
    inner = []
    for V, F in meshes:
        surf.extend(sample_triangles(V[F], surface_spacing))
        surf.append(V)
        inner.append(_hull_interior_grid(V, interior_spacing))
    S = _voxel_downsample(np.concatenate(surf), surface_spacing / 2)  # drop exact/near duplicates
    I = np.concatenate(inner) if inner else np.zeros((0, 3))
    dense = np.concatenate([S, I])
    Pc = np.concatenate([_voxel_downsample(S, cover_cell), _voxel_downsample(I, cover_cell)]) if len(I) else _voxel_downsample(S, cover_cell)
    cand = np.concatenate([_voxel_downsample(I, candidate_cell) if len(I) else np.zeros((0, 3)), _voxel_downsample(S, candidate_cell)])
    d_surf = cKDTree(S).query(cand)[0]
    result = None
    for delta in deltas:
        chosen = _greedy_cover(Pc, cand, d_surf + delta)
        if chosen is not None and len(chosen) <= k_max:
            result = (delta, chosen)
            break
    if result is None:  # budget too small for every delta: take the largest one
        delta = deltas[-1]
        result = (delta, _greedy_cover(Pc, cand, d_surf + delta))
    delta, chosen = result
    C = cand[chosen]
    R0 = d_surf[chosen] + delta
    # every dense sample is owned by the sphere it is (relatively) deepest in
    D = np.linalg.norm(dense[:, None, :] - C[None], axis=2)
    own = np.argmin(D / R0[None], axis=1)
    R = np.array([D[own == j, j].max() if np.any(own == j) else 0.0 for j in range(len(C))])
    ok = R > 0
    C, R = C[ok], R[ok] + surface_spacing
    prot = float(np.max(R - d_surf[np.asarray(chosen)][ok]))
    return C, R, {"k": int(len(C)), "delta_m": float(delta), "protrusion_m": prot, "n_samples": int(len(dense))}


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class JointInfo:
    """One URDF joint of the tree. ``source`` says where its value comes from."""

    name: str
    type: str  # revolute | continuous | prismatic | fixed
    parent: int  # link index
    child: int  # link index
    origin: np.ndarray  # 4x4 parent link -> joint frame at zero
    axis: np.ndarray  # unit (3,) in the joint (= child link) frame
    arm_index: int  # 0..5 for joint1..joint6, -1 otherwise
    finger_mult: float  # value = finger_mult * finger_q + finger_offset (finger joints)
    finger_offset: float


class ArmModel:
    """One OpenYAM arm placed at ``base_pose`` (pose of ``link0`` in ``world``).

    Attributes
        link_names: links in topological order (root ``link0`` first).
        sphere_centers_local (N,3), sphere_radii (N,), sphere_link (N,): collision spheres in their
            link frames; ``sphere_link`` indexes ``link_names``.
        sphere_fit_info: per-link fit report (``k``, ``protrusion_m``).
    """

    def __init__(self, urdf_path: str | Path, base_pose: Pose | None = None, name: str = "arm", *, cache_dir: Path | None = None):
        self.urdf_path = Path(urdf_path).resolve()
        self.name = name
        self.base_pose = base_pose if base_pose is not None else Pose.identity()
        self.base_T = self.base_pose.matrix
        self._parse(self.urdf_path.read_text())
        self._cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
        self._load_or_fit_spheres()

    # -- parsing ----------------------------------------------------------------------------
    def _parse(self, text: str) -> None:
        root = ET.fromstring(text)
        links = {l.attrib["name"]: l for l in root.findall("link")}
        jels = root.findall("joint")
        if "link0" not in links:
            raise ValueError("URDF has no link0")
        # topological order from link0 (other roots, if any, are ignored)
        order = ["link0"]
        by_parent: dict[str, list[ET.Element]] = {}
        for j in jels:
            by_parent.setdefault(j.find("parent").attrib["link"], []).append(j)
        jorder: list[ET.Element] = []
        stack = ["link0"]
        while stack:
            p = stack.pop(0)
            for j in by_parent.get(p, []):
                c = j.find("child").attrib["link"]
                order.append(c)
                jorder.append(j)
                stack.append(c)
        self.link_names: list[str] = order
        self.link_index = {n: i for i, n in enumerate(order)}
        self.joints: list[JointInfo] = []
        for j in jorder:
            name = j.attrib["name"]
            jt = j.attrib["type"]
            ax = j.find("axis")
            axis = np.array(_floats(ax.attrib.get("xyz") if ax is not None else None, "1 0 0"))
            axis = axis / np.linalg.norm(axis)
            arm_index = ARM_JOINTS.index(name) if name in ARM_JOINTS else -1
            fm, fo = 0.0, 0.0
            mim = j.find("mimic")
            if name == FINGER_JOINT:
                fm = 1.0
            elif mim is not None:
                src = mim.attrib["joint"]
                mult = float(mim.attrib.get("multiplier", "1"))
                off = float(mim.attrib.get("offset", "0"))
                if src == FINGER_JOINT:
                    fm, fo = mult, off
                elif src in ARM_JOINTS:
                    raise NotImplementedError("mimic of an arm joint")
            if jt != "fixed" and arm_index < 0 and fm == 0.0 and fo == 0.0 and name != FINGER_JOINT:
                raise ValueError(f"unsupported free joint {name!r}")
            self.joints.append(
                JointInfo(
                    name=name,
                    type=jt,
                    parent=self.link_index[j.find("parent").attrib["link"]],
                    child=self.link_index[j.find("child").attrib["link"]],
                    origin=_xml_origin(j),
                    axis=axis,
                    arm_index=arm_index,
                    finger_mult=fm,
                    finger_offset=fo,
                )
            )
        self.parent_joint = {jt.child: k for k, jt in enumerate(self.joints)}
        # inertials
        L = len(order)
        self.link_mass = np.zeros(L)
        self.link_com = np.zeros((L, 3))
        self.collision: dict[str, list[tuple[Path, np.ndarray, np.ndarray]]] = {}
        base_dir = self.urdf_path.parent
        for n, el in links.items():
            if n not in self.link_index:
                continue
            i = self.link_index[n]
            ine = el.find("inertial")
            if ine is not None:
                m = ine.find("mass")
                self.link_mass[i] = float(m.attrib["value"]) if m is not None else 0.0
                self.link_com[i] = _xml_origin(ine)[:3, 3]
            for c in el.findall("collision"):
                g = c.find("geometry")
                mesh = None if g is None else g.find("mesh")
                if mesh is None:
                    continue  # only mesh collision geometry is used by the OpenYAM URDF
                scale = np.array(_floats(mesh.attrib.get("scale"), "1 1 1"))
                self.collision.setdefault(n, []).append(((base_dir / mesh.attrib["filename"]).resolve(), _xml_origin(c), scale))
        # descendants of each arm joint's child link (for gravity torques)
        self.arm_joint_ids = [next(k for k, jt in enumerate(self.joints) if jt.name == jn) for jn in ARM_JOINTS]
        desc = {}
        for k in reversed(range(len(self.joints))):
            c = self.joints[k].child
            s = {c}
            for k2, j2 in enumerate(self.joints):
                if j2.parent == c:
                    s |= desc[k2]
            desc[k] = s
        self._subtree = [np.array(sorted(desc[k])) for k in self.arm_joint_ids]
        self.tcp_index = self.link_index.get("hand_tcp", L - 1)

    # -- forward kinematics -------------------------------------------------------------------
    def link_transforms(self, Q: np.ndarray, finger_q: float | np.ndarray = 0.0, *, world: bool = True) -> np.ndarray:
        """(M, L, 4, 4) link frames for configurations ``Q`` (M,6) (or (6,) -> (L,4,4)).

        ``finger_q`` is a scalar or (M,) per-finger travel. ``world=False`` returns frames in ``link0``.
        """
        Q = np.asarray(Q, dtype=np.float64)
        single = Q.ndim == 1
        Q = Q.reshape(-1, 6)
        M = Q.shape[0]
        fq = np.broadcast_to(np.asarray(finger_q, dtype=np.float64), (M,))
        T = np.empty((M, len(self.link_names), 4, 4))
        T[:, 0] = self.base_T if world else np.eye(4)
        for jt in self.joints:
            Tp = T[:, jt.parent] @ jt.origin
            if jt.type in ("revolute", "continuous"):
                qv = Q[:, jt.arm_index] if jt.arm_index >= 0 else jt.finger_mult * fq + jt.finger_offset
                R = _rodrigues_batch(jt.axis, qv)
                Tc = Tp.copy()
                Tc[:, :3, :3] = Tp[:, :3, :3] @ R
            elif jt.type == "prismatic":
                qv = Q[:, jt.arm_index] if jt.arm_index >= 0 else jt.finger_mult * fq + jt.finger_offset
                Tc = Tp.copy()
                Tc[:, :3, 3] = Tp[:, :3, 3] + (Tp[:, :3, :3] @ jt.axis)[:, :] * qv[:, None]
            else:
                Tc = Tp
            T[:, jt.child] = Tc
        return T[0] if single else T

    def fk(self, q: Sequence[float], finger_q: float = 0.0) -> dict[str, np.ndarray]:
        """``{link name: 4x4 transform in world}`` for one configuration."""
        T = self.link_transforms(np.asarray(q, dtype=np.float64).reshape(6), finger_q)
        return {n: T[i] for i, n in enumerate(self.link_names)}

    def tcp_pose(self, q: Sequence[float]) -> Pose:
        """``hand_tcp`` pose in world."""
        return Pose.from_matrix(self.link_transforms(np.asarray(q, dtype=np.float64).reshape(6))[self.tcp_index])

    # -- collision spheres --------------------------------------------------------------------
    def _fit_key(self) -> str:
        h = hashlib.sha256()
        h.update(self.urdf_path.read_bytes())
        for n in sorted(self.collision):
            for path, _, _ in self.collision[n]:
                h.update(path.name.encode())
                h.update(path.read_bytes())
        h.update(json.dumps([SPHERE_FIT_VERSION, _FIT_BUDGET, _FIT_DEFAULT], sort_keys=True).encode())
        return h.hexdigest()[:16]

    def collision_meshes(self, link: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """URDF collision meshes of ``link`` as ``[(vertices in link frame (V,3), faces (F,3))]``."""
        import trimesh

        out = []
        for path, T, scale in self.collision.get(link, []):
            m = trimesh.load(str(path), force="mesh", process=False)
            V = np.asarray(m.vertices, dtype=np.float64) * scale
            V = V @ T[:3, :3].T + T[:3, 3]
            out.append((V, np.asarray(m.faces, dtype=np.int64)))
        return out

    def _load_or_fit_spheres(self) -> None:
        key = self._fit_key()
        self.sphere_cache_path = self._cache_dir / f"spheres_{key}.json"
        data = None
        if self.sphere_cache_path.exists():
            try:
                data = json.loads(self.sphere_cache_path.read_text())
            except Exception:
                data = None
        if data is None:
            data = {"version": SPHERE_FIT_VERSION, "urdf": self.urdf_path.name, "links": {}}
            for n in self.link_names:
                meshes = self.collision_meshes(n)
                if not meshes:
                    continue
                C, R, info = fit_spheres(meshes, k_max=_FIT_BUDGET.get(n, _FIT_DEFAULT))
                data["links"][n] = {"centers": np.round(C, 6).tolist(), "radii": np.round(R + 5e-7, 6).tolist(), **info}
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self.sphere_cache_path.write_text(json.dumps(data, indent=1))
        cs, rs, ls = [], [], []
        self.sphere_fit_info = {}
        for n, d in data["links"].items():
            if n not in self.link_index:
                continue
            cs.append(np.asarray(d["centers"], dtype=np.float64).reshape(-1, 3))
            rs.append(np.asarray(d["radii"], dtype=np.float64))
            ls.append(np.full(len(d["radii"]), self.link_index[n]))
            self.sphere_fit_info[n] = {"k": d["k"], "protrusion_m": d["protrusion_m"], "max_radius_m": float(max(d["radii"]))}
        self.sphere_centers_local = np.concatenate(cs)
        self.sphere_radii = np.concatenate(rs)
        self.sphere_link = np.concatenate(ls).astype(np.int64)

    @property
    def n_spheres(self) -> int:
        return int(len(self.sphere_radii))

    def spheres_world_batch(self, Q: np.ndarray, finger_q: float | np.ndarray = 0.0, T: np.ndarray | None = None) -> np.ndarray:
        """(M, N, 3) sphere centres in world for configurations ``Q`` (M,6). Radii: ``sphere_radii``."""
        if T is None:
            T = self.link_transforms(np.asarray(Q, dtype=np.float64).reshape(-1, 6), finger_q)
        Ts = T[:, self.sphere_link]  # (M,N,4,4)
        return np.einsum("mnij,nj->mni", Ts[:, :, :3, :3], self.sphere_centers_local) + Ts[:, :, :3, 3]

    def spheres_world(self, q: Sequence[float], finger_q: float = 0.0):
        """``(centers (N,3), radii (N,), link_index (N,))`` in world for one configuration."""
        c = self.spheres_world_batch(np.asarray(q, dtype=np.float64).reshape(1, 6), finger_q)[0]
        return c, self.sphere_radii.copy(), self.sphere_link.copy()

    # -- statics ------------------------------------------------------------------------------
    def potential_energy(self, q: Sequence[float], g: Sequence[float] = (0.0, 0.0, -9.81), finger_q: float = 0.0, payload_mass: float = 0.0, payload_offset_tcp: Sequence[float] = (0.0, 0.0, 0.0)) -> float:
        """Gravitational potential energy (J) of the moving links (+ payload), up to a constant."""
        T = self.link_transforms(np.asarray(q, dtype=np.float64).reshape(6), finger_q)
        g = np.asarray(g, dtype=np.float64)
        c = np.einsum("lij,lj->li", T[:, :3, :3], self.link_com) + T[:, :3, 3]
        V = -float(np.sum(self.link_mass * (c @ g)))
        if payload_mass:
            p = T[self.tcp_index, :3, :3] @ np.asarray(payload_offset_tcp, dtype=np.float64) + T[self.tcp_index, :3, 3]
            V -= payload_mass * float(p @ g)
        return V

    def gravity_torques(
        self,
        q: Sequence[float],
        g: Sequence[float] = (0.0, 0.0, -9.81),
        payload_mass: float = 0.0,
        payload_offset_tcp: Sequence[float] = (0.0, 0.0, 0.0),
        finger_q: float = 0.0,
    ) -> np.ndarray:
        """(6,) static torques (N m) joint1..6 must apply to hold the arm at ``q`` against gravity.

        ``tau = dV/dq`` (V = potential energy), i.e. the torque the motor applies, the same sign as
        PhysX / Isaac gravity compensation. Includes every link below each joint (hand and both
        fingers at ``finger_q``) plus an optional point ``payload_mass`` (kg) rigidly attached at
        ``payload_offset_tcp`` (m, in the ``hand_tcp`` frame). ``g`` is in world.
        """
        T = self.link_transforms(np.asarray(q, dtype=np.float64).reshape(6), finger_q)
        g = np.asarray(g, dtype=np.float64)
        com = np.einsum("lij,lj->li", T[:, :3, :3], self.link_com) + T[:, :3, 3]
        pay = T[self.tcp_index, :3, :3] @ np.asarray(payload_offset_tcp, dtype=np.float64) + T[self.tcp_index, :3, 3]
        tau = np.zeros(6)
        for i, k in enumerate(self.arm_joint_ids):
            jt = self.joints[k]
            Tj = T[jt.child]
            z = Tj[:3, :3] @ jt.axis
            p = Tj[:3, 3]
            sub = self._subtree[i]
            r = com[sub] - p
            if jt.type == "prismatic":
                f = -np.sum(self.link_mass[sub]) * (z @ g)
            else:
                f = float(np.sum(self.link_mass[sub] * (np.cross(z, r) @ (-g))))
            if payload_mass:
                f += payload_mass * (np.cross(z, pay - p) @ (-g) if jt.type != "prismatic" else -(z @ g))
            tau[i] = f
        return tau
