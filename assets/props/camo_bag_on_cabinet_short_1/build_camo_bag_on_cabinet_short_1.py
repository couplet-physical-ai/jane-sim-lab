#!/usr/bin/env python3
"""Soft camouflage-pattern bag / jacket bundle (khaki, green, blue) on the north half of cabinet_short_1 (scan: x
-3.0..-2.6, y 2.15..2.52, top z ~1.20). Static (soft)."""
import json
import math
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import propkit  # noqa: E402
from propkit import (Prop, box, combine, cylinder, extrude, lathe, move, rotate, rounded_box,  # noqa: E402,F401
                     torus_arc, tube_path)

# west clutter file: new clutter records + envelope patches (used until lab-world merges them into the inventory)
_CL = json.loads((REPO / "docs/equipment/clutter/west.json").read_text())
_inv0 = propkit.inventory


def _inv():
    d = _inv0()
    for r in _CL.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (_CL.get("patch") or {}).items():
        if k in d:
            d[k] = {**d[k], **{f: v for f, v in pt.items() if f != "notes"}}
    return d


propkit.inventory = _inv
_placed0 = propkit.placed_pose
_MINE = {r["id"] for r in _CL.get("items", [])} | set(_CL.get("patch") or {})


def _placed(item):
    """my clutter/patched items: the clutter-file pose (build_lab re-snaps z later; snapping only moves z)"""
    if item["id"] in _MINE:
        pp = _placed0(item)
        out = dict(item["pose"])
        if abs(pp.get("x", 1e9) - out["x"]) < 1e-4 and abs(pp.get("y", 1e9) - out["y"]) < 1e-4:
            out["z"] = pp["z"]
        return out
    return _placed0(item)


propkit.placed_pose = _placed


def soft_bag(size, centre=(0, 0), z0=0.0, r=0.04, seed=0, amp=0.006, sag=0.25):
    """A soft filled bag / pillow: a rounded box, subdivided, with a puffy top, slumped sides and random wrinkles."""
    sx, sy, sz = size
    m = rounded_box((sx, sy, sz), r, z0=0.0, segments=3).subdivide_to_size(0.02)
    v = m.vertices.copy()
    rng = np.random.default_rng(seed)
    u, w = v[:, 0] / (sx / 2), v[:, 1] / (sy / 2)
    top = v[:, 2] / sz
    v[:, 2] *= 1 - sag * (u ** 2 + w ** 2) / 2 * top                 # the top sags toward the edges (pillow)
    wr = np.zeros(len(v))
    for _ in range(14):        # soft random lumps/folds (sum of gaussians), no regular stripes
        c0 = rng.uniform(-0.5, 0.5, 3) * [sx, sy, sz] + [0, 0, sz / 2]
        s = rng.uniform(0.03, 0.07)
        wr += rng.uniform(-1, 1) * np.exp(-np.sum((v - c0) ** 2, axis=1) / (2 * s * s))
    wr *= amp * 1.5
    n = m.vertex_normals
    # cleanup 2026-11-12 (review: back faces): the wrinkle offset along the hull's vertex normals folded the tiny
    # corner slivers of the sphere hull inside out (60-350 inverted faces per bag, seen as back faces / dark dashes on
    # camera). Relax the folded and creased (> 35 deg) spots locally (Laplacian, the flat bottom stays on z = 0)
    # until none is left; the rest of the wrinkles are untouched.
    v = v + n * (wr * (v[:, 2] > 0.01))[:, None]
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    ref = m.face_normals
    nb = [np.asarray(list(x)) for x in m.vertex_neighbors]
    for _ in range(60):
        T = trimesh.Trimesh(v, m.faces, process=False)
        bad = np.einsum("ij,ij->i", T.face_normals, ref) < 0.3
        bad[T.face_adjacency[np.degrees(T.face_adjacency_angles) > 35].ravel()] = True
        if not bad.any():
            break
        idx = np.unique(m.faces[bad])
        idx = np.unique(np.concatenate([idx] + [nb[i] for i in idx]))
        idx = idx[v[idx, 2] > 1e-6]
        v[idx] = np.array([v[nb[i]].mean(0) for i in idx])
    m.vertices = v
    m.apply_translation([centre[0], centre[1], z0])
    return m

p = Prop("camo_bag_on_cabinet_short_1")
sx, sy, sz = p.size
bag = soft_bag((sx - 0.02, sy - 0.02, sz - 0.01), (0, 0), 0.0, r=0.05, seed=11, amp=0.008, sag=0.35)


def scan_height_field(item, half_x, half_y, cell=0.025):
    """Smoothed top-height field (m above the item's base) of the scan over the item's footprint (yaw 0)."""
    import scanview
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter
    V = scanview.load_scan()[0]
    pz = propkit.placed_pose(item)
    q = V[(np.abs(V[:, 0] - pz["x"]) < half_x) & (np.abs(V[:, 1] - pz["y"]) < half_y) & (V[:, 2] > pz["z"] - 0.01)
          & (V[:, 2] < pz["z"] + 0.30)]
    gx = np.arange(-half_x, half_x + 1e-9, cell)
    gy = np.arange(-half_y, half_y + 1e-9, cell)
    ix = np.clip(((q[:, 0] - pz["x"] + half_x) / cell).astype(int), 0, len(gx) - 1)
    iy = np.clip(((q[:, 1] - pz["y"] + half_y) / cell).astype(int), 0, len(gy) - 1)
    H = np.full((len(gx), len(gy)), np.nan)
    for a, b, z in zip(ix, iy, q[:, 2] - pz["z"]):
        H[a, b] = z if np.isnan(H[a, b]) else max(H[a, b], z)
    from scipy.ndimage import distance_transform_edt
    nn = distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True)
    H = gaussian_filter(H[tuple(nn)], 1.2)
    return RegularGridInterpolator((gx, gy), H, bounds_error=False, fill_value=None)


# cleanup 2026-11-12 (review A023, smeared bake: 53 % of the visible baked area > 6 cm from the scan): the scan bag
# is tall at the back (west, 12-14 cm) and slumps to 1-3 cm at the front, the model was a uniform 13 cm pillow, so
# its front faces baked from far-away scan surface. The top now follows the scan's smoothed height field (each
# vertex's z scaled by field / bag height, 0.25..1); footprint, pose and collider unchanged.
Hf = scan_height_field(p.item, sx / 2, sy / 2)
vb = bag.vertices.copy()
k = np.clip(Hf(vb[:, :2]) / (sz - 0.01), 0.25, 1.0)
vb[:, 2] *= k
bag.vertices = vb
p.add("bag", bag, "fabric", bake=True)
p.collide_box((sx - 0.03, sy - 0.03, sz * 0.8))
p.write(px_per_m=450, region_margin=0.02, notes="soft bag (parametric pillow); camo colours baked from the scan; static")
