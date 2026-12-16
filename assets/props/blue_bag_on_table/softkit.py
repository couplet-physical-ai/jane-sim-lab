"""softkit: soft/amorphous table clutter (sample bags, the blue bag, foam pads) as closed 'draped' meshes whose top
surface follows the scan's height above the support, tapering to the footprint outline. Shared by the centre_south
fidelity props (import with importlib from assets/props/blue_bag_on_table/softkit.py)."""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import ScanSampler, item_to_lab  # noqa: E402


def scan_height(item, xy_item, z_lo=0.002, z_hi=0.30, exclude=None):
    """Scan surface height above the item's bottom at item-frame xy points: cast rays straight down onto the scan
    faces in a window (the highest hit below z_hi; 0 where nothing is hit)."""
    T = item_to_lab(item)
    Ti = np.linalg.inv(T)
    s = ScanSampler.get()
    c = s.cent @ Ti[:3, :3].T + Ti[:3, 3]
    lo, hi = xy_item.min(0) - 0.02, xy_item.max(0) + 0.02
    m = (c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1]) & (c[:, 2] > z_lo) & \
        (c[:, 2] < z_hi)
    if exclude is not None:
        m &= ~exclude(c)
    if not m.any():
        return np.zeros(len(xy_item))
    f = s.f[m]
    V = s.v @ Ti[:3, :3].T + Ti[:3, 3]
    h = np.zeros(len(xy_item))
    P = xy_item
    for tri in V[f]:
        if tri[:, 2].max() >= z_hi or abs((tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1]) - (tri[1, 1] - tri[0, 1]) * (tri[2, 0] - tri[0, 0])) < 1e-12:
            continue
        mn, mx = tri[:, :2].min(0), tri[:, :2].max(0)
        sel = np.where((P[:, 0] >= mn[0]) & (P[:, 0] <= mx[0]) & (P[:, 1] >= mn[1]) & (P[:, 1] <= mx[1]))[0]
        if not len(sel):
            continue
        a, b, c = tri[0, :2], tri[1, :2], tri[2, :2]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        q = P[sel]
        l1 = ((b[1] - c[1]) * (q[:, 0] - c[0]) + (c[0] - b[0]) * (q[:, 1] - c[1])) / den
        l2 = ((c[1] - a[1]) * (q[:, 0] - c[0]) + (a[0] - c[0]) * (q[:, 1] - c[1])) / den
        l3 = 1 - l1 - l2
        ins = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        z = l1 * tri[0, 2] + l2 * tri[1, 2] + l3 * tri[2, 2]
        k = sel[ins]
        h[k] = np.maximum(h[k], z[ins])
    return h


def draped(item, poly, res=0.008, h_min=0.004, h_max=None, taper=0.02, z_lo=0.002, exclude=None, smooth=3,
           floor_h=None):
    """Closed mesh: flat bottom at z = 0 over the shapely `poly` (item frame), top = scan height (clipped to h_max,
    at least h_min, Laplacian-smoothed `smooth` times), tapering to h_min over `taper` metres at the outline."""
    from scipy.spatial import Delaunay
    from shapely import vectorized
    from shapely.geometry import Point
    ext = poly.exterior
    nb = max(12, int(ext.length / res))
    bpts = np.array([ext.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, nb, endpoint=False)])
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, res), np.arange(y0, y1, res), indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    inn = vectorized.contains(poly.buffer(-res * 0.6), X, Y)
    pts = np.vstack([bpts, np.c_[X[inn], Y[inn]]])
    nbd = len(bpts)
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(1)
    tri = tri[vectorized.contains(poly, cen[:, 0], cen[:, 1])]
    h = scan_height(item, pts, z_lo=z_lo, z_hi=(h_max or 0.4) + 0.03, exclude=exclude)
    if h_max is not None:
        h = np.minimum(h, h_max)
    if floor_h is not None:
        h = np.maximum(h, floor_h)
    # fill holes (no hit) from neighbours, then smooth
    import scipy.sparse as sp
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(len(pts), len(pts))).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(30):
        miss = h <= 0
        if not miss.any():
            break
        nh = A @ h
        nc = A @ (~miss).astype(float)
        fill = miss & (nc > 0)
        h[fill] = nh[fill] / nc[fill]
    for _ in range(smooth):
        h = 0.5 * h + 0.5 * (A @ h) / np.maximum(deg, 1)
    d = np.array([ext.distance(Point(q)) for q in pts])
    w = np.clip(d / max(taper, 1e-6), 0, 1)
    w = w * w * (3 - 2 * w)
    h = h_min + (np.maximum(h, h_min) - h_min) * w
    n = len(pts)
    V = np.vstack([np.c_[pts, h], np.c_[pts, np.zeros(n)]])
    F = [tri, tri[:, ::-1] + n]
    side = []
    for i in range(nbd):
        a, b = i, (i + 1) % nbd
        side += [[a, b, b + n], [a, b + n, a + n]]
    F.append(np.array(side))
    m = trimesh.Trimesh(V, np.vstack(F), process=True)
    m.fix_normals()
    return m


def ellipse(cx, cy, a, b, rot_deg=0.0, n=48):
    from shapely.geometry import Polygon
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = a * np.cos(t), b * np.sin(t)
    r = math.radians(rot_deg)
    return Polygon(np.c_[cx + x * math.cos(r) - y * math.sin(r), cy + x * math.sin(r) + y * math.cos(r)])


def rounded_rect(cx, cy, sx, sy, r=0.02, rot_deg=0.0):
    from shapely.affinity import rotate as srot
    from shapely.geometry import box as sbox
    p = sbox(cx - sx / 2 + r, cy - sy / 2 + r, cx + sx / 2 - r, cy + sy / 2 - r).buffer(r, quad_segs=6)
    return srot(p, rot_deg, origin=(cx, cy))


def load(name=__file__):
    return sys.modules[__name__]


def cell_colliders(p, mesh, poly, cell=0.03, inset=0.002, h_cap=None, max_boxes=24):
    """Compound collider for a draped mesh: grid cells fully inside `poly` (item frame), merged along x runs, each
    as tall as the mesh's 90th-percentile top height inside it. Disjoint polygons give disjoint colliders."""
    from shapely.geometry import box as sbox
    x0, y0, x1, y1 = poly.bounds
    v = mesh.vertices
    top = v[v[:, 2] > 1e-4]
    rows = []
    for y in np.arange(y0, y1, cell):
        run = None
        for x in np.arange(x0, x1, cell):
            c = sbox(x, y, x + cell, y + cell)
            ok = poly.contains(c)
            if ok:
                sel = top[(top[:, 0] >= x) & (top[:, 0] < x + cell) & (top[:, 1] >= y) & (top[:, 1] < y + cell)]
                h = float(np.percentile(sel[:, 2], 90)) if len(sel) else 0.0
                if h_cap:
                    h = min(h, h_cap)
            if ok and h > 0.003:
                run = [x, x + cell, y, h] if run is None else [run[0], x + cell, y, max(run[3], h)]
            elif run is not None:
                rows.append(run)
                run = None
        if run is not None:
            rows.append(run)
    rows.sort(key=lambda r: -(r[1] - r[0]))
    for xa, xb, y, h in rows[:max_boxes]:
        p.collide_box(((xb - xa) - 2 * inset, cell - 2 * inset, h), centre=((xa + xb) / 2, y + cell / 2, h / 2))
    return len(rows[:max_boxes])
