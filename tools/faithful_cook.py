#!/usr/bin/env python3
"""faithful_cook: convex-hull colliders that PhysX cooks smaller than authored, re-authored so the cooked shape = authored.

Why (lineage-12 world change; read-backs jane-hegemon l12-world/cookfix.md). Isaac's convex cooking (omni.physx 110.4,
PhysX quickhull, GPU-compatible hulls) only ever cooks INSIDE the authored hull, in two ways:
  1. an absolute ~0.7 mm plane tolerance: hull points that close to the hull are dropped, so small and thin pieces
     shrink (a 17 mm thermometer body -25 %, 22 mm handles -3 %, 2 mm plates -7 %);
  2. at most 64 polygons per cooked hull: a dense hull (a 56-point bead, a 262-point container) cooks to 64 polygons
     and loses volume at any scale (hullVertexLimit does not help; the vertex limit is not what binds).
Fix, per collider, only where the as-is cooked volume is more than 1 % short (measured):
  - x100: points authored 100x larger about their centroid with ops translate(c) . scale(0.01) appended (same shape,
    same place; PhysX cooks at 100x size, so its tolerance becomes ~7 um);
  - if the x100 hull still cooks more than 1 % short: split it by planes into 2**depth convex pieces that tile the
    authored hull exactly (<name>_s1.. siblings, copies of its spec), the smallest depth (<= 3) whose cooked total is
    within 0.5 % (the same rule as openyam-bench assets/openyam/tools/cook_split.py, which this mirrors).
Geometry only: no limit, clamp, friction or mass change (bodies whose mass comes from their colliders' volume would move
with the corrected volume; the probe records every body's PhysX mass before / after).

  python tools/faithful_cook.py probe --out tools/faithful_cook.json     # Isaac box: measures, writes the table
  python tools/faithful_cook.py probe --check                            # Isaac box: measured truth only, exit 1
                                                                          # if any collider cooks > 1 % short
  python tools/faithful_cook.py write --table tools/faithful_cook.json   # any pxr: edits the source layers in place
                                                                          # (idempotent)

The asset builders apply the table themselves (jh-l12-cookguard): eqkit.Asset and propkit.Prop register their layer
(register()), and when the builder process ends finalize() runs fix_layer() on every layer it wrote, so a regenerated
layer comes out identical to the committed fixed one. The table keys every measured collider by layer + spec + the
sha256 of its authored (x1) points: a collider whose points changed since the probe gets x100 + its stale split depth
PROVISIONALLY (customData exowatt:cook "PROVISIONAL (unmeasured) ...") and tools/cookcheck.py judges every piece with its
predictor at the cook scale until the probe re-measures it; a new collider is judged by the predictor as authored.
Re-measuring: rebuild the layers with FAITHFUL_COOK=off (the builders then write x1), `probe` on an Isaac box, `write`.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGE = REPO / "scenes/stage/physical_ai_lab_stage.usda"
TABLE = REPO / "tools/faithful_cook.json"
COOK_SCALE = 100.0
THRESHOLD_PCT = 1.0
TARGET_PCT = 0.5
MAX_DEPTH = 3
OP_C, OP_S = "xformOp:translate:cookCentroid", "xformOp:scale:cookScale"


def points_sha256(points) -> str:
    """sha256 of a collider's points as float32 little-endian (n, 3): the key of a measured geometry."""
    import hashlib

    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(points, dtype="<f4").reshape(-1, 3)).tobytes()).hexdigest()


def load_table(table: Path | None = None) -> dict:
    return json.loads(Path(table or TABLE).read_text())


def spec_ops(spec) -> list:
    oo = spec.attributes.get("xformOpOrder") if spec is not None else None
    return [str(x) for x in (oo.default or [])] if oo is not None else []


def layer_colliders(lay) -> list:
    """[(spec path, approximation)] of every Mesh spec in an Sdf layer that holds points and whose same-prim opinions in
    this layer (the spec itself, an `over` outside its variant, ...) apply PhysicsCollisionAPI. Variants included."""
    from pxr import Sdf

    paths: list = []
    lay.Traverse(Sdf.Path.absoluteRootPath,
                 lambda p: paths.append(p) if (p.IsPrimPath() or p.IsPrimVariantSelectionPath()) else None)
    by: dict = {}
    for p in paths:
        s = lay.GetPrimAtPath(p)
        if s is not None and hasattr(s, "attributes"):
            by.setdefault(p.StripAllVariantSelections(), []).append(s)
    out = []
    for _, ss in by.items():
        apis, apx = set(), None
        for s in ss:
            if s.HasInfo("apiSchemas"):
                li = s.GetInfo("apiSchemas")
                apis |= set(li.prependedItems) | set(li.explicitItems) | set(li.appendedItems) | set(li.addedItems)
            a = s.attributes.get("physics:approximation")
            if a is not None and a.default is not None:
                apx = str(a.default)
        if "PhysicsCollisionAPI" not in apis:
            continue
        for s in ss:
            if "points" in s.attributes and s.attributes["points"].default is not None:
                out.append((s.path, apx))
    return out


# ---------------------------------------------------------------- geometry (numpy / scipy)
def split_depth(P, depth: int) -> list:
    """2**depth convex pieces tiling hull(P): each cut through the piece's hull-vertex centroid, normal to its longest
    principal axis; a piece = the hull vertices on its side + the hull edges' crossings of the plane (= hull(P) cut by
    half-spaces). Deterministic. Same as openyam-bench tools/cook_split.py split_depth."""
    import numpy as np
    from scipy.spatial import ConvexHull

    out, todo = [], [(np.asarray(P, dtype=np.float64), 0)]
    while todo:
        Q, d = todo.pop()
        h = ConvexHull(Q)
        if d >= depth:
            out.append(Q[h.vertices])
            continue
        V = Q[h.vertices]
        c = V.mean(axis=0)
        w, U = np.linalg.eigh(np.cov((V - c).T))
        n = U[:, int(np.argmax(w))]
        s = (Q - c) @ n
        X = []
        for tri in h.simplices:
            for i, k in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if s[i] * s[k] < 0:
                    t = s[i] / (s[i] - s[k])
                    X.append(Q[i] + t * (Q[k] - Q[i]))
        X = np.unique(np.round(np.array(X), 12), axis=0)
        hv = h.vertices
        todo += [(np.vstack([Q[hv][s[hv] > 0], X]), d + 1), (np.vstack([Q[hv][s[hv] < 0], X]), d + 1)]
    vol = ConvexHull(P).volume
    got = sum(ConvexHull(q).volume for q in out)
    if abs(got - vol) > 1e-6 * vol:   # the pieces must tile the hull (float64 qhull; thin plates carry more rounding)
        raise ValueError(f"split_depth: pieces {got} vs hull {vol}")
    return out


def piece_x100(Q):
    """(centroid c, x100 float32 points) of a split piece exactly as write authors it."""
    import numpy as np

    V, _ = hull_triangles(Q)
    c = V.mean(axis=0)
    return c, ((V - c) * COOK_SCALE).astype(np.float32)


def order_pieces(pieces: list, recorded: list) -> tuple[list, bool]:
    """The split pieces in the order the table records (piece k = <name> / <name>_sk as committed): by the sha256 of
    their x100 points, else by the nearest recorded centroid. The halves' order follows the sign of an eigenvector,
    which another machine's LAPACK may flip (the committed layers were written on another architecture). Returns
    (pieces, every piece matched its recorded points exactly)."""
    import numpy as np

    if len(recorded) != len(pieces):
        return pieces, False
    info = [piece_x100(Q) for Q in pieces]
    sha = [points_sha256(X) for _, X in info]
    out: list = [None] * len(pieces)
    left = set(range(len(pieces)))
    exact = True
    for k, r in enumerate(recorded):
        hit = [i for i in left if sha[i] == r.get("sha256")]
        if hit:
            out[k] = hit[0]
            left.discard(hit[0])
    for k, r in enumerate(recorded):
        if out[k] is None:
            exact = False
            i = min(left, key=lambda j: float(np.linalg.norm(info[j][0] - np.asarray(r["centroid"], dtype=np.float64))))
            out[k] = i
            left.discard(i)
    return [pieces[i] for i in out], exact


def hull_triangles(Q):
    import numpy as np
    from scipy.spatial import ConvexHull

    h = ConvexHull(Q)
    V = Q[h.vertices]
    idx = {int(v): i for i, v in enumerate(h.vertices)}
    tris = []
    for tri, e in zip(h.simplices, h.equations):
        a, b, c = (int(x) for x in tri)
        if np.dot(np.cross(Q[b] - Q[a], Q[c] - Q[a]), e[:3]) < 0:
            b, c = c, b
        tris += [idx[a], idx[b], idx[c]]
    return V, tris


# ---------------------------------------------------------------- write (pxr only)
PROVISIONAL = "PROVISIONAL (unmeasured)"


def hull_volume(P) -> float:
    from scipy.spatial import ConvexHull
    return float(ConvexHull(P).volume)


def fix_layer(rel: str, entries: list, *, reload: bool = False, root: Path | None = None) -> dict:
    """Apply the table's entries for one layer (`rel`, relative to the lab root), in table order; save if anything
    changed. An entry whose spec holds exactly the measured points (sha256) gets x100 (+ its split); one already fixed is
    left as it is (idempotent); one whose points changed since the probe gets x100 + its stale split depth PROVISIONALLY:
    marked (customData exowatt:cook "PROVISIONAL (unmeasured) ...", cook_depth, cook_hull_volume) and listed under
    `changed` (tools/cookcheck.py judges every piece with its predictor at the cook scale; re-probe on Isaac).
    Returns {layer, fixed, already, changed, missing, inexact, saved}."""
    import numpy as np
    from pxr import Gf, Sdf, Vt

    root = Path(root or REPO)
    lay = Sdf.Layer.FindOrOpen(str(root / rel))
    if reload:
        lay.Reload(True)
    res = {"layer": rel, "fixed": [], "already": [], "changed": [], "missing": [], "inexact": [], "saved": False}
    for e in entries:
        sp = lay.GetPrimAtPath(e["spec"])
        if sp is None:
            res["missing"].append(e["spec"])
            continue
        order = sp.attributes.get("xformOpOrder")
        if order is not None and OP_S in list(order.default or []):
            res["already"].append(e["spec"])
            continue   # already done (idempotent)
        pts_spec = sp.attributes["points"]
        P = np.array(pts_spec.default, dtype=np.float64)
        sha1 = points_sha256(pts_spec.default)
        stale = bool(e.get("points_sha256")) and sha1 != e["points_sha256"]
        pieces = split_depth(P, int(e["depth"])) if int(e["depth"]) > 0 else [P]
        if stale:   # points changed since the probe: fixed PROVISIONALLY (x100 + the stale split depth, which can only
            # cook closer to authored than as-is), marked, and judged piece by piece by tools/cookcheck.py's predictor at
            # the cook scale (it fails the layer if any piece may still cook > 1 % short) until the probe re-measures it
            res["changed"].append(e["spec"])
        elif len(pieces) > 1 and e.get("pieces"):
            pieces, exact = order_pieces(pieces, e["pieces"])
            if not exact:
                res["inexact"].append(e["spec"])
        targets = [sp]
        # the other opinions this layer holds on the same prim (e.g. an `over` outside the variant that applies
        # CollisionAPI / purpose / bindings): each piece gets a copy of every one, so a piece composes like the original
        same = []
        key = sp.path.StripAllVariantSelections()

        def sels(path):
            return {pf.GetVariantSelection() for pf in path.GetPrefixes() if pf.IsPrimVariantSelectionPath()}
        mine = sels(sp.path)
        lay.Traverse(Sdf.Path.absoluteRootPath,
                     lambda p_: same.append(p_) if p_.IsPrimPath() and not p_.IsPrimVariantSelectionPath() and p_ != sp.path
                     and p_.StripAllVariantSelections() == key and sels(p_) <= mine and lay.GetPrimAtPath(p_) is not None else None)
        for p_ in same:
            bad = {"points", "faceVertexIndices", "faceVertexCounts", "xformOpOrder"} & set(lay.GetPrimAtPath(p_).attributes.keys())
            assert not bad, (e["layer"], str(p_), bad)
        for k in range(1, len(pieces)):
            for src_path in [sp.path] + same:
                dst = src_path.GetParentPath().AppendChild(f"{sp.name}_s{k}")
                assert lay.GetPrimAtPath(dst) is None, dst
                assert Sdf.CopySpec(lay, src_path, lay, dst)
            targets.append(lay.GetPrimAtPath(sp.path.GetParentPath().AppendChild(f"{sp.name}_s{k}")))
        for k, (q, Q) in enumerate(zip(targets, pieces)):
            if len(pieces) > 1:
                V, tris = hull_triangles(Q)
                q.attributes["faceVertexCounts"].default = Vt.IntArray([3] * (len(tris) // 3))
                q.attributes["faceVertexIndices"].default = Vt.IntArray(tris)
                for nm in ("normals", "primvars:normals", "primvars:st"):
                    if nm in q.attributes:
                        q.RemoveProperty(q.attributes[nm])
            else:
                V = Q
            c = V.mean(axis=0)
            X = ((V - c) * COOK_SCALE).astype(np.float32)
            q.attributes["points"].default = Vt.Vec3fArray.FromNumpy(X)
            if "extent" in q.attributes:
                q.attributes["extent"].default = Vt.Vec3fArray([Gf.Vec3f(*X.min(axis=0).tolist()), Gf.Vec3f(*X.max(axis=0).tolist())])
            else:
                ex = Sdf.AttributeSpec(q, "extent", Sdf.ValueTypeNames.Float3Array)
                ex.default = Vt.Vec3fArray([Gf.Vec3f(*X.min(axis=0).tolist()), Gf.Vec3f(*X.max(axis=0).tolist())])
            a1 = Sdf.AttributeSpec(q, OP_C, Sdf.ValueTypeNames.Double3)
            a1.default = Gf.Vec3d(*[float(v) for v in c])
            a2 = Sdf.AttributeSpec(q, OP_S, Sdf.ValueTypeNames.Double3)
            a2.default = Gf.Vec3d(1.0 / COOK_SCALE, 1.0 / COOK_SCALE, 1.0 / COOK_SCALE)
            oo = q.attributes.get("xformOpOrder")
            if oo is None:
                oo = Sdf.AttributeSpec(q, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform)
                oo.default = Vt.TokenArray([OP_C, OP_S])
            else:
                oo.default = Vt.TokenArray(list(oo.default or []) + [OP_C, OP_S])
            cd = dict(q.customData) if q.customData else {}
            ex = dict(cd.get("exowatt") or {})
            if stale:
                ex["cook"] = (f"{PROVISIONAL}: points changed since the probe measured this collider ({e['asis_pct']:+.2f} % "
                              f"as-is); x{COOK_SCALE:g} + its stale split depth {e['depth']} applied unmeasured"
                              + (f", piece {k} of {len(pieces)}" if len(pieces) > 1 else "") +
                              ". tools/cookcheck.py judges every piece with its predictor; re-run tools/faithful_cook.py "
                              "probe (Isaac) and write")
                ex["cook_depth"] = int(e["depth"])
                ex["cook_hull_volume"] = float(hull_volume(P))
                ex["cook_points_sha256"] = sha1
            else:
                ex["cook"] = (f"points x{COOK_SCALE:g} about their centroid + scale op 1/{COOK_SCALE:g} (tools/faithful_cook.py): "
                              f"cooked as-is {e['asis_pct']:+.2f} %, after {e['after_pct']:+.3f} %"
                              + (f"; piece {k} of {len(pieces)} (split depth {e['depth']})" if len(pieces) > 1 else ""))
            cd["exowatt"] = ex
            q.customData = cd
        if not stale:
            res["fixed"].append(e["spec"])
        res["saved"] = True
    if res["saved"]:
        assert lay.Save(), rel
    return res


def unmeasured_specs(rel: str, table: dict, root: Path | None = None) -> list:
    """Convex-hull collider specs of a layer the table does not cover (not listed, or listed with other points),
    unfixed: [(spec path, why)]."""
    from pxr import Sdf

    lay = Sdf.Layer.FindOrOpen(str(Path(root or REPO) / rel))
    known = {(e["layer"], e["spec"]): e.get("points_sha256") for e in table.get("fix", []) + table.get("measured", [])}
    out = []
    for path, apx in layer_colliders(lay):
        sp = lay.GetPrimAtPath(path)
        if apx != "convexHull" or OP_S in spec_ops(sp):
            continue
        k = (rel, str(path))
        if k not in known:
            out.append((str(path), "new: not in the measured table"))
        elif known[k] and points_sha256(sp.attributes["points"].default) != known[k]:
            out.append((str(path), "changed: points differ from the measured ones"))
    return out


def write(table: Path) -> int:
    T = load_table(table)
    n = 0
    for rel in sorted({e["layer"] for e in T["fix"]}):
        res = fix_layer(rel, [e for e in T["fix"] if e["layer"] == rel])
        if res["saved"]:
            n += 1
            print("[faithful_cook] wrote", rel, flush=True)
        for k, what in (("changed", "points changed since the probe: x100 + the stale split applied PROVISIONALLY "
                                    "(cookcheck judges it; re-probe)"), ("missing", "not in the layer (not fixed)"),
                        ("inexact", "fixed; this machine's split differs from the measured pieces")):
            for s in res[k]:
                print(f"[faithful_cook] {rel} {s}: {k.upper()}: {what}", flush=True)
    print("[faithful_cook] layers changed:", n, flush=True)
    return 0


# ---------------------------------------------------------------- the asset builders' save path
_PENDING: dict = {}   # layer path -> its mtime_ns when the builder registered it (None: not there yet)
_HOOKED = [False]


def register(path) -> None:
    """The asset builders' save path (eqkit.Asset and propkit.Prop call it with the layer they write): when the builder
    process ends, finalize() applies the table to that layer, after every post-save edit the builder makes to the same
    file. A layer the process did not (re)write is left alone."""
    if os.environ.get("FAITHFUL_COOK", "").lower() in ("off", "0", "no"):   # re-measuring only (probe needs x1 layers)
        print(f"[faithful_cook] FAITHFUL_COOK=off: {path} is written WITHOUT faithful cooking (tools/cookcheck.py fails "
              "it until tools/faithful_cook.py probe + write)", flush=True)
        return
    p = Path(path).resolve()
    if p in _PENDING:
        return
    try:
        _PENDING[p] = p.stat().st_mtime_ns
    except OSError:
        _PENDING[p] = None
    if not _HOOKED[0]:
        # import now: a module first imported inside an atexit callback may itself need atexit (scipy's
        # concurrent.futures: "can't register atexit after shutdown")
        import numpy  # noqa: F401, PLC0415
        import scipy.spatial  # noqa: F401, PLC0415
        from pxr import Gf, Sdf, Vt  # noqa: F401, PLC0415
        atexit.register(_finalize_at_exit)
        _HOOKED[0] = True


def _finalize_at_exit() -> None:
    try:
        finalize()
    except BaseException as e:  # noqa: BLE001 - a builder whose layer could not be cook-fixed must not exit 0
        import traceback
        traceback.print_exc()
        print(f"[faithful_cook] ERROR: faithful cooking NOT applied ({e!r}); the layer this builder wrote is unfixed "
              "(tools/cookcheck.py fails it). Fix the error and re-run the builder or tools/faithful_cook.py write",
              file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(3)


def finalize(root: Path | None = None) -> list:
    """fix_layer() on every registered layer this process wrote, and a loud line for every convex collider the table
    does not cover (new or changed geometry: tools/cookcheck.py fails the ones its predictor flags on the stage; re-run
    the probe). Returns the per-layer results."""
    root = Path(root or REPO)
    todo = []
    for p, m0 in list(_PENDING.items()):
        _PENDING.pop(p, None)
        try:
            if not p.exists() or (m0 is not None and p.stat().st_mtime_ns == m0):
                continue
            todo.append(str(p.relative_to(root)))
        except ValueError:   # outside the lab tree (a scratch out_dir): not a lab layer
            continue
    if not todo:
        return []
    T = load_table(root / "tools/faithful_cook.json")
    out = []
    for rel in todo:
        res = fix_layer(rel, [e for e in T["fix"] if e["layer"] == rel], reload=True, root=root)
        res["unmeasured"] = unmeasured_specs(rel, T, root)
        out.append(res)
        print(f"[faithful_cook] {rel}: faithful cooking applied to {len(res['fixed'])} collider(s) "
              f"({len(res['already'])} already fixed" +
              (f", {len(res['changed'])} PROVISIONALLY" if res["changed"] else "") + ")", flush=True)
        for s, why in res["unmeasured"]:
            print(f"[faithful_cook] WARNING {rel} {s}: {why}; tools/cookcheck.py judges it with its predictor (fails "
                  f"if it may cook > 1 % short); re-run tools/faithful_cook.py probe on an Isaac box", flush=True)
        for s in res["changed"]:
            print(f"[faithful_cook] WARNING {rel} {s}: points changed since the probe measured it: x100 + its stale split "
                  "depth applied PROVISIONALLY (customData exowatt:cook); tools/cookcheck.py judges every piece with its "
                  "predictor (fails if one may cook > 1 % short). To re-measure: rebuild with FAITHFUL_COOK=off, run "
                  "tools/faithful_cook.py probe on an Isaac box, then write (or rebuild)", flush=True)
        for s in res["missing"]:
            print(f"[faithful_cook] WARNING {rel} {s}: in the table but not in the layer any more", flush=True)
        for s in res["inexact"]:
            print(f"[faithful_cook] WARNING {rel} {s}: this machine's split differs from the measured pieces (recorded "
                  "sha256); same hull, tiled, not byte-identical to the measured decomposition (cookcheck reports it)",
                  flush=True)
    return out


# ---------------------------------------------------------------- probe (Isaac)
def probe(out: Path, stage_path: Path, check: bool = False) -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    import numpy as np
    import omni.kit.app
    import omni.physx
    import omni.usd
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryMode
    from pxr import Gf, PhysicsSchemaTools as PST, Sdf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    def query(ctx, bodies):
        vols, mass = {}, {}
        for bp in bodies:
            def col_fn(ci):
                vols.setdefault(str(PST.intToSdfPath(ci.path_id)), 0.0)
                vols[str(PST.intToSdfPath(ci.path_id))] += float(ci.volume)

            def rb_fn(ri, bp=bp):
                mass[bp] = float(ri.mass)
            get_physx_property_query_interface().query_prim(
                stage_id=ctx.get_stage_id(), prim_id=PST.sdfPathToInt(Sdf.Path(bp)),
                query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS, collider_fn=col_fn, rigid_body_fn=rb_fn,
                timeout_ms=60000)
        return vols, mass

    def step(ctx):
        simi = omni.physx.get_physx_simulation_interface()
        simi.attach_stage(ctx.get_stage_id())
        simi.simulate(1.0 / 480.0, 0.0)
        simi.fetch_results()

    # layer paths relative to the lab tree the stage belongs to (this checkout, or another tree's
    # scenes/stage/<stage>.usda: `probe --check --stage <tree>/scenes/stage/physical_ai_lab_stage.usda`)
    tree = REPO if str(stage_path).startswith(str(REPO) + "/") else stage_path.parents[2]

    def _rel(real) -> str:
        r = Path(real).resolve()
        try:
            return str(r.relative_to(tree.resolve()))
        except ValueError:
            return str(r)

    def body_of(p):
        b = p
        while b and b.IsValid() and not b.IsPseudoRoot():
            if b.HasAPI(UsdPhysics.RigidBodyAPI):
                return b
            b = b.GetParent()
        return None

    # 1) the composed stage as the lanes load it: every enabled convexHull collider, as-is cooked vs authored
    ctx = omni.usd.get_context()
    ctx.open_stage(str(stage_path))
    for _ in range(20):
        app.update()
    st = ctx.get_stage()
    scene_txt = None
    for sp in [p for p in st.Traverse() if p.IsA(UsdPhysics.Scene)]:
        sp.CreateAttribute("physics:gravityMagnitude", Sdf.ValueTypeNames.Float).Set(0.0)
    hulls = []
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        apx = p.GetAttribute("physics:approximation")
        if not apx or apx.Get() != "convexHull":
            continue
        stack = p.GetAttribute("points").GetPropertyStack(Usd.TimeCode.Default())
        ostack = p.GetAttribute("xformOpOrder").GetPropertyStack(Usd.TimeCode.Default()) if p.GetAttribute("xformOpOrder") else []
        src = stack[0]
        M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(p), float).T
        raw = np.array(p.GetAttribute("points").Get(), float)
        b = body_of(p)
        fixed = OP_S in [str(x) for x in (p.GetAttribute("xformOpOrder").Get() or [])] if p.GetAttribute("xformOpOrder") else False
        provisional = str(((p.GetCustomData() or {}).get("exowatt") or {}).get("cook", "")).startswith(PROVISIONAL)
        hulls.append({"path": str(p.GetPath()), "body": str(b.GetPath()) if b else None,
                      "layer": _rel(src.layer.realPath), "spec": str(src.path.GetPrimPath()),
                      "order_layers": [_rel(s.layer.realPath) for s in ostack],
                      "M": M.tolist(), "raw": raw.tolist(), "n": len(raw), "fixed": fixed, "provisional": provisional,
                      "points_sha256": points_sha256(raw),
                      "authored_volume": float(ConvexHull(raw).volume) if len(raw) >= 4 else None,
                      "authored_mm3": float(ConvexHull((M[:3, :3] @ raw.T).T).volume) * 1e9 if len(raw) >= 4 else None})
    # static ones: a kinematic body on the collider prim for the query (measurement only)
    for hh in hulls:
        if hh["body"] is None:
            q = st.GetPrimAtPath(hh["path"])
            if q.IsInstanceProxy():
                r_ = q
                while r_ and not r_.IsInstance():
                    r_ = r_.GetParent()
                r_.SetInstanceable(False)
                q = st.GetPrimAtPath(hh["path"])
            UsdPhysics.RigidBodyAPI.Apply(q).CreateKinematicEnabledAttr().Set(True)
            hh["qbody"] = hh["path"]
        else:
            hh["qbody"] = hh["body"]
    for _ in range(5):
        app.update()
    step(ctx)
    vols, mass_before = query(ctx, sorted({hh["qbody"] for hh in hulls}))
    for hh in hulls:
        v = vols.get(hh["path"])
        hh["asis_pct"] = 100.0 * (v * 1e9 - hh["authored_mm3"]) / hh["authored_mm3"] if (v and hh["authored_mm3"]) else None
    prov = sorted({f"{hh['layer']} {re.sub(r'_s[0-9]+$', '', hh['spec'])}" for hh in hulls if hh.get("provisional")})
    print("[faithful_cook] convexHull colliders", len(hulls), "losing >", THRESHOLD_PCT, "%:",
          sum(1 for hh in hulls if hh["asis_pct"] is not None and hh["asis_pct"] < -THRESHOLD_PCT), flush=True)
    old = load_table(out) if out.exists() else (load_table() if TABLE.exists() else {"fix": [], "measured": []})
    old_fix = {(e["layer"], e["spec"]): e for e in old.get("fix", [])}
    fixed_paths = {hh["path"] for hh in hulls if hh["fixed"]}
    for hh in hulls:   # a fixed split piece <name>_sK belongs to its original collider <name> (one row per original;
        hh["group"] = hh["path"]   # the lab's pieces and the robot's alike)
        if hh["fixed"]:
            m_ = re.fullmatch(r"(.*)_s(\d+)", hh["path"])
            if m_ and m_.group(1) in fixed_paths:
                hh["group"] = m_.group(1)
                base = re.sub(r"_s\d+$", "", hh["spec"])
                if (hh["layer"], base) in old_fix:
                    hh["spec"] = base
    groups: dict = {}
    for hh in hulls:
        g = groups.setdefault(hh["group"], {"auth": 0.0, "cooked": 0.0, "ok": True, "fixed": hh["fixed"]})
        v = vols.get(hh["path"])
        if not (v and hh["authored_mm3"]):
            g["ok"] = False
            continue
        g["auth"] += hh["authored_mm3"]
        g["cooked"] += v * 1e9
    short = sorted(((100.0 * (g["cooked"] - g["auth"]) / g["auth"], k) for k, g in groups.items() if g["ok"] and g["auth"] > 0
                    and 100.0 * (g["cooked"] - g["auth"]) / g["auth"] < -THRESHOLD_PCT))
    unread = [k for k, g in groups.items() if not g["ok"]]
    print(f"[faithful_cook] measured truth: {len(groups)} convex colliders (split pieces summed), {len(short)} cook more than "
          f"{THRESHOLD_PCT} % short, {len(unread)} not read back", flush=True)
    for pct, k in short[:40]:
        print(f"[faithful_cook]   SHORT {pct:+.3f} % {k}", flush=True)
    if check:   # never through app.close(): Kit's fast shutdown exits 0 and would hide the verdict
        allp = sorted((100.0 * (g["cooked"] - g["auth"]) / g["auth"], k) for k, g in groups.items() if g["ok"] and g["auth"] > 0)
        for pct, k in allp[:12]:
            print(f"[faithful_cook]   worst {pct:+.3f} % {k}", flush=True)
        for pct, k in allp:
            if any(hh["provisional"] and hh["group"] == k for hh in hulls):
                print(f"[faithful_cook]   PROVISIONAL {pct:+.3f} % {k}", flush=True)
        rc = 1 if (short or unread) else 0
        print(f"[faithful_cook] probe --check: {'FAILED' if rc else 'OK'} ({stage_path})", flush=True)
        sys.stderr.flush()
        os._exit(rc)
    if prov:   # their x1 points are not in the layer: the table cannot be re-measured from it
        print(f"[faithful_cook] {len(prov)} PROVISIONAL collider(s) (points changed since the last probe; the builder "
              f"applied x100 + a stale split): {prov[:12]}. Rebuild their layers with FAITHFUL_COOK=off and probe again; "
              "nothing written", flush=True)
        app.close()
        return 2
    # 2) one entry per SOURCE spec (instances / repeated references share it): the x100 + split measurement; already-fixed
    #    colliders keep their entry from the existing table
    carried = [e for k, e in old_fix.items() if any(hh["fixed"] and (hh["layer"], hh["spec"]) == k for hh in hulls)]
    measured = {}
    for hh in hulls:
        if hh["fixed"] or hh["asis_pct"] is None or hh["asis_pct"] < -THRESHOLD_PCT:
            continue
        key = (hh["layer"], hh["spec"])
        e = measured.setdefault(key, {"layer": key[0], "spec": key[1], "example_path": hh["path"],
                                      "points_sha256": hh["points_sha256"], "asis_pct": hh["asis_pct"], "instances": 0})
        e["instances"] += 1
        e["asis_pct"] = min(e["asis_pct"], hh["asis_pct"])
    srcs = {}
    for hh in hulls:
        if hh["fixed"] or hh["asis_pct"] is None or hh["asis_pct"] >= -THRESHOLD_PCT:
            continue
        key = (hh["layer"], hh["spec"])
        if key not in srcs or hh["asis_pct"] < srcs[key]["asis_pct"]:
            srcs[key] = hh
    ctx.new_stage()
    for _ in range(5):
        app.update()
    st2 = ctx.get_stage()
    UsdGeom.SetStageMetersPerUnit(st2, 1.0)
    UsdGeom.SetStageUpAxis(st2, UsdGeom.Tokens.z)
    t = stage_path.read_text()
    sc = UsdPhysics.Scene.Define(st2, "/World/PhysicsScene")
    sc.CreateGravityMagnitudeAttr(0.0)
    from pxr import PhysxSchema
    ps = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
    ps.CreateEnableGPUDynamicsAttr("enableGPUDynamics = 1" in t or "enableGPUDynamics = true" in t)
    ps.CreateBroadphaseTypeAttr("GPU")
    cases = []
    k = 0
    for key, hh in srcs.items():
        M = np.array(hh["M"])
        raw = np.array(hh["raw"])
        for depth in range(MAX_DEPTH + 1):
            try:
                pieces = split_depth(raw, depth)
            except ValueError as ex:
                print("[faithful_cook] no split", key, depth, ex, flush=True)
                continue
            bp = f"/World/b{k:04d}"
            x = UsdGeom.Xform.Define(st2, bp)
            x.AddTransformOp().Set(Gf.Matrix4d(*[float(v) for v in M.T.flatten()]))
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()).CreateKinematicEnabledAttr().Set(True)
            k += 1
            paths, auth = [], []
            for i, Q in enumerate(pieces):
                V, tris = hull_triangles(Q)
                c = V.mean(axis=0)
                m = UsdGeom.Mesh.Define(st2, f"{bp}/p{i}")
                m.CreatePointsAttr([Gf.Vec3f(*[float(v) for v in r]) for r in ((V - c) * COOK_SCALE)])
                m.CreateFaceVertexCountsAttr([3] * (len(tris) // 3))
                m.CreateFaceVertexIndicesAttr(tris)
                m.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "cookCentroid").Set(Gf.Vec3d(*[float(v) for v in c]))
                m.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, "cookScale").Set(Gf.Vec3d(0.01, 0.01, 0.01))
                UsdPhysics.CollisionAPI.Apply(m.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
                paths.append(f"{bp}/p{i}")
                auth.append(float(ConvexHull((M[:3, :3] @ Q.T).T).volume) * 1e9)
            cases.append({"key": key, "depth": depth, "body": bp, "paths": paths, "auth": auth})
        # spread bodies apart
    for _ in range(5):
        app.update()
    step(ctx)
    v2, _ = query(ctx, [c["body"] for c in cases])
    fix = []
    for key, hh in srcs.items():
        rows = [c for c in cases if c["key"] == key]
        for c in rows:
            ck = [v2.get(p_, 0.0) * 1e9 for p_ in c["paths"]]
            c["pct"] = 100.0 * (sum(ck) - sum(c["auth"])) / sum(c["auth"])
            c["gain"] = max(100.0 * (a_ - b_) / b_ for a_, b_ in zip(ck, c["auth"]))
        if not rows:
            continue
        d0 = rows[0]["pct"]
        if d0 >= -THRESHOLD_PCT:
            depth = 0
        else:
            # smallest depth within TARGET_PCT with no piece cooked larger than authored (a piece that cooks LARGER than
            # its authored hull is not faithful either); else the depth closest to authored among those, labelled
            ok = [c for c in rows if abs(c["pct"]) <= TARGET_PCT and c["gain"] <= TARGET_PCT]
            sane = [c for c in rows if c["gain"] <= TARGET_PCT and c["pct"] <= TARGET_PCT]
            depth = ok[0]["depth"] if ok else min(sane, key=lambda c: abs(c["pct"]))["depth"]
        after = [c for c in rows if c["depth"] == depth][0]["pct"]
        same_layer_order = all(L == hh["layer"] for L in hh["order_layers"][:1])
        fix.append({"layer": key[0], "spec": key[1], "example_path": hh["path"], "n_points": hh["n"], "asis_pct": hh["asis_pct"],
                    "x100_pcts": [round(c["pct"], 4) for c in rows], "depth": depth, "after_pct": after,
                    "order_layer_ok": same_layer_order, "instances": sum(1 for h2 in hulls if (h2["layer"], h2["spec"]) == key),
                    "points_sha256": hh["points_sha256"], "authored_volume": hh["authored_volume"]})
        print(f"[faithful_cook] {key[0]} {key[1]} as-is {hh['asis_pct']:+.2f} % x100 depth 0..3 {[round(c['pct'], 3) for c in rows]} -> depth {depth}",
              flush=True)
    bad = [f for f in fix if not f["order_layer_ok"]]
    out.write_text(json.dumps({
        "what": "convexHull colliders of the composed lab stage whose as-is cooked volume is > 1 % short; tools/faithful_cook.py write applies it",
        "rule": f"x{COOK_SCALE:g} about the centroid; if still > {THRESHOLD_PCT} % short, the smallest split depth (<= {MAX_DEPTH}) within {TARGET_PCT} %",
        "measured_with": {"kit": omni.kit.app.get_app().get_build_version(), "stage": _rel(stage_path)},
        "convex_hulls": len(hulls), "losing_gt_threshold": sum(1 for hh in hulls if hh["asis_pct"] is not None and hh["asis_pct"] < -THRESHOLD_PCT),
        "sources": len(fix), "xformOpOrder_in_other_layer": [f["example_path"] for f in bad],
        "fix": carried + [f for f in fix if f["order_layer_ok"]],
        "measured": sorted(measured.values(), key=lambda e: (e["layer"], e["spec"]))}, indent=1) + "\n")
    print("[faithful_cook] wrote", out, "sources", len(fix), "refused (xformOpOrder in another layer):", len(bad), flush=True)
    app.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("probe")
    p1.add_argument("--out", default=str(REPO / "tools/faithful_cook.json"))
    p1.add_argument("--stage", default=str(STAGE))
    p1.add_argument("--check", action="store_true", help="measured truth only: exit 1 if any convex collider of the stage "
                    "(split pieces summed) cooks more than 1 %% short or is not read back; writes nothing")
    p2 = sub.add_parser("write")
    p2.add_argument("--table", default=str(REPO / "tools/faithful_cook.json"))
    a = ap.parse_args()
    if a.cmd == "probe":
        return probe(Path(a.out), Path(a.stage).resolve(), check=a.check)
    return write(Path(a.table))


if __name__ == "__main__":
    sys.exit(main())
