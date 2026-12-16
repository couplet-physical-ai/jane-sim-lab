#!/usr/bin/env python3
"""cookcheck: fail when a convex collider of the lab can be cooked more than 1 % smaller than authored.

pxr + numpy / scipy only (no Isaac); runs in seconds. Why (lineage-12 world change, jane-hegemon l12-world/cookfix.md):
Isaac's convex cooking only ever cooks INSIDE the authored hull (tools/faithful_cook.py docstring: a ~0.7 mm plane
tolerance and at most 64 polygons per cooked hull). The fix (x100 about the centroid + plane splits, the measured
table tools/faithful_cook.json) lives in the source layers; every asset builder's save applies it
(faithful_cook.finalize). This is the guard: a regenerated layer without the fix, a collider whose geometry changed
since the Isaac probe, or a split that no longer tiles its hull fails here.

  python tools/cookcheck.py                       # stage + vendored robot + every asset layer; exit 1 on a failure
  python tools/cookcheck.py --json out.json       # the same, machine-readable (jane-hegemon stage/cookgate.py reads it)
  python tools/cookcheck.py --root <lab tree>     # another lab tree (e.g. a lanes' git-archive tree)

What is checked:
  - the composed lab stage (scenes/stage/physical_ai_lab_stage.usda, what the lanes load): every enabled collider
    mesh PhysX cooks into a convex hull: physics:approximation convexHull, or a mesh without an approximation (none) on
    a dynamic body (PhysX cooks a convex hull for it). convexDecomposition colliders are counted, not judged (an
    approximation by design: cookfix section 2, "Not touched");
  - the vendored robot (robots/vendor/openyam-bench/assets/openyam/usd, every variant of the bracket): every convex
    collision hull (openyam-bench usd_post.py authors every hull x100 and splits the ones in build/cook_split.json);
  - every asset layer (assets/**/*.usd[ac]): every convexHull collider spec, also the ones the stage does not load
    (variants, unused assets).
Rules, per collider:
  (a) the table lists it as needing the fix (same layer, spec and points sha256) and it lacks it: no x100 ops, or not
      all 2**depth split pieces;
  (b) it is not in the table, or its points changed since the probe (sha256), and the PREDICTOR (below) says the cook
      may lose > 1 % (predicted loss > PRED_FLAG_PCT). A changed collider its builder fixed PROVISIONALLY (x100 + the
      stale split depth, customData exowatt:cook "PROVISIONAL (unmeasured) ...") is judged piece by piece at its cook
      scale, its pieces must tile the hull its builder fixed (cook_hull_volume);
  (c) a split's pieces no longer tile the authored hull (union volume = sum of the pieces = the table's authored
      volume, the pieces pairwise separated by a plane), or an x100 collider is not the measured hull any more.
  (a) and (c) fail everywhere; (b) fails on what the stage or the robot loads, and is reported (not failed) for an
  asset-layer spec the stage does not load (--strict-layers fails those too).

The PREDICTOR (no PhysX; the two mechanisms of faithful_cook.py's docstring, emulated):
  1. plane tolerance: quickhull with an outside threshold. Starting from the extreme points, every face adds its
     farthest point while that point is more than `tol` above the face plane; points within `tol` of the hull are
     never added. tol = 0.7 mm x max(1, the hull's largest extent in metres), in the cooking frame (the mesh's own
     points, i.e. x100 colliders are judged at 100x size). The max(1, extent) term is measured, not assumed: the
     2.17 m wire-shelf posts lose 3.1 % at x1 AND at x100 (scale-invariant), the 23 mm feet only at x1.
  2. polygon limit: if that hull has more than 64 polygons (coplanar triangles merged), farthest-point insertion
     capped at 64 polygons gives the predicted cooked hull.
  Predicted loss = 1 - V(predicted) / V(authored hull); flagged above PRED_FLAG_PCT = 0.5 % (half the 1 % line: the
  emulation under-predicts PhysX, which also merges near-coplanar faces).
  Validated against every Isaac measurement we have (jane-hegemon l12-world/cookguard.md): the 348 as-is colliders
  (lab stage 252: 199 measured > 1 % short; robot 96: 82) -> 0 false negatives, 7 false positives (of 67); the 513
  measured x100 / split-depth cases (faithful_cook.json x100_pcts, openyam-bench build/cook_split.json) -> 0 false
  negatives (58 short), 90 false positives (of 455). A false positive only asks for a probe.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import faithful_cook as FC  # noqa: E402

PLANE_TOL_M = 0.0007      # PhysX convex cooking plane tolerance (metres; scale-invariant term: see the docstring)
POLY_LIMIT = 64           # polygons per cooked (GPU-compatible) convex hull
LOSS_LINE_PCT = 1.0       # the kit ruling's line: a collider cooked more than 1 % short is not faithful
PRED_FLAG_PCT = 0.5       # predictor margin (validated: 0 false negatives, docstring)
TILE_REL = 1e-4           # tiling / volume identity tolerance (float32 x100 points)
ROBOT = "robots/vendor/openyam-bench/assets/openyam"
STAGE_REL = "scenes/stage/physical_ai_lab_stage.usda"
PIECE = re.compile(r"^(.*)_s(\d+)$")


# ------------------------------------------------------------------------------------------- predictor (numpy/scipy)
def _hull(P):
    from scipy.spatial import ConvexHull
    return ConvexHull(P)


def polycount(h, rel: float = 1e-9) -> int:
    """Polygons of a scipy hull: its triangles grouped by plane (qhull gives the triangles of a merged facet one
    equation)."""
    eq = h.equations
    s = max(1e-30, float(np.abs(h.points).max()))
    key = np.round(np.hstack([eq[:, :3], eq[:, 3:] / s]) / rel).astype(np.int64)
    return len({tuple(k) for k in key})


def _start(V):
    idx = []
    for ax in range(3):
        for i in (int(np.argmin(V[:, ax])), int(np.argmax(V[:, ax]))):
            if i not in idx:
                idx.append(i)
    while True:
        try:
            return idx, _hull(V[idx])
        except Exception:   # noqa: BLE001 - fewer than 4 / coplanar extremes: add the farthest point and retry
            if len(idx) >= len(V):
                raise
            c = V[idx].mean(axis=0)
            d = np.linalg.norm(V - c, axis=1)
            d[idx] = -1.0
            idx.append(int(np.argmax(d)))


def tol_hull(V, tol: float):
    """Quickhull with an outside threshold: per face its farthest point more than `tol` above the face plane."""
    idx, h = _start(V)
    while True:
        D = V @ h.equations[:, :3].T + h.equations[:, 3]
        f = np.argmax(D, axis=1)
        dm = D[np.arange(len(V)), f]
        out = np.nonzero(dm > tol)[0]
        if not len(out):
            return h
        best: dict = {}
        for i in out:
            k = int(f[i])
            if k not in best or dm[i] > dm[best[k]]:
                best[k] = int(i)
        idx = sorted(set(idx) | set(best.values()))
        h = _hull(V[idx])


def capped_hull(V, tol: float, cap: int = POLY_LIMIT):
    """Farthest-point insertion (one point at a time, > tol above the hull) while the hull keeps <= cap polygons."""
    idx, h = _start(V)
    while True:
        D = (V @ h.equations[:, :3].T + h.equations[:, 3]).max(axis=1)
        D[idx] = -np.inf
        i = int(np.argmax(D))
        if D[i] <= tol:
            return h
        h2 = _hull(V[idx + [i]])
        if polycount(h2) > cap:
            return h
        idx.append(i)
        h = h2


def predict(points, meters_per_unit: float = 1.0) -> dict:
    """{loss_pct, flag, polygons, tol_mm, why}: the predicted cooking loss of a convex hull collider whose points (in
    its own frame, as PhysX cooks them) are `points`."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    try:
        H = _hull(P)
    except Exception:   # noqa: BLE001 - no 3-D hull: PhysX cannot cook it into the authored shape
        return {"loss_pct": None, "flag": True, "polygons": None, "tol_mm": None,
                "why": "degenerate (fewer than 4 points or all coplanar): no faithful convex cook"}
    V = P[H.vertices]
    ext_m = float(np.ptp(V, axis=0).max()) * meters_per_unit
    tol = PLANE_TOL_M * max(1.0, ext_m) / meters_per_unit
    h = tol_hull(V, tol)
    loss = 100.0 * (H.volume - h.volume) / H.volume
    poly = polycount(h)
    why = f"plane tolerance {tol * meters_per_unit * 1e3:.2f} mm: predicted {-loss:+.2f} %"
    if poly > POLY_LIMIT:
        hc = capped_hull(V, tol)
        lc = 100.0 * (H.volume - hc.volume) / H.volume
        if lc >= loss:
            loss = lc
            why = f"{poly} polygons > {POLY_LIMIT}: predicted {-lc:+.2f} %"
    return {"loss_pct": round(loss, 4), "flag": loss > PRED_FLAG_PCT, "polygons": poly,
            "tol_mm": round(tol * meters_per_unit * 1e3, 4), "why": why}


# ------------------------------------------------------------------------------------------- geometry helpers
def _vol(P) -> float:
    return float(_hull(np.asarray(P, dtype=np.float64)).volume)


def authored_points(points, ops: dict):
    """A collider's points in its authored frame: x100 points mapped back by its own cookCentroid / cookScale ops."""
    X = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if FC.OP_S not in ops:
        return X
    return X * np.asarray(ops[FC.OP_S], dtype=np.float64) + np.asarray(ops.get(FC.OP_C, (0.0, 0.0, 0.0)), dtype=np.float64)


def separated(Qs) -> bool:
    """Every pair of convex pieces has a separating plane among the first piece's face planes (split pieces share
    their cut plane), i.e. the pieces do not overlap."""
    ext = float(np.ptp(np.vstack(Qs), axis=0).max())
    eps = 1e-6 * ext
    hs = [_hull(Q) for Q in Qs]
    for i in range(len(Qs)):
        for j in range(i + 1, len(Qs)):
            D = Qs[j] @ hs[i].equations[:, :3].T + hs[i].equations[:, 3]
            if not bool((D.min(axis=0) >= -eps).any()):
                return False
    return True


def tiling(Qs, authored_volume: float | None) -> tuple[bool, str]:
    """(c): the pieces tile one hull (sum of the pieces = the union's hull, pieces separated) and that hull is the
    measured one (authored_volume, the table's)."""
    vols = [_vol(Q) for Q in Qs]
    U = _vol(np.vstack(Qs))
    S = float(sum(vols))
    msg = f"pieces {len(Qs)}: sum {S:.6g}, union hull {U:.6g}" + (f", measured hull {authored_volume:.6g}" if authored_volume else "")
    ok = abs(S - U) <= TILE_REL * U and (len(Qs) == 1 or separated(Qs))
    if authored_volume:
        ok = ok and abs(U - authored_volume) <= TILE_REL * authored_volume
    return ok, msg


# ------------------------------------------------------------------------------------------- per spec (Sdf)
def _spec_ops(sp) -> dict:
    out = {}
    for nm in FC.spec_ops(sp):
        a = sp.attributes.get(nm)
        if a is not None and a.default is not None:
            out[nm] = tuple(float(v) for v in a.default)
    return out


def _provisional(sp) -> dict | None:
    """The exowatt customData of a collider its builder fixed PROVISIONALLY (faithful_cook.fix_layer), else None."""
    if sp is None:
        return None
    ex = dict((sp.customData or {}).get("exowatt") or {})
    return ex if str(ex.get("cook", "")).startswith(FC.PROVISIONAL) else None


def _mpu(lay) -> float:
    try:
        pr = lay.pseudoRoot
        return float(pr.GetInfo("metersPerUnit")) if pr.HasInfo("metersPerUnit") else 1.0
    except Exception:   # noqa: BLE001
        return 1.0


class Checker:
    def __init__(self, root: Path, table: dict, strict_layers: bool = False):
        self.root = Path(root).resolve()
        self.root_abs = Path(os.path.abspath(root))
        self.fix = {(e["layer"], e["spec"]): e for e in table.get("fix", [])}
        self.meas = {(e["layer"], e["spec"]): e for e in table.get("measured", [])}
        self.strict_layers = strict_layers
        self.judged: dict = {}         # (layer, spec) -> result
        self.findings: list = []       # failing and reported items
        self.counts: dict = {}

    def rel(self, real: str) -> str | None:
        """A layer's path relative to the lab tree (as opened, then with symlinks resolved), else None."""
        for a, b in ((Path(os.path.abspath(real)), self.root_abs), (Path(real).resolve(), self.root)):
            try:
                return str(a.relative_to(b))
            except ValueError:
                pass
        return None

    def count(self, k: str, n: int = 1) -> None:
        self.counts[k] = self.counts.get(k, 0) + n

    def add(self, rule: str, where: str, layer: str, spec: str, msg: str, fail: bool) -> None:
        self.findings.append({"rule": rule, "where": where, "layer": layer, "spec": spec, "msg": msg, "fail": fail})

    # ---- one collider spec of a lab layer
    def judge(self, lay, rel: str, path, where: str) -> dict:
        key = (rel, str(path))
        if key in self.judged:
            r = self.judged[key]
            if where == "stage" and r["where"] != "stage":   # first seen in a layer pass: the stage loads it after all
                r["where"] = "stage"
            return r
        sp = lay.GetPrimAtPath(path)
        ops = _spec_ops(sp)
        mpu = _mpu(lay)
        r = {"where": where, "status": None}
        self.judged[key] = r
        if FC.OP_S in ops:
            e = self.fix.get(key)
            m = PIECE.match(sp.name)
            if m and _provisional(lay.GetPrimAtPath(path.GetParentPath().AppendChild(m.group(1)))) is not None:
                r["status"] = "piece"
                return r
            pv = _provisional(sp)
            if pv is not None:
                return self.judge_provisional(lay, sp, pv, mpu, r)
            if e is None:
                m = PIECE.match(sp.name)
                if m:
                    base = str(path.GetParentPath().AppendChild(m.group(1)))
                    eb = self.fix.get((rel, base))
                    if eb is not None and int(m.group(2)) < 2 ** int(eb["depth"]):
                        r["status"] = "piece"
                        return r
                pr = predict(sp.attributes["points"].default, mpu)   # x100 but unmeasured: judged at its cook scale
                r["status"] = "unmeasured"
                r["predict"] = pr
                return r
            return self.judge_fixed(lay, rel, sp, e, r)
        h = FC.points_sha256(sp.attributes["points"].default)
        e = self.fix.get(key)
        if e is not None and e.get("points_sha256") == h:
            r["status"] = "unfixed"
            r["msg"] = (f"measured {e['asis_pct']:+.2f} % as-is (Isaac probe); needs x100" +
                        (f" + split depth {e['depth']} ({2 ** int(e['depth'])} pieces)" if int(e["depth"]) else "") +
                        " and lacks it: run tools/faithful_cook.py write (or re-run its builder)")
            return r
        m = self.meas.get(key)
        if m is not None and m.get("points_sha256") == h:
            r["status"] = "measured"
            return r
        r["status"] = "unmeasured"
        r["why"] = "points changed since the probe" if (e is not None or m is not None) else "not in the measured table"
        r["predict"] = predict(sp.attributes["points"].default, mpu)
        return r

    def judge_fixed(self, lay, rel: str, sp, e: dict, r: dict) -> dict:
        d = int(e["depth"])
        n = 2 ** d
        par = sp.path.GetParentPath()
        names = [sp.name] + [f"{sp.name}_s{k}" for k in range(1, n)]
        specs = [lay.GetPrimAtPath(par.AppendChild(nm)) for nm in names]
        bad = [nm for nm, q in zip(names, specs) if q is None or FC.OP_S not in FC.spec_ops(q)]
        extra = lay.GetPrimAtPath(par.AppendChild(f"{sp.name}_s{n}")) is not None
        if bad or extra:
            r["status"] = "pieces"
            r["msg"] = (f"split depth {d} needs {n} x100 pieces {sp.name}, {sp.name}_s1..: " +
                        (f"missing or without the x100 ops: {bad}" if bad else f"an extra piece {sp.name}_s{n}"))
            return r
        opss = [_spec_ops(q) for q in specs]
        scale_bad = [nm for nm, o in zip(names, opss) if any(abs(v - 1.0 / FC.COOK_SCALE) > 1e-12 for v in o[FC.OP_S])]
        if scale_bad:
            r["status"] = "pieces"
            r["msg"] = f"cookScale is not 1/{FC.COOK_SCALE:g} on {scale_bad}"
            return r
        Qs = [authored_points(q.attributes["points"].default, o) for q, o in zip(specs, opss)]
        ok, msg = tiling(Qs, e.get("authored_volume"))
        if not ok:
            r["status"] = "tiling"
            r["msg"] = ("the x100 pieces no longer tile the measured hull (" + msg + "): the geometry changed after the "
                        "fix; re-run the builder (it re-applies the table) or the probe")
            return r
        r["status"] = "fixed"
        if e.get("pieces"):
            same = sum(1 for q, rec in zip(specs, e["pieces"]) if FC.points_sha256(q.attributes["points"].default) == rec["sha256"])
            if same != len(specs):
                r["note"] = (f"{len(specs) - same} of {len(specs)} pieces differ from the measured decomposition (same hull, "
                             "tiled; split on another machine)")
        return r

    def judge_provisional(self, lay, sp, pv: dict, mpu: float, r: dict) -> dict:
        """A collider whose points changed since the probe, fixed by its builder with x100 + the stale split depth
        (faithful_cook.fix_layer): its pieces must be there and tile its hull (customData cook_hull_volume); every piece
        is judged by the predictor at its cook scale (rule b)."""
        d = int(pv.get("cook_depth", 0))
        n = 2 ** d
        par = sp.path.GetParentPath()
        names = [sp.name] + [f"{sp.name}_s{k}" for k in range(1, n)]
        specs = [lay.GetPrimAtPath(par.AppendChild(nm)) for nm in names]
        bad = [nm for nm, q in zip(names, specs) if q is None or FC.OP_S not in FC.spec_ops(q)]
        if bad:
            r["status"] = "pieces"
            r["msg"] = f"PROVISIONAL split depth {d} needs {n} x100 pieces; missing or without the ops: {bad}"
            return r
        opss = [_spec_ops(q) for q in specs]
        ok, msg = tiling([authored_points(q.attributes["points"].default, o) for q, o in zip(specs, opss)],
                         pv.get("cook_hull_volume"))
        if not ok:
            r["status"] = "tiling"
            r["msg"] = "the PROVISIONAL x100 pieces do not tile the hull their builder fixed (" + msg + ")"
            return r
        prs = [predict(q.attributes["points"].default, mpu) for q in specs]
        worst = max(prs, key=lambda pr: (pr["flag"], -1 if pr["loss_pct"] is None else pr["loss_pct"]))
        r["status"] = "unmeasured"
        r["why"] = (f"PROVISIONAL: points changed since the probe; its builder applied x100 + the stale split depth {d}; "
                    f"worst of {n} piece(s) at the cook scale")
        r["predict"] = worst
        return r

    # ---- the composed stage
    def stage_pass(self, stage_rel: str) -> None:
        from pxr import Usd, UsdGeom, UsdPhysics

        st = Usd.Stage.Open(str(self.root / stage_rel))
        if st is None:
            self.add("open", "stage", stage_rel, "", "cannot open the stage", True)
            return
        for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)):
                continue
            if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
                continue
            a = p.GetAttribute("physics:approximation")
            apx = a.Get() if a else None
            if apx == "convexDecomposition":
                self.count("stage convexDecomposition (an approximation by design; not judged)")
                continue
            if apx not in ("convexHull", None, "none"):
                self.count(f"stage {apx} (not a convex hull)")
                continue
            if apx in (None, "none"):
                b = _body(p)
                if b is None or bool(b.GetAttribute("physics:kinematicEnabled").Get() if b.GetAttribute("physics:kinematicEnabled") else False):
                    self.count("stage triangle mesh (static / kinematic: exact)")
                    continue
                self.count("stage triangle mesh on a dynamic body (cooked as a convex hull)")
            stack = p.GetAttribute("points").GetPropertyStack(Usd.TimeCode.Default())
            if not stack:
                continue
            src = stack[0]
            rel = self.rel(src.layer.realPath)
            if rel is None:
                self.count("stage convex colliders outside the lab tree (not judged)")
                continue
            if rel.startswith("robots/vendor/"):
                self.count("stage robot hulls (robot pass)")
                continue
            path = src.path.GetPrimPath()
            r = self.judge(src.layer, rel, path, "stage")
            r["instances"] = r.get("instances", 0) + 1
            r.setdefault("example", str(p.GetPath()))
            if r["status"] in ("fixed", "piece"):   # the fix must not be masked by a stronger opinion on the op order
                order = [str(x) for x in (p.GetAttribute("xformOpOrder").Get() or [])]
                if order[-2:] != [FC.OP_C, FC.OP_S]:
                    self.add("a", "stage", rel, str(path), f"{p.GetPath()}: the composed xformOpOrder {order} does not end "
                             "with the cook ops: a stronger layer masks the fix", True)
            self.count("stage convex-hull colliders")

    # ---- every asset layer
    def layer_pass(self, globs=("assets/**/*.usda", "assets/**/*.usdc", "assets/**/*.usd")) -> None:
        from pxr import Sdf

        files = sorted({f for g in globs for f in self.root.glob(g) if not f.name.startswith(".")})
        for f in files:
            rel = str(f.relative_to(self.root))
            try:
                lay = Sdf.Layer.FindOrOpen(str(f))
            except Exception as e:  # noqa: BLE001
                self.add("open", "layer", rel, "", f"cannot open: {e!r}"[:200], True)
                continue
            if lay is None:
                continue
            self.count("asset layers read")
            for path, apx in FC.layer_colliders(lay):
                if apx != "convexHull":
                    continue
                self.judge(lay, rel, path, "layer")

    def verdicts(self) -> None:
        for (rel, spec), r in sorted(self.judged.items()):
            st, where = r["status"], r["where"]
            loaded = where == "stage"
            self.count(f"{'stage' if loaded else 'layer-only'} colliders {st}")
            if st == "unfixed":
                self.add("a", where, rel, spec, r["msg"], True)
            elif st in ("pieces", "tiling"):
                self.add("a" if st == "pieces" else "c", where, rel, spec, r["msg"], True)
            elif st == "unmeasured":
                pr = r["predict"]
                why = r.get("why", "x100 collider not in the measured table")
                if pr["flag"]:
                    self.add("b", where, rel, spec, f"{why}; predictor: may cook > {LOSS_LINE_PCT:g} % short ({pr['why']}): "
                             "re-run tools/faithful_cook.py probe (Isaac) and write", loaded or self.strict_layers)
                else:
                    self.add("b-ok", where, rel, spec, f"{why}; predictor: within {PRED_FLAG_PCT} % ({pr['why']})", False)
            if r.get("note"):
                self.add("note", where, rel, spec, r["note"], False)


def _body(p):
    from pxr import UsdPhysics

    b = p
    while b and b.IsValid() and not b.IsPseudoRoot():
        if b.HasAPI(UsdPhysics.RigidBodyAPI):
            en = b.GetAttribute("physics:rigidBodyEnabled")
            return b if not (en and en.Get() is False) else None
        b = b.GetParent()
    return None


# ------------------------------------------------------------------------------------------- the vendored robot
def _obj_points(path: Path):
    return np.array([[float(x) for x in ln.split()[1:4]] for ln in path.read_text().splitlines() if ln.startswith("v ")],
                    dtype=np.float64)


def bracket_cols(base: Path) -> dict:
    """{bracket variant: [mesh stem of collision_0, ...]} from the robot's build/manifest.json (usd_post.py build_bimanual)."""
    f = Path(base) / "build/manifest.json"
    if not f.exists():
        return {}
    man = json.loads(f.read_text()).get("bracket") or {}
    out = {"middle_bracket": man.get("collisions") or [], "frame_with_handles": (man.get("frame_with_handles") or {}).get("collisions") or []}
    return {k: [Path(fn).stem for fn in v] for k, v in out.items()}


def robot_key(name: str, sel: str | None = None, cols: dict | None = None) -> str:
    """Hull key of build/cook_split.json and meshes/collision: follower_l_link3_c4 -> link3_c4; a bracket variant's
    collision_<k> -> its manifest mesh."""
    m = re.fullmatch(r"collision_(\d+)", name)
    if m and sel and cols and sel in cols and int(m.group(1)) < len(cols[sel]):
        return cols[sel][int(m.group(1))]
    for pre in ("follower_l_", "follower_r_"):
        if name.startswith(pre):
            return name[len(pre):]
    return name


def robot_pass(C: Checker, oyb: Path | None = None) -> None:
    """Every convex collision hull of the robot USDs (each bracket variant): x100 cook ops on every piece, the split
    depth of build/cook_split.json, the pieces tiling the hull of meshes/collision/<key>.obj, and a hull the probe did
    not measure (or whose mesh changed: the table's points sha256) judged by the predictor."""
    import hashlib

    from pxr import Usd, UsdGeom, UsdPhysics

    base = (Path(oyb) / "assets/openyam") if oyb else C.root / ROBOT
    if not (base / "usd").is_dir():
        C.add("robot", "robot", ROBOT, "", "no vendored openyam-bench robot USD here: the robot hulls are not checked", True)
        return
    csf = base / "build/cook_split.json"
    cs = json.loads(csf.read_text()) if csf.exists() else {}
    depth, measured, hashes = cs.get("depth", {}), cs.get("measured", {}), cs.get("points_sha256") or {}
    if not hashes:
        C.add("note", "robot", f"{base}/build/cook_split.json", "", "records no points sha256 (openyam-bench before "
              "l12-cookguard): a hull mesh changed since the probe is caught by the tiling check against meshes/collision "
              "only", False)
    groups: dict = {}
    for f in sorted((base / "usd").glob("*.usd*")):
        st = Usd.Stage.Open(str(f))
        dp = st.GetDefaultPrim()
        sels = [None]
        if dp and dp.GetVariantSets().HasVariantSet("bracket"):
            sels = list(dp.GetVariantSets().GetVariantSet("bracket").GetVariantNames())
        for sel in sels:
            if sel is not None:
                dp.GetVariantSets().GetVariantSet("bracket").SetVariantSelection(sel)   # in memory, never saved
            for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
                if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)):
                    continue
                a = p.GetAttribute("physics:approximation")
                if not a or a.Get() != "convexHull":
                    C.count("robot colliders not convexHull")
                    continue
                name = p.GetName()
                m = PIECE.match(name)
                bname = m.group(1) if m else name
                order = [str(x) for x in (p.GetAttribute("xformOpOrder").Get() or [])]
                ops = {nm: tuple(float(v) for v in p.GetAttribute(nm).Get()) for nm in order if nm in (FC.OP_C, FC.OP_S)}
                gk = (f.name, sel, str(p.GetPath().GetParentPath()), bname)
                groups.setdefault(gk, []).append((name, order, ops, np.array(p.GetAttribute("points").Get(), dtype=np.float64)))
    seen: dict = {}
    cols = bracket_cols(base)
    for (fname, sel, parent, bname), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2], kv[0][3])):
        key = robot_key(bname, sel, cols)
        where = (f"{ROBOT}/usd/{fname}" if not oyb else f"{base}/usd/{fname}") + (f" (bracket={sel})" if sel else "")
        spec = f"{parent}/{bname}"
        C.count("robot hull prims", len(items))
        lacking = [nm for nm, order, _, _ in items if order[-2:] != [FC.OP_C, FC.OP_S]]
        if lacking:
            C.add("a", "robot", where, spec, f"no x100 cook ops on {lacking} (openyam-bench usd_post.py faithful_cooking)", True)
            continue
        items.sort(key=lambda it: 0 if it[0] == bname else int(PIECE.match(it[0]).group(2)))
        d = int(depth.get(key, 0))
        if len(items) != 2 ** d:
            C.add("a", "robot", where, spec, f"split depth {d} (build/cook_split.json) needs {2 ** d} pieces, found "
                  f"{len(items)}", True)
            continue
        sig = (key, tuple(hashlib.sha256(np.asarray(X, dtype="<f4").tobytes()).hexdigest() for _, _, _, X in items))
        if sig in seen:
            continue
        seen[sig] = True
        Qs = [authored_points(X, ops) for _, _, ops, X in items]
        obj = base / "meshes/collision" / f"{key}.obj"
        objP = _obj_points(obj) if obj.exists() else None
        ok, msg = tiling(Qs, _vol(objP) if objP is not None else None)
        if not ok:
            C.add("c", "robot", where, spec, f"the x100 pieces do not tile meshes/collision/{key}.obj's hull ({msg})", True)
            continue
        known = key in measured and (not hashes or (objP is not None and FC.points_sha256(objP) == hashes.get(key)))
        if known:
            C.count("robot hulls measured and fixed (unique geometry)")
            continue
        prs = [predict(X) for _, _, _, X in items]
        flag = any(pr["flag"] for pr in prs)
        worst = max(prs, key=lambda pr: -1 if pr["loss_pct"] is None else pr["loss_pct"])
        why = "not in build/cook_split.json" if key not in measured else "meshes/collision points changed since the probe"
        C.count("robot hulls unmeasured (unique geometry)")
        C.add("b" if flag else "b-ok", "robot", where, spec, f"{why}; predictor at the cook scale: {worst['why']}" +
              (": re-run openyam-bench tools/cook_split_probe.py (Isaac) and rebuild" if flag else ""), flag)


CELL = "robots/openyam_cell.usda"


def cell_pass(C: Checker) -> None:
    """The robot as the lanes compose it (robots/openyam_cell.usda references the vendored arms and bracket and adds its
    own opinions, e.g. finger-pad contact offsets): every convex collision hull whose points come from the vendored
    robot must still compose the x100 cook ops (a stronger opinion here could mask them)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    f = C.root / CELL
    if not f.exists():
        return
    st = Usd.Stage.Open(str(f))
    if st is None:
        C.add("open", "robot", CELL, "", "cannot open the robot cell", True)
        return
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        a = p.GetAttribute("physics:approximation")
        if not a or a.Get() != "convexHull":
            continue
        stack = p.GetAttribute("points").GetPropertyStack(Usd.TimeCode.Default())
        if not stack or "openyam-bench" not in stack[0].layer.realPath:
            continue
        C.count("robot cell convex hulls (composed)")
        order = [str(x) for x in (p.GetAttribute("xformOpOrder").Get() or [])]
        sc = p.GetAttribute(FC.OP_S).Get() if p.GetAttribute(FC.OP_S) else None
        if order[-2:] != [FC.OP_C, FC.OP_S] or sc is None or any(abs(float(v) - 1.0 / FC.COOK_SCALE) > 1e-12 for v in sc):
            C.add("a", "robot", CELL, str(p.GetPath()), "the composed robot hull lacks the x100 cook ops (xformOpOrder "
                  f"{order[-3:]}, cookScale {sc}): an opinion stronger than openyam-bench's masks them", True)


# ------------------------------------------------------------------------------------------- main
def run(root: Path | None = None, stage_rel: str = STAGE_REL, robot: bool = True, layers: bool = True,
        strict_layers: bool = False, oyb: Path | None = None) -> dict:
    root = Path(root or HERE.parent).resolve()
    table = FC.load_table(root / "tools/faithful_cook.json")
    C = Checker(root, table, strict_layers)
    C.stage_pass(stage_rel)
    if layers:
        C.layer_pass()
    C.verdicts()
    if robot:
        robot_pass(C, oyb)
        if oyb is None:
            cell_pass(C)
    fails = [f for f in C.findings if f["fail"]]
    return {"ok": not fails, "root": str(root), "failures": len(fails), "counts": C.counts, "findings": C.findings,
            "table": {"fix": len(table.get("fix", [])), "measured": len(table.get("measured", []))},
            "predictor": {"plane_tol_m": PLANE_TOL_M, "poly_limit": POLY_LIMIT, "flag_pct": PRED_FLAG_PCT}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(HERE.parent), help="the lab tree (default: this checkout)")
    ap.add_argument("--stage", default=STAGE_REL, help="the stage the lanes load, relative to --root")
    ap.add_argument("--no-robot", action="store_true", help="skip the vendored robot")
    ap.add_argument("--oyb", default=None, help="an openyam-bench checkout to check instead of robots/vendor/openyam-bench")
    ap.add_argument("--no-layers", action="store_true", help="skip the asset-layer pass (the stage only)")
    ap.add_argument("--strict-layers", action="store_true", help="(b) fails on asset-layer colliders the stage does not load too")
    ap.add_argument("--json", default=None, help="write the report as JSON to this path ('-' = stdout, nothing else printed)")
    a = ap.parse_args()
    rep = run(Path(a.root), a.stage, robot=not a.no_robot, layers=not a.no_layers, strict_layers=a.strict_layers,
              oyb=Path(a.oyb) if a.oyb else None)
    if a.json == "-":
        print(json.dumps(rep, default=str))
        return 0 if rep["ok"] else 1
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(f"[cookcheck] {rep['root']}: table {rep['table']['fix']} fixed + {rep['table']['measured']} measured sources")
    for k, v in sorted(rep["counts"].items()):
        print(f"[cookcheck]   {k}: {v}")
    rep_only = [f for f in rep["findings"] if not f["fail"]]
    by = {}
    for f in rep_only:
        by.setdefault(f["rule"], []).append(f)
    for rule, fs in sorted(by.items()):
        print(f"[cookcheck] reported, not failing ({rule}): {len(fs)}")
        for f in fs[:6]:
            print(f"[cookcheck]     {f['where']} {f['layer']} {f['spec']}: {f['msg']}")
    fails = [f for f in rep["findings"] if f["fail"]]
    for f in fails[:60]:
        print(f"[cookcheck] FAIL ({f['rule']}) {f['where']} {f['layer']} {f['spec']}: {f['msg']}")
    print(f"[cookcheck] {'OK' if rep['ok'] else 'FAILED'}: {len(fails)} failing collider(s)")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
