"""Contact / interpenetration audit for a MuJoCo dynamics world (jh-l13-dyn-audit, Dec 2 2026).

The overseer's standing rule (RULINGS.md 06:21Z Dec 2, prereg Amendment 16): before a dynamics number is reported,
every body pair the task can bring together is listed with whether contact between them is ENABLED, and per attempt
the deepest penetration (minimum signed distance) of each pair over the whole episode is measured. This module does
both, for any MJCF world, from a live simulation (hook) or from recorded states (replay).

Static:   static_pairs(m)  -> per body pair: geom pairs, how many are enabled and by what (explicit <pair>, contype /
          conaffinity, <exclude>, parent filter, both static, same weld).
Dynamic:  a = Audit(m); per attempt: a.begin(seed); a.sample(d, t) (geometric distance, every pair, any contact
          setting, via mj_geomDistance with a vectorized bounding-sphere prefilter); optionally a.contacts(d) every
          physics step (contact list: penetration + normal force of ENABLED pairs at full rate); a.end(success=...).
          a.table() -> per body pair: enabled status, worst penetration over attempts, attempts with penetration
          > 1 mm (and among successes), peak contact force, worst attempt / time.
Replay:   python contact_audit.py replay --world world.xml --npz DIR/seed*.npz --key t_qpos [--qpos-cols 1:]
          (each npz holds rows (t, qpos...) ; success from a scalar 'credit' / 'success' key when present).
Line:     a.card_line() -> "contact audit: ..." for the card.

Grouping: --group 'label=regex' (repeatable) folds bodies into labels (e.g. arm=link[1-6]|hand|finger) so the table
reads per part. Bodies that match no group keep their own name. Geoms used per body: its collidable geoms (contype /
conaffinity nonzero or in an explicit pair) plus its non-mesh non-collidable geoms; a body with no collidable geom
uses all its geoms (so a contact-less tool is still audited by its drawn shape). Pairs welded together or across one
joint (parent / child) are not audited (they touch at the joint by construction).

D103: this is an audit. It reports missing collisions; it never changes a world.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict

import mujoco
import numpy as np

PEN_MM = 1.0   # the "over 1 mm" threshold of the rule


def _name(m, obj, i):
    n = mujoco.mj_id2name(m, obj, i)
    return n if n else f"#{i}"


class Grouper:
    def __init__(self, m, groups=(), strip=""):
        self.m, self.rx = m, [(lab, re.compile(rx)) for lab, rx in groups]
        self.strip = strip

    def body(self, b):
        n = _name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
        if b == 0:
            return "world"
        for lab, rx in self.rx:
            if rx.search(n):
                return lab
        return n.replace(self.strip, "") if self.strip else n

    def geom(self, g):
        b = int(self.m.geom_bodyid[g])
        gn = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if gn:   # a named geom may be grouped by its own name (e.g. tabletop vs the table's legs)
            for lab, rx in self.rx:
                if lab.startswith("geom:") and rx.search(gn):
                    return lab[5:]
        if b == 0:   # world geoms: name them by the geom (floor, table, ...)
            n = _name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g)
            for lab, rx in self.rx:
                if rx.search(n):
                    return lab
            return n
        return self.body(b)


def _audit_geoms(m):
    inpair = set(m.pair_geom1.tolist()) | set(m.pair_geom2.tolist())
    by_body = defaultdict(list)
    for g in range(m.ngeom):
        by_body[int(m.geom_bodyid[g])].append(g)
    use = []
    for b, gs in by_body.items():
        coll = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g] or g in inpair]
        if b == 0:
            use += gs   # world geoms (floor, table, rig) are always partners
        elif coll:
            use += coll + [g for g in gs if g not in coll and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH]
        else:
            use += gs
    return sorted(set(use))


def _excluded(m):
    sig = set(int(s) for s in m.exclude_signature)
    return sig


def enabled(m, g1, g2, pairset, exsig):
    """(enabled: bool, why: str) for one geom pair, as MuJoCo 3.x decides it."""
    if (g1, g2) in pairset or (g2, g1) in pairset:
        return True, "pair"
    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
    w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
    if w1 == w2:
        return False, "same weld"
    if w1 == 0 and w2 == 0:
        return False, "both static"
    for s in ((b1 << 16) + b2, (b2 << 16) + b1):
        if s in exsig:
            return False, "exclude"
    if not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT):
        p1, p2 = int(m.body_weldid[m.body_parentid[w1]]), int(m.body_weldid[m.body_parentid[w2]])
        if (p1 == w2 and w2 != 0) or (p2 == w1 and w1 != 0):
            return False, "parent filter"
    if (m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]):
        return True, "contype"
    return False, "contype/conaffinity 0" if not (m.geom_contype[g1] or m.geom_conaffinity[g1]) or not (
        m.geom_contype[g2] or m.geom_conaffinity[g2]) else "bitmask mismatch"


def _adjacent(m, b1, b2):
    w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
    if w1 == w2:
        return True
    p1, p2 = int(m.body_weldid[m.body_parentid[w1]]), int(m.body_weldid[m.body_parentid[w2]])
    return (p1 == w2 and w2 != 0) or (p2 == w1 and w1 != 0)


def static_pairs(m, grouper=None, skip=()):
    """Every candidate geom pair (at least one side moves; not welded / adjacent) grouped into label pairs."""
    G = grouper or Grouper(m)
    geoms = _audit_geoms(m)
    pairset = set(zip(m.pair_geom1.tolist(), m.pair_geom2.tolist()))
    exsig = _excluded(m)
    out = {}
    gp = []
    for i, g1 in enumerate(geoms):
        for g2 in geoms[i + 1:]:
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 == b2 or _adjacent(m, b1, b2):
                continue
            if m.body_weldid[b1] == 0 and m.body_weldid[b2] == 0:
                continue
            l1, l2 = G.geom(g1), G.geom(g2)
            en0, _ = enabled(m, g1, g2, pairset, exsig)
            key = tuple(sorted((l1, l2))) + (("",) if en0 else (" [no contact]",))   # enabled / disabled geom pairs apart
            if any(re.search(s, key[0]) or re.search(s, key[1]) for s in skip):
                continue
            en, why = enabled(m, g1, g2, pairset, exsig)
            e = out.setdefault(key, dict(pair=f"{key[0]} - {key[1]}{key[2]}", geom_pairs=0, enabled=0, why=defaultdict(int)))
            e["geom_pairs"] += 1
            e["enabled"] += int(en)
            e["why"][why] += 1
            gp.append((g1, g2, key, en))
    for e in out.values():
        e["why"] = dict(e["why"])
        e["status"] = "ON" if e["enabled"] == e["geom_pairs"] else ("OFF" if e["enabled"] == 0 else "PARTIAL")
    return out, gp


class Audit:
    def __init__(self, m, groups=(), strip="", distmax=0.02, skip=()):
        self.m, self.G = m, Grouper(m, groups, strip)
        self.static, gp = static_pairs(m, self.G, skip)
        self.g1 = np.array([a for a, _, _, _ in gp], int)
        self.g2 = np.array([b for _, b, _, _ in gp], int)
        self.keys = sorted(self.static)
        kid = {k: i for i, k in enumerate(self.keys)}
        self.k = np.array([kid[k] for _, _, k, _ in gp], int)
        self.en = np.array([e for _, _, _, e in gp], bool)
        self.geomkey = {(int(a), int(b)): int(k) for a, b, k in zip(self.g1, self.g2, self.k)}
        self.geomkey.update({(b, a): k for (a, b), k in list(self.geomkey.items())})
        plane = mujoco.mjtGeom.mjGEOM_PLANE
        self.p1 = m.geom_type[self.g1] == plane
        self.p2 = m.geom_type[self.g2] == plane
        self.r1, self.r2 = m.geom_rbound[self.g1], m.geom_rbound[self.g2]
        self.distmax = distmax
        self.attempts = []
        self.ft = np.zeros(6)

    def begin(self, seed):
        n = len(self.keys)
        self.cur = dict(seed=seed, dmin=np.full(n, np.inf), tmin=np.full(n, np.nan), fmax=np.zeros(n),
                        cmin=np.full(n, np.inf), d0=None)

    def _lb(self, d):
        x1, x2 = d.geom_xpos[self.g1], d.geom_xpos[self.g2]
        lb = np.linalg.norm(x1 - x2, axis=1) - self.r1 - self.r2
        if self.p1.any():   # plane on side 1: distance along its normal
            n = d.geom_xmat[self.g1[self.p1]].reshape(-1, 3, 3)[:, :, 2]
            lb[self.p1] = np.einsum("ij,ij->i", x2[self.p1] - x1[self.p1], n) - self.r2[self.p1]
        if self.p2.any():
            n = d.geom_xmat[self.g2[self.p2]].reshape(-1, 3, 3)[:, :, 2]
            lb[self.p2] = np.einsum("ij,ij->i", x1[self.p2] - x2[self.p2], n) - self.r1[self.p2]
        return lb

    def sample(self, d, t):
        """Geometric signed distance of every audited pair (contact enabled or not) at this state."""
        lb = self._lb(d)
        c = self.cur
        far = lb >= self.distmax
        # pairs already known far: still a lower bound on their min distance
        for i in np.nonzero(~far)[0]:
            dist = mujoco.mj_geomDistance(self.m, d, int(self.g1[i]), int(self.g2[i]), self.distmax, None)
            k = self.k[i]
            if dist < c["dmin"][k]:
                c["dmin"][k], c["tmin"][k] = dist, t
        kf = self.k[far]
        if len(kf):
            v = np.minimum(lb[far], self.distmax)
            np.minimum.at(c["dmin"], kf, v)
        if c["d0"] is None:   # distances at the attempt's first sample (the start pose): separates a model's
            c["d0"] = c["dmin"].copy()   # built-in hull overlap (present at rest) from a crossing made by the motion

    def contacts(self, d, t=None):
        """Full-rate pass over the contact list: penetration and normal force of the enabled pairs."""
        c = self.cur
        for j in range(d.ncon):
            con = d.contact[j]
            k = self.geomkey.get((int(con.geom1), int(con.geom2)))
            if k is None:
                continue
            if con.dist < c["cmin"][k]:
                c["cmin"][k] = con.dist
                if con.dist < c["dmin"][k]:
                    c["dmin"][k], c["tmin"][k] = con.dist, (t if t is not None else np.nan)
            mujoco.mj_contactForce(self.m, d, j, self.ft)
            if self.ft[0] > c["fmax"][k]:
                c["fmax"][k] = self.ft[0]

    def end(self, success=None, **extra):
        c = self.cur
        c["success"] = None if success is None else bool(success)
        c.update(extra)
        self.attempts.append(c)

    # ---------- results ----------
    def records(self):
        P = [self.static[k]["pair"] for k in self.keys]
        St = [self.static[k]["status"] for k in self.keys]
        return [dict(seed=a["seed"], success=bool(a["success"]), keys=P, status=St, dmin=a["dmin"].tolist(),
                     tmin=a["tmin"].tolist(), fmax=a["fmax"].tolist(),
                     d0=None if a["d0"] is None else a["d0"].tolist()) for a in self.attempts]

    def table(self):
        rows, _ = rows_from_records(self.records())
        for r in rows:
            k = next(k for k in self.keys if self.static[k]["pair"] == r["pair"])
            r["why"], r["enabled"] = self.static[k]["why"], f"{self.static[k]['enabled']}/{self.static[k]['geom_pairs']}"
            if not self.static[k]["enabled"] or getattr(self, "no_force", False):
                r["peak_force_N"] = None   # no contact, or replayed states (forces need the live simulation)
        return rows

    def summary(self):
        rows = self.table()
        _, S = rows_from_records(self.records())
        S["crossed_off_pairs"] = [(r["pair"], r["max_pen_mm"], r["attempts_crossing"]) for r in rows
                                  if r["status"] != "ON" and r["attempts_crossing"]]
        S["rows"] = rows
        return S

    def card_line(self):
        S = self.summary()
        on = [r for r in S["rows"] if r["status"] == "ON"]
        worst_on = max(on, key=lambda r: r["max_pen_mm"]) if on else None
        cr = "; ".join(f"{p} {mm:.0f} mm in {n}" for p, mm, n in S["crossed_off_pairs"]) or "none"
        return (f"contact audit: {len(self.keys)} body pairs, {sum(r['status'] == 'ON' for r in S['rows'])} with contact on; "
                f"no-contact pairs crossed > 1 mm: {cr}; deepest enabled-pair penetration "
                f"{worst_on['max_pen_mm'] if worst_on else 0:.1f} mm ({worst_on['pair'] if worst_on else '-'}); "
                f"{S['attempts']} attempts, successes {S['successes']} -> {S['successes_clean']} clean")


def crossing(D, D0, tol=PEN_MM / 1000):
    """An attempt crosses a pair when its deepest point is > 1 mm inside AND > 1 mm deeper than at the start pose."""
    return (D < -tol) & (D < D0 - tol)


def rows_from_records(recs):
    """Pair table from per-attempt records {seed, success, keys, status, dmin (m), tmin, fmax} (e.g. a batch's JSON)."""
    keys, status = recs[0]["keys"], recs[0]["status"]
    D = np.array([r["dmin"] for r in recs], float)
    F = np.array([r.get("fmax", [0.0] * len(keys)) for r in recs], float)
    T = np.array([r.get("tmin", [np.nan] * len(keys)) for r in recs], float)
    S = np.array([bool(r["success"]) for r in recs])
    rows = []
    for k, key in enumerate(keys):
        pen = np.maximum(0.0, -D[:, k]) * 1000
        w = int(np.argmax(pen))
        rows.append(dict(pair=key, status=status[k], min_dist_mm=round(float(D[:, k].min()) * 1000, 2),
                         max_pen_mm=round(float(pen.max()), 2), attempts_over_1mm=int((pen > PEN_MM).sum()),
                         successes_over_1mm=int(((pen > PEN_MM) & S).sum()), peak_force_N=round(float(F[:, k].max()), 1),
                         worst_seed=recs[w]["seed"], worst_t=None if np.isnan(T[w, k]) else round(float(T[w, k]), 3),
                         why={}, enabled=status[k]))
    rows.sort(key=lambda r: (-r["max_pen_mm"], r["pair"]))
    off = [k for k in range(len(keys)) if status[k] != "ON"]
    D0 = np.array([r["d0"] if r.get("d0") is not None else [np.inf] * len(keys) for r in recs], float)
    X = crossing(D, D0)
    bad = np.any(X[:, off], axis=1) if off else np.zeros(len(recs), bool)
    for r in rows:
        k = keys.index(r["pair"])
        r["overlap_at_start_mm"] = round(float(np.maximum(0, -D0[:, k]).max()) * 1000, 2) if np.isfinite(D0[:, k]).any() else None
        r["attempts_crossing"] = int(X[:, k].sum())
        r["successes_crossing"] = int((X[:, k] & S).sum())
    return rows, dict(attempts=len(recs), successes=int(S.sum()), successes_clean=int((S & ~bad).sum()),
                      attempts_crossing_off_pair=int(bad.sum()),
                      crossing_seeds=[recs[i]["seed"] for i in np.nonzero(bad)[0]])


def markdown(rows, top=40):
    h = ("| pair | contact | enabled geom pairs (why off) | min distance (mm) | overlap at start (mm) | max penetration (mm) | "
         "attempts crossing | successes crossing | peak force (N) | worst seed @ t |\n|---|---|---|---|---|---|---|---|---|---|\n")
    out = []
    for r in rows[:top]:
        why = ", ".join(f"{k} {v}" for k, v in r["why"].items() if k not in ("pair", "contype"))
        out.append(f"| {r['pair']} | {r['status']} | {r['enabled']}{' (' + why + ')' if why else ''} | {r['min_dist_mm']:.1f} | "
                   f"{r.get('overlap_at_start_mm')} | {r['max_pen_mm']:.1f} | "
                   f"{r['attempts_crossing']} | {r['successes_crossing']} | {'-' if r['peak_force_N'] is None else r['peak_force_N']} | "
                   f"{r['worst_seed']} @ {r['worst_t']} |")
    return h + "\n".join(out)


def replay(world, files, key="t_qpos", cols="1:", groups=(), strip="", every=1, skip=(), success_key=("credit", "success"), distmax=0.02):
    m = mujoco.MjModel.from_xml_path(world)
    d = mujoco.MjData(m)
    a = Audit(m, groups, strip, skip=skip, distmax=distmax)
    a.no_force = True
    c0, c1 = (cols.split(":") + [""])[:2]
    for f in files:
        z = np.load(f)
        X = z[key]
        Q = X[:, int(c0 or 0): (int(c1) if c1 else None)]
        T = X[:, 0]
        seed = int(re.findall(r"(\d+)", f.split("/")[-1])[-1])
        succ = None
        for sk in success_key:
            if sk in z.files:
                succ = float(z[sk]) >= 1.0 - 1e-9 if sk == "credit" else bool(z[sk])
                break
        a.begin(seed)
        for i in range(0, len(Q), every):
            d.qpos[:] = Q[i, :m.nq]
            mujoco.mj_kinematics(m, d)
            a.sample(d, float(T[i]))
        a.end(success=succ)
    return a


def _groups(gs):
    return [tuple(g.split("=", 1)) for g in gs or []]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static")
    s.add_argument("--world", required=True)
    s.add_argument("--group", action="append")
    s.add_argument("--strip", default="")
    r = sub.add_parser("replay")
    r.add_argument("--world", required=True)
    r.add_argument("--npz", required=True, help="glob")
    r.add_argument("--key", default="t_qpos")
    r.add_argument("--cols", default="1:")
    r.add_argument("--group", action="append")
    r.add_argument("--strip", default="")
    r.add_argument("--skip", action="append", default=[])
    r.add_argument("--every", type=int, default=1)
    r.add_argument("--out", default="")
    r.add_argument("--md", default="")
    r.add_argument("--distmax", type=float, default=0.02, help="m: distances above it are reported as >= it")
    a = ap.parse_args()
    if a.cmd == "static":
        m = mujoco.MjModel.from_xml_path(a.world)
        st, _ = static_pairs(m, Grouper(m, _groups(a.group), a.strip))
        for k, v in sorted(st.items()):
            print(v["status"], v["pair"], v["enabled"], "/", v["geom_pairs"], v["why"])
    else:
        files = sorted(glob.glob(a.npz))
        A = replay(a.world, files, a.key, a.cols, _groups(a.group), a.strip, a.every, a.skip, distmax=a.distmax)
        S = A.summary()
        print(markdown(S["rows"]))
        if a.md:
            open(a.md, "w").write(markdown(S["rows"], 200) + "\n\n" + A.card_line() + "\n")
        print(A.card_line())
        if a.out:
            json.dump(dict(summary={k: v for k, v in S.items() if k != "rows"}, rows=S["rows"], records=A.records()),
                      open(a.out, "w"), default=float)

