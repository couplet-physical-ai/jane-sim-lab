# scratch GPU per-body diagnostic for denstone_carton_open (not shipped)
# usage: python.sh _diag_gpu.py <case> [<case> ...]
import sys
import math
cases = sys.argv[1:] or ["base"]
sys.argv = [sys.argv[0], "denstone_carton_open", "--gpu"]
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "_lib"))
import validate_isaac as vi  # noqa: E402  (boots Kit, parses ARGS from sys.argv)
import numpy as np  # noqa: E402
from pxr import Usd, UsdPhysics, PhysxSchema, Sdf, Gf, UsdGeom  # noqa: E402

vi.ASSET_PATH = vi.EQ / "denstone_carton_open" / "denstone_carton_open.usda"


def edits_for(case):
    def ed(st):
        root = st.GetPrimAtPath("/World/denstone_carton_open")
        for opt in case.split("+"):
            if opt == "base":
                continue
            if opt.startswith("lift"):            # lift free balls by N micro-metres... value in mm
                dz = float(opt[4:]) / 1000
                for p in st.GetPrimAtPath("/World/denstone_carton_open/balls").GetChildren():
                    op = [o for o in UsdGeom.Xformable(p).GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]
                    v = op.Get()
                    op.Set(Gf.Vec3d(v[0], v[1], v[2] + dz))
            if opt.startswith("clumpco"):          # contact offset on clump spheres (mm)
                co = float(opt[7:]) / 1000
                for p in Usd.PrimRange(st.GetPrimAtPath("/World/denstone_carton_open/carton/collision")):
                    if p.GetName().startswith("s_") and p.HasAPI(UsdPhysics.CollisionAPI):
                        a = PhysxSchema.PhysxCollisionAPI.Apply(p)
                        a.CreateContactOffsetAttr(co)
                        a.CreateRestOffsetAttr(0.0)
            if opt.startswith("ballco"):
                co = float(opt[6:]) / 1000
                for p in Usd.PrimRange(st.GetPrimAtPath("/World/denstone_carton_open/balls")):
                    if p.HasAPI(UsdPhysics.CollisionAPI):
                        a = PhysxSchema.PhysxCollisionAPI.Apply(p)
                        a.CreateContactOffsetAttr(co)
                        a.CreateRestOffsetAttr(0.0)
            if opt.startswith("depen"):
                v = float(opt[5:])
                for p in st.GetPrimAtPath("/World/denstone_carton_open/balls").GetChildren():
                    for q in Usd.PrimRange(p):
                        if q.HasAPI(UsdPhysics.RigidBodyAPI):
                            PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateMaxDepenetrationVelocityAttr(v)
                q = st.GetPrimAtPath("/World/denstone_carton_open/carton")
                PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateMaxDepenetrationVelocityAttr(v)
            if opt == "noccd":
                for q in Usd.PrimRange(root):
                    if q.HasAPI(UsdPhysics.RigidBodyAPI):
                        PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateEnableCCDAttr(False)
                PhysxSchema.PhysxSceneAPI(st.GetPrimAtPath("/World/PhysicsScene")).GetEnableCCDAttr().Set(False)
            if opt == "noflaps":
                for s in ("yp", "yn", "xp", "xn"):
                    st.GetPrimAtPath(f"/World/denstone_carton_open/flap_{s}").SetActive(False)
                    st.GetPrimAtPath(f"/World/denstone_carton_open/joints/crease_{s}").SetActive(False)
            if opt == "fixcarton":
                j = UsdPhysics.FixedJoint.Define(st, "/World/fixc")
                j.CreateBody1Rel().SetTargets([Sdf.Path("/World/denstone_carton_open/carton")])
                T = vi.usd_world_T(st.GetPrimAtPath("/World/denstone_carton_open/carton"))
                j.CreateLocalPos0Attr(Gf.Vec3f(*T[:3, 3].tolist()))
            if opt.startswith("iter"):
                n = int(opt[4:])
                for q in Usd.PrimRange(root):
                    if q.HasAPI(UsdPhysics.RigidBodyAPI):
                        PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateSolverPositionIterationCountAttr(n)
            if opt.startswith("nballs"):
                n = int(opt[6:])
                for i, p in enumerate(st.GetPrimAtPath("/World/denstone_carton_open/balls").GetChildren()):
                    if i >= n:
                        p.SetActive(False)
            if opt.startswith("only"):
                lo, hi = (int(v) for v in opt[4:].split("-"))
                for i, p in enumerate(st.GetPrimAtPath("/World/denstone_carton_open/balls").GetChildren()):
                    if not (lo <= i <= hi):
                        p.SetActive(False)
            if opt == "even":
                for i, p in enumerate(st.GetPrimAtPath("/World/denstone_carton_open/balls").GetChildren()):
                    if i % 2:
                        p.SetActive(False)
            if opt.startswith("parts"):
                PhysxSchema.PhysxSceneAPI(st.GetPrimAtPath("/World/PhysicsScene")).CreateGpuMaxNumPartitionsAttr(int(opt[5:]))
            if opt == "gpubuf":
                sa = PhysxSchema.PhysxSceneAPI(st.GetPrimAtPath("/World/PhysicsScene"))
                sa.CreateGpuMaxRigidContactCountAttr(524288 * 8)
                sa.CreateGpuMaxRigidPatchCountAttr(81920 * 8)
                sa.CreateGpuFoundLostPairsCapacityAttr(262144 * 8)
                sa.CreateGpuCollisionStackSizeAttr(67108864 * 4)
                sa.CreateGpuHeapCapacityAttr(67108864 * 4)
                sa.CreateGpuTempBufferCapacityAttr(16777216 * 8)
            if opt == "stab":
                PhysxSchema.PhysxSceneAPI(st.GetPrimAtPath("/World/PhysicsScene")).CreateEnableStabilizationAttr(True)
            if opt == "pcm0":
                PhysxSchema.PhysxSceneAPI(st.GetPrimAtPath("/World/PhysicsScene")).CreateEnableEnhancedDeterminismAttr(True)
    return ed


def run(case):
    st, _ = vi.build_stage(edits=edits_for(case))
    bodies = [str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath("/World/denstone_carton_open"))
              if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.IsActive()]
    vi.SIMI.attach_stage(vi.omni.usd.get_context().get_stage_id())
    prims = [st.GetPrimAtPath(b) for b in bodies]
    p0 = np.array([vi.usd_world_T(p)[:3, 3] for p in prims])
    t = 0.0
    first = {}
    hist = []
    for k in range(int(3.0 * vi.HZ)):
        vi.SIMI.simulate(vi.DT, t)
        vi.SIMI.fetch_results()
        t += vi.DT
        if k < 24 or (k + 1) % 12 == 0:
            P = np.array([vi.usd_world_T(p)[:3, 3] for p in prims])
            d = np.linalg.norm(P - p0, axis=1)
            hist.append((round(t, 4), float(d.max()), bodies[int(d.argmax())].split("/")[-1], (P - p0)[int(d.argmax())]))
            for i in np.nonzero(d > 0.003)[0]:
                first.setdefault(i, (round(t, 4), (P - p0)[i].round(4).tolist()))
    vi.SIMI.detach_stage()
    P = np.array([vi.usd_world_T(p)[:3, 3] for p in prims])
    d = np.linalg.norm(P - p0, axis=1)
    order = np.argsort(-d)[:8]
    print(f"[diag] CASE {case}: bodies {len(bodies)} worst {d.max()*1000:.1f} mm; n>3mm {int((d>0.003).sum())}, n>50mm {int((d>0.05).sum())}")
    for i in order:
        print(f"[diag]   {bodies[i].split('/')[-1]} final disp {d[i]*1000:.1f} mm dz {1000*(P[i,2]-p0[i,2]):+.2f} first>3mm {first.get(i)}")
    for h in hist[:12] + hist[12::12]:
        print(f"[diag]   t {h[0]} max {h[1]*1000:.2f} mm ({h[2]}) d={np.round(h[3]*1000,2).tolist()}")
    sys.stdout.flush()


for c in cases:
    try:
        run(c)
    except Exception as e:  # noqa: BLE001
        import traceback
        print("[diag] CASE", c, "ERROR", traceback.format_exc())
vi.APP.close()
