"""Rolling resistance of a ball on a surface: ONE explicit law for every engine (jh-l13-dyn-reset, Dec 1 2026; prereg
Amendment 12: "the lab world carries one rolling-resistance model on both engines").

PhysX has no rolling resistance (a sphere on a box rolls on forever but for the body's damping). The law here is the
classical rolling-resistance couple M = c_rr N r opposing the rolling motion of a sphere on a flat surface (Coulomb's
rolling friction; c_rr dimensionless, = the lever length over the radius). For a sphere of inertia I = k m r^2 rolling
without slip it decelerates the centre at a = c_rr g / (1 + k) (5/7 c_rr g for a solid sphere, k = 0.4); the law is
applied as that velocity change after every physics step (the impulse of the couple over the step), the horizontal
spin scaled with the speed so a rolling ball keeps rolling; it never reverses the motion (stops at 0). Applied while
the ball's centre is within ``band`` of the surface top plus its radius (resting on it). It is a physics property of
the ball / surface pair, NOT a limit (D103 unaffected): it removes no motion the real ball keeps.

Authored on the ball prim (customData), nothing else in the stage touched, every other stage unchanged:
    customData = { double "exowatt:c_rr" = 0.005; double "exowatt:rr_surface_z" = 0.88201;
                   double "exowatt:rr_radius" = 0.014; double "exowatt:rr_k" = 0.4 }     (z in stage metres)
The same function (``step_velocity``) is what the second engine's twin applies after each MuJoCo step.
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger("lab.rolling_resistance")
G = 9.81


def step_velocity(lv, av, c_rr: float, k: float, h: float, g: float = G):
    """New (lv, av) after one step of h s of the rolling-resistance couple (z up). lv, av: 3-vectors (copied)."""
    lv, av = np.array(lv, float), np.array(av, float)
    sp = math.hypot(lv[0], lv[1])
    if sp <= 0.0 or c_rr <= 0.0:
        return lv, av, False
    a = c_rr * g / (1.0 + k)
    f = max(0.0, 1.0 - a * h / sp)
    lv[0] *= f
    lv[1] *= f
    av[0] *= f
    av[1] *= f
    return lv, av, True


class RollingResistance:
    def __init__(self, be, items: list[dict]):
        self.be, self.items = be, items
        self.views = {}
        self.applied = 0
        self.steps = 0

    def info(self) -> dict:
        return dict(bodies=[{k: v for k, v in it.items() if k != "path"} | {"path": it["path"]} for it in self.items],
                    steps=self.steps, applied=self.applied)

    def after_step(self) -> None:
        from isaacsim.core.experimental.prims import RigidPrim

        be = self.be
        h = getattr(be, "physics_dt", be.dt)
        self.steps += 1
        for it in self.items:
            v = self.views.get(it["path"])
            if v is None or not v.is_physics_tensor_entity_valid():
                v = self.views[it["path"]] = RigidPrim(it["path"])
            z = float(v.get_world_poses()[0].numpy().reshape(-1)[2])
            if abs(z - (it["surface_z"] + it["radius"])) > it["band"]:
                continue
            lv, av = (x.numpy().reshape(-1) for x in v.get_velocities())
            lv2, av2, did = step_velocity(lv, av, it["c_rr"], it["k"], h)
            if did:
                v.set_velocities(linear_velocities=[lv2.tolist()], angular_velocities=[av2.tolist()])
                self.applied += 1


def gate(be) -> RollingResistance | None:
    """A stage whose rigid bodies author exowatt:c_rr: the law on those bodies; any other stage: None (nothing touched)."""
    UP = be._UsdPhysics
    items = []
    for p in be.stage.Traverse():
        if not p.HasAPI(UP.RigidBodyAPI):
            continue
        cd = p.GetCustomData()
        if "exowatt:c_rr" not in cd:
            continue
        items.append(dict(path=p.GetPath().pathString, c_rr=float(cd["exowatt:c_rr"]),
                          surface_z=float(cd["exowatt:rr_surface_z"]), radius=float(cd["exowatt:rr_radius"]),
                          k=float(cd.get("exowatt:rr_k", 0.4)), band=float(cd.get("exowatt:rr_band", 0.001))))
    if not items:
        return None
    log.info("rolling resistance on %s", items)
    return RollingResistance(be, items)
