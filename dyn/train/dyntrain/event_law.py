"""Event-driven ball impact law (sim-fidelity.md 4.1.7(b); architecture.md A-4): a selectable CONTACT MODE for ball
impacts against planar faces (table, wall, paddle face). The ball has no engine contact with those faces; when a
physics step ends with the ball through a face, the crossing time inside the step is back-solved, the calibrated
rigid impact map is applied at that time (restitution e(v_n), Coulomb slide-or-roll with the ball's own inertia,
spin out), the rest of the step is re-propagated ballistically, and the reaction impulse is returned for the face's
body (a paddle must feel the ball). Rate-independent from 240 Hz up for planes; edges, rims and meshes keep the
engine's contact (native mode).

STATUS (Hegemon 19:2xZ Dec 1): built as a selectable mode; NO counted R4+ policy uses it before the overseer's ruling
(architecture A-4 + the PhysX probe physx-ball.md V4). Native contact (>= 8 / 16 steps per contact) stays the default.

Backend-neutral: arrays and an `xp` namespace (numpy or jax.numpy), no in-place writes, batched over envs [N, ...].
"""
import numpy as np

G = 9.81


def e_of_vn(xp, vn, e0=0.94, e_slope=0.0):
    """Normal restitution vs normal impact speed (m/s): e0 - e_slope * vn. The default (slope 0) is a constant e; the
    table-tennis calibration uses sim-fidelity 1.1's Inaba et al. 2017 lines (e.g. e0 0.99, slope 0.0306 = the steeper
    line: 0.95 at 2 m/s, 0.70 at 10 m/s). A model value, randomized under DR, not a bound."""
    return e0 - e_slope * vn


def impact_map(xp, v_rel, w, n, r, e, mu, a=2.0 / 3.0):
    """Rigid ball-on-face impact in the face's frame of motion. v_rel [N,3] ball velocity minus face velocity at the
    contact point, w [N,3] ball spin (rad/s), n [N,3] unit face normal (pointing toward the ball), r ball radius,
    e [N] restitution, mu [N] Coulomb friction, a = I / (m r^2) (2/3 hollow shell, 2/5 solid).
    Returns (v_rel_out, w_out, J_per_mass [N,3]) with J the impulse on the ball divided by its mass."""
    vn = (v_rel * n).sum(-1)                                     # < 0 when approaching
    jn = -(1.0 + e) * vn                                         # normal impulse / m (>= 0)
    # contact-point slip velocity: v_t + w x (-r n)
    v_t = v_rel - vn[..., None] * n
    slip = v_t + xp.cross(w, -r * n)
    s = xp.sqrt((slip ** 2).sum(-1) + 1e-18)
    t_hat = slip / s[..., None]
    jt_roll = s * a / (1.0 + a)                                  # tangential impulse that ends in rolling
    jt = xp.where(jt_roll <= mu * jn, jt_roll, mu * jn)          # Coulomb: stick (roll) or slide
    J = jn[..., None] * n - jt[..., None] * t_hat
    v_out = v_rel + J
    # torque impulse of the friction force at the contact point (-r n): dL = (-r n) x (-jt t_hat) m
    w_out = w + xp.cross(-r * n, -jt[..., None] * t_hat) / (a * r * r)
    return v_out, w_out, J


def resolve_plane(xp, p_prev, v_prev, p, v, w, dt, face_p, face_n, face_v, r, e0, e_slope, mu, a=2.0 / 3.0,
                  active=None):
    """One physics step's event check for a ball against one planar face per env (face point face_p, unit normal
    face_n toward the free side, face velocity face_v, all [N,3]). p_prev / v_prev: ball state at the start of the
    step, p / v / w: at its end (as the engine left it, without contact). If the ball crossed the face from the free
    side during the step: back-solve the crossing time tc (ballistic between samples), apply impact_map there and
    re-propagate (dt - tc) ballistically. Returns (p_out, v_out, w_out, hit [N] bool, J_per_mass [N,3]).
    Gravity and drag inside one step are taken ballistic (drag changes speed by < 0.1 % per 1 ms step at 15 m/s)."""
    g = xp.asarray(np.array([0.0, 0.0, -G]))
    d0 = ((p_prev - face_p) * face_n).sum(-1) - r                # signed gap at step start
    d1 = ((p - face_p - face_v * dt) * face_n).sum(-1) - r      # at step end (face moved)
    vn0 = ((v_prev - face_v) * face_n).sum(-1)
    hit = (d0 >= 0.0) & (d1 < 0.0) & (vn0 < 0.0)
    if active is not None:
        hit = hit & active
    # gap(t) = d0 + vn0 t + 0.5 gn t^2 with gn = g . n (the face moves at constant velocity within the step)
    gn = (g * face_n).sum(-1)
    A, B, C = 0.5 * gn, vn0, d0
    disc = xp.maximum(B * B - 4 * A * C, 0.0)
    A_safe = xp.where(xp.abs(A) > 1e-9, A, 1.0)
    t_quad = (-B - xp.sqrt(disc)) / (2 * A_safe)                 # first crossing for either sign of A
    t_lin = -C / xp.where(B == 0, -1e-9, B)
    tq = xp.where(xp.abs(A) > 1e-9, t_quad, t_lin)
    tc = xp.where(hit, xp.minimum(xp.maximum(tq, 0.0), dt), 0.0)
    v_c = v_prev + g * tc[..., None]
    p_c = p_prev + v_prev * tc[..., None] + 0.5 * g * (tc ** 2)[..., None]
    e = e_of_vn(xp, -(((v_c - face_v) * face_n).sum(-1)), e0, e_slope)
    v_rel_o, w_o, J = impact_map(xp, v_c - face_v, w, face_n, r, e, mu, a)
    v_o = v_rel_o + face_v
    rem = (dt - tc)[..., None]
    p_new = p_c + v_o * rem + 0.5 * g * rem ** 2
    v_new = v_o + g * rem
    hit_ = hit[..., None]
    return (xp.where(hit_, p_new, p), xp.where(hit_, v_new, v), xp.where(hit_, w_o, w), hit,
            xp.where(hit_, J, 0.0))
