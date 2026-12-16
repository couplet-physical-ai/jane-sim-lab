//! The event bounce law: a rigid ball against a planar face.
//!
//! The rigid impact map with restitution as a function of the normal impact speed and Coulomb stick-or-slide with
//! the ball's own inertia. Model values (restitution, friction, inertia ratio) are parameters, never bounds.

use crate::{add, cross, dot, scale, sub, V3};

/// Gravity (m/s^2), +z up.
pub const G: V3 = [0.0, 0.0, -9.81];

/// Inertia ratio `I / (m r^2)` of a hollow shell (table-tennis ball).
pub const A_SHELL: f64 = 2.0 / 3.0;
/// Inertia ratio of a solid ball.
pub const A_SOLID: f64 = 2.0 / 5.0;

/// Normal restitution against the normal impact speed: `e0 - slope * v_n` (slope 0 = constant).
#[must_use]
pub fn e_of_vn(vn: f64, e0: f64, slope: f64) -> f64 {
    slope.mul_add(-vn, e0)
}

/// The ball and face model of one impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// unit face normal, pointing toward the ball
    pub normal: V3,
    pub radius: f64,
    pub restitution: f64,
    /// Coulomb friction coefficient
    pub mu: f64,
    /// inertia ratio `I / (m r^2)`
    pub inertia: f64,
}

/// The result of one impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    /// ball velocity relative to the face, after
    pub v_rel: V3,
    /// ball spin after (rad/s)
    pub spin: V3,
    /// impulse on the ball per unit mass
    pub j_per_mass: V3,
    /// true when friction ended the slip (rolling at separation), false when the ball slid through the impact
    pub rolled: bool,
}

/// Rigid ball-on-face impact with Coulomb stick-or-slide.
///
/// `v_rel` is the ball velocity minus the face velocity at the contact point, `spin` the ball's spin. The tangential
/// impulse is the one that ends in rolling, unless that exceeds `mu` times the normal impulse.
#[must_use]
pub fn impact_map(v_rel: V3, spin: V3, c: &Contact) -> Impact {
    let n = c.normal;
    let vn = dot(v_rel, n);
    let jn = -(1.0 + c.restitution) * vn;
    let v_t = sub(v_rel, scale(n, vn));
    let arm = scale(n, -c.radius);
    let slip = add(v_t, cross(spin, arm));
    let speed = (dot(slip, slip) + 1e-18).sqrt();
    let t_hat = scale(slip, 1.0 / speed);
    let jt_roll = speed * c.inertia / (1.0 + c.inertia);
    let rolled = jt_roll <= c.mu * jn;
    let jt = if rolled { jt_roll } else { c.mu * jn };
    let j = sub(scale(n, jn), scale(t_hat, jt));
    let spin_out = add(spin, scale(cross(arm, scale(t_hat, -jt)), 1.0 / (c.inertia * c.radius * c.radius)));
    Impact { v_rel: add(v_rel, j), spin: spin_out, j_per_mass: j, rolled }
}

/// Ballistic (vacuum) state after `tau` seconds: (position, velocity).
#[must_use]
pub fn ballistic(p: V3, v: V3, tau: f64) -> (V3, V3) {
    (add(add(p, scale(v, tau)), scale(G, 0.5 * tau * tau)), add(v, scale(G, tau)))
}

/// A static plane: a point on it and its unit normal (toward the free side).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub point: V3,
    pub normal: V3,
}

/// First time `tau >= 0` at which a ballistic ball (center `p`, velocity `v`, radius `radius`) touches the face, or
/// None if it does not within `horizon` (or starts through it).
#[must_use]
pub fn plane_crossing(p: V3, v: V3, radius: f64, face: &Face, horizon: f64) -> Option<f64> {
    let gap0 = dot(sub(p, face.point), face.normal) - radius;
    let qa = 0.5 * dot(G, face.normal);
    let qb = dot(v, face.normal);
    if gap0 < 0.0 {
        return None;
    }
    let tau = if qa.abs() > 1e-12 {
        let disc = qb.mul_add(qb, -4.0 * qa * gap0);
        if disc < 0.0 {
            return None;
        }
        let root = disc.sqrt();
        let r1 = (-qb - root) / (2.0 * qa);
        let r2 = (-qb + root) / (2.0 * qa);
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        if lo >= 0.0 {
            lo
        } else if hi >= 0.0 {
            hi
        } else {
            return None;
        }
    } else if qb < 0.0 {
        -gap0 / qb
    } else {
        return None;
    };
    (tau <= horizon).then_some(tau)
}

/// The state just after a bounce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounce {
    pub tau: f64,
    pub p: V3,
    pub v: V3,
    pub spin: V3,
}

/// Fly to a static face and bounce (vacuum flight; drag and Magnus belong to the estimator). The restitution
/// follows `e_of_vn(v_n, e0, e_slope)`; `contact.restitution` is ignored.
#[must_use]
pub fn fly_and_bounce(p: V3, v: V3, spin: V3, face: &Face, contact: &Contact, e_slope: f64, horizon: f64)
                      -> Option<Bounce> {
    let tau = plane_crossing(p, v, contact.radius, face, horizon)?;
    let (pc, vc) = ballistic(p, v, tau);
    let e = e_of_vn(-dot(vc, face.normal), contact.restitution, e_slope);
    let im = impact_map(vc, spin, &Contact { restitution: e, normal: face.normal, ..*contact });
    Some(Bounce { tau, p: pc, v: im.v_rel, spin: im.spin })
}

#[cfg(test)]
mod tests {
    use super::*;

    const UP: V3 = [0.0, 0.0, 1.0];

    fn close(a: V3, b: V3, tol: f64) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < tol)
    }

    fn contact(e: f64, mu: f64) -> Contact {
        Contact { normal: UP, radius: 0.02, restitution: e, mu, inertia: A_SHELL }
    }

    /// Reference values computed independently in numpy (r 0.02, e 0.9).
    #[test]
    fn matches_trainer_law() {
        let cases: [(V3, V3, f64, V3, V3); 3] = [
            ([2.0, 0.0, -5.0], [0.0, 0.0, 0.0], 0.25, [1.2, 0.0, 4.5], [0.0, 60.0, 0.0]),
            ([4.0, 1.0, -3.0], [0.0, 60.0, 10.0], 0.1,
             [3.463_207_110_390_942_8, 0.808_288_253_711_051, 2.699_999_999_999_999_3],
             [-14.378_380_971_671_177, 100.259_466_720_679_28, 10.0]),
            ([0.3, 0.0, -6.0], [0.0, -200.0, 0.0], 0.3, [-1.42, 0.0, 5.399_999_999_999_999], [0.0, -71.0, 0.0]),
        ];
        for (v, w, mu, vo, wo) in cases {
            let im = impact_map(v, w, &contact(0.9, mu));
            assert!(close(im.v_rel, vo, 1e-9), "{:?} vs {vo:?}", im.v_rel);
            assert!(close(im.spin, wo, 1e-7), "{:?} vs {wo:?}", im.spin);
        }
    }

    #[test]
    fn normal_restitution_and_frictionless_energy() {
        let im = impact_map([1.0, 0.0, -4.0], [0.0; 3], &contact(1.0, 0.0));
        assert!(close(im.v_rel, [1.0, 0.0, 4.0], 1e-12));
        let im = impact_map([0.0, 0.0, -4.0], [0.0; 3], &contact(0.8, 0.3));
        assert!(close(im.v_rel, [0.0, 0.0, 3.2], 1e-12));
    }

    #[test]
    fn stick_ends_rolling() {
        let c = contact(0.9, 5.0);
        let im = impact_map([2.0, 0.0, -3.0], [0.0, 30.0, 0.0], &c);
        assert!(im.rolled);
        let cp = add(im.v_rel, cross(im.spin, scale(UP, -c.radius)));
        assert!(close(cp, [0.0, 0.0, cp[2]], 1e-9));
    }

    #[test]
    fn e_line() {
        assert!((e_of_vn(10.0, 0.99, 0.0306) - 0.684).abs() < 1e-12);
    }

    #[test]
    fn crossing_and_bounce() {
        let floor = Face { point: [0.0; 3], normal: UP };
        let t = plane_crossing([0.0, 0.0, 1.0], [0.0; 3], 0.02, &floor, 2.0);
        assert!(t.is_some_and(|t| (t - (2.0 * 0.98 / 9.81_f64).sqrt()).abs() < 1e-12));
        let b = fly_and_bounce([0.0, 0.0, 1.0], [0.0; 3], [0.0; 3], &floor, &contact(0.9, 0.2), 0.0, 2.0);
        let v_up = 0.9 * (2.0 * 9.81 * 0.98_f64).sqrt();
        assert!(b.is_some_and(|b| (b.p[2] - 0.02).abs() < 1e-9 && (b.v[2] - v_up).abs() < 1e-9));
        assert!(plane_crossing([0.0, 0.0, 1.0], [0.0, 0.0, 5.0], 0.02, &floor, 0.1).is_none());
    }
}
