//! The dynamics base library: the interfaces and the physics a dynamic skill starts from.
//!
//! - [`abi`]: the per-tick observation / command interface (lab-owned, ABI version 1).
//! - [`tracker`]: the tracker reader: a fixed-capacity sample buffer filled from each tick's observation.
//! - [`bounce`]: the bounce law's equations (restitution `e(v_n)`, Coulomb slide-or-roll with the ball's inertia,
//!   spin out; plane crossing time): the world's physics as a documented, tested library, not a skill.
//! - [`estimator`], [`predictor`], [`planner`], [`stroke`]: EMPTY modules (interfaces and their checks), to be
//!   written. Each empty implementation answers "not confident" (no estimate, no prediction, no plan), never a guess.
//!
//! Nothing in this crate clamps, bounds or rate limits a command: limits, if any, belong to the controls written on
//! top of it.

pub use jl_dyn_abi as abi;

pub mod bounce;
pub mod estimator;
pub mod planner;
pub mod predictor;
pub mod stroke;
pub mod tracker;

/// A 3-vector.
pub type V3 = [f64; 3];

#[must_use]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[must_use]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1].mul_add(b[2], -(a[2] * b[1])), a[2].mul_add(b[0], -(a[0] * b[2])), a[0].mul_add(b[1], -(a[1] * b[0]))]
}

#[must_use]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[must_use]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[must_use]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
