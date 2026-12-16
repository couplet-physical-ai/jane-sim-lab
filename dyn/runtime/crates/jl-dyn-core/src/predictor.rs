//! Predictor.
//!
//! Predictor (EMPTY, to be written). Rolls an estimated ball state through the predicted events (table, wall,
//! paddle bounces: `crate::bounce`) to the strike region and answers the crossing of a hitting plane. At each
//! strike the robot's own strike specification starts the next prediction (pre-position from the own hit).

use crate::estimator::BallState;
use crate::planner::StrikeSpec;
use crate::V3;

/// A predicted crossing of the hitting plane.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Crossing {
    pub t: f64,
    pub p: V3,
    pub v: V3,
    pub w: V3,
    /// 1-sigma of the crossing point (m) and time (s)
    pub sd_p: f64,
    pub sd_t: f64,
}

/// A hitting plane: point and unit normal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Plane {
    pub p: V3,
    pub n: V3,
}

pub trait Predictor {
    fn reset(&mut self);
    /// Called when the robot strikes: what it sent (its own strike) starts the next prediction.
    fn seed_strike(&mut self, strike: &StrikeSpec);
    fn predict(&self, s: &BallState, plane: &Plane, horizon: f64) -> Option<Crossing>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Empty;

impl Predictor for Empty {
    fn reset(&mut self) {}
    fn seed_strike(&mut self, _strike: &StrikeSpec) {}
    fn predict(&self, _s: &BallState, _plane: &Plane, _horizon: f64) -> Option<Crossing> {
        None
    }
}

/// Check: same input, same answer; a confident answer lies inside the horizon and is finite.
///
/// # Errors
/// A description of the first violation.
pub fn check<P: Predictor + Clone>(proto: &P, states: &[BallState], plane: &Plane, horizon: f64) -> Result<usize, String> {
    let (mut first, mut second) = (proto.clone(), proto.clone());
    first.reset();
    second.reset();
    let mut n: usize = 0;
    for s in states {
        let answer = first.predict(s, plane, horizon);
        if answer != second.predict(s, plane, horizon) {
            return Err("not deterministic".into());
        }
        if let Some(c) = answer {
            if c.t < s.t || c.t > s.t + horizon || !c.p.iter().all(|z| z.is_finite()) {
                return Err(format!("bad crossing {c:?}"));
            }
            n = n.saturating_add(1);
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_predicts_nothing() {
        let st = [BallState { t: 0.0, p: [2.0, 0.0, 1.0], v: [-5.0, 0.0, 1.0], ..BallState::default() }];
        let pl = Plane { p: [0.3, 0.0, 0.0], n: [1.0, 0.0, 0.0] };
        assert_eq!(check(&Empty, &st, &pl, 1.0), Ok(0));
    }
}
