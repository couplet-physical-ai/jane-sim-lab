//! Strike planner.
//!
//! Strike planner (EMPTY, to be written). Inverse contact model: from a predicted crossing and the desired outgoing
//! ball (target point, apex band), the strike specification: point, time, paddle normal, paddle velocity
//! (the seam where code and learned layers can be swapped).

use crate::predictor::Crossing;
use crate::V3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrikeSpec {
    pub t: f64,
    pub p: V3,
    pub normal: V3,
    pub paddle_v: V3,
    /// the ball the robot expects to send (the predictor starts the next prediction from it)
    pub ball_out_v: V3,
    pub ball_out_w: V3,
}

/// What the strike should achieve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Goal {
    pub target: V3,
    pub apex_z: f64,
}

pub trait StrikePlanner {
    fn plan(&self, c: &Crossing, goal: &Goal) -> Option<StrikeSpec>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Empty;

impl StrikePlanner for Empty {
    fn plan(&self, _c: &Crossing, _goal: &Goal) -> Option<StrikeSpec> {
        None
    }
}

/// Check: same input, same answer; a confident answer has a unit normal and a finite velocity.
///
/// # Errors
/// A description of the first violation.
pub fn check<S: StrikePlanner>(p: &S, cs: &[Crossing], goal: &Goal) -> Result<usize, String> {
    let mut n: usize = 0;
    for c in cs {
        let (x, y) = (p.plan(c, goal), p.plan(c, goal));
        if x != y {
            return Err("not deterministic".into());
        }
        if let Some(s) = x {
            let nn = crate::dot(s.normal, s.normal).sqrt();
            if (nn - 1.0).abs() > 1e-6 || !s.paddle_v.iter().all(|z| z.is_finite()) {
                return Err(format!("bad strike {s:?}"));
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
    fn empty_plans_nothing() {
        assert_eq!(check(&Empty, &[Crossing::default()], &Goal::default()), Ok(0));
    }
}
