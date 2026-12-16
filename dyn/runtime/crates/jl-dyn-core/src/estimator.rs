//! Ball state estimator.
//!
//! Ball state estimator (EMPTY, to be written). Interface: fed every tracker sample, answers the ball's state
//! (position, velocity, spin) with a per-component standard deviation, or None when it does not know.

use crate::abi::Sample;
use crate::V3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BallState {
    /// time the state refers to (s, the robot clock)
    pub t: f64,
    pub p: V3,
    pub v: V3,
    pub w: V3,
    /// 1-sigma of p, v, w (per axis)
    pub sd: [f64; 9],
}

pub trait Estimator {
    fn reset(&mut self);
    fn update(&mut self, s: &Sample);
    /// The state at time t (propagated from the last update), or None: not confident.
    fn state_at(&self, t: f64) -> Option<BallState>;
}

/// The empty estimator: never confident.
#[derive(Clone, Copy, Debug, Default)]
pub struct Empty;

impl Estimator for Empty {
    fn reset(&mut self) {}
    fn update(&mut self, _s: &Sample) {}
    fn state_at(&self, _t: f64) -> Option<BallState> {
        None
    }
}

/// Test check for any estimator: two fresh copies fed the same samples answer the same (determinism), and every
/// answer is finite. Returns the number of confident answers.
///
/// # Errors
/// A description of the first violation.
pub fn check<E: Estimator + Clone>(proto: &E, samples: &[Sample]) -> Result<usize, String> {
    let (mut first, mut second) = (proto.clone(), proto.clone());
    first.reset();
    second.reset();
    let mut n: usize = 0;
    for s in samples {
        first.update(s);
        second.update(s);
        let answer = first.state_at(s.t_arrive);
        if answer != second.state_at(s.t_arrive) {
            return Err(format!("not deterministic at t = {}", s.t_arrive));
        }
        if let Some(st) = answer {
            let ok = st.p.iter().chain(st.v.iter()).chain(st.w.iter()).chain(st.sd.iter()).all(|z| z.is_finite());
            if !ok {
                return Err(format!("non-finite state at t = {}", s.t_arrive));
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
    fn empty_is_never_confident() {
        let s: Vec<Sample> = (0..50)
            .map(|i| {
                let t = f64::from(i) * 0.005;
                Sample { t_capture: t, t_arrive: t + 0.02, p: [1.0 - t, 0.0, 1.0], sigma: 0.002 }
            })
            .collect();
        assert_eq!(check(&Empty, &s), Ok(0));
    }
}
