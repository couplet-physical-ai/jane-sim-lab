//! Stroke / motion.
//!
//! EMPTY, to be written. Every tick: from the joint state and the current strike specification, the arm command
//! (`q`, `dq`, `tau_ff`) for the servo law, re-planned every tick (commit late, correct fast). Any limits on the
//! robot's own motion live here, in its controls; the runtime has none.

use crate::abi::{Cmd, Obs, Status};
use crate::planner::StrikeSpec;

pub trait Stroke {
    fn reset(&mut self);
    fn tick(&mut self, obs: &Obs<'_>, strike: Option<&StrikeSpec>, cmd: &mut Cmd) -> Status;
}

/// The empty stroke: never commands; the host holds the start command.
#[derive(Clone, Copy, Debug, Default)]
pub struct Empty;

impl Stroke for Empty {
    fn reset(&mut self) {}
    fn tick(&mut self, _obs: &Obs<'_>, _strike: Option<&StrikeSpec>, _cmd: &mut Cmd) -> Status {
        Status::Hold
    }
}

/// Check: a stroke run twice over the same observation buffers writes the same commands, and every New
/// command is finite.
///
/// # Errors
/// A description of the first violation.
pub fn check<S: Stroke + Clone>(proto: &S, obs: &[[f64; crate::abi::OBS_LEN]]) -> Result<usize, String> {
    let (mut a, mut b) = (proto.clone(), proto.clone());
    a.reset();
    b.reset();
    let mut n: usize = 0;
    for buf in obs {
        let o = Obs::new(buf).map_err(|e| format!("{e:?}"))?;
        let (mut ca, mut cb) = (Cmd::default(), Cmd::default());
        let (sa, sb) = (a.tick(&o, None, &mut ca), b.tick(&o, None, &mut cb));
        if sa != sb || ca != cb {
            return Err("not deterministic".into());
        }
        if sa == Status::New {
            if !ca.q.iter().chain(ca.dq.iter()).chain(ca.tau_ff.iter()).all(|z| z.is_finite()) {
                return Err("non-finite command".into());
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
    fn empty_holds() {
        let mut b = [0.0; crate::abi::OBS_LEN];
        b[crate::abi::O_ABI] = 1.0;
        assert_eq!(check(&Empty, &[b, b]), Ok(0));
    }
}
