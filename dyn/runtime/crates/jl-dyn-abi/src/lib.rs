//! The per-tick reflex ABI, version 1.
//!
//! Two flat f64 buffers with fixed offsets, owned by the host and reused every tick: the observation
//! (`OBS_LEN` = 136) and the command (`CMD_LEN` = 20). A reflex owns all its state across ticks; `tick` must not
//! allocate, do I/O, read a clock or use a global random generator. The command goes to the arm's servo law
//! unchanged: nothing here clamps, bounds or rate limits it.

pub const JL_DYN_ABI: u32 = 1;
pub const NJ: usize = 6;
pub const MAX_SAMPLES: usize = 16;
pub const SAMPLE_W: usize = 6;

pub const O_ABI: usize = 0;
pub const O_TICK: usize = 1;
pub const O_T: usize = 2;
pub const O_PERIOD: usize = 3;
pub const O_LAST_APPLIED: usize = 4;
pub const O_NSAMP: usize = 5;
pub const O_Q: usize = 6;
pub const O_DQ: usize = 12;
pub const O_TAU: usize = 18;
pub const O_GRIP_Q: usize = 24;
pub const O_GRIP_DQ: usize = 25;
pub const O_FT: usize = 26;
pub const O_CUE: usize = 32;
pub const N_CUE: usize = 8;
pub const O_SAMPLES: usize = 40;
pub const OBS_LEN: usize = O_SAMPLES + MAX_SAMPLES * SAMPLE_W;

pub const C_Q: usize = 0;
pub const C_DQ: usize = 6;
pub const C_TAU: usize = 12;
pub const C_GRIP_Q: usize = 18;
pub const C_GRIP_TAU: usize = 19;
pub const CMD_LEN: usize = 20;

/// What a tick returns. `New`: `cmd` holds a new command. `Hold`: no new command (the host holds the last one).
/// `Error(code)`: the reflex could not answer (held, logged); `code` is negative on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    New,
    Hold,
    Error(i32),
}

impl Status {
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::New => 0,
            Self::Hold => 1,
            Self::Error(c) => {
                if c < 0 {
                    c
                } else {
                    -1
                }
            }
        }
    }
}

/// One tracker sample as delivered: capture time, arrival time, world position (m), stated 1-sigma (m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub t_capture: f64,
    pub t_arrive: f64,
    pub p: [f64; 3],
    pub sigma: f64,
}

/// A typed read-only view of the observation buffer.
#[derive(Clone, Copy, Debug)]
pub struct Obs<'a> {
    raw: &'a [f64; OBS_LEN],
}

/// Why a buffer is not an observation of this ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObsError {
    Length(usize),
    Version,
    SampleCount,
}

fn arr6(s: &[f64; OBS_LEN], o: usize) -> [f64; NJ] {
    let mut a = [0.0; NJ];
    if let Some(src) = s.get(o..).and_then(|x| x.get(..NJ)) {
        for (v, x) in a.iter_mut().zip(src) {
            *v = *x;
        }
    }
    a
}

/// The sample count as a whole number 0..=16, or None.
fn count(x: f64) -> Option<usize> {
    (0_u8..=16).find(|k| (f64::from(*k) - x).abs() < 0.25).map(usize::from)
}

impl<'a> Obs<'a> {
    /// # Errors
    /// The buffer has the wrong length, another ABI version, or a sample count outside 0..=16.
    pub fn new(buf: &'a [f64]) -> Result<Self, ObsError> {
        let raw: &[f64; OBS_LEN] = buf.try_into().map_err(|_| ObsError::Length(buf.len()))?;
        #[allow(clippy::float_cmp, reason = "the version is written as an exact small integer")]
        if raw[O_ABI] != f64::from(JL_DYN_ABI) {
            return Err(ObsError::Version);
        }
        if count(raw[O_NSAMP]).is_none() {
            return Err(ObsError::SampleCount);
        }
        Ok(Self { raw })
    }
    #[must_use]
    pub const fn tick(&self) -> f64 {
        self.raw[O_TICK]
    }
    #[must_use]
    pub const fn t(&self) -> f64 {
        self.raw[O_T]
    }
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.raw[O_PERIOD]
    }
    #[must_use]
    pub fn last_applied(&self) -> bool {
        self.raw[O_LAST_APPLIED] > 0.5
    }
    #[must_use]
    pub fn q(&self) -> [f64; NJ] {
        arr6(self.raw, O_Q)
    }
    #[must_use]
    pub fn dq(&self) -> [f64; NJ] {
        arr6(self.raw, O_DQ)
    }
    #[must_use]
    pub fn tau(&self) -> [f64; NJ] {
        arr6(self.raw, O_TAU)
    }
    #[must_use]
    pub fn cue(&self, i: usize) -> f64 {
        self.raw.get(O_CUE..O_SAMPLES).and_then(|c| c.get(i)).copied().unwrap_or(0.0)
    }
    #[must_use]
    pub fn n_samples(&self) -> usize {
        count(self.raw[O_NSAMP]).unwrap_or(0)
    }
    /// This tick's delivered samples, in arrival order (no allocation).
    pub fn samples(&self) -> impl Iterator<Item = Sample> + '_ {
        self.raw
            .get(O_SAMPLES..)
            .unwrap_or(&[])
            .as_chunks::<SAMPLE_W>()
            .0
            .iter()
            .take(self.n_samples())
            .map(|&[t_capture, t_arrive, x, y, z, sigma]| Sample { t_capture, t_arrive, p: [x, y, z], sigma })
    }
}

/// The command written by a reflex.
///
/// Joint position, velocity and feed-forward torque targets for the servo law
/// `tau = kp (q - q_meas) + kv (dq - dq_meas) + tau_ff`, and the gripper's target and torque. The feed-forward is on
/// top of the drive's own gravity compensation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cmd {
    pub q: [f64; NJ],
    pub dq: [f64; NJ],
    pub tau_ff: [f64; NJ],
    pub gripper_q: f64,
    pub gripper_tau: f64,
}

impl Cmd {
    pub fn write(&self, out: &mut [f64; CMD_LEN]) {
        let parts = self.q.iter().chain(self.dq.iter()).chain(self.tau_ff.iter());
        for (o, v) in out.iter_mut().zip(parts.chain([self.gripper_q, self.gripper_tau].iter())) {
            *o = *v;
        }
    }
}

/// The reflex trait every compiled reflex implements.
///
/// `reset` starts a new attempt and may allocate; `tick` is called once per control tick and must not allocate.
pub trait Reflex: Send {
    fn name(&self) -> &'static str;
    fn reset(&mut self, attempt: u64);
    fn tick(&mut self, obs: &Obs<'_>, cmd: &mut Cmd) -> Status;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_sizes() {
        assert_eq!(OBS_LEN, 136);
        assert_eq!(CMD_LEN, 20);
        assert_eq!(C_Q + 6, C_DQ);
        assert_eq!(C_DQ + 6, C_TAU);
        assert_eq!(C_TAU + 6, C_GRIP_Q);
        assert_eq!(C_GRIP_Q + 1, C_GRIP_TAU);
    }

    #[test]
    fn rejects_wrong_version_and_length() {
        let mut b = [0.0; OBS_LEN];
        assert_eq!(Obs::new(&b).err(), Some(ObsError::Version));
        b[O_ABI] = 1.0;
        assert!(Obs::new(&b).is_ok());
        assert_eq!(Obs::new(b.get(..10).unwrap_or(&[])).err(), Some(ObsError::Length(10)));
        b[O_NSAMP] = 17.0;
        assert_eq!(Obs::new(&b).err(), Some(ObsError::SampleCount));
    }

    #[test]
    fn samples_view() {
        let mut b = [0.0; OBS_LEN];
        b[O_ABI] = 1.0;
        b[O_NSAMP] = 2.0;
        let vals = [0.1, 0.12, 1.0, 2.0, 3.0, 0.002, 0.2, 0.22, 4.0, 5.0, 6.0, 0.002];
        for (o, v) in b.iter_mut().skip(O_SAMPLES).zip(vals) {
            *o = v;
        }
        assert!(Obs::new(&b).is_ok());
        let Ok(o) = Obs::new(&b) else { return };
        let mut it = o.samples();
        let s0 = it.next();
        let s1 = it.next();
        assert!(it.next().is_none());
        assert_eq!(s0.map(|s| s.p), Some([1.0, 2.0, 3.0]));
        assert_eq!(s1.map(|s| s.p), Some([4.0, 5.0, 6.0]));
        assert_eq!(Obs::new(&b).map(|o| o.n_samples()), Ok(2));
    }

    #[test]
    fn cmd_write_order() {
        let c = Cmd { q: [1.0; NJ], dq: [2.0; NJ], tau_ff: [3.0; NJ], gripper_q: 4.0, gripper_tau: 5.0 };
        let mut out = [0.0; CMD_LEN];
        c.write(&mut out);
        assert_eq!(out[C_Q], 1.0);
        assert_eq!(out[C_DQ + 5], 2.0);
        assert_eq!(out[C_TAU], 3.0);
        assert_eq!(out[C_GRIP_Q], 4.0);
        assert_eq!(out[C_GRIP_TAU], 5.0);
    }

    #[test]
    fn status_codes() {
        assert_eq!(Status::New.code(), 0);
        assert_eq!(Status::Hold.code(), 1);
        assert_eq!(Status::Error(5).code(), -1);
        assert_eq!(Status::Error(-3).code(), -3);
    }
}
