//! The tracker reader.
//!
//! Keeps the last `CAP` tracker samples (capture time, position, sigma) across ticks in a fixed ring, filled from each
//! tick's observation. Allocates once, at construction; never in a tick.

use crate::abi::{Obs, Sample};

pub const CAP: usize = 512;

#[derive(Clone, Debug)]
pub struct TrackerReader {
    buf: Box<[Sample]>,
    head: usize,
    len: usize,
    total: u64,
}

impl Default for TrackerReader {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackerReader {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: vec![Sample::default(); CAP].into_boxed_slice(), head: 0, len: 0, total: 0 }
    }

    pub const fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.total = 0;
    }

    /// Append this tick's samples (arrival order). Returns how many were new.
    pub fn push_obs(&mut self, obs: &Obs<'_>) -> usize {
        let mut n: usize = 0;
        for s in obs.samples() {
            self.push(s);
            n = n.saturating_add(1);
        }
        n
    }

    pub fn push(&mut self, s: Sample) {
        let i = self.head.wrapping_add(self.len).wrapping_rem(CAP);
        if let Some(slot) = self.buf.get_mut(i) {
            *slot = s;
        }
        if self.len < CAP {
            self.len = self.len.saturating_add(1);
        } else {
            self.head = self.head.wrapping_add(1).wrapping_rem(CAP);
        }
        self.total = self.total.saturating_add(1);
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Samples pushed since the last clear (kept or not).
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }

    /// The i-th kept sample, oldest first.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<&Sample> {
        if i < self.len {
            self.buf.get(self.head.wrapping_add(i).wrapping_rem(CAP))
        } else {
            None
        }
    }

    #[must_use]
    pub fn last(&self) -> Option<&Sample> {
        self.len.checked_sub(1).and_then(|i| self.get(i))
    }

    /// Kept samples captured at or after `t0`, oldest first.
    pub fn since(&self, t0: f64) -> impl Iterator<Item = &Sample> + '_ {
        (0..self.len).filter_map(move |i| self.get(i)).filter(move |s| s.t_capture >= t0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(t: f64) -> Sample {
        Sample { t_capture: t, t_arrive: t + 0.02, p: [t, 0.0, 0.0], sigma: 0.002 }
    }

    #[test]
    fn ring_keeps_last_cap() {
        let mut r = TrackerReader::new();
        let mut t = 0.0;
        for _ in 0..(CAP + 10) {
            r.push(s(t));
            t += 1.0;
        }
        assert_eq!(r.len(), CAP);
        assert_eq!(r.total(), 522);
        assert!((r.get(0).map_or(-1.0, |x| x.t_capture) - 10.0).abs() < 1e-12);
        assert!((r.last().map_or(-1.0, |x| x.t_capture) - 521.0).abs() < 1e-12);
        assert_eq!(r.since(512.0).count(), 10);
        r.clear();
        assert!(r.is_empty() && r.last().is_none());
    }

    #[test]
    fn reads_obs() {
        use crate::abi::{OBS_LEN, O_ABI, O_NSAMP, O_SAMPLES};
        let mut b = [0.0; OBS_LEN];
        b[O_ABI] = 1.0;
        b[O_NSAMP] = 1.0;
        for (o, v) in b.iter_mut().skip(O_SAMPLES).zip([0.5, 0.52, 1.0, 2.0, 3.0, 0.002]) {
            *o = v;
        }
        assert!(Obs::new(&b).is_ok());
        let Ok(o) = Obs::new(&b) else { return };
        let mut r = TrackerReader::new();
        assert_eq!(r.push_obs(&o), 1);
        assert_eq!(r.last().map(|x| x.p), Some([1.0, 2.0, 3.0]));
    }
}
