//! Example reflexes for the runtime (lab-owned, not Jane's library). `make(kind, config_json)` is the registry the
//! loaders (pyo3 class, C ABI) use.
//!
//! - `aim`: keeps the start pose and turns the base joint toward the ball's predicted position 0.25 s ahead. Its
//!   estimator is the demo's two-pass ballistic least squares (gravity prior) written as scalar code, so the Python
//!   reference (`reflexes/aim.py`) gives the same commands bit for bit. State across ticks: the tracker reader,
//!   the tick count, the last fit. No allocation in `tick`.
//! - `hold`: answers Hold every tick (the host holds the start command); for missed-tick tests.

use jl_dyn_abi::{Cmd, Obs, Reflex, Status, NJ};
use jl_dyn_core::tracker::TrackerReader;

pub mod fit;

#[derive(Debug)]
pub enum MakeError {
    Json(String),
    Kind(String),
    Field(&'static str),
}

/// # Errors
/// Bad JSON, an unknown kind, or a missing / malformed field.
pub fn make(kind: &str, config: &str) -> Result<Box<dyn Reflex>, MakeError> {
    let v: serde_json::Value = serde_json::from_str(config).map_err(|e| MakeError::Json(e.to_string()))?;
    match kind {
        "aim" => Ok(Box::new(Aim::from_config(&v)?)),
        "hold" => Ok(Box::new(HoldAll)),
        other => Err(MakeError::Kind(other.to_string())),
    }
}

fn arr6(v: &serde_json::Value, key: &'static str) -> Result<[f64; NJ], MakeError> {
    let a = v.get(key).and_then(serde_json::Value::as_array).ok_or(MakeError::Field(key))?;
    let mut out = [0.0; NJ];
    if a.len() != NJ {
        return Err(MakeError::Field(key));
    }
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or(MakeError::Field(key))?;
    }
    Ok(out)
}

pub struct Aim {
    q_hold: [f64; NJ],
    sigma: f64,
    lead: f64,
    window: f64,
    tracker: TrackerReader,
    ticks: u64,
    est: Option<fit::Est>,
    work: fit::Work,
}

impl Aim {
    /// # Errors
    /// Missing `q_hold`.
    pub fn from_config(v: &serde_json::Value) -> Result<Self, MakeError> {
        Ok(Self {
            q_hold: arr6(v, "q_hold")?,
            sigma: v.get("sigma_m").and_then(serde_json::Value::as_f64).unwrap_or(0.002),
            lead: v.get("lead_s").and_then(serde_json::Value::as_f64).unwrap_or(0.25),
            window: v.get("window_s").and_then(serde_json::Value::as_f64).unwrap_or(0.5),
            tracker: TrackerReader::new(),
            ticks: 0,
            est: None,
            work: fit::Work::default(),
        })
    }

    #[must_use]
    pub const fn ticks(&self) -> u64 {
        self.ticks
    }
}

impl Reflex for Aim {
    fn name(&self) -> &'static str {
        "rust:aim@0.1"
    }

    fn reset(&mut self, _attempt: u64) {
        self.tracker.clear();
        self.ticks = 0;
        self.est = None;
    }

    fn tick(&mut self, obs: &Obs<'_>, cmd: &mut Cmd) -> Status {
        self.ticks += 1;
        let t = obs.t();
        if self.tracker.push_obs(obs) > 0 && self.tracker.len() >= 8 {
            self.est = fit::ballistic(&self.tracker, self.window, self.sigma, 0.6, &mut self.work);
        }
        cmd.q = self.q_hold;
        cmd.dq = [0.0; NJ];
        cmd.tau_ff = [0.0; NJ];
        cmd.gripper_q = 0.0;
        cmd.gripper_tau = 0.0;
        if let Some(e) = self.est {
            let p = e.predict(t + self.lead);
            cmd.q[0] = p[1].atan2(p[0]);
        }
        Status::New
    }
}

pub struct HoldAll;

impl Reflex for HoldAll {
    fn name(&self) -> &'static str {
        "rust:hold@0.1"
    }
    fn reset(&mut self, _attempt: u64) {}
    fn tick(&mut self, _obs: &Obs<'_>, _cmd: &mut Cmd) -> Status {
        Status::Hold
    }
}
