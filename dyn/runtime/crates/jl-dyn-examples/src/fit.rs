//! Weighted least squares p(tau) = p0 + v0 tau + a tau^2 / 2 per axis over the recent window, with a Gaussian prior
//! a ~ N(-g, sigma_a^2) on z and N(0, sigma_a^2) on x, y (the demo's `BallisticFit`, written as scalar normal
//! equations solved by Cramer's rule). Same operation order as `dyn/runtime/reflexes/aim.py`.

use jl_dyn_core::tracker::TrackerReader;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Est {
    pub tr: f64,
    pub p: [f64; 3],
    pub v: [f64; 3],
    pub a: [f64; 3],
}

impl Est {
    #[must_use]
    pub fn predict(&self, t: f64) -> [f64; 3] {
        let tau = t - self.tr;
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            *o = self.p[k] + self.v[k] * tau + 0.5 * self.a[k] * tau * tau;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Work;

const G_PRIOR: [f64; 3] = [0.0, 0.0, -9.81];

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// # Returns
/// The fit at the newest sample's time, or None (fewer than 6 samples in the window, or a singular system).
#[must_use]
pub fn ballistic(tr: &TrackerReader, window: f64, sigma: f64, sigma_a: f64, _w: &mut Work) -> Option<Est> {
    let last = tr.last()?;
    let t_ref = last.t_capture;
    let w = 1.0 / (sigma * sigma);
    let wa = 1.0 / (sigma_a * sigma_a);
    // normal matrix of the basis (1, tau, tau^2 / 2), shared by the three axes
    let mut n = [[0.0_f64; 3]; 3];
    let mut b = [[0.0_f64; 3]; 3]; // b[axis][row]
    let mut count = 0_usize;
    for s in tr.since(t_ref - window) {
        let tau = s.t_capture - t_ref;
        let f = [1.0, tau, 0.5 * tau * tau];
        for i in 0..3 {
            for j in 0..3 {
                n[i][j] += w * f[i] * f[j];
            }
            for k in 0..3 {
                b[k][i] += w * f[i] * s.p[k];
            }
        }
        count += 1;
    }
    if count < 6 {
        return None;
    }
    n[2][2] += wa;
    let d = det3(&n);
    if d.abs() < 1e-300 {
        return None;
    }
    let mut x = [[0.0_f64; 3]; 3]; // x[axis] = (p0, v0, a)
    for k in 0..3 {
        let mut rhs = b[k];
        rhs[2] += wa * G_PRIOR[k];
        for c in 0..3 {
            let mut m = n;
            for r in 0..3 {
                m[r][c] = rhs[r];
            }
            x[k][c] = det3(&m) / d;
        }
    }
    Some(Est { tr: t_ref, p: [x[0][0], x[1][0], x[2][0]], v: [x[0][1], x[1][1], x[2][1]], a: [x[0][2], x[1][2], x[2][2]] })
}
