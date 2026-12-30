//! OPTWIN drift detector (Tosi & Theobald 2024, "OPTWIN: Drift
//! identification with optimal sub-windows").
//!
//! Port of CapyMOA's own Python implementation
//! (`capymoa/drift/detectors/optwin.py`, BSD-3-Clause), which this module
//! follows step by step so that detections and warnings coincide. Three
//! things are deliberately different:
//!
//! * The optimal cut of each window length is the **largest** root of the
//!   t-test equation, found by bracketing. CapyMOA calls `scipy.optimize.
//!   fsolve` from the starting point `(L - 30) / L`, which gives that same
//!   root whenever the starting point is to the right of the maximum of the
//!   function (always the case with `w_length_min >= 30`, the default); for
//!   smaller `w_length_min` it can land on the lower root or fail.
//! * When the window is full, CapyMOA's circular list overwrites the oldest
//!   value before reading it, so the running sums subtract the value that
//!   has just arrived instead of the one that leaves, and move the wrong
//!   element between the two sub-windows. From then on its statistics no
//!   longer describe the window. Here the sums are kept right.
//! * A negative radicand caused by rounding (constant non-integer input)
//!   is clamped to zero; CapyMOA raises `ValueError` there.
//!
//! As in CapyMOA, the test statistic divides by the standard deviations,
//! not the variances, of the two sub-windows.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::drift::{DetectorSnapshot, DriftDetector};
use crate::error::{Error, Result};
use crate::stats::{f_ppf, t_ppf};

/// Per window length: optimal cut, F threshold and t thresholds (drift and
/// warning). Index = window length; entries below `w_length_min` are zero.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OptwinTables {
    /// Optimal cut: how many of the oldest values of the window form the historical
    /// sub-window.
    pub opt_cut: Vec<u32>,
    /// F quantile: drift threshold for the ratio of the variances of the new and the
    /// historical sub-window.
    pub opt_phi: Vec<f64>,
    /// t quantile at the drift confidence: drift threshold of the t statistic.
    pub t_stats: Vec<f64>,
    /// t quantile at the warning confidence: warning threshold of the t statistic.
    pub t_stats_warning: Vec<f64>,
}

/// Welch-Satterthwaite style degrees of freedom of CapyMOA's t-test for a
/// window of `len` values split at fraction `n`, given the F quantile `f`.
fn degrees_of_freedom(n: f64, len: f64, f: f64) -> f64 {
    let inv_f2 = 1.0 / (f * f);
    let a = len * n;
    let b = (1.0 - n) * len;
    let num = (1.0 / a.max(1e-15) + inv_f2 / b).powi(2);
    let den = 1.0 / (a * a * (a - 1.0)).max(1e-15) + inv_f2 * inv_f2 / (b * b * (b - 1.0)).max(1e-15);
    num / den
}

fn f_test(n: f64, len: f64, confidence: f64) -> f64 {
    f_ppf(confidence, n * len - 1.0, len - n * len - 1.0)
}

/// `rigor - t * sqrt(1/(L n) + f/((1-n) L))`: zero at the optimal cut.
fn t_test(n: f64, len: f64, confidence: f64, rigor: f64) -> f64 {
    let f = f_test(n, len, confidence);
    let t = t_ppf(confidence, degrees_of_freedom(n, len, f));
    rigor - t * (1.0 / (len * n) + f / ((1.0 - n) * len)).sqrt()
}

/// Largest root of [`t_test`] in the split fraction, if the function
/// reaches zero at all.
fn optimal_fraction(len: f64, confidence: f64, rigor: f64) -> Option<f64> {
    let f = |n: f64| {
        let v = t_test(n, len, confidence, rigor);
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v
        }
    };
    let (mut a, mut b) = (1.001 / len, 1.0 - 1.001 / len);
    let upper = b;
    // Golden-section search of the maximum (the function is unimodal).
    const R: f64 = 0.618_033_988_749_894_9;
    let (mut c, mut d) = (b - R * (b - a), a + R * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    while b - a > 1e-10 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - R * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + R * (b - a);
            fd = f(d);
        }
    }
    let (peak, f_peak) = if fc > fd { (c, fc) } else { (d, fd) };
    if f_peak < 0.0 {
        return None;
    }
    // Bisection with secant steps (Illinois) between the peak and the end.
    let (mut lo, mut f_lo, mut hi, mut f_hi) = (peak, f_peak, upper, f(upper));
    if f_hi >= 0.0 {
        return Some(upper);
    }
    let mut side = 0i8;
    for _ in 0..200 {
        if hi - lo <= 4e-16 * hi {
            break;
        }
        let mut x = if f_hi.is_finite() { (lo * f_hi - hi * f_lo) / (f_hi - f_lo) } else { 0.5 * (lo + hi) };
        if !(x > lo && x < hi) {
            x = 0.5 * (lo + hi);
        }
        let fx = f(x);
        if fx >= 0.0 {
            lo = x;
            f_lo = fx;
            if side == 1 {
                f_hi *= 0.5;
            }
            side = 1;
        } else {
            hi = x;
            f_hi = fx;
            if side == -1 {
                f_lo *= 0.5;
            }
            side = -1;
        }
        if fx == 0.0 {
            break;
        }
    }
    Some(lo)
}

impl OptwinTables {
    /// Computes the tables for every window length up to `w_length_max`.
    /// `confidence` is the per-test confidence (`drift_confidence^(1/4)`).
    pub fn compute(rigor: f64, confidence: f64, warning_confidence: f64, w_length_min: usize, w_length_max: usize) -> Self {
        let n = w_length_max + 1;
        let mut t = Self { opt_cut: vec![0; n], opt_phi: vec![0.0; n], t_stats: vec![0.0; n], t_stats_warning: vec![0.0; n] };
        for i in w_length_min..n {
            let len = i as f64;
            let cut = match optimal_fraction(len, confidence, rigor) {
                Some(root) => (root * len).floor(),
                None => (len / 2.0 + 1.0).floor(),
            };
            let frac = cut / len;
            let dof = degrees_of_freedom(frac, len, f_test(frac, len, confidence));
            t.opt_cut[i] = cut as u32;
            t.opt_phi[i] = f_ppf(confidence, cut - 1.0, len - cut - 1.0);
            t.t_stats[i] = t_ppf(confidence, dof);
            t.t_stats_warning[i] = t_ppf(warning_confidence, dof);
        }
        t
    }
}

/// Sum, sum of squares and count of one sub-window.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct Running {
    sum: f64,
    sq: f64,
    count: f64,
}

impl Running {
    fn add(&mut self, v: f64) {
        self.sum += v;
        self.sq += v * v;
        self.count += 1.0;
    }

    fn remove(&mut self, v: f64) {
        self.sum -= v;
        self.sq -= v * v;
        self.count -= 1.0;
    }

    fn mean(&self) -> f64 {
        self.sum / self.count
    }

    fn std_dev(&self) -> f64 {
        (self.count * self.sq - self.sum * self.sum).max(0.0).sqrt() / self.count
    }
}

/// Which test signalled the drift of the last update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OptwinTest {
    /// Difference of means (t-test).
    T,
    /// Ratio of standard deviations (F-test).
    F,
}

/// OPTWIN: a window split at a pre-computed optimal point, with a t-test
/// on the means and an F-test on the deviations of the two parts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Optwin {
    /// Difference of means, in standard deviations, for which the optimal cuts are
    /// solved (default 0.5).
    pub rigor: f64,
    /// Confidence of the drift tests, in `(0, 1)`; each test uses its fourth root
    /// (default 0.999).
    pub drift_confidence: f64,
    /// Confidence of the t-test that raises a warning, in `(0, 1)` (default 0.9).
    pub warning_confidence: f64,
    /// Largest window kept; beyond it the oldest value is dropped (default 1000).
    pub w_length_max: usize,
    /// Values needed in the window before any test is made; at least 4 (default 30).
    pub w_length_min: usize,
    /// Amount added to both standard deviations, so that constant sub-windows do not
    /// divide by zero (default 1e-6).
    pub minimum_noise: f64,
    tables: Arc<OptwinTables>,
    window: VecDeque<f64>,
    hist: Running,
    new: Running,
    last_cut: usize,
    change: bool,
    warning: bool,
    warning_raised: bool,
    drift_test: Option<OptwinTest>,
}

impl Optwin {
    /// CapyMOA defaults: rigor 0.5, drift confidence 0.999, warning
    /// confidence 0.9, window of 30 to 1000 values, noise 1e-6. Computing
    /// the tables takes time proportional to `w_length_max`.
    pub fn new(
        rigor: f64,
        drift_confidence: f64,
        warning_confidence: f64,
        w_length_max: usize,
        w_length_min: usize,
        minimum_noise: f64,
    ) -> Result<Self> {
        Self::validate(rigor, drift_confidence, warning_confidence, w_length_max, w_length_min, minimum_noise)?;
        let tables =
            OptwinTables::compute(rigor, drift_confidence.powf(0.25), warning_confidence, w_length_min, w_length_max);
        Ok(Self {
            rigor,
            drift_confidence,
            warning_confidence,
            w_length_max,
            w_length_min,
            minimum_noise,
            tables: Arc::new(tables),
            window: VecDeque::with_capacity(w_length_max + 1),
            hist: Running::default(),
            new: Running::default(),
            last_cut: 0,
            change: false,
            warning: false,
            warning_raised: false,
            drift_test: None,
        })
    }

    fn validate(rigor: f64, drift: f64, warning: f64, w_max: usize, w_min: usize, noise: f64) -> Result<()> {
        if !(rigor > 0.0 && rigor.is_finite()) {
            return Err(Error::InvalidConfig(format!("rigor must be > 0, got {rigor}")));
        }
        for (name, v) in [("drift_confidence", drift), ("warning_confidence", warning)] {
            if !(v > 0.0 && v < 1.0) {
                return Err(Error::InvalidConfig(format!("{name} must be in (0, 1), got {v}")));
            }
        }
        if w_min < 4 || w_max < w_min {
            return Err(Error::InvalidConfig("need 4 <= w_length_min <= w_length_max".into()));
        }
        if !(noise >= 0.0) {
            return Err(Error::InvalidConfig(format!("minimum_noise must be >= 0, got {noise}")));
        }
        Ok(())
    }


    /// The pre-computed cut and thresholds of every window length.
    pub fn tables(&self) -> &OptwinTables {
        &self.tables
    }

    /// Whether the detector is in the warning zone after the last update.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }

    /// Whether the t-test crossed the warning level at the last update,
    /// even if the F-test then signalled a drift or emptied the window
    /// (this is what CapyMOA records in `warning_index`).
    pub fn warning_raised(&self) -> bool {
        self.warning_raised
    }

    /// The test that signalled the drift of the last update, if any.
    pub fn drift_test(&self) -> Option<OptwinTest> {
        self.drift_test
    }

    /// Number of values in the current window.
    pub fn width(&self) -> usize {
        self.window.len()
    }

    fn empty_window(&mut self) {
        self.window.clear();
        self.hist = Running::default();
        self.new = Running::default();
        self.last_cut = 0;
    }

    fn insert(&mut self, value: f64) {
        self.window.push_back(value);
        self.new.add(value);
        if self.window.len() > self.w_length_max {
            let oldest = self.window.pop_front().expect("window is not empty");
            if self.last_cut == 0 {
                self.new.remove(oldest);
            } else {
                self.hist.remove(oldest);
                let moved = self.window[self.last_cut - 1];
                self.new.remove(moved);
                self.hist.add(moved);
            }
        }
    }
}

impl Default for Optwin {
    fn default() -> Self {
        Self::new(0.5, 0.999, 0.9, 1000, 30, 1e-6).expect("valid defaults")
    }
}

impl DriftDetector for Optwin {
    fn update(&mut self, value: f64) -> bool {
        self.warning_raised = false;
        self.drift_test = None;
        self.insert(value);
        let len = self.window.len();
        if len < self.w_length_min {
            self.change = false;
            self.warning = false;
            return false;
        }
        let cut = self.tables.opt_cut[len] as usize;
        // The values between the old and the new cut change side. Their sum
        // is formed first and then applied, as CapyMOA does, so that the
        // rounding is the same on real-valued input.
        let (from, to) = (cut.min(self.last_cut), cut.max(self.last_cut));
        if from < to {
            let moved = Running {
                sum: self.window.range(from..to).fold(0.0, |s, v| s + v),
                sq: self.window.range(from..to).fold(0.0, |s, v| s + v * v),
                count: (to - from) as f64,
            };
            let (grow, shrink) = if cut > self.last_cut { (&mut self.hist, &mut self.new) } else { (&mut self.new, &mut self.hist) };
            shrink.sum -= moved.sum;
            shrink.sq -= moved.sq;
            shrink.count -= moved.count;
            grow.sum += moved.sum;
            grow.sq += moved.sq;
            grow.count += moved.count;
        }
        self.last_cut = cut;
        let (avg_h, avg_new) = (self.hist.mean(), self.new.mean());
        let sd_h = self.hist.std_dev() + self.minimum_noise;
        let sd_new = self.new.std_dev() + self.minimum_noise;

        let t = (avg_new - avg_h) / (sd_new / (len - cut) as f64 + sd_h / cut as f64).sqrt();
        if t > self.tables.t_stats[len] {
            self.drift_test = Some(OptwinTest::T);
        } else {
            self.warning = t > self.tables.t_stats_warning[len];
            self.warning_raised = self.warning;
            self.change = false;
            if sd_new * sd_new / (sd_h * sd_h) > self.tables.opt_phi[len] {
                if avg_h - avg_new < 0.0 {
                    self.drift_test = Some(OptwinTest::F);
                } else {
                    // The error went down: no drift, but the window restarts.
                    self.empty_window();
                    self.warning = false;
                }
            }
        }
        if self.drift_test.is_some() {
            self.change = true;
            self.warning = false;
            self.empty_window();
        }
        self.change
    }

    fn drift_detected(&self) -> bool {
        self.change
    }

    /// Mean of the current window.
    fn estimation(&self) -> f64 {
        let n = self.hist.count + self.new.count;
        if n > 0.0 {
            (self.hist.sum + self.new.sum) / n
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        self.empty_window();
        self.change = false;
        self.warning = false;
        self.warning_raised = false;
        self.drift_test = None;
    }

    fn fresh(&self) -> Box<dyn DriftDetector> {
        let mut d = self.clone();
        DriftDetector::reset(&mut d);
        Box::new(d)
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.w_length_max + 1) * (8 + 4 + 3 * 8)
    }

    fn snapshot(&self) -> Option<DetectorSnapshot> {
        Some(DetectorSnapshot::Optwin(self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn stream(seed: u64, segments: &[(usize, f64)]) -> Vec<f64> {
        let mut r = Rng::new(seed);
        segments.iter().flat_map(|&(n, p)| (0..n).map(move |_| p)).map(|p| (r.next_f64() < p) as u8 as f64).collect()
    }

    fn small() -> Optwin {
        Optwin::new(0.5, 0.999, 0.9, 400, 30, 1e-6).unwrap()
    }

    #[test]
    fn tables_have_the_expected_shape() {
        let d = small();
        let t = d.tables();
        assert_eq!(t.opt_cut.len(), 401);
        assert!(t.opt_cut[..30].iter().all(|c| *c == 0));
        // Short windows have no root: the cut is the middle of the window.
        assert_eq!(t.opt_cut[30], 16);
        assert_eq!(t.opt_cut[100], 51);
        // Long windows: the root of the test equation, which satisfies it.
        let (len, conf) = (400.0, 0.999f64.powf(0.25));
        let cut = t.opt_cut[400] as f64;
        assert!(cut > 200.0 && cut < 399.0, "{cut}");
        assert!(t_test(cut / len, len, conf, 0.5) >= 0.0 && t_test((cut + 1.0) / len, len, conf, 0.5) < 0.0);
        assert!((30..=400).all(|i| t.t_stats[i] > t.t_stats_warning[i] && t.opt_phi[i] > 1.0));
    }

    #[test]
    fn detects_an_increase_and_warns_before() {
        let s = stream(3, &[(1500, 0.1), (1500, 0.7)]);
        let mut d = small();
        let (mut hits, mut warns) = (Vec::new(), Vec::new());
        for (i, v) in s.iter().enumerate() {
            if d.update(*v) {
                hits.push(i);
                assert!(d.drift_test().is_some() && !d.warning_detected() && d.width() == 0);
            }
            if d.warning_raised() {
                warns.push(i);
            }
        }
        assert!(hits.iter().any(|&i| (1500..1600).contains(&i)), "{hits:?}");
        assert!(!warns.is_empty());
    }

    #[test]
    fn full_window_statistics_are_exact() {
        let s = stream(5, &[(3000, 0.3)]);
        {
            let mut d = Optwin::new(0.5, 0.999, 0.9, 200, 30, 1e-6).unwrap();
            let mut worst = 0.0f64;
            for v in &s {
                d.update(*v);
                if d.width() == 200 {
                    let cut = d.last_cut;
                    let h: f64 = d.window.iter().take(cut).sum();
                    let n: f64 = d.window.iter().skip(cut).sum();
                    worst = worst.max((h - d.hist.sum).abs()).max((n - d.new.sum).abs());
                }
            }
            assert!(worst < 1e-9, "worst={worst}");
        }
    }

    #[test]
    fn reset_and_invalid_parameters() {
        let mut a = small();
        let mut b = small();
        let s = stream(7, &[(800, 0.2), (800, 0.6)]);
        let first: Vec<bool> = s.iter().map(|v| a.update(*v)).collect();
        assert_eq!(first, s.iter().map(|v| b.update(*v)).collect::<Vec<_>>());
        a.reset();
        assert_eq!(first, s.iter().map(|v| a.update(*v)).collect::<Vec<_>>());
        assert!(first.iter().any(|x| *x));
        assert!(Optwin::new(0.0, 0.999, 0.9, 100, 30, 1e-6).is_err());
        assert!(Optwin::new(0.5, 1.0, 0.9, 100, 30, 1e-6).is_err());
        assert!(Optwin::new(0.5, 0.999, 0.9, 20, 30, 1e-6).is_err());
    }
}
