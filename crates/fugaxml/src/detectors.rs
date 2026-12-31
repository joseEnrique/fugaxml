//! Error-rate drift detectors: DDM, EDDM, Page-Hinkley, CUSUM and HDDM-A.
//!
//! All of them consume a stream of values (normally 0 = correct prediction,
//! 1 = error) through [`DriftDetector::update`]. Parameter defaults and
//! reset behaviour follow MOA: after a drift is signalled, the detector
//! starts from scratch on the next value.

use crate::drift::{DetectorSnapshot, DriftDetector};
use crate::error::{Error, Result};

fn positive(name: &str, v: f64) -> Result<()> {
    if v > 0.0 && v.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidConfig(format!("{name} must be > 0, got {v}")))
    }
}

macro_rules! detector_boilerplate {
    ($ty:ident) => {
        fn drift_detected(&self) -> bool {
            self.change
        }
        fn estimation(&self) -> f64 {
            self.estimation
        }
        fn reset(&mut self) {
            self.restart();
            self.change = false;
            self.warning = false;
            self.estimation = 0.0;
        }
        fn fresh(&self) -> Box<dyn DriftDetector> {
            let mut d = self.clone();
            DriftDetector::reset(&mut d);
            Box::new(d)
        }
        fn bytes(&self) -> usize {
            std::mem::size_of::<Self>()
        }
        fn snapshot(&self) -> Option<DetectorSnapshot> {
            Some(DetectorSnapshot::$ty(self.clone()))
        }
    };
}

/// Drift Detection Method (Gama et al. 2004).
///
/// Tracks the error rate `p` and its standard deviation `s = sqrt(p(1-p)/n)`
/// and remembers the point where `p + s` was lowest. Warning when
/// `p + s > p_min + warning_level * s_min`, drift when it exceeds
/// `p_min + drift_level * s_min`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Ddm {
    /// Values seen before any warning or drift can be signalled (default 30).
    pub min_instances: u32,
    /// Standard deviations above the minimum of `p + s` that raise a warning (default 2).
    pub warning_level: f64,
    /// Standard deviations above the minimum of `p + s` that signal a drift (default 3).
    pub drift_level: f64,
    n: u32,
    p: f64,
    s: f64,
    ps_min: f64,
    p_min: f64,
    s_min: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl Ddm {
    /// MOA defaults: 30 instances, warning 2, drift 3.
    pub fn new(min_instances: u32, warning_level: f64, drift_level: f64) -> Result<Self> {
        positive("warning_level", warning_level)?;
        positive("drift_level", drift_level)?;
        let mut d = Self {
            min_instances,
            warning_level,
            drift_level,
            n: 1,
            p: 1.0,
            s: 0.0,
            ps_min: f64::MAX,
            p_min: f64::MAX,
            s_min: f64::MAX,
            change: false,
            warning: false,
            estimation: 0.0,
        };
        d.restart();
        Ok(d)
    }

    fn restart(&mut self) {
        self.n = 1;
        self.p = 1.0;
        self.s = 0.0;
        self.ps_min = f64::MAX;
        self.p_min = f64::MAX;
        self.s_min = f64::MAX;
    }

    /// Whether the last update left the detector in the warning zone.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }
}

impl Default for Ddm {
    fn default() -> Self {
        Self::new(30, 2.0, 3.0).expect("valid defaults")
    }
}

impl DriftDetector for Ddm {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.p += (value - self.p) / self.n as f64;
        self.s = (self.p * (1.0 - self.p) / self.n as f64).sqrt();
        self.n += 1;
        self.estimation = self.p;
        self.change = false;
        self.warning = false;
        if self.n < self.min_instances {
            return false;
        }
        if self.p + self.s <= self.ps_min {
            self.p_min = self.p;
            self.s_min = self.s;
            self.ps_min = self.p + self.s;
        }
        if self.n > self.min_instances && self.p + self.s > self.p_min + self.drift_level * self.s_min {
            self.change = true;
        } else if self.p + self.s > self.p_min + self.warning_level * self.s_min {
            self.warning = true;
        }
        self.change
    }
    detector_boilerplate!(Ddm);
}

/// Early Drift Detection Method (Baena-García et al. 2006).
///
/// Monitors the distance (in instances) between consecutive errors: its
/// mean plus two standard deviations shrinks when errors become more
/// frequent. Compared against the maximum seen: below 0.95 is a warning,
/// below 0.90 a drift.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Eddm {
    /// Values seen before any warning or drift can be signalled (default 30).
    pub min_instances: u32,
    /// Errors seen before any warning or drift can be signalled (default 30).
    pub min_errors: u32,
    /// Warning when mean + 2 deviations of the distance between errors, divided by its
    /// maximum, falls below this ratio (default 0.95).
    pub warning_ratio: f64,
    /// Drift when the same ratio falls below this value (default 0.90).
    pub drift_ratio: f64,
    n: u64,
    errors: u64,
    d: u64,
    last_d: u64,
    mean: f64,
    std_temp: f64,
    m2s_max: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl Eddm {
    /// MOA defaults: 30 instances and 30 errors before testing, warning ratio 0.95,
    /// drift ratio 0.90.
    pub fn new() -> Self {
        let mut d = Self {
            min_instances: 30,
            min_errors: 30,
            warning_ratio: 0.95,
            drift_ratio: 0.90,
            n: 1,
            errors: 0,
            d: 0,
            last_d: 0,
            mean: 0.0,
            std_temp: 0.0,
            m2s_max: 0.0,
            change: false,
            warning: false,
            estimation: 0.0,
        };
        d.restart();
        d
    }

    fn restart(&mut self) {
        self.n = 1;
        self.errors = 0;
        self.d = 0;
        self.last_d = 0;
        self.mean = 0.0;
        self.std_temp = 0.0;
        self.m2s_max = 0.0;
    }

    /// Whether the detector is in the warning zone; it is re-evaluated at each error.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }
}

impl Default for Eddm {
    fn default() -> Self {
        Self::new()
    }
}

impl DriftDetector for Eddm {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.change = false;
        self.n += 1;
        if value == 1.0 {
            self.warning = false;
            self.errors += 1;
            self.last_d = self.d;
            self.d = self.n - 1;
            let distance = (self.d - self.last_d) as f64;
            let old_mean = self.mean;
            self.mean += (distance - self.mean) / self.errors as f64;
            self.estimation = self.mean;
            self.std_temp += (distance - self.mean) * (distance - old_mean);
            let std = (self.std_temp / self.errors as f64).sqrt();
            let m2s = self.mean + 2.0 * std;
            if m2s > self.m2s_max {
                if self.n > self.min_instances as u64 {
                    self.m2s_max = m2s;
                }
            } else {
                let p = m2s / self.m2s_max;
                let enough = self.n > self.min_instances as u64 && self.errors > self.min_errors as u64;
                if enough && p < self.drift_ratio {
                    self.change = true;
                } else if enough && p < self.warning_ratio {
                    self.warning = true;
                }
            }
        }
        self.change
    }
    detector_boilerplate!(Eddm);
}

/// Page-Hinkley test (Page 1954) for an increase of the mean.
///
/// Accumulates `x - mean - delta` with forgetting factor `alpha`; drift when
/// the sum exceeds `lambda`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PageHinkley {
    /// Values seen before a drift can be signalled (default 30).
    pub min_instances: u32,
    /// Tolerated deviation, subtracted from every `x - mean` before it is accumulated
    /// (default 0.005).
    pub delta: f64,
    /// Drift threshold of the accumulated sum (default 50).
    pub lambda: f64,
    /// Forgetting factor that multiplies the accumulated sum at each value, in `(0, 1]`
    /// (default 0.9999; 1 = no forgetting).
    pub alpha: f64,
    n: u32,
    mean: f64,
    sum: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl PageHinkley {
    /// MOA defaults: 30, 0.005, 50, 0.9999.
    pub fn new(min_instances: u32, delta: f64, lambda: f64, alpha: f64) -> Result<Self> {
        positive("lambda", lambda)?;
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err(Error::InvalidConfig(format!("alpha must be in (0, 1], got {alpha}")));
        }
        if !delta.is_finite() {
            return Err(Error::InvalidConfig("delta must be finite".into()));
        }
        Ok(Self { min_instances, delta, lambda, alpha, n: 1, mean: 0.0, sum: 0.0, change: false, warning: false, estimation: 0.0 })
    }

    fn restart(&mut self) {
        self.n = 1;
        self.mean = 0.0;
        self.sum = 0.0;
    }
}

impl Default for PageHinkley {
    fn default() -> Self {
        Self::new(30, 0.005, 50.0, 0.9999).expect("valid defaults")
    }
}

impl DriftDetector for PageHinkley {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.mean += (value - self.mean) / self.n as f64;
        self.sum = self.alpha * self.sum + (value - self.mean - self.delta);
        self.n += 1;
        self.estimation = self.mean;
        self.change = self.n >= self.min_instances && self.sum > self.lambda;
        self.change
    }
    detector_boilerplate!(PageHinkley);
}

/// CUSUM (Page 1954) for an increase of the mean: accumulates
/// `max(0, sum + x - mean - delta)`; drift when it exceeds `lambda`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Cusum {
    /// Values seen before a drift can be signalled (default 30).
    pub min_instances: u32,
    /// Tolerated deviation, subtracted from every `x - mean` before it is accumulated
    /// (default 0.005).
    pub delta: f64,
    /// Drift threshold of the accumulated sum (default 50).
    pub lambda: f64,
    n: u32,
    mean: f64,
    sum: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl Cusum {
    /// MOA defaults: 30, 0.005, 50.
    pub fn new(min_instances: u32, delta: f64, lambda: f64) -> Result<Self> {
        positive("lambda", lambda)?;
        if !delta.is_finite() {
            return Err(Error::InvalidConfig("delta must be finite".into()));
        }
        Ok(Self { min_instances, delta, lambda, n: 1, mean: 0.0, sum: 0.0, change: false, warning: false, estimation: 0.0 })
    }

    fn restart(&mut self) {
        self.n = 1;
        self.mean = 0.0;
        self.sum = 0.0;
    }
}

impl Default for Cusum {
    fn default() -> Self {
        Self::new(30, 0.005, 50.0).expect("valid defaults")
    }
}

impl DriftDetector for Cusum {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.mean += (value - self.mean) / self.n as f64;
        self.sum = (self.sum + value - self.mean - self.delta).max(0.0);
        self.n += 1;
        self.estimation = self.mean;
        self.change = self.n >= self.min_instances && self.sum > self.lambda;
        self.change
    }
    detector_boilerplate!(Cusum);
}

/// HDDM-A (Frías-Blanco et al. 2015): drift detection with Hoeffding's
/// inequality on the difference between the mean of the whole sample and
/// the mean up to the point where it was lowest (increase) or highest
/// (decrease, two-sided test only; a decrease restarts the statistics
/// without signalling a drift).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HddmA {
    /// Significance level of the drift test, in `(0, 1)`: smaller is more conservative
    /// (default 0.001).
    pub drift_confidence: f64,
    /// Significance level of the warning test, in `(0, 1)` (default 0.005).
    pub warning_confidence: f64,
    /// Also test for a decrease of the mean, which restarts the statistics without
    /// signalling a drift (default `true`).
    pub two_sided: bool,
    n_min: f64,
    c_min: f64,
    n_total: f64,
    c_total: f64,
    n_max: f64,
    c_max: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl HddmA {
    /// MOA defaults: 0.001, 0.005, two-sided.
    pub fn new(drift_confidence: f64, warning_confidence: f64, two_sided: bool) -> Result<Self> {
        for (name, v) in [("drift_confidence", drift_confidence), ("warning_confidence", warning_confidence)] {
            if !(v > 0.0 && v < 1.0) {
                return Err(Error::InvalidConfig(format!("{name} must be in (0, 1), got {v}")));
            }
        }
        Ok(Self {
            drift_confidence,
            warning_confidence,
            two_sided,
            n_min: 0.0,
            c_min: 0.0,
            n_total: 0.0,
            c_total: 0.0,
            n_max: 0.0,
            c_max: 0.0,
            change: false,
            warning: false,
            estimation: 0.0,
        })
    }

    fn restart(&mut self) {
        self.n_min = 0.0;
        self.c_min = 0.0;
        self.n_total = 0.0;
        self.c_total = 0.0;
        self.n_max = 0.0;
        self.c_max = 0.0;
    }

    /// Whether the last update left the detector in the warning zone.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }

    fn mean_increased(&self, confidence: f64) -> bool {
        if self.n_min == self.n_total {
            return false;
        }
        let m = (self.n_total - self.n_min) / self.n_min * (1.0 / self.n_total);
        let bound = (m / 2.0 * (2.0 / confidence).ln()).sqrt();
        self.c_total / self.n_total - self.c_min / self.n_min >= bound
    }

    fn mean_decreased(&self) -> bool {
        if self.n_max == self.n_total {
            return false;
        }
        let m = (self.n_total - self.n_max) / self.n_max * (1.0 / self.n_total);
        let bound = (m / 2.0 * (2.0 / self.drift_confidence).ln()).sqrt();
        self.c_max / self.n_max - self.c_total / self.n_total >= bound
    }
}

impl Default for HddmA {
    fn default() -> Self {
        Self::new(0.001, 0.005, true).expect("valid defaults")
    }
}

impl DriftDetector for HddmA {
    fn update(&mut self, value: f64) -> bool {
        self.n_total += 1.0;
        self.c_total += value;
        if self.n_min == 0.0 {
            self.n_min = self.n_total;
            self.c_min = self.c_total;
        }
        if self.n_max == 0.0 {
            self.n_max = self.n_total;
            self.c_max = self.c_total;
        }
        let ln_inv = (1.0 / self.drift_confidence).ln();
        let bound_total = (1.0 / (2.0 * self.n_total) * ln_inv).sqrt();
        let bound_min = (1.0 / (2.0 * self.n_min) * ln_inv).sqrt();
        if self.c_min / self.n_min + bound_min >= self.c_total / self.n_total + bound_total {
            self.c_min = self.c_total;
            self.n_min = self.n_total;
        }
        let bound_max = (1.0 / (2.0 * self.n_max) * ln_inv).sqrt();
        if self.c_max / self.n_max - bound_max <= self.c_total / self.n_total - bound_total {
            self.c_max = self.c_total;
            self.n_max = self.n_total;
        }
        let mut estimate = (self.n_total, self.c_total);
        if self.mean_increased(self.drift_confidence) {
            estimate = (self.n_total - self.n_min, self.c_total - self.c_min);
            self.restart();
            self.change = true;
            self.warning = false;
        } else {
            self.change = false;
            self.warning = self.mean_increased(self.warning_confidence);
        }
        if self.two_sided && self.n_total > 0.0 && self.mean_decreased() {
            estimate = (self.n_total - self.n_max, self.c_total - self.c_max);
            self.restart();
        }
        if estimate.0 > 0.0 {
            self.estimation = estimate.1 / estimate.0;
        }
        self.change
    }
    detector_boilerplate!(HddmA);
}

/// Geometric moving average chart (Roberts 1959): an exponentially
/// weighted average (factor `alpha`) of `x - mean`; drift when it exceeds
/// `lambda`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GeometricMovingAverage {
    /// Values seen before a drift can be signalled (default 30).
    pub min_instances: u32,
    /// Drift threshold of the weighted average (default 1.0).
    pub lambda: f64,
    /// Weight kept by the previous average at each value, in `(0, 1]`; the new deviation
    /// gets `1 - alpha` (default 0.99).
    pub alpha: f64,
    n: u32,
    mean: f64,
    sum: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl GeometricMovingAverage {
    /// MOA defaults: 30, 1.0, 0.99.
    pub fn new(min_instances: u32, lambda: f64, alpha: f64) -> Result<Self> {
        positive("lambda", lambda)?;
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err(Error::InvalidConfig(format!("alpha must be in (0, 1], got {alpha}")));
        }
        Ok(Self { min_instances, lambda, alpha, n: 1, mean: 0.0, sum: 0.0, change: false, warning: false, estimation: 0.0 })
    }

    fn restart(&mut self) {
        self.n = 1;
        self.mean = 0.0;
        self.sum = 0.0;
    }
}

impl Default for GeometricMovingAverage {
    fn default() -> Self {
        Self::new(30, 1.0, 0.99).expect("valid defaults")
    }
}

impl DriftDetector for GeometricMovingAverage {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.mean += (value - self.mean) / self.n as f64;
        self.sum = self.alpha * self.sum + (1.0 - self.alpha) * (value - self.mean);
        self.n += 1;
        self.estimation = self.mean;
        self.change = self.n >= self.min_instances && self.sum > self.lambda;
        self.change
    }
    detector_boilerplate!(GeometricMovingAverage);
}

/// EWMA chart for Bernoulli streams (Ross et al. 2012): an exponentially
/// weighted average `z` of the errors (factor `lambda`) is compared against
/// the overall error rate `p` plus `L(p)` standard deviations of `z`, where
/// `L` is the paper's polynomial for an average run length of 400.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EwmaChart {
    /// Values seen before any warning or drift can be signalled (default 30).
    pub min_instances: u32,
    /// Weight of the newest value in the moving average `z`, in `(0, 1]` (default 0.2).
    pub lambda: f64,
    n: f64,
    sum: f64,
    z: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl EwmaChart {
    /// MOA defaults: 30, 0.2.
    pub fn new(min_instances: u32, lambda: f64) -> Result<Self> {
        if !(lambda > 0.0 && lambda <= 1.0) {
            return Err(Error::InvalidConfig(format!("lambda must be in (0, 1], got {lambda}")));
        }
        Ok(Self { min_instances, lambda, n: 1.0, sum: 0.0, z: 0.0, change: false, warning: false, estimation: 0.0 })
    }

    fn restart(&mut self) {
        self.n = 1.0;
        self.sum = 0.0;
        self.z = 0.0;
    }

    /// Whether the last update left the detector in the warning zone (`z` above half
    /// the drift limit).
    pub fn warning_detected(&self) -> bool {
        self.warning
    }
}

impl Default for EwmaChart {
    fn default() -> Self {
        Self::new(30, 0.2).expect("valid defaults")
    }
}

impl DriftDetector for EwmaChart {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
        }
        self.sum += value;
        let p = self.sum / self.n;
        let l = self.lambda;
        let s = (p * (1.0 - p) * l * (1.0 - (1.0 - l).powf(2.0 * self.n)) / (2.0 - l)).sqrt();
        self.n += 1.0;
        self.z += l * (value - self.z);
        let limit = 3.97 - 6.56 * p + 48.73 * p.powi(3) - 330.13 * p.powi(5) + 848.18 * p.powi(7);
        self.estimation = p;
        self.change = false;
        self.warning = false;
        let min = self.min_instances as f64;
        if self.n < min {
            return false;
        }
        if self.n > min && self.z > p + limit * s {
            self.change = true;
        } else if self.z > p + 0.5 * limit * s {
            self.warning = true;
        }
        self.change
    }
    detector_boilerplate!(EwmaChart);
}

/// STEPD (Nishida & Yamauchi 2007): a test of equal proportions between the
/// accuracy in the most recent `window_size` instances and the accuracy in
/// all the older ones (since the last drift).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Stepd {
    /// Instances in the recent window; the test starts once as many older ones have
    /// been seen (default 30).
    pub window_size: usize,
    /// Significance level of the test below which a drift is signalled (default 0.003).
    pub alpha_drift: f64,
    /// Significance level of the test below which a warning is raised (default 0.05).
    pub alpha_warning: f64,
    /// Errors in the recent window (ring buffer).
    stored: Vec<u8>,
    first: usize,
    last: usize,
    /// Errors / instances in the older part and in the recent window.
    wrong_old: f64,
    wrong_recent: f64,
    n_old: f64,
    n_recent: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl Stepd {
    /// MOA defaults: 30, 0.003, 0.05.
    pub fn new(window_size: usize, alpha_drift: f64, alpha_warning: f64) -> Result<Self> {
        if window_size == 0 {
            return Err(Error::InvalidConfig("window_size must be >= 1".into()));
        }
        for (name, v) in [("alpha_drift", alpha_drift), ("alpha_warning", alpha_warning)] {
            if !(v > 0.0 && v < 1.0) {
                return Err(Error::InvalidConfig(format!("{name} must be in (0, 1), got {v}")));
            }
        }
        let mut d = Self {
            window_size,
            alpha_drift,
            alpha_warning,
            stored: vec![0; window_size],
            first: 0,
            last: 0,
            wrong_old: 0.0,
            wrong_recent: 0.0,
            n_old: 0.0,
            n_recent: 0.0,
            change: false,
            warning: false,
            estimation: 0.0,
        };
        d.restart();
        Ok(d)
    }

    fn restart(&mut self) {
        self.first = 0;
        self.last = self.window_size - 1;
        self.wrong_old = 0.0;
        self.wrong_recent = 0.0;
        self.n_old = 0.0;
        self.n_recent = 0.0;
    }

    /// Whether the detector is in the warning zone after the last update.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }
}

impl Default for Stepd {
    fn default() -> Self {
        Self::new(30, 0.003, 0.05).expect("valid defaults")
    }
}

impl DriftDetector for Stepd {
    fn update(&mut self, value: f64) -> bool {
        if self.change {
            self.restart();
            self.warning = false;
        }
        self.change = false;
        let w = self.window_size;
        if self.n_recent as usize == w {
            let oldest = self.stored[self.first] as f64;
            self.wrong_old += oldest;
            self.n_old += 1.0;
            self.wrong_recent -= oldest;
            self.first = (self.first + 1) % w;
        } else {
            self.n_recent += 1.0;
        }
        self.last = (self.last + 1) % w;
        self.stored[self.last] = (value != 0.0) as u8;
        self.wrong_recent += (value != 0.0) as u8 as f64;
        self.estimation = (self.wrong_old + self.wrong_recent) / (self.n_old + self.n_recent);
        if self.n_old as usize >= w {
            let (ro, rr) = (self.n_old - self.wrong_old, self.n_recent - self.wrong_recent);
            let inv = 1.0 / self.n_old + 1.0 / self.n_recent;
            let p = (ro + rr) / (self.n_old + self.n_recent);
            let z = ((ro / self.n_old - rr / self.n_recent).abs() - inv / 2.0) / (p * (1.0 - p) * inv).sqrt();
            let p_value = 2.0 * (1.0 - crate::observers::normal_cdf(z.abs()));
            if p_value < self.alpha_drift {
                self.change = true;
            } else {
                self.warning = p_value < self.alpha_warning;
            }
        }
        self.change
    }
    detector_boilerplate!(Stepd);
}

/// One exponentially weighted sample of HDDM-W: its mean and the sum of
/// squared weights that enters McDiarmid's bound. `ewma < 0` = empty.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct WeightedSample {
    ewma: f64,
    bound_sum: f64,
}

impl WeightedSample {
    const EMPTY: Self = Self { ewma: -1.0, bound_sum: 0.0 };

    fn add(&mut self, value: f64, lambda: f64) {
        if self.ewma < 0.0 {
            self.ewma = value;
            self.bound_sum = 1.0;
        } else {
            let decay = 1.0 - lambda;
            self.ewma = lambda * value + decay * self.ewma;
            self.bound_sum = lambda * lambda + decay * decay * self.bound_sum;
        }
    }
}

/// HDDM-W (Frías-Blanco et al. 2015): like [`HddmA`], but on exponentially
/// weighted moving averages (factor `lambda`) with McDiarmid's inequality,
/// which reacts faster to gradual changes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HddmW {
    /// Significance level of the drift test, in `(0, 1)`: smaller is more conservative
    /// (default 0.001).
    pub drift_confidence: f64,
    /// Significance level of the warning test, in `(0, 1)` (default 0.005).
    pub warning_confidence: f64,
    /// Weight of the newest value in the moving averages, in `(0, 1)` (default 0.05).
    pub lambda: f64,
    /// Also test for a decrease of the mean, which restarts the statistics without
    /// signalling a drift (default `true`).
    pub two_sided: bool,
    total: WeightedSample,
    incr: [WeightedSample; 2],
    decr: [WeightedSample; 2],
    incr_cut: f64,
    decr_cut: f64,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl HddmW {
    /// MOA defaults: 0.001, 0.005, 0.05, two-sided.
    pub fn new(drift_confidence: f64, warning_confidence: f64, lambda: f64, two_sided: bool) -> Result<Self> {
        for (name, v) in [("drift_confidence", drift_confidence), ("warning_confidence", warning_confidence), ("lambda", lambda)] {
            if !(v > 0.0 && v < 1.0) {
                return Err(Error::InvalidConfig(format!("{name} must be in (0, 1), got {v}")));
            }
        }
        Ok(Self {
            drift_confidence,
            warning_confidence,
            lambda,
            two_sided,
            total: WeightedSample::EMPTY,
            incr: [WeightedSample::EMPTY; 2],
            decr: [WeightedSample::EMPTY; 2],
            incr_cut: f64::MAX,
            decr_cut: f64::MIN,
            change: false,
            warning: false,
            estimation: 0.0,
        })
    }

    fn restart(&mut self) {
        self.total = WeightedSample::EMPTY;
        self.incr = [WeightedSample::EMPTY; 2];
        self.decr = [WeightedSample::EMPTY; 2];
        self.incr_cut = f64::MAX;
        self.decr_cut = f64::MIN;
    }

    /// Whether the last update left the detector in the warning zone.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }

    fn increased(first: &WeightedSample, second: &WeightedSample, confidence: f64) -> bool {
        if first.ewma < 0.0 || second.ewma < 0.0 {
            return false;
        }
        let bound = ((first.bound_sum + second.bound_sum) * (1.0 / confidence).ln() / 2.0).sqrt();
        second.ewma - first.ewma > bound
    }
}

impl Default for HddmW {
    fn default() -> Self {
        Self::new(0.001, 0.005, 0.05, true).expect("valid defaults")
    }
}

impl DriftDetector for HddmW {
    fn update(&mut self, value: f64) -> bool {
        self.total.add(value, self.lambda);
        let epsilon = (self.total.bound_sum * (1.0 / self.drift_confidence).ln() / 2.0).sqrt();
        if self.total.ewma + epsilon < self.incr_cut {
            self.incr_cut = self.total.ewma + epsilon;
            self.incr = [self.total, WeightedSample::EMPTY];
        } else {
            self.incr[1].add(value, self.lambda);
        }
        let mut estimate = self.total.ewma;
        if Self::increased(&self.incr[0], &self.incr[1], self.drift_confidence) {
            self.restart();
            self.change = true;
            self.warning = false;
        } else {
            self.change = false;
            self.warning = Self::increased(&self.incr[0], &self.incr[1], self.warning_confidence);
        }
        if self.total.ewma >= 0.0 {
            if self.total.ewma - epsilon > self.decr_cut {
                self.decr_cut = self.total.ewma - epsilon;
                self.decr = [self.total, WeightedSample::EMPTY];
            } else {
                self.decr[1].add(value, self.lambda);
            }
            if self.two_sided && Self::increased(&self.decr[1], &self.decr[0], self.drift_confidence) {
                self.restart();
            }
            if self.total.ewma >= 0.0 {
                estimate = self.total.ewma;
            }
        }
        self.estimation = estimate;
        self.change
    }
    detector_boilerplate!(HddmW);
}

/// Reactive Drift Detection Method (Barros et al. 2017).
///
/// DDM whose statistics are periodically rebuilt from the most recent
/// predictions so that it does not lose sensitivity on long stable
/// concepts: when a concept grows beyond `max_size_concept` instances the
/// statistics are recomputed over the last `min_size_concept` ones, and a
/// warning that lasts `warning_limit` instances is turned into a drift.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Rddm {
    /// Values the statistics must cover before any warning or drift can be signalled
    /// (default 129).
    pub min_instances: u32,
    /// Standard deviations above the minimum of `p + s` that raise a warning
    /// (default 1.773).
    pub warning_level: f64,
    /// Standard deviations above the minimum of `p + s` that signal a drift
    /// (default 2.258).
    pub drift_level: f64,
    /// Instances after which a concept is too long and the statistics are rebuilt
    /// (default 40 000).
    pub max_size_concept: u32,
    /// Number of most recent predictions stored, from which the statistics are rebuilt
    /// (default 7000).
    pub min_size_concept: usize,
    /// Instances a warning may last before it is turned into a drift (default 1400).
    pub warning_limit: i64,
    stored: Vec<u8>,
    n_stored: usize,
    first: usize,
    last: usize,
    last_warn_pos: Option<usize>,
    last_warn_inst: i64,
    inst: i64,
    n: u32,
    p: f64,
    s: f64,
    p_min: f64,
    s_min: f64,
    ps_min: f64,
    /// Statistics must be rebuilt from the stored predictions on the next value.
    rebuild: bool,
    change: bool,
    warning: bool,
    estimation: f64,
}

impl Rddm {
    /// MOA defaults: 129, 1.773, 2.258, 40000, 7000, 1400.
    pub fn new(
        min_instances: u32,
        warning_level: f64,
        drift_level: f64,
        max_size_concept: u32,
        min_size_concept: usize,
        warning_limit: u32,
    ) -> Result<Self> {
        positive("warning_level", warning_level)?;
        positive("drift_level", drift_level)?;
        if min_size_concept == 0 {
            return Err(Error::InvalidConfig("min_size_concept must be >= 1".into()));
        }
        let mut d = Self {
            min_instances,
            warning_level,
            drift_level,
            max_size_concept,
            min_size_concept,
            warning_limit: warning_limit as i64,
            stored: vec![0; min_size_concept],
            n_stored: 0,
            first: 0,
            last: 0,
            last_warn_pos: None,
            last_warn_inst: -1,
            inst: 0,
            n: 1,
            p: 1.0,
            s: 0.0,
            p_min: f64::MAX,
            s_min: f64::MAX,
            ps_min: f64::MAX,
            rebuild: false,
            change: false,
            warning: false,
            estimation: 0.0,
        };
        d.restart();
        Ok(d)
    }

    fn restart(&mut self) {
        self.n_stored = 0;
        self.first = 0;
        self.last = self.min_size_concept - 1;
        self.last_warn_pos = None;
        self.last_warn_inst = -1;
        self.inst = 0;
        self.rebuild = false;
        self.clear_statistics();
    }

    fn clear_statistics(&mut self) {
        self.n = 1;
        self.p = 1.0;
        self.s = 0.0;
        self.p_min = f64::MAX;
        self.s_min = f64::MAX;
        self.ps_min = f64::MAX;
    }

    /// Whether the last update left the detector in the warning zone.
    pub fn warning_detected(&self) -> bool {
        self.warning
    }
}

impl Default for Rddm {
    fn default() -> Self {
        Self::new(129, 1.773, 2.258, 40_000, 7_000, 1_400).expect("valid defaults")
    }
}

impl DriftDetector for Rddm {
    fn update(&mut self, value: f64) -> bool {
        let size = self.min_size_concept;
        if self.rebuild {
            // After a drift the minima start again; after a rebuild caused by
            // the concept's length they are kept (as in MOA), which makes the
            // detector very sensitive right after such a rebuild.
            let keep = (!self.change).then_some((self.p_min, self.s_min, self.ps_min));
            self.clear_statistics();
            if let Some((p, s, ps)) = keep {
                self.p_min = p;
                self.s_min = s;
                self.ps_min = ps;
            }
            if let Some(w) = self.last_warn_pos {
                self.first = w;
                self.n_stored = (self.last + size - self.first) % size + 1;
            }
            let mut pos = self.first;
            for _ in 0..self.n_stored {
                self.p += (self.stored[pos] as f64 - self.p) / self.n as f64;
                self.s = (self.p * (1.0 - self.p) / self.n as f64).sqrt();
                if self.change && self.n > self.min_instances && self.p + self.s < self.ps_min {
                    self.p_min = self.p;
                    self.s_min = self.s;
                    self.ps_min = self.p + self.s;
                }
                self.n += 1;
                pos = (pos + 1) % size;
            }
            self.last_warn_pos = None;
            self.last_warn_inst = -1;
            self.rebuild = false;
            self.change = false;
        }
        self.last = (self.last + 1) % size;
        self.stored[self.last] = (value != 0.0) as u8;
        if self.n_stored < size {
            self.n_stored += 1;
        } else {
            self.first = (self.first + 1) % size;
            if self.last_warn_pos == Some(self.last) {
                self.last_warn_pos = None;
            }
        }
        self.p += (value - self.p) / self.n as f64;
        self.s = (self.p * (1.0 - self.p) / self.n as f64).sqrt();
        self.inst += 1;
        self.n += 1;
        self.estimation = self.p;
        self.warning = false;
        if self.n <= self.min_instances {
            return false;
        }
        if self.p + self.s < self.ps_min {
            self.p_min = self.p;
            self.s_min = self.s;
            self.ps_min = self.p + self.s;
        }
        if self.p + self.s > self.p_min + self.drift_level * self.s_min {
            self.change = true;
            self.rebuild = true;
            if self.last_warn_inst == -1 {
                // Drift without a previous warning: keep only this instance.
                self.first = self.last;
                self.n_stored = 1;
            }
            return true;
        }
        if self.p + self.s > self.p_min + self.warning_level * self.s_min {
            if self.last_warn_inst != -1 && self.last_warn_inst + self.warning_limit <= self.inst {
                // A warning that lasts too long is treated as a drift.
                self.change = true;
                self.rebuild = true;
                self.first = self.last;
                self.n_stored = 1;
                self.last_warn_pos = None;
                self.last_warn_inst = -1;
                return true;
            }
            self.warning = true;
            if self.last_warn_inst == -1 {
                self.last_warn_inst = self.inst;
                self.last_warn_pos = Some(self.last);
            }
        } else {
            self.last_warn_inst = -1;
            self.last_warn_pos = None;
        }
        if self.n > self.max_size_concept && !self.warning {
            // The concept is too long: rebuild from the stored predictions.
            self.rebuild = true;
        }
        false
    }

    fn drift_detected(&self) -> bool {
        self.change
    }
    fn estimation(&self) -> f64 {
        self.estimation
    }
    fn reset(&mut self) {
        self.restart();
        self.stored.fill(0);
        self.change = false;
        self.warning = false;
        self.estimation = 0.0;
    }
    fn fresh(&self) -> Box<dyn DriftDetector> {
        let mut d = self.clone();
        DriftDetector::reset(&mut d);
        Box::new(d)
    }
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.stored.capacity()
    }
    fn snapshot(&self) -> Option<DetectorSnapshot> {
        Some(DetectorSnapshot::Rddm(self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn detections(d: &mut dyn DriftDetector, stream: &[f64]) -> Vec<usize> {
        stream.iter().enumerate().filter_map(|(i, v)| d.update(*v).then_some(i)).collect()
    }

    fn stream(seed: u64, segments: &[(usize, f64)]) -> Vec<f64> {
        let mut r = Rng::new(seed);
        segments.iter().flat_map(|&(n, p)| (0..n).map(move |_| p)).map(|p| (r.next_f64() < p) as u8 as f64).collect()
    }

    fn all() -> Vec<(&'static str, Box<dyn DriftDetector>)> {
        vec![
            ("ddm", Box::new(Ddm::default())),
            ("eddm", Box::new(Eddm::default())),
            ("page_hinkley", Box::new(PageHinkley::default())),
            ("cusum", Box::new(Cusum::default())),
            ("hddm_a", Box::new(HddmA::default())),
            ("hddm_w", Box::new(HddmW::default())),
            ("rddm", Box::new(Rddm::default())),
        ]
    }

    #[test]
    fn rejects_bad_parameters() {
        assert!(Ddm::new(30, 0.0, 3.0).is_err());
        assert!(PageHinkley::new(30, 0.005, -1.0, 0.9999).is_err());
        assert!(PageHinkley::new(30, 0.005, 50.0, 1.5).is_err());
        assert!(Cusum::new(30, f64::NAN, 50.0).is_err());
        assert!(HddmA::new(0.0, 0.005, true).is_err());
        assert!(HddmW::new(0.001, 0.005, 1.0, true).is_err());
        assert!(Rddm::new(129, 1.773, 2.258, 40_000, 0, 1_400).is_err());
    }

    /// Error rate 0.1 -> 0.6 at instance 3000, 20 seeds. Measured: every
    /// detector fires within 400 instances of the change (allowed: 800).
    /// False alarms before the change, over the 20 runs: DDM 25, RDDM 26, EDDM 94,
    /// the other three 0 (DDM and EDDM are known to be alarm-prone, and
    /// produce the same detections as MOA's, see python/tests). Allowed:
    /// about twice the measured count.
    #[test]
    fn detect_an_abrupt_increase_and_stay_quiet_before_it() {
        for (name, proto) in all() {
            let (mut false_alarms, mut missed) = (0, 0);
            for seed in 0..20 {
                let s = stream(seed, &[(3000, 0.1), (2000, 0.6)]);
                let mut d = proto.fresh();
                let det = detections(d.as_mut(), &s);
                false_alarms += det.iter().filter(|i| **i < 3000).count();
                missed += !det.iter().any(|i| (3000..3800).contains(i)) as usize;
            }
            assert_eq!(missed, 0, "{name} missed the drift");
            let allowed = match name {
                "ddm" => 50,
                "rddm" => 52,
                "eddm" => 190,
                _ => 2,
            };
            assert!(false_alarms <= allowed, "{name}: {false_alarms} false alarms in 20 runs");
        }
    }

    /// 20 stationary streams of 10 000 values with error rate 0.2. Measured
    /// alarms in total: DDM 9, EDDM 196, Page-Hinkley 0, CUSUM 4, HDDM-A 3,
    /// HDDM-W 16, RDDM 31.
    #[test]
    fn stationary_streams_rarely_trigger() {
        for (name, proto) in all() {
            let mut alarms = 0;
            for seed in 100..120 {
                let s = stream(seed, &[(10_000, 0.2)]);
                alarms += detections(proto.fresh().as_mut(), &s).len();
            }
            let allowed = match name {
                "ddm" => 20,
                "eddm" => 400,
                "page_hinkley" => 2,
                "hddm_w" => 35,
                "rddm" => 62,
                _ => 10,
            };
            assert!(alarms <= allowed, "{name}: {alarms} alarms on stationary data");
        }
    }

    /// The three chart/test based detectors. The geometric moving average
    /// with MOA's default `lambda = 1` can never fire on a 0/1 stream (its
    /// statistic stays below 1), so it is tested with `lambda = 0.25`.
    fn charts() -> Vec<(&'static str, Box<dyn DriftDetector>)> {
        vec![
            ("gma", Box::new(GeometricMovingAverage::new(30, 0.25, 0.99).unwrap())),
            ("ewma", Box::new(EwmaChart::default())),
            ("stepd", Box::new(Stepd::default())),
        ]
    }

    /// (name, runs out of 20 allowed to miss the drift within 800 instances,
    /// false alarms allowed before it). Measured: GMA 0 / 0, EWMA 1 / 171,
    /// STEPD 0 / 17. The EWMA chart is very alarm-prone on this stream, and
    /// so is MOA's (identical detections, see python/tests/test_compat.py).
    const LIMITS: [(&str, usize, usize); 3] = [("gma", 0, 2), ("ewma", 3, 340), ("stepd", 0, 40)];

    #[test]
    fn charts_detect_an_abrupt_increase() {
        assert!(GeometricMovingAverage::new(30, 0.0, 0.99).is_err());
        assert!(EwmaChart::new(30, 0.0).is_err());
        assert!(Stepd::new(0, 0.003, 0.05).is_err() && Stepd::new(30, 0.0, 0.05).is_err());
        let s = stream(1, &[(5000, 0.3)]);
        assert!(detections(&mut GeometricMovingAverage::default(), &s).is_empty());
        for (name, proto) in charts() {
            let (mut false_alarms, mut missed) = (0, 0);
            for seed in 0..20 {
                let s = stream(seed, &[(3000, 0.1), (2000, 0.6)]);
                let det = detections(proto.fresh().as_mut(), &s);
                false_alarms += det.iter().filter(|i| **i < 3000).count();
                missed += !det.iter().any(|i| (3000..3800).contains(i)) as usize;
            }
            println!("{name}: false alarms {false_alarms}, missed {missed}");
            let (max_missed, max_alarms) = LIMITS.iter().find(|l| l.0 == name).map(|l| (l.1, l.2)).unwrap();
            assert!(missed <= max_missed, "{name} missed the drift in {missed} runs");
            assert!(false_alarms <= max_alarms, "{name}: {false_alarms} false alarms in 20 runs");
        }
    }

    #[test]
    fn reset_fresh_and_snapshot_are_consistent() {
        let s = stream(7, &[(1500, 0.1), (1500, 0.5), (1500, 0.1), (1500, 0.7)]);
        for (name, mut d) in all().into_iter().chain(charts()) {
            let first = detections(d.as_mut(), &s);
            assert!(!first.is_empty(), "{name}");
            d.reset();
            assert!(!d.drift_detected());
            assert_eq!(detections(d.as_mut(), &s), first, "{name}: reset must restore the initial state");
            assert_eq!(detections(d.fresh().as_mut(), &s), first, "{name}: fresh");
            // Snapshot in the middle of the stream continues identically.
            let mut a = d.fresh();
            let head = detections(a.as_mut(), &s[..2000]);
            let mut b = a.snapshot().expect("built-in detector").into_detector();
            assert_eq!(detections(a.as_mut(), &s[2000..]), detections(b.as_mut(), &s[2000..]), "{name}: snapshot");
            assert!(head.len() <= first.len());
        }
    }
}
