//! Drift detection: common interface and ADWIN.
//!
//! [`Adwin`] is a port of the reference implementation shipped with MOA
//! (`moa.classifiers.core.driftdetection.ADWIN`, Bifet & Gavaldà 2007,
//! "ADWIN2" with exponential-histogram buckets). The bucket layout, the
//! check period (`clock`), the minimum sub-window sizes and the cut
//! condition follow that code so that detections are comparable.

use crate::error::{Error, Result};

/// Common interface of drift detectors fed with a real-valued stream
/// (typically 0/1 prediction errors).
pub trait DriftDetector: Send + Sync {
    /// Feeds one value; returns `true` if a drift is signalled at this step.
    fn update(&mut self, value: f64) -> bool;
    /// Whether the last `update` signalled a drift.
    fn drift_detected(&self) -> bool;
    /// Current estimate of the monitored mean.
    fn estimation(&self) -> f64;
    /// Forgets all state; parameters are kept.
    fn reset(&mut self);
    /// A fresh detector with the same parameters.
    fn fresh(&self) -> Box<dyn DriftDetector>;
    /// Approximate bytes used.
    fn bytes(&self) -> usize;
    /// Serialisable copy of the detector, if it is one of the built-in
    /// ones. Custom detectors return `None` and cannot be saved with a model.
    fn snapshot(&self) -> Option<DetectorSnapshot> {
        None
    }
}

/// Serialisable form of the built-in detectors.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum DetectorSnapshot {
    /// A saved `Adwin`.
    Adwin(Adwin),
    /// A saved `AdwinChangeDetector`.
    AdwinChange(AdwinChangeDetector),
    /// A saved `Ddm`.
    Ddm(crate::detectors::Ddm),
    /// A saved `Eddm`.
    Eddm(crate::detectors::Eddm),
    /// A saved `PageHinkley`.
    PageHinkley(crate::detectors::PageHinkley),
    /// A saved `Cusum`.
    Cusum(crate::detectors::Cusum),
    /// A saved `HddmA`.
    HddmA(crate::detectors::HddmA),
    /// A saved `GeometricMovingAverage`.
    GeometricMovingAverage(crate::detectors::GeometricMovingAverage),
    /// A saved `EwmaChart`.
    EwmaChart(crate::detectors::EwmaChart),
    /// A saved `Stepd`.
    Stepd(crate::detectors::Stepd),
    /// A saved `HddmW`.
    HddmW(crate::detectors::HddmW),
    /// A saved `Rddm`.
    Rddm(crate::detectors::Rddm),
    /// A saved `Seed`.
    Seed(crate::seed::Seed),
    /// A saved `Optwin`.
    Optwin(crate::optwin::Optwin),
}

impl DetectorSnapshot {
    /// Turns the snapshot back into a boxed detector that continues from the saved state.
    pub fn into_detector(self) -> Box<dyn DriftDetector> {
        match self {
            DetectorSnapshot::Adwin(d) => Box::new(d),
            DetectorSnapshot::AdwinChange(d) => Box::new(d),
            DetectorSnapshot::Ddm(d) => Box::new(d),
            DetectorSnapshot::Eddm(d) => Box::new(d),
            DetectorSnapshot::PageHinkley(d) => Box::new(d),
            DetectorSnapshot::Cusum(d) => Box::new(d),
            DetectorSnapshot::HddmA(d) => Box::new(d),
            DetectorSnapshot::GeometricMovingAverage(d) => Box::new(d),
            DetectorSnapshot::EwmaChart(d) => Box::new(d),
            DetectorSnapshot::Stepd(d) => Box::new(d),
            DetectorSnapshot::HddmW(d) => Box::new(d),
            DetectorSnapshot::Rddm(d) => Box::new(d),
            DetectorSnapshot::Seed(d) => Box::new(d),
            DetectorSnapshot::Optwin(d) => Box::new(d),
        }
    }
}

/// `#[serde(with = ...)]` helpers for boxed detectors.
pub(crate) mod boxed {
    use super::{DetectorSnapshot, DriftDetector};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    fn snap<E: serde::ser::Error>(d: &dyn DriftDetector) -> Result<DetectorSnapshot, E> {
        d.snapshot().ok_or_else(|| E::custom("custom drift detectors cannot be serialised"))
    }

    pub fn serialize<S: Serializer>(d: &Box<dyn DriftDetector>, s: S) -> Result<S::Ok, S::Error> {
        snap::<S::Error>(d.as_ref())?.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Box<dyn DriftDetector>, D::Error> {
        Ok(DetectorSnapshot::deserialize(d)?.into_detector())
    }

    pub mod option {
        use super::*;

        pub fn serialize<S: Serializer>(d: &Option<Box<dyn DriftDetector>>, s: S) -> Result<S::Ok, S::Error> {
            match d {
                Some(d) => Some(snap::<S::Error>(d.as_ref())?).serialize(s),
                None => None::<DetectorSnapshot>.serialize(s),
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Box<dyn DriftDetector>>, D::Error> {
            Ok(Option::<DetectorSnapshot>::deserialize(d)?.map(DetectorSnapshot::into_detector))
        }
    }
}

/// Maximum number of buckets of each size, minus one (MOA `MAXBUCKETS`).
const MAX_BUCKETS: usize = 5;
/// Minimum window width before any cut is attempted (MOA `mintMinimLongitudWindow`).
const MIN_WINDOW: u64 = 10;
/// Minimum size of each sub-window (MOA `mintMinWinLength`).
const MIN_SUB_WINDOW: u64 = 5;

/// One row of the exponential histogram: up to `MAX_BUCKETS + 1` buckets,
/// each summarising `2^row` elements. Index 0 is the oldest bucket of the row.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct Row {
    total: [f64; MAX_BUCKETS + 1],
    variance: [f64; MAX_BUCKETS + 1],
    len: u8,
}

impl Row {
    #[inline]
    fn push(&mut self, total: f64, variance: f64) {
        let k = self.len as usize;
        self.total[k] = total;
        self.variance[k] = variance;
        self.len += 1;
    }

    /// Removes the `n` oldest buckets.
    #[inline]
    fn drop_oldest(&mut self, n: usize) {
        self.total.copy_within(n.., 0);
        self.variance.copy_within(n.., 0);
        for k in (MAX_BUCKETS + 1 - n)..=MAX_BUCKETS {
            self.total[k] = 0.0;
            self.variance[k] = 0.0;
        }
        self.len -= n as u8;
    }
}

/// ADaptive WINdowing: keeps a variable-length window of recent values and
/// drops its oldest part whenever two sub-windows have significantly
/// different means.
///
/// Memory is `O(log W)` for a window of width `W`; an update is `O(1)`
/// amortised plus an `O(log W)` scan every `clock` updates.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Adwin {
    delta: f64,
    clock: u32,
    /// `rows[i]` holds buckets of `2^i` elements; the last row is the oldest data.
    rows: Vec<Row>,
    time: u64,
    width: u64,
    total: f64,
    /// Sum of squared deviations of the window (variance * width).
    variance: f64,
    n_detections: u64,
    last_change: bool,
}

impl Adwin {
    /// MOA default confidence.
    pub const DEFAULT_DELTA: f64 = 0.002;
    /// MOA default check period.
    pub const DEFAULT_CLOCK: u32 = 32;

    /// `delta` in `(0, 1)`: smaller is more conservative. Checks every 32 updates.
    pub fn new(delta: f64) -> Result<Self> {
        Self::with_clock(delta, Self::DEFAULT_CLOCK)
    }

    /// As [`new`](Self::new) with a custom check period (`clock >= 1`).
    pub fn with_clock(delta: f64, clock: u32) -> Result<Self> {
        if !(delta > 0.0 && delta < 1.0) {
            return Err(Error::InvalidConfig(format!("ADWIN delta must be in (0, 1), got {delta}")));
        }
        if clock == 0 {
            return Err(Error::InvalidConfig("ADWIN clock must be >= 1".into()));
        }
        Ok(Self {
            delta,
            clock,
            rows: vec![Row::default()],
            time: 0,
            width: 0,
            total: 0.0,
            variance: 0.0,
            n_detections: 0,
            last_change: false,
        })
    }

    /// The confidence parameter `delta` given at construction.
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Number of elements currently in the window.
    pub fn width(&self) -> u64 {
        self.width
    }

    /// Sum of the window.
    pub fn total(&self) -> f64 {
        self.total
    }

    /// Mean of the window (0 when empty).
    pub fn mean(&self) -> f64 {
        if self.width > 0 {
            self.total / self.width as f64
        } else {
            0.0
        }
    }

    /// Population variance of the window (0 when empty).
    pub fn variance(&self) -> f64 {
        if self.width > 0 {
            (self.variance / self.width as f64).max(0.0)
        } else {
            0.0
        }
    }

    /// Number of updates that shrank the window.
    pub fn n_detections(&self) -> u64 {
        self.n_detections
    }

    /// Number of buckets in use.
    pub fn n_buckets(&self) -> usize {
        self.rows.iter().map(|r| r.len as usize).sum()
    }

    /// Adds a value. Returns `true` if the window was shrunk, i.e. the mean
    /// changed in either direction.
    pub fn add(&mut self, value: f64) -> bool {
        self.time += 1;
        self.insert(value);
        let mut change = false;
        if self.time % self.clock as u64 == 0 && self.width > MIN_WINDOW {
            let mut reduce = true;
            while reduce {
                reduce = false;
                let mut n0 = 0u64;
                let mut n1 = self.width;
                let mut u0 = 0.0;
                let mut u1 = self.total;
                // Scan cut points from the oldest bucket to the newest.
                'scan: for i in (0..self.rows.len()).rev() {
                    let size = 1u64 << i;
                    let len = self.rows[i].len as usize;
                    for k in 0..len {
                        let t = self.rows[i].total[k];
                        n0 += size;
                        n1 -= size;
                        u0 += t;
                        u1 -= t;
                        if i == 0 && k == len - 1 {
                            break 'scan;
                        }
                        if n1 > MIN_SUB_WINDOW + 1
                            && n0 > MIN_SUB_WINDOW + 1
                            && self.cut(n0, n1, u0 / n0 as f64 - u1 / n1 as f64)
                        {
                            reduce = true;
                            change = true;
                            if self.width > 0 {
                                self.delete_oldest();
                                break 'scan;
                            }
                        }
                    }
                }
            }
        }
        if change {
            self.n_detections += 1;
        }
        self.last_change = change;
        change
    }

    #[inline]
    fn cut(&self, n0: u64, n1: u64, diff: f64) -> bool {
        let n = self.width as f64;
        let dd = (2.0 * n.ln() / self.delta).ln();
        let v = self.variance / n;
        let m = 1.0 / (n0 - MIN_SUB_WINDOW + 1) as f64 + 1.0 / (n1 - MIN_SUB_WINDOW + 1) as f64;
        let epsilon = (2.0 * m * v * dd).sqrt() + 2.0 / 3.0 * dd * m;
        diff.abs() > epsilon
    }

    #[inline]
    fn insert(&mut self, value: f64) {
        self.width += 1;
        self.rows[0].push(value, 0.0);
        if self.width > 1 {
            let prev = (self.width - 1) as f64;
            let d = value - self.total / prev;
            self.variance += prev * d * d / self.width as f64;
        }
        self.total += value;
        self.compress();
    }

    /// Merges the two oldest buckets of a full row into one bucket of the next row.
    #[inline]
    fn compress(&mut self) {
        let mut i = 0;
        while self.rows[i].len as usize == MAX_BUCKETS + 1 {
            if i + 1 == self.rows.len() {
                self.rows.push(Row::default());
            }
            let n = (1u64 << i) as f64;
            let row = self.rows[i];
            let u1 = row.total[0] / n;
            let u2 = row.total[1] / n;
            let inc = n * n * (u1 - u2) * (u1 - u2) / (n + n);
            self.rows[i + 1].push(row.total[0] + row.total[1], row.variance[0] + row.variance[1] + inc);
            self.rows[i].drop_oldest(2);
            if self.rows[i + 1].len as usize <= MAX_BUCKETS {
                break;
            }
            i += 1;
        }
    }

    /// Drops the oldest bucket of the window.
    fn delete_oldest(&mut self) {
        let last = self.rows.len() - 1;
        let n1 = 1u64 << last;
        let row = &mut self.rows[last];
        let (t, v) = (row.total[0], row.variance[0]);
        self.width -= n1;
        self.total -= t;
        if self.width > 0 {
            let u1 = t / n1 as f64;
            let d = u1 - self.total / self.width as f64;
            self.variance -= v + n1 as f64 * self.width as f64 * d * d / (n1 + self.width) as f64;
            // Rounding can push the running variance slightly below zero.
            if self.variance < 0.0 {
                self.variance = 0.0;
            }
        } else {
            self.total = 0.0;
            self.variance = 0.0;
        }
        row.drop_oldest(1);
        if row.len == 0 && last > 0 {
            self.rows.pop();
        }
    }
}

impl DriftDetector for Adwin {
    fn update(&mut self, value: f64) -> bool {
        self.add(value)
    }

    fn drift_detected(&self) -> bool {
        self.last_change
    }

    fn estimation(&self) -> f64 {
        self.mean()
    }

    fn reset(&mut self) {
        *self = Self::with_clock(self.delta, self.clock).expect("parameters were validated");
    }

    fn fresh(&self) -> Box<dyn DriftDetector> {
        Box::new(Self::with_clock(self.delta, self.clock).expect("parameters were validated"))
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.rows.capacity() * std::mem::size_of::<Row>()
    }

    fn snapshot(&self) -> Option<DetectorSnapshot> {
        Some(DetectorSnapshot::Adwin(self.clone()))
    }
}

/// ADWIN used as an *error-increase* detector, as MOA's
/// `ADWINChangeDetector`: a drift is signalled only when the window shrinks
/// **and** the estimated mean went up. This is the detector ARF uses for
/// both warnings and drifts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AdwinChangeDetector {
    adwin: Adwin,
    last_change: bool,
}

impl AdwinChangeDetector {
    /// `delta` in `(0, 1)`, as in `Adwin::new`: smaller is more conservative.
    pub fn new(delta: f64) -> Result<Self> {
        Ok(Self { adwin: Adwin::new(delta)?, last_change: false })
    }

    /// The underlying ADWIN window.
    pub fn adwin(&self) -> &Adwin {
        &self.adwin
    }
}

impl DriftDetector for AdwinChangeDetector {
    #[inline]
    fn update(&mut self, value: f64) -> bool {
        let before = self.adwin.mean();
        self.last_change = self.adwin.add(value) && self.adwin.mean() > before;
        self.last_change
    }

    fn drift_detected(&self) -> bool {
        self.last_change
    }

    fn estimation(&self) -> f64 {
        self.adwin.mean()
    }

    fn reset(&mut self) {
        DriftDetector::reset(&mut self.adwin);
        self.last_change = false;
    }

    fn fresh(&self) -> Box<dyn DriftDetector> {
        Box::new(Self::new(self.adwin.delta).expect("parameters were validated"))
    }

    fn bytes(&self) -> usize {
        DriftDetector::bytes(&self.adwin) + 8
    }

    fn snapshot(&self) -> Option<DetectorSnapshot> {
        Some(DetectorSnapshot::AdwinChange(self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn bernoulli(r: &mut Rng, p: f64) -> f64 {
        (r.next_f64() < p) as u8 as f64
    }

    #[test]
    fn rejects_bad_parameters() {
        assert!(Adwin::new(0.0).is_err());
        assert!(Adwin::new(1.0).is_err());
        assert!(Adwin::with_clock(0.01, 0).is_err());
    }

    /// Without any cut, the bucket statistics must reproduce the exact
    /// window statistics (sum, width, variance).
    #[test]
    fn statistics_match_reference_without_cuts() {
        let mut r = Rng::new(3);
        // delta tiny => no cuts on a stationary stream.
        let mut a = Adwin::new(1e-12).unwrap();
        let vals: Vec<f64> = (0..5000).map(|_| 10.0 + r.gaussian()).collect();
        for &v in &vals {
            assert!(!a.add(v));
        }
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        assert_eq!(a.width(), 5000);
        assert!((a.total() - vals.iter().sum::<f64>()).abs() < 1e-8);
        assert!((a.mean() - mean).abs() < 1e-12);
        assert!((a.variance() - var).abs() < 1e-9, "{} vs {}", a.variance(), var);
        // Exponential histogram: at most (MAX_BUCKETS + 1) buckets per row.
        assert!(a.n_buckets() <= 6 * 13);
    }

    /// Bucket totals always add up to the window total and widths to the
    /// window width, across cuts.
    #[test]
    fn bucket_invariants_hold_across_cuts() {
        let mut r = Rng::new(11);
        let mut a = Adwin::new(0.002).unwrap();
        for t in 0..30_000 {
            let p = if (t / 5000) % 2 == 0 { 0.2 } else { 0.7 };
            a.add(bernoulli(&mut r, p));
            if t % 97 == 0 {
                let w: u64 = a.rows.iter().enumerate().map(|(i, row)| (row.len as u64) << i).sum();
                let s: f64 = a.rows.iter().map(|row| row.total[..row.len as usize].iter().sum::<f64>()).sum();
                assert_eq!(w, a.width());
                assert!((s - a.total()).abs() < 1e-6);
                assert!(a.variance() >= 0.0 && a.variance() <= 0.25 + 1e-9);
            }
        }
        assert!(a.n_detections() >= 5);
    }

    /// Stationary Bernoulli streams: ADWIN bounds the false-positive rate per
    /// check by delta. With delta = 0.002 MOA's implementation still fires
    /// occasionally (the bound is applied per cut point); over 20 seeds x
    /// 20k samples we require very few detections and a large final window.
    #[test]
    fn stationary_stream_rarely_fires() {
        let mut detections = 0;
        for seed in 0..20u64 {
            let mut r = Rng::new(seed);
            let mut a = Adwin::new(0.002).unwrap();
            for _ in 0..20_000 {
                a.add(bernoulli(&mut r, 0.3));
            }
            detections += a.n_detections();
            assert!((a.mean() - 0.3).abs() < 0.03, "seed {seed}: mean {}", a.mean());
        }
        // 20 runs * 625 checks each = 12_500 checks; allow up to 20 shrinks.
        assert!(detections <= 20, "too many false alarms: {detections}");
    }

    /// Abrupt change 0.2 -> 0.6 at t = 5000: every seed must detect it
    /// shortly after, and the window must forget the old concept.
    #[test]
    fn abrupt_change_is_detected_quickly() {
        for seed in 0..20u64 {
            let mut r = Rng::new(100 + seed);
            let mut a = Adwin::new(0.002).unwrap();
            for _ in 0..5000 {
                a.add(bernoulli(&mut r, 0.2));
            }
            let before = a.n_detections();
            let mut first = None;
            for t in 0..2000 {
                if a.add(bernoulli(&mut r, 0.6)) && first.is_none() {
                    first = Some(t);
                }
            }
            let delay = first.unwrap_or_else(|| panic!("seed {seed}: change not detected"));
            // A 0.4 jump is detectable with a few dozen samples; the check
            // runs every 32 updates.
            assert!(delay <= 320, "seed {seed}: delay {delay}");
            assert!(a.n_detections() > before);
            assert!(a.width() < 2600, "seed {seed}: width {}", a.width());
            assert!((a.mean() - 0.6).abs() < 0.06, "seed {seed}: mean {}", a.mean());
        }
    }

    #[test]
    fn gradual_change_shrinks_window_and_tracks_mean() {
        for seed in 0..5u64 {
            let mut r = Rng::new(500 + seed);
            let mut a = Adwin::new(0.002).unwrap();
            for t in 0..20_000 {
                let p = 0.1 + 0.8 * (t as f64 / 20_000.0);
                a.add(bernoulli(&mut r, p));
            }
            assert!(a.n_detections() >= 3);
            assert!(a.mean() > 0.75, "mean {}", a.mean());
            assert!(a.width() < 6000);
        }
    }

    /// Large magnitudes and constant streams must not produce NaN or
    /// negative variance.
    #[test]
    fn numerically_stable_on_extreme_inputs() {
        let mut a = Adwin::new(0.002).unwrap();
        for _ in 0..10_000 {
            assert!(!a.add(1.0e12));
        }
        assert_eq!(a.variance(), 0.0);
        assert!((a.mean() - 1.0e12).abs() < 1.0);
        let mut r = Rng::new(9);
        let mut changes = 0;
        for t in 0..40_000 {
            let base = if t < 20_000 { 1.0e9 } else { 1.0e9 + 50.0 };
            if a.add(base + r.gaussian()) {
                changes += 1;
            }
            assert!(a.variance().is_finite() && a.variance() >= 0.0);
            assert!(a.mean().is_finite());
        }
        assert!(changes >= 1);
        assert!((a.mean() - (1.0e9 + 50.0)).abs() < 1.0);
    }

    #[test]
    fn change_detector_only_flags_increases() {
        let mut r = Rng::new(77);
        let mut d = AdwinChangeDetector::new(0.002).unwrap();
        let mut ups = 0;
        for _ in 0..5000 {
            ups += d.update(bernoulli(&mut r, 0.6)) as u32;
        }
        let ups_before = ups;
        for _ in 0..5000 {
            ups += d.update(bernoulli(&mut r, 0.1)) as u32; // error drops
        }
        assert_eq!(ups, ups_before, "a decrease must not be flagged");
        assert!(d.adwin().n_detections() >= 1, "the window itself must shrink");
        let mut flagged = false;
        for _ in 0..2000 {
            flagged |= d.update(bernoulli(&mut r, 0.7)); // error rises
        }
        assert!(flagged);
        let mut f = d.fresh();
        assert_eq!(f.estimation(), 0.0);
        assert!(!f.update(1.0));
    }
}
