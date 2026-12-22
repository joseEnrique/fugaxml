//! Prequential (test-then-train) evaluation and metrics.
//!
//! For every instance, in stream order: (1) predict, (2) update the metrics
//! with that prediction, (3) train on the label. A model therefore never
//! sees a label before being scored on it.
//!
//! # Metric definitions
//! * Instances count 1 each in the metrics, whatever their training weight.
//! * **Accuracy**: correct / total.
//! * **Macro-F1**: unweighted mean of per-class `2TP / (2TP + FP + FN)` over
//!   the classes that occur in the labels or in the predictions of the
//!   period; classes absent from both are skipped. (MOA instead reports the
//!   harmonic mean of macro-precision and macro-recall, so compare F1 across
//!   libraries only from confusion matrices.)
//! * **Log loss**: mean of `-ln(p_true)` in nats, with `p_true` clipped to
//!   `[1e-15, 1 - 1e-15]`, so a confident mistake costs at most ~34.5.
//! * Before a model has information it answers the uniform distribution and
//!   class 0; such predictions are scored like any other.

use std::time::{Duration, Instant};

use crate::classifier::{argmax, Classifier};
use crate::error::{Error, Result};

/// Probability clip used by the log loss.
pub const LOG_LOSS_EPS: f64 = 1e-15;

/// Confusion matrix, log-loss accumulator and the two reference
/// classifiers MOA uses for its kappa variants.
///
/// MOA-compatible definitions (`BasicClassificationPerformanceEvaluator`):
/// * `kappa = (p0 - pc) / (1 - pc)` with `pc` the chance agreement of the
///   row/column marginals;
/// * `kappa_temporal`: `pc` = accuracy of the *no-change* classifier (predicts
///   the previous label; the label before the first instance is class 0);
/// * `kappa_m`: `pc` = accuracy of the *majority* classifier (predicts the most
///   frequent label seen so far **including the current one**, lowest index on
///   ties) — this is exactly what MOA computes;
/// * per-class precision/recall are 0 when undefined, and their macro
///   averages run over **all** classes.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Metrics {
    k: usize,
    /// `counts[truth * k + predicted]`.
    counts: Vec<u64>,
    n: u64,
    log_loss_sum: f64,
    truth_counts: Vec<u64>,
    majority: u32,
    last_seen: u32,
    no_change_correct: u64,
    majority_correct: u64,
}

impl Metrics {
    pub fn new(n_classes: usize) -> Self {
        Self {
            k: n_classes,
            counts: vec![0; n_classes * n_classes],
            n: 0,
            log_loss_sum: 0.0,
            truth_counts: vec![0; n_classes],
            majority: 0,
            last_seen: 0,
            no_change_correct: 0,
            majority_correct: 0,
        }
    }

    /// Builds metrics from a confusion matrix and the hit counts of the two
    /// reference classifiers (used for sliding-window snapshots).
    pub(crate) fn from_parts(k: usize, counts: Vec<u64>, no_change_correct: u64, majority_correct: u64) -> Self {
        let n = counts.iter().sum();
        let truth_counts: Vec<u64> = counts.chunks_exact(k).map(|r| r.iter().sum()).collect();
        Self { k, counts, n, log_loss_sum: 0.0, truth_counts, majority: 0, last_seen: 0, no_change_correct, majority_correct }
    }

    #[inline]
    pub fn update(&mut self, truth: usize, predicted: usize, proba_truth: f64) {
        self.counts[truth * self.k + predicted] += 1;
        self.n += 1;
        self.log_loss_sum -= proba_truth.clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS).ln();
        // Reference classifiers.
        self.truth_counts[truth] += 1;
        let m = self.majority as usize;
        if truth != m {
            let (c, cm) = (self.truth_counts[truth], self.truth_counts[m]);
            if c > cm || (c == cm && truth < m) {
                self.majority = truth as u32;
            }
        }
        self.majority_correct += (self.majority as usize == truth) as u64;
        self.no_change_correct += (self.last_seen as usize == truth) as u64;
        self.last_seen = truth as u32;
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.k);
    }

    pub fn n(&self) -> u64 {
        self.n
    }

    pub fn n_classes(&self) -> usize {
        self.k
    }

    /// Row-major confusion matrix: `[truth][predicted]`.
    pub fn confusion_matrix(&self) -> &[u64] {
        &self.counts
    }

    /// 0 when no instance has been scored.
    pub fn accuracy(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let correct: u64 = (0..self.k).map(|c| self.counts[c * self.k + c]).sum();
        correct as f64 / self.n as f64
    }

    fn predicted_count(&self, class: usize) -> u64 {
        (0..self.k).map(|t| self.counts[t * self.k + class]).sum()
    }

    fn kappa_against(&self, pc: f64) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            (self.accuracy() - pc) / (1.0 - pc)
        }
    }

    /// Cohen's kappa; `NaN` when chance agreement is 1 (as in MOA).
    pub fn kappa(&self) -> f64 {
        let n = self.n as f64;
        let pc: f64 = (0..self.k).map(|c| (self.predicted_count(c) as f64 / n) * (self.truth_counts[c] as f64 / n)).sum();
        self.kappa_against(pc)
    }

    /// Kappa against the no-change classifier.
    pub fn kappa_temporal(&self) -> f64 {
        self.kappa_against(self.no_change_correct as f64 / self.n as f64)
    }

    /// Kappa against the majority-class classifier.
    pub fn kappa_m(&self) -> f64 {
        self.kappa_against(self.majority_correct as f64 / self.n as f64)
    }

    /// `TP / predicted as class`; 0 when the class was never predicted.
    pub fn precision(&self, class: usize) -> f64 {
        let p = self.predicted_count(class);
        if p == 0 {
            0.0
        } else {
            self.counts[class * self.k + class] as f64 / p as f64
        }
    }

    /// `TP / instances of class`; 0 when the class never occurred.
    pub fn recall(&self, class: usize) -> f64 {
        let t = self.truth_counts[class];
        if t == 0 {
            0.0
        } else {
            self.counts[class * self.k + class] as f64 / t as f64
        }
    }

    /// Harmonic mean of [`precision`](Self::precision) and [`recall`](Self::recall); 0 when both are 0.
    pub fn f1(&self, class: usize) -> f64 {
        let (p, r) = (self.precision(class), self.recall(class));
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }

    /// Mean precision over all classes (MOA "Precision macro").
    pub fn macro_precision(&self) -> f64 {
        (0..self.k).map(|c| self.precision(c)).sum::<f64>() / self.k as f64
    }

    /// Mean recall over all classes (MOA "Recall macro").
    pub fn macro_recall(&self) -> f64 {
        (0..self.k).map(|c| self.recall(c)).sum::<f64>() / self.k as f64
    }

    /// Mean per-class F1 over **all** classes (MOA "F1 Score macro").
    /// [`macro_f1`](Self::macro_f1) instead skips classes that never appear.
    pub fn macro_f1_all_classes(&self) -> f64 {
        (0..self.k).map(|c| self.f1(c)).sum::<f64>() / self.k as f64
    }

    /// ROC AUC of the hard predictions for binary problems (positive class
    /// = 1): `(TPR + TNR) / 2`. `NaN` unless there are exactly two classes
    /// and both occur.
    pub fn roc_auc_hard(&self) -> f64 {
        if self.k != 2 || self.truth_counts[0] == 0 || self.truth_counts[1] == 0 {
            return f64::NAN;
        }
        (self.recall(0) + self.recall(1)) / 2.0
    }

    /// See the module documentation for the exact definition.
    pub fn macro_f1(&self) -> f64 {
        let k = self.k;
        let (mut sum, mut present) = (0.0, 0u32);
        for c in 0..k {
            let tp = self.counts[c * k + c];
            let denom = self.truth_counts[c] + self.predicted_count(c); // 2TP + FP + FN
            if denom > 0 {
                sum += 2.0 * tp as f64 / denom as f64;
                present += 1;
            }
        }
        if present == 0 {
            0.0
        } else {
            sum / present as f64
        }
    }

    /// Mean negative log-likelihood (nats); 0 when empty.
    pub fn log_loss(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.log_loss_sum / self.n as f64
        }
    }
}

/// Metrics over the last `window` instances, with MOA's
/// `WindowClassificationPerformanceEvaluator` semantics: every statistic,
/// including the majority class used by `kappa_m`, is computed over the
/// sliding window.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SlidingMetrics {
    k: usize,
    /// `(truth, predicted, no-change hit | majority hit << 1)`.
    ring: Vec<(u32, u32, u8)>,
    window: usize,
    pos: usize,
    truth_counts: Vec<u64>,
    last_seen: u32,
    seen: u64,
}

impl SlidingMetrics {
    pub fn new(n_classes: usize, window: usize) -> Self {
        let window = window.max(1);
        Self { k: n_classes, ring: Vec::with_capacity(window), window, pos: 0, truth_counts: vec![0; n_classes], last_seen: 0, seen: 0 }
    }

    #[inline]
    pub fn update(&mut self, truth: usize, predicted: usize) {
        if self.ring.len() == self.window {
            self.truth_counts[self.ring[self.pos].0 as usize] -= 1;
        }
        self.truth_counts[truth] += 1;
        let mut majority = 0;
        let mut best = 0;
        for (c, &n) in self.truth_counts.iter().enumerate() {
            if n > best {
                best = n;
                majority = c;
            }
        }
        let flags = (self.last_seen as usize == truth) as u8 | (((majority == truth) as u8) << 1);
        let item = (truth as u32, predicted as u32, flags);
        if self.ring.len() < self.window {
            self.ring.push(item);
        } else {
            self.ring[self.pos] = item;
        }
        self.pos = (self.pos + 1) % self.window;
        self.last_seen = truth as u32;
        self.seen += 1;
    }

    /// Total instances fed (not just those in the window).
    pub fn seen(&self) -> u64 {
        self.seen
    }

    /// Metrics of the instances currently in the window (log loss is 0).
    pub fn snapshot(&self) -> Metrics {
        let mut counts = vec![0u64; self.k * self.k];
        let (mut nc, mut mj) = (0, 0);
        for &(t, p, f) in &self.ring {
            counts[t as usize * self.k + p as usize] += 1;
            nc += (f & 1) as u64;
            mj += (f >> 1) as u64;
        }
        Metrics::from_parts(self.k, counts, nc, mj)
    }
}

/// Metrics of one completed (tumbling) window.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowResult {
    /// Number of instances processed when the window closed.
    pub end: u64,
    pub n: u64,
    pub accuracy: f64,
    pub macro_f1: f64,
    pub log_loss: f64,
}

/// Prequential evaluator with cumulative and tumbling-window metrics.
///
/// Call [`process`](Self::process) with consecutive blocks of the stream; the
/// result is independent of how the stream is cut into blocks.
#[derive(Debug, Clone)]
pub struct PrequentialEvaluator {
    cumulative: Metrics,
    window: Metrics,
    window_size: u64,
    windows: Vec<WindowResult>,
    proba: Vec<f64>,
    elapsed: Duration,
    predictions: Option<Vec<u32>>,
    snapshot_every: u64,
    block: usize,
    sliding: Option<SlidingMetrics>,
    cumulative_snapshots: Vec<Metrics>,
    sliding_snapshots: Vec<Metrics>,
}

/// Rows handed to the model per call.
const EVAL_BLOCK: usize = 1024;

impl PrequentialEvaluator {
    /// `window_size` = 0 disables windowed metrics.
    pub fn new(n_classes: usize, window_size: u64) -> Self {
        Self {
            cumulative: Metrics::new(n_classes),
            window: Metrics::new(n_classes),
            window_size,
            windows: Vec::new(),
            proba: Vec::new(),
            elapsed: Duration::ZERO,
            predictions: None,
            snapshot_every: 0,
            block: 0,
            sliding: None,
            cumulative_snapshots: Vec::new(),
            sliding_snapshots: Vec::new(),
        }
    }

    /// MOA/CapyMOA-style reporting: every `every` instances, record a copy
    /// of the cumulative metrics and the metrics of the last `every`
    /// instances (sliding window). `every = 0` turns it off.
    /// Evaluation in blocks: every row of a block of `size` rows is predicted
    /// before any of them is learned (labels that arrive in batches). 0 or 1
    /// is plain test-then-train. Blocks are counted from the start of each
    /// call to [`process`](Self::process).
    pub fn with_block(mut self, size: usize) -> Self {
        self.block = size;
        self
    }

    pub fn with_snapshots(mut self, every: u64) -> Self {
        self.snapshot_every = every;
        self.sliding = (every > 0).then(|| SlidingMetrics::new(self.cumulative.k, every as usize));
        self
    }

    /// Cumulative metrics recorded at each multiple of the snapshot period.
    pub fn cumulative_snapshots(&self) -> &[Metrics] {
        &self.cumulative_snapshots
    }

    /// Sliding-window metrics recorded at each multiple of the snapshot period.
    pub fn sliding_snapshots(&self) -> &[Metrics] {
        &self.sliding_snapshots
    }

    /// Metrics of the current sliding window (`None` if snapshots are off).
    pub fn sliding_now(&self) -> Option<Metrics> {
        self.sliding.as_ref().map(|s| s.snapshot())
    }

    /// Also keep every prediction (one `u32` per instance).
    pub fn store_predictions(mut self, yes: bool) -> Self {
        self.predictions = yes.then(Vec::new);
        self
    }

    /// Runs test-then-train over a row-major block. Input is validated once
    /// per call; the time spent (validation included) is added to
    /// [`elapsed`](Self::elapsed).
    pub fn process<C: Classifier + ?Sized>(
        &mut self,
        model: &mut C,
        xs: &[f64],
        ys: &[u32],
        weights: Option<&[f64]>,
    ) -> Result<()> {
        let t0 = Instant::now();
        let schema = model.schema();
        let (nf, k) = (schema.n_features(), schema.n_classes());
        if k != self.cumulative.k {
            return Err(Error::Shape { what: "n_classes", expected: self.cumulative.k, got: k });
        }
        schema.validate_block(xs, ys, weights)?;
        let step = if self.block > 1 { self.block } else { EVAL_BLOCK };
        self.proba.resize(step.min(ys.len()).max(1) * k, 0.0);
        let mut start = 0;
        while start < ys.len() {
            let end = (start + step).min(ys.len());
            let by = &ys[start..end];
            let proba = &mut self.proba[..by.len() * k];
            let bx = &xs[start * nf..end * nf];
            if self.block > 1 {
                for (x, p) in bx.chunks_exact(nf).zip(proba.chunks_exact_mut(k)) {
                    if !model.votes_into(x, p) {
                        p.fill(1.0 / k as f64);
                    }
                }
                for (i, (x, &y)) in bx.chunks_exact(nf).zip(by).enumerate() {
                    let w = weights.map_or(1.0, |w| w[start + i]);
                    if w > 0.0 {
                        model.learn(x, y as usize, w);
                    }
                }
            } else {
                model.prequential_block(bx, by, weights.map(|w| &w[start..end]), proba);
            }
            for (p, &y) in proba.chunks_exact(k).zip(by) {
                let pred = argmax(p);
                let pt = p[y as usize];
                self.cumulative.update(y as usize, pred, pt);
                if let Some(store) = self.predictions.as_mut() {
                    store.push(pred as u32);
                }
                if let Some(sliding) = self.sliding.as_mut() {
                    sliding.update(y as usize, pred);
                    if self.cumulative.n % self.snapshot_every == 0 {
                        self.cumulative_snapshots.push(self.cumulative.clone());
                        self.sliding_snapshots.push(sliding.snapshot());
                    }
                }
                if self.window_size > 0 {
                    self.window.update(y as usize, pred, pt);
                    if self.window.n == self.window_size {
                        self.windows.push(WindowResult {
                            end: self.cumulative.n,
                            n: self.window.n,
                            accuracy: self.window.accuracy(),
                            macro_f1: self.window.macro_f1(),
                            log_loss: self.window.log_loss(),
                        });
                        self.window.clear();
                    }
                }
            }
            start = end;
        }
        self.elapsed += t0.elapsed();
        Ok(())
    }

    pub fn cumulative(&self) -> &Metrics {
        &self.cumulative
    }

    /// Completed windows, oldest first.
    pub fn windows(&self) -> &[WindowResult] {
        &self.windows
    }

    /// Metrics of the current, still incomplete window.
    pub fn partial_window(&self) -> &Metrics {
        &self.window
    }

    pub fn predictions(&self) -> Option<&[u32]> {
        self.predictions.as_deref()
    }

    /// Wall-clock time spent inside [`process`](Self::process).
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    pub fn instances_per_second(&self) -> f64 {
        let s = self.elapsed.as_secs_f64();
        if s > 0.0 {
            self.cumulative.n as f64 / s
        } else {
            0.0
        }
    }
}

/// Per-instance latency of `predict` followed by `learn`, in nanoseconds.
///
/// Each instance is timed individually with the monotonic clock
/// (`Instant::now()` before the prediction and after the update), using the
/// single-sample API. The two clock reads add roughly 20–50 ns per sample,
/// which is included in the figures. Returns `(latencies, correct)`.
pub fn per_sample_latencies<C: Classifier + ?Sized>(model: &mut C, xs: &[f64], ys: &[u32]) -> (Vec<u64>, u64) {
    let nf = model.schema().n_features();
    let mut lat = Vec::with_capacity(ys.len());
    let mut correct = 0u64;
    for (x, &y) in xs.chunks_exact(nf).zip(ys) {
        let t0 = Instant::now();
        let p = model.predict(x);
        model.learn(x, y as usize, 1.0);
        lat.push(t0.elapsed().as_nanos() as u64);
        correct += (p == y as usize) as u64;
    }
    (lat, correct)
}

/// Nearest-rank percentile (`q` in `[0, 100]`) of an **already sorted** slice.
pub fn percentile(sorted: &[u64], q: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((q / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_match_hand_computation() {
        // truth/pred pairs for 3 classes; class 2 never appears.
        let mut m = Metrics::new(3);
        for (t, p, pr) in [(0, 0, 0.9), (0, 1, 0.4), (1, 1, 0.8), (1, 1, 0.6), (1, 0, 0.3), (0, 0, 0.7)] {
            m.update(t, p, pr);
        }
        assert_eq!(m.confusion_matrix(), &[2, 1, 0, 1, 2, 0, 0, 0, 0]);
        assert!((m.accuracy() - 4.0 / 6.0).abs() < 1e-15);
        // F1(class 0) = 2*2/(3+3) = 2/3, F1(class 1) = 2*2/(3+3) = 2/3, class 2 skipped.
        assert!((m.macro_f1() - 2.0 / 3.0).abs() < 1e-15);
        let ll = -[0.9f64, 0.4, 0.8, 0.6, 0.3, 0.7].iter().map(|p| p.ln()).sum::<f64>() / 6.0;
        assert!((m.log_loss() - ll).abs() < 1e-15);
    }

    /// Values taken from CapyMOA 0.15.1 (MOA's evaluator) for the same six
    /// (truth, prediction) pairs, snapshot after 4 and after 6 instances.
    #[test]
    fn metrics_match_capymoa_reference_values() {
        let pairs = [(0, 0), (1, 0), (2, 2), (1, 1), (0, 0), (2, 1)];
        let mut m = Metrics::new(3);
        let mut at4 = None;
        for (i, (t, p)) in pairs.into_iter().enumerate() {
            m.update(t, p, 1.0);
            if i == 3 {
                at4 = Some(m.clone());
            }
        }
        let pct = |v: f64| (v * 1e6).round() / 1e4;
        let all = |m: &Metrics| {
            let mut v = vec![m.accuracy(), m.kappa(), m.kappa_temporal(), m.kappa_m(), m.macro_f1_all_classes()];
            v.extend((0..3).map(|c| m.f1(c)));
            v.push(m.macro_precision());
            v.extend((0..3).map(|c| m.precision(c)));
            v.push(m.macro_recall());
            v.extend((0..3).map(|c| m.recall(c)));
            v.into_iter().map(pct).collect::<Vec<_>>()
        };
        assert_eq!(
            all(&m),
            vec![66.6667, 50.0, 60.0, 33.3333, 65.5556, 80.0, 50.0, 66.6667, 72.2222, 66.6667, 50.0, 100.0, 66.6667, 100.0, 50.0, 50.0]
        );
        assert_eq!(
            all(&at4.unwrap()),
            vec![75.0, 63.6364, 66.6667, 50.0, 77.7778, 66.6667, 66.6667, 100.0, 83.3333, 50.0, 100.0, 100.0, 83.3333, 100.0, 50.0, 100.0]
        );
        assert!(m.roc_auc_hard().is_nan());
        let mut b = Metrics::new(2);
        for (t, p) in [(1, 1), (1, 0), (0, 0), (0, 0), (1, 1), (0, 1)] {
            b.update(t, p, 1.0);
        }
        assert!((b.roc_auc_hard() - 2.0 / 3.0).abs() < 1e-15);
    }

    #[test]
    fn sliding_metrics_cover_exactly_the_last_window() {
        let mut r = crate::rng::Rng::new(4);
        let seq: Vec<(usize, usize)> = (0..500).map(|_| (r.below(3) as usize, r.below(3) as usize)).collect();
        let mut s = SlidingMetrics::new(3, 64);
        for (i, &(t, p)) in seq.iter().enumerate() {
            s.update(t, p);
            let lo = (i + 1).saturating_sub(64);
            let snap = s.snapshot();
            let mut cm = vec![0u64; 9];
            seq[lo..=i].iter().for_each(|&(t, p)| cm[t * 3 + p] += 1);
            assert_eq!(snap.confusion_matrix(), &cm[..]);
            // no-change hits over the window, with class 0 before the stream starts
            let nc = (lo..=i).filter(|&j| (if j == 0 { 0 } else { seq[j - 1].0 }) == seq[j].0).count() as f64;
            let acc = snap.accuracy();
            let expect = (acc - nc / snap.n() as f64) / (1.0 - nc / snap.n() as f64);
            assert!((snap.kappa_temporal() - expect).abs() < 1e-12 || expect.is_nan());
        }
        assert_eq!(s.seen(), 500);
    }

    #[test]
    fn log_loss_clips_extreme_probabilities() {
        let mut m = Metrics::new(2);
        m.update(0, 1, 0.0);
        assert!((m.log_loss() - -(LOG_LOSS_EPS.ln())).abs() < 1e-12);
        assert!(m.log_loss().is_finite());
        let mut m = Metrics::new(2);
        m.update(0, 0, 1.0);
        assert!(m.log_loss() >= 0.0 && m.log_loss() < 1e-14);
        let mut m = Metrics::new(2);
        m.update(0, 0, f64::NAN); // clamp propagates NaN; documented as invalid input
        assert!(m.log_loss().is_nan());
    }

    #[test]
    fn empty_metrics_are_zero() {
        let m = Metrics::new(4);
        assert_eq!((m.accuracy(), m.macro_f1(), m.log_loss()), (0.0, 0.0, 0.0));
    }

    #[test]
    fn percentiles_nearest_rank() {
        let v: Vec<u64> = (1..=100).collect();
        assert_eq!(percentile(&v, 50.0), 50);
        assert_eq!(percentile(&v, 95.0), 95);
        assert_eq!(percentile(&v, 99.0), 99);
        assert_eq!(percentile(&v, 100.0), 100);
        assert_eq!(percentile(&v, 0.0), 1);
        assert_eq!(percentile(&[], 50.0), 0);
    }
}
