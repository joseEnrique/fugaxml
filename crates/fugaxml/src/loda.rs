//! Loda: Lightweight on-line detector of anomalies (Pevný, 2016), with
//! histograms refitted every window.
//!
//! Port of CapyMOA's own Python implementation (`capymoa/anomaly/_loda.py`,
//! BSD-3-Clause). The random projections come from this crate's generator,
//! so results agree with CapyMOA in distribution, not value by value.

use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

/// Equal-width histogram of one projection.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Histogram {
    lo: f64,
    hi: f64,
    /// Logarithm of the (Laplace-smoothed) probability of each bin.
    log_probs: Vec<f64>,
}

/// Left edge of bin `i` of `bins` equal bins over `[lo, hi]` (`i == bins`
/// gives `hi`), computed as NumPy's `linspace` does.
#[inline]
fn edge(lo: f64, hi: f64, bins: usize, i: usize) -> f64 {
    if i == bins {
        hi
    } else {
        lo + i as f64 * ((hi - lo) / bins as f64)
    }
}

/// Bin of `v`: the last bin whose left edge is `<= v`, clamped to the
/// histogram (the last bin is closed on the right). This is both
/// `numpy.histogram`'s assignment and the `searchsorted` lookup CapyMOA uses
/// when scoring.
#[inline]
fn bin_of(v: f64, lo: f64, hi: f64, bins: usize) -> usize {
    if v.is_nan() || v >= hi {
        return bins - 1;
    }
    if v <= lo {
        return 0;
    }
    let mut i = (((v - lo) / (hi - lo)) * bins as f64) as usize;
    i = i.min(bins - 1);
    if v < edge(lo, hi, bins, i) {
        i -= 1;
    } else if i + 1 < bins && v >= edge(lo, hi, bins, i + 1) {
        i += 1;
    }
    i
}

/// Regular histogram with the number of bins that maximises the penalised
/// likelihood of Birgé & Rozenholc (2006):
/// `sum_j N_j ln(D N_j / n) - (D - 1 + (ln D)^2.5)` over `1 <= D <= d_max`
/// (`d_max = floor(n / ln n)` if `None`); the first maximum wins. Returns
/// the range and the bin counts.
#[cfg(test)]
pub(crate) fn optimal_histogram(values: &[f64], d_max: Option<usize>) -> (f64, f64, Vec<u32>) {
    optimal_histogram_with(values, d_max, &mut LogCache::default())
}

/// `ln(D N_j / n)` by the integer `D N_j`, for one `n`: the same logarithms
/// come up again and again across candidates and projections.
#[derive(Default)]
pub(crate) struct LogCache {
    n: usize,
    logs: Vec<f64>,
}

impl LogCache {
    #[inline]
    fn ln(&mut self, bins: usize, count: u32, n: usize) -> f64 {
        if self.n != n {
            self.n = n;
            self.logs.clear();
        }
        let key = bins * count as usize;
        if key >= self.logs.len() {
            self.logs.resize(key + 1, f64::NAN);
        }
        if self.logs[key].is_nan() {
            self.logs[key] = (bins as f64 * count as f64 / n as f64).ln();
        }
        self.logs[key]
    }
}

pub(crate) fn optimal_histogram_with(values: &[f64], d_max: Option<usize>, cache: &mut LogCache) -> (f64, f64, Vec<u32>) {
    let x: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let n = x.len();
    let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if n < 2 || lo == hi {
        let lo = if n == 0 { 0.0 } else { lo };
        return (lo, lo + 1.0, vec![n as u32]);
    }
    let d_max = d_max.unwrap_or_else(|| ((n as f64 / (n as f64).ln()).floor() as usize).max(1));
    let (mut best, mut best_score) = (vec![n as u32], f64::NEG_INFINITY);
    let mut counts = Vec::new();
    // Sorted once, the counts of every candidate come from a search per edge
    // instead of a division per value: the values below the left edge of bin
    // `i` are those of the bins before it (`bin_of`'s rule).
    let mut x = x;
    x.sort_unstable_by(f64::total_cmp);
    for bins in 1..=d_max {
        counts.clear();
        let mut below = 0;
        for i in 1..bins {
            let edge = edge(lo, hi, bins, i);
            let upto = below + x[below..].partition_point(|v| *v < edge);
            counts.push((upto - below) as u32);
            below = upto;
        }
        counts.push((n - below) as u32);
        let loglik: f64 = counts.iter().filter(|c| **c > 0).map(|c| *c as f64 * cache.ln(bins, *c, n)).sum();
        let score = loglik - ((bins - 1) as f64 + (bins as f64).ln().powf(2.5));
        if score > best_score {
            best_score = score;
            best.clone_from(&counts);
        }
    }
    (lo, hi, best)
}

/// Loda (`capymoa.anomaly.Loda`).
///
/// `n_projections` sparse random projections (each with
/// `floor(sqrt(n_features))` non-zero standard normal weights), and one
/// histogram per projection. The score is the average negative
/// log-probability of the instance's projections: `>= 0`, unbounded, higher
/// = more anomalous. Every `window_size` instances all histograms are
/// refitted to the projections of the last `window_size` instances
/// (non-overlapping windows), with the number of bins chosen by the
/// Birgé-Rozenholc rule and Laplace smoothing. The score is 0.0 during the
/// first window.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Loda {
    schema: Arc<Schema>,
    n_projections: usize,
    window_size: usize,
    max_bins: Option<usize>,
    seed: u64,
    /// `n_projections` rows of (feature, weight) pairs.
    weights: Vec<Vec<(u32, f64)>>,
    /// Projections of the current window, `window_size` per projection.
    windows: Vec<f64>,
    seen: usize,
    histograms: Vec<Histogram>,
}

impl Loda {
    /// CapyMOA defaults: 100 projections, window 256, `max_bins = None`
    /// ("auto": up to `floor(n / ln n)` bins).
    pub fn new(schema: Arc<Schema>, n_projections: usize, window_size: usize, max_bins: Option<usize>, seed: u64) -> Result<Self> {
        if n_projections == 0 || window_size == 0 || max_bins == Some(0) {
            return Err(Error::InvalidConfig("n_projections, window_size and max_bins must be >= 1".into()));
        }
        if schema.n_features() == 0 {
            return Err(Error::InvalidConfig("at least one feature is required".into()));
        }
        let mut s = Self {
            schema,
            n_projections,
            window_size,
            max_bins,
            seed,
            weights: Vec::new(),
            windows: Vec::new(),
            seen: 0,
            histograms: Vec::new(),
        };
        AnomalyDetector::reset(&mut s);
        Ok(s)
    }

    #[inline]
    fn project(&self, k: usize, x: &[f64]) -> f64 {
        self.weights[k].iter().map(|(f, w)| w * x[*f as usize]).sum()
    }

    /// Counts the instance just stored and, at the end of a window, refits every histogram.
    fn close_window(&mut self) {
        self.seen += 1;
        if self.seen % self.window_size != 0 {
            return;
        }
        let mut cache = LogCache::default();
        self.histograms = self
            .windows
            .chunks_exact(self.window_size)
            .map(|w| {
                let (lo, hi, counts) = optimal_histogram_with(w, self.max_bins, &mut cache);
                let total = counts.iter().sum::<u32>() as f64 + counts.len() as f64;
                Histogram { lo, hi, log_probs: counts.iter().map(|c| ((*c as f64 + 1.0) / total).ln()).collect() }
            })
            .collect();
    }

    /// Number of bins of each histogram (empty during the first window).
    pub fn bins(&self) -> Vec<usize> {
        self.histograms.iter().map(|h| h.log_probs.len()).collect()
    }
}

impl AnomalyDetector for Loda {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        let pos = self.seen % self.window_size;
        for k in 0..self.n_projections {
            self.windows[k * self.window_size + pos] = self.project(k, x);
        }
        self.close_window();
    }
    fn score(&self, x: &[f64]) -> f64 {
        if self.histograms.is_empty() {
            return 0.0;
        }
        let total: f64 =
            self.histograms.iter().enumerate().map(|(k, h)| h.log_probs[bin_of(self.project(k, x), h.lo, h.hi, h.log_probs.len())]).sum();
        -total / self.n_projections as f64
    }

    /// Each projection is computed once, for the score and for the window.
    fn score_then_learn(&mut self, x: &[f64]) -> f64 {
        let pos = self.seen % self.window_size;
        let mut total = 0.0;
        for k in 0..self.n_projections {
            let z = self.project(k, x);
            if let Some(h) = self.histograms.get(k) {
                total += h.log_probs[bin_of(z, h.lo, h.hi, h.log_probs.len())];
            }
            self.windows[k * self.window_size + pos] = z;
        }
        let score = if self.histograms.is_empty() { 0.0 } else { -total / self.n_projections as f64 };
        self.close_window();
        score
    }

    fn reset(&mut self) {
        let d = self.schema.n_features();
        let nonzero = ((d as f64).sqrt() as usize).max(1);
        let mut rng = Rng::new(self.seed);
        let mut order: Vec<u32> = (0..d as u32).collect();
        self.weights = (0..self.n_projections)
            .map(|_| {
                for i in 0..nonzero {
                    let j = i + rng.below((d - i) as u32) as usize;
                    order.swap(i, j);
                }
                order[..nonzero].iter().map(|f| (*f, rng.gaussian())).collect()
            })
            .collect();
        self.windows = vec![0.0; self.n_projections * self.window_size];
        self.seen = 0;
        self.histograms = Vec::new();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.windows.capacity() * 8
            + self.weights.iter().map(|w| w.capacity() * 16).sum::<usize>()
            + self.histograms.iter().map(|h| std::mem::size_of::<Histogram>() + h.log_probs.capacity() * 8).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn rejects_bad_parameters() {
        assert!(Loda::new(schema(2), 0, 256, None, 1).is_err());
        assert!(Loda::new(schema(2), 10, 0, None, 1).is_err());
        assert!(Loda::new(schema(2), 10, 256, Some(0), 1).is_err());
    }

    #[test]
    fn bins_by_hand() {
        // 4 bins over [0, 1]: edges 0, .25, .5, .75, 1; left-closed, last bin closed.
        for (v, b) in [(0.0, 0), (0.2499, 0), (0.25, 1), (0.5, 2), (0.75, 3), (1.0, 3), (-3.0, 0), (7.0, 3), (f64::NAN, 3)] {
            assert_eq!(bin_of(v, 0.0, 1.0, 4), b, "{v}");
        }
        // Values on computed edges go to the bin that starts there.
        for bins in 1..60usize {
            for i in 0..bins {
                assert_eq!(bin_of(edge(0.1, 0.7, bins, i), 0.1, 0.7, bins), i);
            }
        }
    }

    /// Values 0, 0, 0, 0, 1, 1, 1, 1 (n = 8, d_max = floor(8 / ln 8) = 3):
    /// D = 1 scores 8 ln 1 - 0 = 0; D = 2, counts (4, 4), scores
    /// 8 ln(2 * 4 / 8) - (1 + (ln 2)^2.5) = -1.40; D = 3, counts (4, 0, 4),
    /// scores 8 ln(3 * 4 / 8) - (2 + (ln 3)^2.5) = 3.24 - 3.27 < 0. One bin wins.
    #[test]
    fn optimal_histogram_by_hand() {
        let (lo, hi, counts) = optimal_histogram(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], None);
        assert_eq!((lo, hi, counts), (0.0, 1.0, vec![8]));
        // 90 values at 0 and 10 at 9 (n = 100): D = 1 scores 0; D = 2 (90, 10) scores
        // 90 ln 1.8 + 10 ln 0.2 - 1.4000 = 52.90 - 16.09 - 1.40 = 35.41; D = 10
        // (90, 0, ..., 10) scores 90 ln 9 + 10 ln 1 - (9 + (ln 10)^2.5) = 197.75 - 17.05 = 180.7.
        // The likelihood keeps growing with D (the mass concentrates in two bins) up to d_max = 21:
        // 90 ln 18.9 + 10 ln 2.1 - (20 + (ln 21)^2.5) = 264.5 + 7.42 - 36.2 = 235.8.
        let mut v = vec![0.0; 90];
        v.extend([9.0; 10]);
        let (lo, hi, counts) = optimal_histogram(&v, None);
        assert_eq!((lo, hi, counts.len()), (0.0, 9.0, 21));
        assert_eq!((counts[0], counts[20], counts.iter().sum::<u32>()), (90, 10, 100));
        // Capped at 2 bins.
        assert_eq!(optimal_histogram(&v, Some(2)).2, vec![90, 10]);
        // Degenerate inputs: one bin of width 1.
        assert_eq!(optimal_histogram(&[3.0, 3.0, 3.0], None), (3.0, 4.0, vec![3]));
        assert_eq!(optimal_histogram(&[], None), (0.0, 1.0, vec![0]));
    }

    #[test]
    fn projections_are_sparse() {
        let m = Loda::new(schema(10), 50, 16, None, 1).unwrap();
        // floor(sqrt(10)) = 3 distinct features per projection.
        for w in &m.weights {
            let mut f: Vec<u32> = w.iter().map(|p| p.0).collect();
            f.sort_unstable();
            f.dedup();
            assert_eq!(f.len(), 3);
        }
        let used: std::collections::BTreeSet<u32> = m.weights.iter().flatten().map(|p| p.0).collect();
        assert_eq!(used.len(), 10);
    }

    /// One feature, one projection, window 8: the histogram is known, so the score is too.
    /// The counts found by searching the sorted values are those of assigning every value with `bin_of`.
    #[test]
    fn histogram_counts_equal_one_by_one_assignment() {
        let mut rng = Rng::new(5);
        for round in 0..200 {
            let n = 2 + rng.below(300) as usize;
            // ties, values on the edges and a coarse grid, besides plain random values
            let values: Vec<f64> = (0..n).map(|i| match (round + i) % 4 {
                0 => (rng.below(8) as f64) / 7.0,
                1 => rng.gaussian(),
                2 => (rng.next_f64() * 10.0).round() / 10.0,
                _ => rng.next_f64(),
            }).collect();
            let (lo, hi, counts) = optimal_histogram(&values, None);
            let mut expected = vec![0u32; counts.len()];
            values.iter().for_each(|v| expected[bin_of(*v, lo, hi, counts.len())] += 1);
            assert_eq!(counts, expected, "round {round}");
        }
    }

    #[test]
    fn score_by_hand() {
        let mut m = Loda::new(schema(1), 1, 8, None, 1).unwrap();
        let w = m.weights[0][0].1;
        for v in [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] {
            assert_eq!(m.score(&[v]), 0.0);
            m.learn(&[v]);
        }
        // One bin holding all 8 values: probability (8 + 1) / (8 + 1) = 1, score 0 everywhere.
        assert_eq!(m.bins(), vec![1]);
        assert_eq!(m.score(&[0.3]), 0.0);
        // Second window: 7 values at 0 and 1 at 1 -> more bins; an empty middle bin has probability 1 / (8 + D).
        for v in [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
            m.learn(&[v]);
        }
        let bins = m.bins()[0];
        assert_eq!(bins, 3, "d_max = floor(8 / ln 8)");
        let total = 8.0 + bins as f64;
        // w may be negative: the bin of value 0 is the first or the last one.
        assert!((m.score(&[0.0]) + (8.0 / total).ln()).abs() < 1e-12);
        assert!((m.score(&[1.0]) + (2.0 / total).ln()).abs() < 1e-12);
        assert!((m.score(&[0.5]) + (1.0 / total).ln()).abs() < 1e-12);
        assert!(w != 0.0);
    }

    /// Measured AUC over seeds 1-5 (default parameters, first window not counted): 0.993-0.997.
    #[test]
    fn separates_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut m = Loda::new(schema(3), 100, 256, None, seed).unwrap();
            let a = auc_on_cluster(&mut m, seed, 256);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.98, "seed {seed}: auc {a}");
        }
    }
}
