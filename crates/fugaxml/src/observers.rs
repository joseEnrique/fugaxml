//! Sufficient statistics shared by Naive Bayes and Hoeffding Tree leaves.
//!
//! An [`ObserverSet`] keeps, for a set of features, per-class statistics:
//! * numeric feature: a weighted Gaussian estimator plus min/max per class
//!   (MOA's `GaussianNumericAttributeClassObserver`);
//! * categorical feature: weighted counts per (class, value)
//!   (MOA's `NominalAttributeClassObserver`).
//!
//! Everything lives in two flat arrays, so a leaf costs three allocations and
//! updates touch contiguous memory.

use crate::schema::{FeatureKind, Schema};

const LN_2PI: f64 = 1.837_877_066_409_345_3;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Weighted incremental Gaussian statistics for one (feature, class) pair.
///
/// Uses the weighted Welford/West update (same recurrence as MOA's
/// `GaussianEstimator`), which is numerically stable for long streams.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GaussCell {
    /// Total weight of the values added.
    pub weight: f64,
    /// Weighted mean of the values added.
    pub mean: f64,
    /// Sum of weighted squared deviations from the mean.
    pub var_sum: f64,
    /// Lowest value added (`+inf` while empty).
    pub min: f64,
    /// Highest value added (`-inf` while empty).
    pub max: f64,
    /// Cached `1 / variance` (0 while the variance is zero or undefined).
    /// Costs 8 bytes per cell and one division per update, and removes the
    /// division from every likelihood evaluation, which happen several
    /// times more often than updates (see `docs/DECISIONS.md`).
    inv_var: f64,
}

impl Default for GaussCell {
    fn default() -> Self {
        Self { weight: 0.0, mean: 0.0, var_sum: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, inv_var: 0.0 }
    }
}

impl GaussCell {
    /// Adds one value with the given weight.
    #[inline]
    pub fn add(&mut self, value: f64, weight: f64) {
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        if self.weight > 0.0 {
            self.weight += weight;
            let last_mean = self.mean;
            self.mean += weight * (value - last_mean) / self.weight;
            self.var_sum += weight * (value - last_mean) * (value - self.mean);
            let inv = (self.weight - 1.0) / self.var_sum;
            self.inv_var = if inv > 0.0 && inv < f64::INFINITY { inv } else { 0.0 };
        } else {
            self.mean = value;
            self.weight = weight;
        }
    }

    /// Sample variance (`var_sum / (weight - 1)`), 0 when `weight <= 1`.
    #[inline]
    pub fn variance(&self) -> f64 {
        if self.weight > 1.0 {
            self.var_sum / (self.weight - 1.0)
        } else {
            0.0
        }
    }

    /// Standard deviation (0 while the total weight is at most 1).
    #[inline]
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Density at `value`. Degenerate (zero-variance) estimators return 1 at
    /// the mean and 0 elsewhere, as MOA does.
    #[inline]
    pub fn pdf(&self, value: f64) -> f64 {
        if self.weight > 0.0 {
            let var = self.variance();
            if var > 0.0 {
                let diff = value - self.mean;
                return INV_SQRT_2PI / var.sqrt() * (-(diff * diff) / (2.0 * var)).exp();
            }
            return if value == self.mean { 1.0 } else { 0.0 };
        }
        0.0
    }

    /// Natural log of [`pdf`](Self::pdf); `-inf` where the density is 0.
    #[inline]
    pub fn ln_pdf(&self, value: f64) -> f64 {
        if self.weight > 0.0 {
            let var = self.variance();
            if var > 0.0 {
                let diff = value - self.mean;
                return -0.5 * (LN_2PI + var.ln() + diff * diff / var);
            }
            return if value == self.mean { 0.0 } else { f64::NEG_INFINITY };
        }
        f64::NEG_INFINITY
    }

    /// Estimated weight `(<= value, > value)` under the fitted Gaussian.
    ///
    /// MOA (`estimatedWeight_LessThan_EqualTo_GreaterThan_Value`) computes
    /// `eq = pdf * w`, `lt = cdf * w - eq`, `gt = max(w - eq - lt, 0)` and
    /// then uses `lt + eq` and `gt`. Algebraically that is `cdf * w` and
    /// `w - cdf * w`; computing it directly gives the same values up to
    /// rounding and avoids an `exp` per call.
    #[inline]
    pub fn weight_le_gt(&self, value: f64) -> (f64, f64) {
        let sd = self.std_dev();
        if sd > 0.0 {
            let le = normal_cdf((value - self.mean) / sd) * self.weight;
            (le, (self.weight - le).max(0.0))
        } else if value <= self.mean {
            // Zero variance: MOA's formulas put everything on the left here
            // (also for `value < mean`), and on the right otherwise.
            (self.weight, 0.0)
        } else {
            (0.0, self.weight)
        }
    }
}

/// Standard normal CDF.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Slot {
    feat: u32,
    /// Offset into `num` (numeric) or `cat` (categorical).
    off: u32,
    /// 0 for numeric features, otherwise the cardinality.
    card: u32,
    /// Categorical: offset into `cat_seen` (`n_classes` entries).
    seen_off: u32,
}

/// Per-class statistics for a set of features.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ObserverSet {
    slots: Box<[Slot]>,
    /// Numeric: `n_classes` cells per numeric slot.
    num: Box<[GaussCell]>,
    /// Categorical: per slot, per class, `card + 1` counts (last = row total).
    cat: Box<[f64]>,
    /// Categorical: per slot, per class, 1 + the highest category index seen
    /// with that class (0 = none). Sets the denominator of the smoothing.
    cat_seen: Box<[u32]>,
    n_classes: u32,
}

impl ObserverSet {
    /// Observes every feature of the schema.
    pub fn full(schema: &Schema) -> Self {
        Self::build(schema, 0..schema.n_features() as u32)
    }

    /// Observes only `features` (must be sorted ascending and unique).
    pub fn subset(schema: &Schema, features: &[u32]) -> Self {
        debug_assert!(features.windows(2).all(|w| w[0] < w[1]));
        Self::build(schema, features.iter().copied())
    }

    fn build(schema: &Schema, feats: impl Iterator<Item = u32>) -> Self {
        let k = schema.n_classes();
        let mut slots = Vec::new();
        let (mut n_num, mut n_cat, mut n_seen) = (0usize, 0usize, 0usize);
        for f in feats {
            match schema.kind(f as usize) {
                FeatureKind::Numeric => {
                    slots.push(Slot { feat: f, off: n_num as u32, card: 0, seen_off: 0 });
                    n_num += k;
                }
                FeatureKind::Categorical(card) => {
                    slots.push(Slot { feat: f, off: n_cat as u32, card, seen_off: n_seen as u32 });
                    n_cat += k * (card as usize + 1);
                    n_seen += k;
                }
            }
        }
        Self {
            slots: slots.into_boxed_slice(),
            num: vec![GaussCell::default(); n_num].into_boxed_slice(),
            cat: vec![0.0; n_cat].into_boxed_slice(),
            cat_seen: vec![0; n_seen].into_boxed_slice(),
            n_classes: k as u32,
        }
    }

    /// Number of features this set observes.
    pub fn n_observed_features(&self) -> usize {
        self.slots.len()
    }

    /// Heap bytes owned by this set.
    pub fn heap_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<Slot>()
            + self.num.len() * std::mem::size_of::<GaussCell>()
            + self.cat.len() * std::mem::size_of::<f64>()
            + self.cat_seen.len() * std::mem::size_of::<u32>()
    }

    /// Updates the statistics with one weighted instance.
    /// Missing (`NaN`) and infinite values are skipped for that feature.
    #[inline]
    pub fn observe(&mut self, x: &[f64], y: usize, weight: f64) {
        for s in self.slots.iter() {
            let v = x[s.feat as usize];
            if !v.is_finite() {
                continue;
            }
            if s.card == 0 {
                self.num[s.off as usize + y].add(v, weight);
            } else {
                let stride = s.card as usize + 1;
                let base = s.off as usize + y * stride;
                let row = &mut self.cat[base..base + stride];
                row[v as usize] += weight;
                row[s.card as usize] += weight;
                let seen = &mut self.cat_seen[s.seen_off as usize + y];
                *seen = (*seen).max(v as u32 + 1);
            }
        }
    }

    /// Adds `ln P(x_f | class)` for every observed, non-missing feature to
    /// `out[class]`. `smoothing` is the additive (Laplace) constant used for
    /// categorical features.
    ///
    /// Classes whose `out` entry is already `-inf` (never observed) are left
    /// untouched and cost nothing.
    ///
    /// Gaussian terms are `-0.5 * (ln 2*pi + ln var + d^2 / var)`. Each cell
    /// caches `1 / var`, and instead of one logarithm per (feature, class)
    /// the cached inverses are multiplied into one running product per class
    /// whose logarithm is taken once (or whenever the product leaves
    /// `[1e-100, 1e100]`). The hottest loop of the library is thus free of
    /// divisions and almost free of `ln` calls; the result equals the
    /// term-by-term sum up to rounding.
    #[inline]
    pub fn add_ln_likelihood(&self, x: &[f64], smoothing: f64, out: &mut [f64]) {
        let k = self.n_classes as usize;
        debug_assert_eq!(out.len(), k);
        if self.num.is_empty() {
            self.add_ln_likelihood_impl(x, smoothing, out, &mut []);
        } else {
            crate::classifier::with_scratch(k, |prod| {
                prod.fill(1.0);
                self.add_ln_likelihood_impl(x, smoothing, out, prod);
                for (o, p) in out.iter_mut().zip(prod.iter()) {
                    // sum of -0.5 * ln var = 0.5 * ln(prod of 1/var)
                    *o += 0.5 * p.ln();
                }
            });
        }
    }

    #[inline(always)]
    fn add_ln_likelihood_impl(&self, x: &[f64], smoothing: f64, out: &mut [f64], prod: &mut [f64]) {
        const LO: f64 = 1e-100;
        const HI: f64 = 1e100;
        let k = self.n_classes as usize;
        for s in self.slots.iter() {
            let v = x[s.feat as usize];
            if v.is_nan() {
                continue;
            }
            if s.card == 0 {
                let cells = &self.num[s.off as usize..s.off as usize + k];
                for ((o, cell), p) in out.iter_mut().zip(cells).zip(prod.iter_mut()) {
                    if !(*o > f64::NEG_INFINITY) {
                        continue;
                    }
                    let inv = cell.inv_var;
                    if inv > 0.0 {
                        let d = v - cell.mean;
                        *o -= 0.5 * (LN_2PI + d * d * inv);
                        // Keep the running product far from overflow/underflow.
                        if inv > LO && inv < HI {
                            *p *= inv;
                            if !(*p > LO && *p < HI) {
                                *o += 0.5 * p.ln();
                                *p = 1.0;
                            }
                        } else {
                            *o += 0.5 * inv.ln();
                        }
                    } else {
                        // No data, or zero variance: density 1 at the mean, 0 elsewhere.
                        *o += cell.ln_pdf(v);
                    }
                }
            } else {
                let card = s.card as usize;
                let stride = card + 1;
                let vi = v as usize;
                let table = &self.cat[s.off as usize..s.off as usize + k * stride];
                let seen = &self.cat_seen[s.seen_off as usize..s.seen_off as usize + k];
                for ((o, row), &n_seen) in out.iter_mut().zip(table.chunks_exact(stride)).zip(seen) {
                    if *o > f64::NEG_INFINITY {
                        // Laplace smoothing over the categories seen with this
                        // class (as MOA does), not over the whole cardinality:
                        // with many possible values (e.g. 293 airports) the
                        // latter flattens the likelihoods.
                        // A class never seen with any value of this feature
                        // (only missing ones) gets the uniform 1 / cardinality.
                        let den = if n_seen == 0 { smoothing * card as f64 } else { row[card] + smoothing * n_seen as f64 };
                        let num = row[vi] + smoothing;
                        *o += if den > 0.0 { (num / den).ln() } else { f64::NEG_INFINITY };
                    }
                }
            }
        }
    }

    /// Iterates over the observed features in ascending feature order.
    pub(crate) fn features(&self) -> impl Iterator<Item = ObservedFeature<'_>> {
        let k = self.n_classes as usize;
        self.slots.iter().map(move |s| {
            if s.card == 0 {
                ObservedFeature::Numeric {
                    feature: s.feat,
                    cells: &self.num[s.off as usize..s.off as usize + k],
                }
            } else {
                let stride = s.card as usize + 1;
                ObservedFeature::Categorical {
                    feature: s.feat,
                    card: s.card,
                    counts: &self.cat[s.off as usize..s.off as usize + k * stride],
                }
            }
        })
    }

    /// Numeric statistics of `(feature, class)`, if `feature` is observed and numeric.
    pub fn gauss(&self, feature: usize, class: usize) -> Option<&GaussCell> {
        self.slots
            .iter()
            .find(|s| s.feat as usize == feature && s.card == 0)
            .map(|s| &self.num[s.off as usize + class])
    }

    /// Weighted count of `(feature, class, value)`, if `feature` is observed and categorical.
    pub fn count(&self, feature: usize, class: usize, value: usize) -> Option<f64> {
        self.slots
            .iter()
            .find(|s| s.feat as usize == feature && s.card != 0)
            .map(|s| self.cat[s.off as usize + class * (s.card as usize + 1) + value])
    }
}

pub(crate) enum ObservedFeature<'a> {
    Numeric { feature: u32, cells: &'a [GaussCell] },
    /// `counts` holds `n_classes` rows of `card + 1` (last column = row total).
    Categorical { feature: u32, card: u32, counts: &'a [f64] },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Two-pass weighted reference: mean and sum of squared deviations.
    fn reference(vals: &[f64], ws: &[f64]) -> (f64, f64, f64) {
        let w: f64 = ws.iter().sum();
        let mean = vals.iter().zip(ws).map(|(v, w)| v * w).sum::<f64>() / w;
        let ss = vals.iter().zip(ws).map(|(v, w)| w * (v - mean) * (v - mean)).sum::<f64>();
        (w, mean, ss)
    }

    #[test]
    fn gaussian_matches_two_pass_reference() {
        for seed in 0..5u64 {
            let mut r = Rng::new(seed);
            let n = 20_000;
            // Large offset stresses cancellation: a naive sum-of-squares
            // formulation loses ~12 digits here.
            let vals: Vec<f64> = (0..n).map(|_| 1.0e6 + r.gaussian() * 3.0).collect();
            let ws: Vec<f64> = (0..n).map(|_| 1.0 + r.below(4) as f64).collect();
            let mut c = GaussCell::default();
            for (v, w) in vals.iter().zip(&ws) {
                c.add(*v, *w);
            }
            let (w, mean, ss) = reference(&vals, &ws);
            assert_eq!(c.weight, w);
            assert!((c.mean - mean).abs() < 1e-9 * mean.abs());
            // Relative error of the incremental variance stays ~1e-10 even
            // with the 1e6 offset.
            assert!((c.var_sum - ss).abs() < 1e-8 * ss, "{} vs {}", c.var_sum, ss);
            assert_eq!(c.min, vals.iter().cloned().fold(f64::INFINITY, f64::min));
            assert_eq!(c.max, vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
        }
    }

    #[test]
    fn weighted_update_equals_repetition() {
        let mut a = GaussCell::default();
        let mut b = GaussCell::default();
        for (v, k) in [(1.5, 3), (-2.0, 1), (0.25, 4), (7.0, 2)] {
            a.add(v, k as f64);
            for _ in 0..k {
                b.add(v, 1.0);
            }
        }
        assert!((a.mean - b.mean).abs() < 1e-12);
        assert!((a.var_sum - b.var_sum).abs() < 1e-10);
        assert_eq!(a.weight, b.weight);
    }

    #[test]
    fn pdf_and_cdf_reference_values() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((normal_cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-12);
        assert!((normal_cdf(-1.0) - 0.158_655_253_931_457_05).abs() < 1e-14);
        let mut c = GaussCell::default();
        for v in [-1.0, 1.0, -1.0, 1.0, 0.0] {
            c.add(v, 1.0);
        }
        // mean 0, sample variance 4/4 = 1
        assert!((c.variance() - 1.0).abs() < 1e-15);
        assert!((c.pdf(0.0) - INV_SQRT_2PI).abs() < 1e-15);
        assert!((c.ln_pdf(0.7) - c.pdf(0.7).ln()).abs() < 1e-13);
        let (le, gt) = c.weight_le_gt(0.0);
        assert!((le - 2.5).abs() < 1e-12 && (gt - 2.5).abs() < 1e-12);
    }

    #[test]
    fn degenerate_estimators() {
        let mut c = GaussCell::default();
        assert_eq!(c.pdf(1.0), 0.0);
        assert_eq!(c.ln_pdf(1.0), f64::NEG_INFINITY);
        c.add(2.0, 1.0);
        assert_eq!(c.pdf(2.0), 1.0);
        assert_eq!(c.ln_pdf(2.0), 0.0);
        assert_eq!(c.ln_pdf(2.5), f64::NEG_INFINITY);
    }

    /// The product-of-variances shortcut must equal the term-by-term sum,
    /// including for extreme scales that force intermediate folding.
    #[test]
    fn batched_log_likelihood_equals_term_by_term() {
        for (seed, scale) in [(1u64, 1.0), (2, 1e-60), (3, 1e70), (4, 1e-120), (5, 1e120)] {
            let nf = 40;
            let schema = Schema::numeric(nf, 3).unwrap();
            let mut o = ObserverSet::full(&schema);
            let mut r = Rng::new(seed);
            let mut x = vec![0.0; nf];
            for i in 0..600 {
                // class 2 only gets one instance: degenerate cells
                let y = if i == 0 { 2 } else { i % 2 };
                x.iter_mut().for_each(|v| *v = (r.gaussian() + y as f64) * scale);
                o.observe(&x, y, 1.0 + r.below(3) as f64);
            }
            for _ in 0..20 {
                x.iter_mut().for_each(|v| *v = r.gaussian() * 2.0 * scale);
                let mut got = [0.0; 3];
                o.add_ln_likelihood(&x, 1.0, &mut got);
                for c in 0..3 {
                    let want: f64 = (0..nf).map(|f| o.gauss(f, c).unwrap().ln_pdf(x[f])).sum();
                    if want.is_finite() {
                        assert!((got[c] - want).abs() <= 1e-9 * want.abs().max(1.0), "scale {scale}: {} vs {want}", got[c]);
                    } else {
                        assert_eq!(got[c], want);
                    }
                }
            }
        }
    }

    #[test]
    fn smoothing_counts_only_categories_seen_with_the_class() {
        // Cardinality 10, but class 0 has only seen categories 0 and 1.
        let schema = Schema::new(vec![FeatureKind::Categorical(10)], 2).unwrap();
        let mut o = ObserverSet::full(&schema);
        for v in [0.0, 0.0, 0.0, 1.0] {
            o.observe(&[v], 0, 1.0);
        }
        o.observe(&[9.0], 1, 1.0);
        let mut out = [0.0, 0.0];
        o.add_ln_likelihood(&[1.0], 1.0, &mut out);
        // Class 0: (1 + 1) / (4 + 2); class 1 (saw up to index 9): (0 + 1) / (1 + 10).
        assert!((out[0] - (2.0f64 / 6.0).ln()).abs() < 1e-15);
        assert!((out[1] - (1.0f64 / 11.0).ln()).abs() < 1e-15);
    }

    #[test]
    fn categorical_counts_and_missing() {
        let schema = Schema::new(vec![FeatureKind::Categorical(3), FeatureKind::Numeric], 2).unwrap();
        let mut o = ObserverSet::full(&schema);
        o.observe(&[0.0, 1.0], 0, 1.0);
        o.observe(&[2.0, f64::NAN], 0, 2.0);
        o.observe(&[f64::NAN, 3.0], 1, 1.0);
        assert_eq!(o.count(0, 0, 0), Some(1.0));
        assert_eq!(o.count(0, 0, 2), Some(2.0));
        assert_eq!(o.count(0, 1, 0), Some(0.0));
        assert_eq!(o.gauss(1, 0).unwrap().weight, 1.0);
        assert_eq!(o.gauss(1, 1).unwrap().mean, 3.0);
        // ln P(v=2 | class 0) with Laplace 1 over the categories seen with
        // class 0 (indices 0..=2, i.e. 3): (2 + 1) / (3 + 3). Class 1 never saw
        // a value of this feature: uniform 1/3.
        let mut out = [0.0, 0.0];
        o.add_ln_likelihood(&[2.0, f64::NAN], 1.0, &mut out);
        assert!((out[0] - (0.5f64).ln()).abs() < 1e-15);
        assert!((out[1] - (1.0f64 / 3.0).ln()).abs() < 1e-15);
    }
}
