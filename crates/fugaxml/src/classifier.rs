//! Common classifier interface and small numeric helpers.

use crate::schema::Schema;

/// Incremental classifier.
///
/// # Input contract
/// The per-sample methods are the hot path and do **not** validate their
/// input: `x.len()` must equal `schema().n_features()`, `y < n_classes`,
/// categorical values must be integers in range (or `NaN` = missing) and
/// `weight` must be finite and `>= 0`. Violations cannot cause undefined
/// behaviour (the crate has no `unsafe`), but may panic or corrupt the
/// statistics. Use [`Schema::validate_instance`] / [`Schema::validate_block`]
/// at trust boundaries; the evaluator and the Python bindings do so once per
/// block.
///
/// # Behaviour before any training
/// A model that has no information yet answers the uniform distribution from
/// [`predict_proba_into`](Self::predict_proba_into) and class `0` from
/// [`predict`](Self::predict).
pub trait Classifier: Send {
    /// Features and classes the model was built for.
    fn schema(&self) -> &Schema;

    /// Updates the model with one weighted instance.
    fn learn(&mut self, x: &[f64], y: usize, weight: f64);

    /// Writes a normalised class distribution into `out` and returns `true`,
    /// or returns `false` when the model has no information for `x` (then the
    /// content of `out` is unspecified). Ensembles use the flag to skip
    /// members without information, as MOA does with all-zero votes.
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool;

    /// Normalised class probabilities (uniform when there is no information).
    fn predict_proba_into(&self, x: &[f64], out: &mut [f64]) {
        if !self.votes_into(x, out) {
            out.fill(1.0 / out.len() as f64);
        }
    }

    /// Most probable class; ties resolve to the lowest index.
    fn predict(&self, x: &[f64]) -> usize {
        with_scratch(self.schema().n_classes(), |buf| {
            if self.votes_into(x, buf) {
                argmax(buf)
            } else {
                0
            }
        })
    }

    /// Exactly `votes_into(x, out)` followed by `learn(x, y, weight)`
    /// (`weight == 0` means "do not learn"), returning the flag of
    /// `votes_into`. Models override it to share work between the two steps
    /// (a tree routes the instance and evaluates its leaf only once).
    #[inline]
    fn test_then_train(&mut self, x: &[f64], y: usize, weight: f64, out: &mut [f64]) -> bool {
        let has = self.votes_into(x, out);
        if weight > 0.0 {
            self.learn(x, y, weight);
        }
        has
    }

    /// Forgets everything learned; configuration and seed are kept.
    fn reset(&mut self);

    /// Approximate bytes attributable to the model (struct + owned heap).
    fn model_bytes(&self) -> usize;

    /// Test-then-train over a row-major block, preserving per-sample order:
    /// for each row, first write its probabilities to `proba_out`, then learn
    /// from it. Implementations may reorganise the work (e.g. per ensemble
    /// member) only if the result is identical to this per-sample loop.
    fn prequential_block(
        &mut self,
        xs: &[f64],
        ys: &[u32],
        weights: Option<&[f64]>,
        proba_out: &mut [f64],
    ) {
        let nf = self.schema().n_features();
        let k = self.schema().n_classes();
        for (i, ((x, &y), p)) in
            xs.chunks_exact(nf).zip(ys).zip(proba_out.chunks_exact_mut(k)).enumerate()
        {
            if !self.test_then_train(x, y as usize, weights.map_or(1.0, |w| w[i]), p) {
                p.fill(1.0 / k as f64);
            }
        }
    }
}

/// Index of the maximum; first one on ties; 0 for all-NaN input.
#[inline]
pub fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// Runs `f` with a zeroed scratch buffer of `n` floats, on the stack when small.
#[inline]
pub(crate) fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    const STACK: usize = 32;
    if n <= STACK {
        let mut buf = [0.0f64; STACK];
        f(&mut buf[..n])
    } else {
        let mut buf = vec![0.0f64; n];
        f(&mut buf)
    }
}

/// Converts unnormalised log scores to probabilities in place (stable
/// softmax). Returns `false`, leaving `v` unspecified, when every score is
/// `-inf` or a `NaN` shows up.
#[inline]
pub(crate) fn ln_scores_to_proba(v: &mut [f64]) -> bool {
    let mut m = f64::NEG_INFINITY;
    for &x in v.iter() {
        if x > m {
            m = x;
        }
    }
    if !(m > f64::NEG_INFINITY && m < f64::INFINITY) {
        return false;
    }
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        sum += *x;
    }
    if !sum.is_finite() {
        return false;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Normalises non-negative counts in place; `false` when their sum is not positive.
#[inline]
pub(crate) fn normalize(v: &mut [f64]) -> bool {
    let sum: f64 = v.iter().sum();
    if !(sum > 0.0) {
        return false;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}
