//! Incremental Naive Bayes (Gaussian numeric features, smoothed categorical).

use std::sync::Arc;

use crate::classifier::{ln_scores_to_proba, normalize, Classifier};
use crate::error::{Error, Result};
use crate::observers::ObserverSet;
use crate::schema::Schema;

/// Incremental Naive Bayes.
///
/// * Numeric features: one weighted Gaussian per class.
/// * Categorical features: `(count + s) / (total + s * cardinality)` with
///   configurable additive smoothing `s` (1 = Laplace, MOA's choice).
/// * Posteriors are accumulated in the log domain and normalised with a
///   stable softmax, so many features cannot underflow the result.
/// * Missing values (`NaN`) are ignored, both when learning and predicting.
///
/// If every class has zero likelihood for an instance (e.g. it falls outside
/// zero-variance estimators) the prediction falls back to the class priors.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NaiveBayes {
    schema: Arc<Schema>,
    class_weights: Vec<f64>,
    observers: ObserverSet,
    smoothing: f64,
}

impl NaiveBayes {
    /// An untrained model with additive smoothing 1 (Laplace).
    pub fn new(schema: Arc<Schema>) -> Self {
        Self::with_smoothing(schema, 1.0).expect("1.0 is a valid smoothing")
    }

    /// An untrained model with the given additive smoothing; fails when it is negative
    /// or not finite.
    pub fn with_smoothing(schema: Arc<Schema>, smoothing: f64) -> Result<Self> {
        if !(smoothing.is_finite() && smoothing >= 0.0) {
            return Err(Error::InvalidConfig(format!("smoothing must be finite and >= 0, got {smoothing}")));
        }
        Ok(Self {
            class_weights: vec![0.0; schema.n_classes()],
            observers: ObserverSet::full(&schema),
            schema,
            smoothing,
        })
    }

    /// Total weight of the instances learned of each class.
    pub fn class_weights(&self) -> &[f64] {
        &self.class_weights
    }

    /// Per-class statistics of every feature.
    pub fn observers(&self) -> &ObserverSet {
        &self.observers
    }
}

/// Writes unnormalised log posteriors `ln(prior weight) + sum ln P(x_f | c)`.
#[inline]
pub(crate) fn ln_posteriors(
    class_weights: &[f64],
    observers: &ObserverSet,
    smoothing: f64,
    x: &[f64],
    out: &mut [f64],
) {
    for (o, &w) in out.iter_mut().zip(class_weights) {
        *o = if w > 0.0 { w.ln() } else { f64::NEG_INFINITY };
    }
    observers.add_ln_likelihood(x, smoothing, out);
}

impl Classifier for NaiveBayes {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    #[inline]
    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if weight > 0.0 {
            self.class_weights[y] += weight;
            self.observers.observe(x, y, weight);
        }
    }

    #[inline]
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        ln_posteriors(&self.class_weights, &self.observers, self.smoothing, x, out);
        if ln_scores_to_proba(out) {
            return true;
        }
        out.copy_from_slice(&self.class_weights);
        normalize(out)
    }

    fn reset(&mut self) {
        self.class_weights.fill(0.0);
        self.observers = ObserverSet::full(&self.schema);
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.class_weights.capacity() * std::mem::size_of::<f64>()
            + self.observers.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::schema::FeatureKind;

    #[test]
    fn untrained_model_is_uniform_and_predicts_zero() {
        let nb = NaiveBayes::new(Arc::new(Schema::numeric(2, 3).unwrap()));
        let mut p = [0.0; 3];
        assert!(!nb.votes_into(&[0.0, 0.0], &mut p));
        nb.predict_proba_into(&[0.0, 0.0], &mut p);
        assert_eq!(p, [1.0 / 3.0; 3]);
        assert_eq!(nb.predict(&[0.0, 0.0]), 0);
    }

    /// Reference posterior computed directly (non-incremental, linear domain).
    #[test]
    fn matches_closed_form_posterior() {
        let schema = Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Categorical(2)], 2).unwrap());
        let mut nb = NaiveBayes::new(schema);
        let data: [([f64; 2], usize); 6] = [
            ([1.0, 0.0], 0),
            ([2.0, 0.0], 0),
            ([3.0, 1.0], 0),
            ([6.0, 1.0], 1),
            ([8.0, 1.0], 1),
            ([7.0, 0.0], 1),
        ];
        for (x, y) in data {
            nb.learn(&x, y, 1.0);
        }
        // class 0: mean 2, var 1; class 1: mean 7, var 1
        let pdf = |v: f64, m: f64| (-(v - m) * (v - m) / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let x = [4.0, 1.0];
        let s0 = 0.5 * pdf(4.0, 2.0) * ((1.0 + 1.0) / (3.0 + 2.0));
        let s1 = 0.5 * pdf(4.0, 7.0) * ((2.0 + 1.0) / (3.0 + 2.0));
        let mut p = [0.0; 2];
        nb.predict_proba_into(&x, &mut p);
        assert!((p[0] - s0 / (s0 + s1)).abs() < 1e-12);
        assert!((p[1] - s1 / (s0 + s1)).abs() < 1e-12);
        assert_eq!(nb.predict(&x), 0);
    }

    #[test]
    fn probabilities_are_normalised_and_finite_with_many_features() {
        // 2000 features: a linear-domain product would underflow to 0 for
        // every class; the log-domain posterior must stay normalised.
        for seed in 0..3u64 {
            let nf = 2000;
            let schema = Arc::new(Schema::numeric(nf, 3).unwrap());
            let mut nb = NaiveBayes::new(schema);
            let mut r = Rng::new(seed);
            let mut x = vec![0.0; nf];
            for i in 0..300 {
                let y = i % 3;
                for v in x.iter_mut() {
                    *v = r.gaussian() + y as f64 * 0.1;
                }
                nb.learn(&x, y, 1.0);
            }
            let mut p = [0.0; 3];
            for _ in 0..50 {
                for v in x.iter_mut() {
                    *v = r.gaussian() * 5.0;
                }
                nb.predict_proba_into(&x, &mut p);
                assert!(p.iter().all(|v| v.is_finite() && *v >= 0.0));
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn weights_equal_repetition_and_missing_is_ignored() {
        let schema = Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Categorical(3)], 2).unwrap());
        let mut a = NaiveBayes::new(schema.clone());
        let mut b = NaiveBayes::new(schema);
        let data = [([0.5, 1.0], 0usize, 3u32), ([1.5, 2.0], 1, 2), ([f64::NAN, 0.0], 0, 1), ([2.5, f64::NAN], 1, 4), ([0.1, 1.0], 0, 2)];
        for (x, y, k) in data {
            a.learn(&x, y, k as f64);
            for _ in 0..k {
                b.learn(&x, y, 1.0);
            }
        }
        let (mut pa, mut pb) = ([0.0; 2], [0.0; 2]);
        for x in [[0.7, 1.0], [2.0, f64::NAN], [f64::NAN, f64::NAN]] {
            a.predict_proba_into(&x, &mut pa);
            b.predict_proba_into(&x, &mut pb);
            assert!((pa[0] - pb[0]).abs() < 1e-10);
            assert!((pa.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // With every feature missing the posterior equals the prior.
        a.predict_proba_into(&[f64::NAN, f64::NAN], &mut pa);
        assert!((pa[0] - 6.0 / 12.0).abs() < 1e-12);
    }

    #[test]
    fn zero_likelihood_everywhere_falls_back_to_priors() {
        let mut nb = NaiveBayes::new(Arc::new(Schema::numeric(1, 2).unwrap()));
        nb.learn(&[1.0], 0, 1.0);
        nb.learn(&[1.0], 0, 1.0);
        nb.learn(&[5.0], 1, 1.0);
        let mut p = [0.0; 2];
        nb.predict_proba_into(&[3.0], &mut p); // both estimators have zero variance
        assert!((p[0] - 2.0 / 3.0).abs() < 1e-12);
    }
}
