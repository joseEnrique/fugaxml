//! Self-Optimising k-Nearest Leaves (Sun, Pfahringer, Gomes & Bifet, "SOKNL:
//! A novel way of integrating K-nearest neighbours with adaptive random
//! forest regression for data streams", Data Mining and Knowledge Discovery
//! 36(5), 2022).
//!
//! An [`AdaptiveRandomForestRegressor`] whose leaves also keep the centroid
//! of the instances they have learnt (per numeric attribute, the mean of its
//! values; one count per instance, whatever its Poisson weight). To predict
//! `x`, every tree sends it to a leaf, the leaves are sorted by the Euclidean
//! distance from `x` to their centroid (raw attribute values, as in the
//! paper), and the prediction is the mean of the predictions of the `k`
//! nearest leaves.
//!
//! Self-optimising `k`: for every `k` in `1..=n_trees` the sum of squared
//! errors of the `k`-nearest prediction is accumulated over the whole
//! stream, and the next prediction uses the `k` with the lowest sum (the
//! smallest `k` on ties, as the paper says). With self-optimising disabled
//! the fixed `k` is used.
//!
//! Implemented from the paper. Deliberate choices where MOA (CapyMOA 0.15.1,
//! observed as a black box) differs:
//! * the errors of every `k` are measured with the predictions made before
//!   the instance is learnt (MOA reuses the predictions cached by the last
//!   `predict` call, which are stale when `predict` was not called on that
//!   instance);
//! * a leaf contributes its own prediction (weighted mean target, as the
//!   tree predicts); MOA uses the unweighted mean target of the centroid;
//! * a leaf that has not learnt anything yet is ranked after every leaf with
//!   a centroid and contributes the prediction of its tree (the mean of its
//!   branch at the split); MOA gives it distance 0 or prediction 0;
//! * the trees are those of our forest (detectors fed with the error, one
//!   random generator per tree; see [`AdaptiveRandomForestRegressor`]).

use std::sync::Arc;

use crate::arf_reg::{AdaptiveRandomForestRegressor, ArfRegConfig};
use crate::error::{Error, Result};
use crate::regression::Regressor;
use crate::schema::Schema;

/// Parameters of [`Soknl`]. See the module documentation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SoknlConfig {
    /// The forest (CapyMOA's defaults: those of the ARF regressor).
    pub forest: ArfRegConfig,
    /// Choose `k` on line; when false `k` is fixed.
    pub self_optimising: bool,
    /// Number of nearest leaves when `self_optimising` is false.
    pub k: usize,
}

impl Default for SoknlConfig {
    fn default() -> Self {
        Self { forest: ArfRegConfig::default(), self_optimising: true, k: 10 }
    }
}

/// SOKNL regressor. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Soknl {
    schema: Arc<Schema>,
    cfg: SoknlConfig,
    forest: AdaptiveRandomForestRegressor,
    /// Weighted sum of squared errors of the `k`-nearest prediction, index `k - 1`.
    sse: Vec<f64>,
    k_best: usize,
}

impl Soknl {
    /// Builds the forest with leaf centroids; fails when `k` is 0 or the forest
    /// configuration is not valid.
    pub fn new(schema: Arc<Schema>, cfg: SoknlConfig) -> Result<Self> {
        if cfg.k == 0 {
            return Err(Error::InvalidConfig("k must be >= 1".into()));
        }
        let mut forest = AdaptiveRandomForestRegressor::new(schema.clone(), cfg.forest.clone())?;
        forest.keep_centroids();
        let n = cfg.forest.n_trees;
        let k_best = if cfg.self_optimising { 1 } else { cfg.k.min(n) };
        Ok(Self { schema, cfg, forest, sse: vec![0.0; n], k_best })
    }

    /// Configuration the model was built with.
    pub fn config(&self) -> &SoknlConfig {
        &self.cfg
    }

    /// The `k` the next prediction uses.
    pub fn k(&self) -> usize {
        self.k_best
    }

    /// Sum of squared errors of every `k` (index `k - 1`).
    pub fn sse(&self) -> &[f64] {
        &self.sse
    }

    /// The underlying forest.
    pub fn forest(&self) -> &AdaptiveRandomForestRegressor {
        &self.forest
    }

    /// Predictions of the trees, nearest leaf first (stable: equal distances
    /// keep the order of the trees; leaves without a centroid go last).
    fn ranked(&self, x: &[f64]) -> Vec<f64> {
        let mut v: Vec<(f64, f64)> = self
            .forest
            .trees()
            .map(|t| {
                let (p, d) = t.predict_with_distance(x);
                (d.unwrap_or(f64::INFINITY), p)
            })
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v.into_iter().map(|(_, p)| p).collect()
    }
}

impl Regressor for Soknl {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        if self.cfg.self_optimising {
            let ranked = self.ranked(x);
            let mut sum = 0.0;
            for (i, p) in ranked.iter().enumerate() {
                sum += p;
                let e = y - sum / (i + 1) as f64;
                self.sse[i] += weight * e * e;
            }
            let mut best = 0;
            for i in 1..self.sse.len() {
                if self.sse[i] < self.sse[best] {
                    best = i;
                }
            }
            self.k_best = best + 1;
        }
        self.forest.learn(x, y, weight);
    }

    fn predict(&self, x: &[f64]) -> f64 {
        let ranked = self.ranked(x);
        let k = self.k_best.min(ranked.len());
        ranked[..k].iter().sum::<f64>() / k as f64
    }

    fn reset(&mut self) {
        *self = Self::new(self.schema.clone(), self.cfg.clone()).expect("configuration was validated");
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.forest.model_bytes() + self.sse.capacity() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fimtdd::FimtddConfig;
    use crate::schema::FeatureKind;

    fn schema(m: usize) -> Arc<Schema> {
        Arc::new(Schema::regression(vec![FeatureKind::Numeric; m]).unwrap())
    }

    fn small(n_trees: usize, self_optimising: bool, k: usize) -> SoknlConfig {
        SoknlConfig {
            forest: ArfRegConfig {
                n_trees,
                tree: FimtddConfig { grace_period: 50, split_confidence: 0.01, ..FimtddConfig::default() },
                ..ArfRegConfig::default()
            },
            self_optimising,
            k,
        }
    }

    /// With k = n_trees the prediction is the forest's mean.
    #[test]
    fn k_equal_to_the_ensemble_is_the_forest_mean() {
        let mut m = Soknl::new(schema(3), small(7, false, 7)).unwrap();
        let mut r = crate::rng::Rng::new(3);
        for _ in 0..2000 {
            let x = [r.next_f64(), r.next_f64(), r.next_f64()];
            let y = 10.0 * x[0] + if x[1] > 0.5 { 5.0 } else { 0.0 };
            m.learn(&x, y, 1.0);
        }
        for _ in 0..50 {
            let x = [r.next_f64(), r.next_f64(), r.next_f64()];
            let a = m.predict(&x);
            let b = m.forest().predict(&x);
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
    }

    /// The chosen k is the arg-min of the accumulated squared errors.
    #[test]
    fn k_is_the_argmin_of_the_squared_errors() {
        let mut m = Soknl::new(schema(4), small(10, true, 10)).unwrap();
        assert_eq!(m.k(), 1);
        let mut r = crate::rng::Rng::new(5);
        for _ in 0..3000 {
            let x = [r.next_f64(), r.next_f64(), r.next_f64(), r.next_f64()];
            let y = (x[0] * 6.0).sin() * 3.0 + x[1] * x[2] * 4.0;
            m.learn(&x, y, 1.0);
        }
        let sse = m.sse();
        let best = sse.iter().enumerate().fold(0, |b, (i, &v)| if v < sse[b] { i } else { b });
        assert_eq!(m.k(), best + 1);
        assert!(sse.iter().all(|&v| v > 0.0));
    }
}
