//! Shrub Ensembles for regression (Buschjäger, Hess & Morik, "Shrub
//! Ensembles for Online Classification", AAAI 2022).
//!
//! Ported from CapyMOA's own Python (`capymoa/classifier/_shrubs_ensemble.py`
//! and `capymoa/regressor/_shrubs_regressor.py`, BSD-3-Clause, CapyMOA
//! developers), with scikit-learn's CART replaced by [`crate::cart`].
//!
//! Every instance enters a sliding window of `batch_size` instances; a new
//! CART tree, grown to purity, is fitted on the window and enters the
//! ensemble with weight 0. Then `burnin_steps + 1` steps of gradient descent
//! on the mean squared error of the weighted sum of the trees over the
//! window update the weights (plus the optional penalties: `l_tree_reg` ×
//! number of nodes, L2), a proximal step applies the ensemble regulariser
//! (hard-L0 keeps the `l_ensemble_reg` largest weights; L0 and L1 are
//! thresholds), the non-zero weights are projected onto the probability
//! simplex (`normalize_weights`) and the trees with weight 0 are dropped.
//! The prediction is the weighted sum of the trees (0 before any tree).
//!
//! **Scale.** The algorithm comes from classification, where the outputs
//! are probabilities in [0, 1] and the adaptive step `1 / (trees + 1)` is
//! sized for them. Here the weights are optimised on targets mapped onto
//! [0, 1] with the smallest and largest target seen so far (the trees keep
//! the original units); without it the steps grow with the square of the
//! target's scale, one tree takes all the weight after each projection, and
//! on targets in the hundreds the weights overflow (measured, see
//! `docs/DECISIONS.md`). This is our change; CapyMOA uses the raw targets.
//!
//! Defects of CapyMOA 0.15.1 that are not reproduced (measured effects in
//! `docs/DECISIONS.md`):
//! * the window stores the targets as `int32`, so every regression target is
//!   truncated towards zero before the trees see it;
//! * the window is taken as full one instance early, so one fit includes a
//!   row of zeros;
//! * `l_tree_reg != 0` raises an error for regression (the node counts are
//!   taken only from classification trees) — here it penalises every tree;
//! * `update_leaves=True` does nothing for regression — here every leaf
//!   moves by the step size times the mean gradient of the window
//!   instances it holds, and the tree outputs are recomputed afterwards;
//! * trees with a negative weight are dropped when `normalize_weights` is
//!   off (its comment says "non-zero"); here only zero weights are dropped.
//!
//! Ties between equally good cuts are broken by a random order of the
//! attributes (as scikit-learn's splitter does); every tree draws its own
//! seed from the learner's generator (`seed`, CapyMOA's `random_state` 1234),
//! whereas CapyMOA clones the same `random_state` into every tree.
//!
//! Instance weights: an instance with weight > 0 is learnt once, like in
//! CapyMOA (which ignores the weight).

use std::sync::Arc;

use crate::cart::{CartConfig, CartTree};
use crate::error::{Error, Result};
use crate::regression::Regressor;
use crate::rng::Rng;
use crate::schema::Schema;

/// Ensemble regulariser applied by the proximal step.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EnsembleRegularizer {
    /// Keep the `l_ensemble_reg` largest weights.
    HardL0,
    /// Zero the weights below `sqrt(2 l step)` in absolute value.
    L0,
    /// Soft threshold by `l step`.
    L1,
    /// No proximal step: the weights stay as gradient descent left them.
    None,
}

/// Shrubs parameters. Defaults equal CapyMOA's; the module documentation describes each step.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShrubsConfig {
    /// `None`: adaptive, `1 / (number of trees + 1)`.
    pub step_size: Option<f64>,
    /// Regulariser the proximal step applies to the tree weights (default hard-L0).
    pub ensemble_regularizer: EnsembleRegularizer,
    /// Strength of the ensemble regulariser: the number of trees kept with hard-L0 (default
    /// 32), the `l` of the threshold with L0 and L1; unused with `None`.
    pub l_ensemble_reg: f64,
    /// Strength of the L2 penalty on the tree weights (default 0: none).
    pub l_l2_reg: f64,
    /// Penalty on the weight of a tree per node it has (default 0: none; must be >= 0).
    pub l_tree_reg: f64,
    /// Project the non-zero weights onto the probability simplex after every instance.
    pub normalize_weights: bool,
    /// Extra gradient-descent steps per instance: `burnin_steps + 1` are run (default 5).
    pub burnin_steps: usize,
    /// Also move the leaf values of the trees along the gradient at every step.
    pub update_leaves: bool,
    /// Length of the sliding window.
    pub batch_size: usize,
    /// Parameters of the CART trees fitted on the window.
    pub tree: CartConfig,
    /// Seeds the random order in which every tree visits the attributes
    /// (it decides between equally good cuts).
    pub seed: u64,
}

impl Default for ShrubsConfig {
    /// CapyMOA's defaults.
    fn default() -> Self {
        Self {
            step_size: None,
            ensemble_regularizer: EnsembleRegularizer::HardL0,
            l_ensemble_reg: 32.0,
            l_l2_reg: 0.0,
            l_tree_reg: 0.0,
            normalize_weights: true,
            burnin_steps: 5,
            update_leaves: false,
            batch_size: 32,
            tree: CartConfig::default(),
            seed: 1234,
        }
    }
}

/// Shrubs regressor. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShrubsRegressor {
    schema: Arc<Schema>,
    cfg: ShrubsConfig,
    buf_x: Vec<f64>,
    buf_y: Vec<f64>,
    next: usize,
    filled: usize,
    trees: Vec<CartTree>,
    weights: Vec<f64>,
    rng: Rng,
    /// Smallest and largest target seen (the [0, 1] scale of the weights).
    y_min: f64,
    y_max: f64,
}

/// Euclidean projection onto the probability simplex (Wang &
/// Carreira-Perpiñán 2013), as CapyMOA's `to_prob_simplex`.
fn to_prob_simplex(x: &mut [f64]) {
    if x.is_empty() {
        return;
    }
    let mut u = x.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let (mut l, mut sum) = (0.0, 0.0);
    for (i, &ui) in u.iter().enumerate() {
        sum += ui;
        let tmp = (1.0 - sum) / (i as f64 + 1.0);
        if ui + tmp > 0.0 {
            l = tmp;
        }
    }
    for v in x.iter_mut() {
        *v = (*v + l).max(0.0);
    }
}

impl ShrubsRegressor {
    /// Untrained ensemble; fails when `cfg` is invalid.
    pub fn new(schema: Arc<Schema>, cfg: ShrubsConfig) -> Result<Self> {
        if cfg.batch_size == 0 {
            return Err(Error::InvalidConfig("batch_size must be >= 1".into()));
        }
        if cfg.l_tree_reg < 0.0 {
            return Err(Error::InvalidConfig("l_tree_reg must be >= 0".into()));
        }
        if cfg.ensemble_regularizer == EnsembleRegularizer::HardL0 && !(cfg.l_ensemble_reg >= 1.0) {
            return Err(Error::InvalidConfig("with hard-L0, l_ensemble_reg is the number of trees and must be >= 1".into()));
        }
        if cfg.step_size.is_some_and(|s| !(s > 0.0 && s.is_finite())) {
            return Err(Error::InvalidConfig("step_size must be > 0".into()));
        }
        let nf = schema.n_features();
        let cfg_seed = cfg.seed;
        Ok(Self {
            buf_x: vec![0.0; cfg.batch_size * nf],
            buf_y: vec![0.0; cfg.batch_size],
            schema,
            cfg,
            next: 0,
            filled: 0,
            trees: Vec::new(),
            weights: Vec::new(),
            rng: Rng::new(cfg_seed),
            y_min: f64::INFINITY,
            y_max: f64::NEG_INFINITY,
        })
    }

    /// The parameters the ensemble was built with.
    pub fn config(&self) -> &ShrubsConfig {
        &self.cfg
    }

    /// Trees in the ensemble and their weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Trees currently in the ensemble, in the order of `weights`.
    pub fn trees(&self) -> &[CartTree] {
        &self.trees
    }

    /// Offset and range that map the targets seen so far onto [0, 1].
    /// While all targets are equal they are mapped to 1 (with 0, the output
    /// of a constant tree would get no gradient).
    fn scale(&self) -> (f64, f64) {
        if !self.y_min.is_finite() {
            return (0.0, 1.0);
        }
        let r = self.y_max - self.y_min;
        if r > 0.0 {
            (self.y_min, r)
        } else {
            (self.y_min - 1.0, 1.0)
        }
    }
}

impl Regressor for ShrubsRegressor {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let nf = self.schema.n_features();
        let b = self.cfg.batch_size;
        self.buf_x[self.next * nf..(self.next + 1) * nf].copy_from_slice(x);
        self.buf_y[self.next] = y;
        self.next = (self.next + 1) % b;
        self.filled = (self.filled + 1).min(b);
        let n = self.filled;
        let (data, target) = (&self.buf_x[..n * nf], &self.buf_y[..n]);
        self.y_min = self.y_min.min(y);
        self.y_max = self.y_max.max(y);
        let (lo, range) = self.scale();
        let tn: Vec<f64> = target.iter().map(|v| (v - lo) / range).collect();

        self.trees.push(CartTree::fit_regression(data, nf, target, &self.cfg.tree, Some(self.rng.next_u64())));
        self.weights.push(0.0);
        let step = self.cfg.step_size.unwrap_or(1.0 / (self.trees.len() as f64 + 1.0));

        let rows = |i: usize| &data[i * nf..(i + 1) * nf];
        // preds[j * n + i]: tree j on window row i, on the [0, 1] scale.
        let mut preds: Vec<f64> =
            self.trees.iter().flat_map(|t| (0..n).map(move |i| (t.predict(rows(i)) - lo) / range)).collect();
        let m = self.trees.len();
        let mut deriv = vec![0.0; n];
        for _ in 0..=self.cfg.burnin_steps {
            for (i, d) in deriv.iter_mut().enumerate() {
                let out: f64 = (0..m).map(|j| self.weights[j] * preds[j * n + i]).sum();
                *d = 2.0 * (out - tn[i]);
            }
            for j in 0..m {
                let dir = (0..n).map(|i| preds[j * n + i] * deriv[i]).sum::<f64>() / n as f64;
                let node = self.cfg.l_tree_reg * self.trees[j].node_count() as f64;
                let w = self.weights[j];
                self.weights[j] = w - step * dir - step * node - step * self.cfg.l_l2_reg * 2.0 * w;
            }
            if self.cfg.update_leaves {
                for j in 0..m {
                    let w = self.weights[j];
                    let leaves: Vec<usize> = (0..n).map(|i| self.trees[j].apply(rows(i))).collect();
                    for (i, &leaf) in leaves.iter().enumerate() {
                        self.trees[j].node_values_mut(leaf)[0] -= range * step * w * deriv[i] / n as f64;
                    }
                    for i in 0..n {
                        preds[j * n + i] = (self.trees[j].predict(rows(i)) - lo) / range;
                    }
                }
            }
        }

        let w = &mut self.weights;
        match self.cfg.ensemble_regularizer {
            EnsembleRegularizer::L0 => {
                let thr = (2.0 * self.cfg.l_ensemble_reg * step).sqrt();
                w.iter_mut().filter(|v| v.abs() < thr).for_each(|v| *v = 0.0);
            }
            EnsembleRegularizer::L1 => {
                let t = step * self.cfg.l_ensemble_reg;
                w.iter_mut().for_each(|v| *v = v.signum() * (v.abs() - t).max(0.0));
            }
            EnsembleRegularizer::HardL0 => {
                let k = self.cfg.l_ensemble_reg as usize;
                if w.len() > k {
                    let mut order: Vec<usize> = (0..w.len()).collect();
                    // Ascending and stable: among equal weights the later trees are kept.
                    order.sort_by(|&a, &b| w[a].total_cmp(&w[b]));
                    for &i in &order[..w.len() - k] {
                        w[i] = 0.0;
                    }
                }
            }
            EnsembleRegularizer::None => {}
        }
        if self.cfg.normalize_weights {
            let nz: Vec<usize> = (0..w.len()).filter(|&i| w[i] != 0.0).collect();
            let mut v: Vec<f64> = nz.iter().map(|&i| w[i]).collect();
            to_prob_simplex(&mut v);
            for (&i, vi) in nz.iter().zip(v) {
                w[i] = vi;
            }
        }
        let mut keep = w.iter().map(|&v| v != 0.0);
        self.trees.retain(|_| keep.next().unwrap());
        self.weights.retain(|&v| v != 0.0);
    }

    /// `lo + range * sum_j w_j (p_j - lo) / range`; with normalised weights
    /// (sum 1) simply the weighted sum of the trees.
    fn predict(&self, x: &[f64]) -> f64 {
        if self.trees.is_empty() {
            return 0.0;
        }
        let (lo, _) = self.scale();
        let sum_w: f64 = self.weights.iter().sum();
        self.trees.iter().zip(&self.weights).map(|(t, w)| w * t.predict(x)).sum::<f64>() + lo * (1.0 - sum_w)
    }

    fn reset(&mut self) {
        *self = Self::new(self.schema.clone(), self.cfg.clone()).expect("configuration was validated");
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buf_x.capacity() * 8
            + self.buf_y.capacity() * 8
            + self.weights.capacity() * 8
            + self.trees.iter().map(CartTree::bytes).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::FeatureKind;

    #[test]
    fn simplex_projection() {
        let mut v = vec![0.5, 0.5];
        to_prob_simplex(&mut v);
        assert_eq!(v, vec![0.5, 0.5]);
        let mut v = vec![2.0, 0.0, -1.0];
        to_prob_simplex(&mut v);
        assert_eq!(v, vec![1.0, 0.0, 0.0]);
        let mut v = vec![0.3, 0.2];
        to_prob_simplex(&mut v);
        assert!((v[0] - 0.55).abs() < 1e-12 && (v[1] - 0.45).abs() < 1e-12);
    }

    #[test]
    fn keeps_at_most_k_trees_with_weights_on_the_simplex() {
        let schema = Arc::new(Schema::regression(vec![FeatureKind::Numeric; 2]).unwrap());
        let mut m = ShrubsRegressor::new(schema, ShrubsConfig { l_ensemble_reg: 8.0, ..ShrubsConfig::default() }).unwrap();
        assert_eq!(m.predict(&[0.0, 0.0]), 0.0);
        // One instance: one constant tree with weight 1.
        m.learn(&[0.3, 0.4], 2.5, 1.0);
        assert_eq!((m.trees().len(), m.weights()[0], m.predict(&[0.9, 0.9])), (1, 1.0, 2.5));
        let mut r = crate::rng::Rng::new(1);
        for _ in 0..2000 {
            let x = [r.next_f64(), r.next_f64()];
            let y = if x[0] > 0.5 { 10.5 } else { -3.25 };
            m.learn(&x, y, 1.0);
            assert!(!m.trees().is_empty() && m.trees().len() <= 8);
            let s: f64 = m.weights().iter().sum();
            assert!((s - 1.0).abs() < 1e-9, "weights sum to {s}");
            assert!(m.weights().iter().all(|&w| w > 0.0));
        }
    }
}
