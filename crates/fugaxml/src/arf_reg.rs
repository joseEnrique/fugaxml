//! Adaptive Random Forest for regression (Gomes, Barddal, Ferreira & Bifet,
//! "Adaptive random forests for data stream regression", ESANN 2018).
//!
//! An ensemble of [`ArfFimtdd`] trees (FIMT-DD regression trees whose leaves
//! observe a random subset of the attributes). Each tree is trained on every
//! instance with a Poisson(λ) weight (online bagging) and has two ADWIN
//! detectors: a warning starts a background tree, a drift replaces the tree
//! by its background tree (or resets it). The prediction is the mean of the
//! trees.
//!
//! The detectors receive the absolute error of the prediction made before
//! learning, in units of three standard deviations of the target and capped
//! at 1, and every tree (and every replacement tree) has its own random
//! generator.

use std::sync::Arc;

use crate::drift::{AdwinChangeDetector, DriftDetector};
use crate::ensemble::MaxFeatures;
use crate::error::{Error, Result};
use crate::fimtdd::{ArfFimtdd, FimtddConfig};
use crate::regression::Regressor;
use crate::rng::Rng;
use crate::schema::Schema;

/// Parameters of [`AdaptiveRandomForestRegressor`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArfRegConfig {
    /// Number of trees in the forest (default 100); must be at least 1.
    pub n_trees: usize,
    /// Attributes observed by each leaf.
    pub max_features: MaxFeatures,
    /// Poisson parameter of the online bootstrap.
    pub lambda: f64,
    /// ADWIN delta of the drift detector (tree replacement).
    pub drift_delta: f64,
    /// ADWIN delta of the warning detector (background tree start).
    pub warning_delta: f64,
    /// Disable to turn the forest into one without adaptation.
    pub drift_detection: bool,
    /// Disable to reset trees on drift instead of swapping in a background tree.
    pub background_learner: bool,
    /// Parameters of the trees; `seed` is set by the forest and
    /// `regression_tree` is always on.
    pub tree: FimtddConfig,
    /// Seed from which the random generator of every tree is derived (default 1).
    pub seed: u64,
}

impl Default for ArfRegConfig {
    /// CapyMOA's defaults: 100 trees with grace period 50 and split
    /// confidence 0.01, 60 % of the attributes, λ = 6, ADWIN 0.001 / 0.01.
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_features: MaxFeatures::Fraction(0.6),
            lambda: 6.0,
            drift_delta: 1e-3,
            warning_delta: 1e-2,
            drift_detection: true,
            background_learner: true,
            tree: FimtddConfig { grace_period: 50, split_confidence: 0.01, ..FimtddConfig::default() },
            seed: 1,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Member {
    tree: ArfFimtdd,
    background: Option<Box<ArfFimtdd>>,
    drift: Option<AdwinChangeDetector>,
    warning: Option<AdwinChangeDetector>,
    rng: Rng,
    n_drifts: u64,
    n_warnings: u64,
}

/// Adaptive Random Forest regressor. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveRandomForestRegressor {
    schema: Arc<Schema>,
    cfg: ArfRegConfig,
    subspace_size: usize,
    members: Vec<Member>,
}

impl AdaptiveRandomForestRegressor {
    /// Builds the forest for `schema`; fails when `n_trees` is 0, `lambda` is not
    /// positive and finite or the `max_features` fraction is outside `(0, 1]`.
    pub fn new(schema: Arc<Schema>, cfg: ArfRegConfig) -> Result<Self> {
        if cfg.n_trees == 0 {
            return Err(Error::InvalidConfig("n_trees must be >= 1".into()));
        }
        if !(cfg.lambda > 0.0 && cfg.lambda.is_finite()) {
            return Err(Error::InvalidConfig(format!("lambda must be > 0, got {}", cfg.lambda)));
        }
        let m = schema.n_features();
        let subspace_size = match cfg.max_features {
            MaxFeatures::Sqrt => (m as f64).sqrt().round() as usize + 1,
            MaxFeatures::Fraction(f) => {
                if !(f > 0.0 && f <= 1.0) {
                    return Err(Error::InvalidConfig(format!("max_features fraction must be in (0, 1], got {f}")));
                }
                (m as f64 * f).round() as usize
            }
            MaxFeatures::Fixed(n) => n,
            MaxFeatures::All => m,
        }
        .clamp(1, m);
        let use_drift = cfg.drift_detection;
        let use_warning = use_drift && cfg.background_learner;
        let mut members = Vec::with_capacity(cfg.n_trees);
        for i in 0..cfg.n_trees {
            let mut rng = Rng::derive(cfg.seed, i as u64);
            let seed = rng.next_u64();
            let tree_cfg = FimtddConfig { seed, ..cfg.tree.clone() };
            members.push(Member {
                tree: ArfFimtdd::new(schema.clone(), tree_cfg, subspace_size)?,
                background: None,
                drift: if use_drift { Some(AdwinChangeDetector::new(cfg.drift_delta)?) } else { None },
                warning: if use_warning { Some(AdwinChangeDetector::new(cfg.warning_delta)?) } else { None },
                rng,
                n_drifts: 0,
                n_warnings: 0,
            });
        }
        Ok(Self { schema, cfg, subspace_size, members })
    }

    /// Configuration the forest was built with.
    pub fn config(&self) -> &ArfRegConfig {
        &self.cfg
    }

    /// Attributes observed by each leaf.
    pub fn subspace_size(&self) -> usize {
        self.subspace_size
    }

    /// Makes every tree (and every future background or replacement tree)
    /// keep leaf centroids; used by [`crate::Soknl`].
    pub(crate) fn keep_centroids(&mut self) {
        for m in &mut self.members {
            m.tree.keep_centroids();
        }
    }

    /// The current (foreground) trees.
    pub(crate) fn trees(&self) -> impl Iterator<Item = &ArfFimtdd> {
        self.members.iter().map(|m| &m.tree)
    }

    /// Total number of drifts (tree replacements) and warnings so far.
    pub fn n_drifts_and_warnings(&self) -> (u64, u64) {
        self.members.iter().fold((0, 0), |(d, w), m| (d + m.n_drifts, w + m.n_warnings))
    }
}

impl Member {
    fn learn(&mut self, cfg: &ArfRegConfig, x: &[f64], y: f64, weight: f64) {
        let before = if self.drift.is_none() { 0.0 } else { self.tree.predict(x) };
        let k = self.rng.poisson(cfg.lambda);
        if k == 0 {
            return;
        }
        let w = k as f64 * weight;
        self.tree.learn(x, y, w);
        if let Some(b) = self.background.as_mut() {
            b.learn(x, y, w);
        }
        let Some(drift) = self.drift.as_mut() else { return };
        let signal = self.tree.normalised_error(y, before).min(1.0);
        if let Some(warning) = self.warning.as_mut() {
            if warning.update(signal) {
                self.n_warnings += 1;
                let mut b = Box::new(self.tree.clone());
                let seed = self.rng.next_u64();
                b.reset_with_seed(seed);
                self.background = Some(b);
                *warning = AdwinChangeDetector::new(cfg.warning_delta).expect("validated");
            }
        }
        if drift.update(signal) {
            self.n_drifts += 1;
            match self.background.take() {
                Some(b) => self.tree = *b,
                None => {
                    let seed = self.rng.next_u64();
                    self.tree.reset_with_seed(seed);
                }
            }
            *drift = AdwinChangeDetector::new(cfg.drift_delta).expect("validated");
            if let Some(w) = self.warning.as_mut() {
                *w = AdwinChangeDetector::new(cfg.warning_delta).expect("validated");
            }
        }
    }
}

impl Regressor for AdaptiveRandomForestRegressor {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        for m in &mut self.members {
            m.learn(&self.cfg, x, y, weight);
        }
    }

    fn predict(&self, x: &[f64]) -> f64 {
        self.members.iter().map(|m| m.tree.predict(x)).sum::<f64>() / self.members.len() as f64
    }

    fn reset(&mut self) {
        *self = Self::new(self.schema.clone(), self.cfg.clone()).expect("configuration was validated");
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .members
                .iter()
                .map(|m| {
                    std::mem::size_of::<Member>()
                        + m.tree.model_bytes()
                        + m.background.as_ref().map_or(0, |b| b.model_bytes())
                        + m.drift.as_ref().map_or(0, |d| d.bytes())
                        + m.warning.as_ref().map_or(0, |d| d.bytes())
                })
                .sum::<usize>()
    }
}
