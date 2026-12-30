//! Regression: common interface, baselines, sliding-window kNN, linear
//! models trained by SGD, and prequential metrics.
//!
//! Targets are `f64`. Feature schemas are built with
//! [`Schema::regression`], which has no classes.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::schema::{FeatureKind, Schema};

/// Incremental regressor. The per-sample methods do not validate their
/// input (see [`crate::Classifier`] for the contract).
pub trait Regressor: Send {
    /// Schema of the features the model was built for.
    fn schema(&self) -> &Schema;
    /// Updates the model with one weighted instance.
    fn learn(&mut self, x: &[f64], y: f64, weight: f64);
    /// Predicted target; `0.0` before any training.
    fn predict(&self, x: &[f64]) -> f64;
    /// Forgets everything learned; configuration is kept.
    fn reset(&mut self);
    /// Approximate bytes used by the model.
    fn model_bytes(&self) -> usize;

    /// Prequential pass over a block: predicts each row, writes the
    /// prediction into `preds_out`, then learns the row.
    fn prequential_block(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, preds_out: &mut [f64]) {
        let nf = self.schema().n_features();
        for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
            preds_out[i] = self.predict(x);
            self.learn(x, y, weights.map_or(1.0, |w| w[i]));
        }
    }
}

/// Predicts the mean of the targets seen so far.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TargetMean {
    schema: Arc<Schema>,
    sum: f64,
    weight: f64,
    /// 1 = plain mean; below 1, older targets are discounted.
    fading: f64,
}

impl TargetMean {
    /// Plain mean of all the targets (no fading).
    pub fn new(schema: Arc<Schema>) -> Self {
        Self { schema, sum: 0.0, weight: 0.0, fading: 1.0 }
    }

    /// Fading mean: before each update the accumulated sum and weight are
    /// multiplied by `factor` (MOA `FadingTargetMean`, default 0.99).
    pub fn fading(schema: Arc<Schema>, factor: f64) -> Result<Self> {
        if !(factor > 0.0 && factor <= 1.0) {
            return Err(Error::InvalidConfig(format!("fading factor must be in (0, 1], got {factor}")));
        }
        Ok(Self { schema, sum: 0.0, weight: 0.0, fading: factor })
    }
}

impl Regressor for TargetMean {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, _x: &[f64], y: f64, weight: f64) {
        if weight > 0.0 {
            self.sum = self.sum * self.fading + y * weight;
            self.weight = self.weight * self.fading + weight;
        }
    }

    fn predict(&self, _x: &[f64]) -> f64 {
        if self.weight > 0.0 {
            self.sum / self.weight
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        self.sum = 0.0;
        self.weight = 0.0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

/// Predicts the previous target (0 before any data).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NoChangeRegressor {
    schema: Arc<Schema>,
    last: f64,
}

impl NoChangeRegressor {
    /// Predicts 0 until the first target arrives.
    pub fn new(schema: Arc<Schema>) -> Self {
        Self { schema, last: 0.0 }
    }
}

impl Regressor for NoChangeRegressor {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, _x: &[f64], y: f64, weight: f64) {
        if weight > 0.0 {
            self.last = y;
        }
    }

    fn predict(&self, _x: &[f64]) -> f64 {
        self.last
    }

    fn reset(&mut self) {
        self.last = 0.0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

/// kNN regression over a sliding window: the mean (or median) target of the
/// `k` nearest stored instances. Same distance as [`crate::Knn`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct KnnRegressor {
    schema: Arc<Schema>,
    k: usize,
    window_size: usize,
    median: bool,
    xs: Vec<f64>,
    ys: Vec<f64>,
    head: usize,
    /// As in [`crate::Knn`]: the range of each feature in the window, kept by `learn`. Not saved.
    #[serde(skip)]
    ranges: Vec<(f64, f64)>,
}

impl KnnRegressor {
    /// `k` neighbours among the last `window_size` instances; `median = true` predicts
    /// the median of their targets instead of the mean. Both sizes must be at least 1.
    pub fn new(schema: Arc<Schema>, k: usize, window_size: usize, median: bool) -> Result<Self> {
        if k == 0 || window_size == 0 {
            return Err(Error::InvalidConfig("k and window_size must be >= 1".into()));
        }
        Ok(Self { schema, k, window_size, median, xs: Vec::new(), ys: Vec::new(), head: 0, ranges: Vec::new() })
    }

    /// Number of instances currently stored in the window.
    pub fn len(&self) -> usize {
        self.ys.len()
    }

    /// Whether the window holds no instance yet.
    pub fn is_empty(&self) -> bool {
        self.ys.is_empty()
    }
}

impl Regressor for KnnRegressor {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let nf = self.schema.n_features();
        if self.ys.len() < self.window_size {
            self.xs.extend_from_slice(x);
            self.ys.push(y);
            crate::knn::update_ranges(&mut self.ranges, &self.xs, nf, None, x);
        } else {
            let row = self.head * nf..(self.head + 1) * nf;
            let old = self.xs[row.clone()].to_vec();
            self.xs[row].copy_from_slice(x);
            self.ys[self.head] = y;
            self.head = (self.head + 1) % self.window_size;
            crate::knn::update_ranges(&mut self.ranges, &self.xs, nf, Some(&old), x);
        }
    }

    fn predict(&self, x: &[f64]) -> f64 {
        let n = self.ys.len();
        if n == 0 {
            return 0.0;
        }
        let nf = self.schema.n_features();
        let mut scale = vec![0.0f64; nf];
        for (f, s) in scale.iter_mut().enumerate() {
            if let FeatureKind::Numeric = self.schema.kind(f) {
                let (lo, hi) = if self.ranges.len() == nf { self.ranges[f] } else { crate::knn::scan_range(&self.xs, nf, f) };
                *s = if hi > lo { 1.0 / (hi - lo) } else { 0.0 };
            }
        }
        let mut dist: Vec<(f64, u32)> = (0..n)
            .map(|age| {
                let row = if n < self.window_size { age } else { (self.head + age) % self.window_size };
                let r = &self.xs[row * nf..(row + 1) * nf];
                let mut d = 0.0;
                for f in 0..nf {
                    let (a, b) = (x[f], r[f]);
                    let diff = if a.is_nan() || b.is_nan() {
                        1.0
                    } else if scale[f] > 0.0 {
                        (a - b) * scale[f]
                    } else if let FeatureKind::Categorical(_) = self.schema.kind(f) {
                        (a != b) as u8 as f64
                    } else {
                        0.0
                    };
                    d += diff * diff;
                }
                (d, row as u32)
            })
            .collect();
        let k = self.k.min(n);
        if k < n {
            dist.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            dist.truncate(k);
        }
        let mut targets: Vec<f64> = dist.iter().map(|(_, row)| self.ys[*row as usize]).collect();
        if self.median {
            targets.sort_by(f64::total_cmp);
            let m = targets.len() / 2;
            if targets.len() % 2 == 1 {
                targets[m]
            } else {
                (targets[m - 1] + targets[m]) / 2.0
            }
        } else {
            targets.iter().sum::<f64>() / targets.len() as f64
        }
    }

    fn reset(&mut self) {
        self.xs.clear();
        self.ys.clear();
        self.head = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.xs.capacity() + self.ys.capacity()) * 8
    }
}

/// Loss whose gradient drives the SGD update of a `LinearRegressor`, for a target `y`
/// and a prediction `p`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RegressionLoss {
    /// `(y - p)² / 2`.
    SquaredError,
    /// Quadratic up to `epsilon`, linear beyond.
    Huber,
    /// `max(0, |y - p| - epsilon)`.
    EpsilonInsensitive,
    /// `max(0, |y - p| - epsilon)²`.
    SquaredEpsilonInsensitive,
}

impl RegressionLoss {
    #[inline]
    fn gradient(self, y: f64, p: f64, epsilon: f64) -> f64 {
        match self {
            RegressionLoss::SquaredError => p - y,
            RegressionLoss::Huber => {
                let r = p - y;
                if r.abs() <= epsilon {
                    r
                } else if r > 0.0 {
                    epsilon
                } else {
                    -epsilon
                }
            }
            RegressionLoss::EpsilonInsensitive => {
                if y - p > epsilon {
                    -1.0
                } else if p - y > epsilon {
                    1.0
                } else {
                    0.0
                }
            }
            RegressionLoss::SquaredEpsilonInsensitive => {
                let z = y - p;
                if z > epsilon {
                    -2.0 * (z - epsilon)
                } else if z < -epsilon {
                    2.0 * (-z - epsilon)
                } else {
                    0.0
                }
            }
        }
    }
}

/// Configuration of a `LinearRegressor`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinearRegressorConfig {
    /// Loss of the SGD update. The Passive-Aggressive rules ignore it and use the
    /// epsilon-insensitive loss.
    pub loss: RegressionLoss,
    /// Threshold of the Huber and epsilon-insensitive losses and of the
    /// Passive-Aggressive rules; the squared error does not use it.
    pub epsilon: f64,
    /// L2 regularisation strength; 0 disables it. Also sets the `Optimal` schedule.
    pub alpha: f64,
    /// Apply the L2 penalty (`false` = scikit-learn's `penalty=None`).
    pub l2: bool,
    /// Learning-rate schedule, or the Passive-Aggressive rule to use instead of SGD.
    pub learning_rate: crate::linear::LearningRate,
    /// Initial / constant learning rate, or the maximum step of the PA rules.
    pub eta0: f64,
    /// Learn an intercept; `false` keeps it at 0.
    pub fit_intercept: bool,
}

impl LinearRegressorConfig {
    /// scikit-learn's `SGDRegressor` defaults: squared error, L2 with
    /// `alpha = 1e-4`, `eta = 0.01 / t^0.25`.
    pub fn sgd() -> Self {
        Self {
            loss: RegressionLoss::SquaredError,
            epsilon: 0.1,
            alpha: 1e-4,
            l2: true,
            learning_rate: crate::linear::LearningRate::InvScaling { power_t: 0.25 },
            eta0: 0.01,
            fit_intercept: true,
        }
    }

    /// Passive-Aggressive regression (PA-I, maximum step 1, epsilon 0.1).
    pub fn passive_aggressive() -> Self {
        Self {
            loss: RegressionLoss::EpsilonInsensitive,
            epsilon: 0.1,
            alpha: 1.0,
            l2: false,
            learning_rate: crate::linear::LearningRate::PassiveAggressive1,
            eta0: 1.0,
            fit_intercept: true,
        }
    }
}

/// Linear regression trained by SGD, one instance at a time, with the
/// update rule of scikit-learn's `SGDRegressor.partial_fit` (what CapyMOA's
/// `SGDRegressor` and `PassiveAggressiveRegressor` wrap). Features are used
/// as given; a missing value counts as 0.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LinearRegressor {
    schema: Arc<Schema>,
    cfg: LinearRegressorConfig,
    /// Stored divided by `scale` (see [`crate::LinearClassifier`]).
    coef: Vec<f64>,
    scale: f64,
    intercept: f64,
    t: f64,
    optimal_init: f64,
}

impl LinearRegressor {
    /// Builds an untrained regressor. Fails if `alpha` or `epsilon` is negative, if
    /// `eta0` is not positive (unless the schedule is `Optimal`), or if `Optimal` is
    /// used with `alpha = 0`.
    pub fn new(schema: Arc<Schema>, cfg: LinearRegressorConfig) -> Result<Self> {
        use crate::linear::LearningRate;
        if !(cfg.alpha >= 0.0 && cfg.alpha.is_finite()) || !(cfg.epsilon >= 0.0) {
            return Err(Error::InvalidConfig("alpha and epsilon must be >= 0".into()));
        }
        if cfg.learning_rate != LearningRate::Optimal && !(cfg.eta0 > 0.0 && cfg.eta0.is_finite()) {
            return Err(Error::InvalidConfig(format!("eta0 must be > 0, got {}", cfg.eta0)));
        }
        if cfg.learning_rate == LearningRate::Optimal && !(cfg.alpha > 0.0) {
            return Err(Error::InvalidConfig("the optimal learning rate needs alpha > 0".into()));
        }
        let optimal_init = if cfg.alpha > 0.0 {
            let typw = (1.0 / cfg.alpha.sqrt()).sqrt();
            let eta0 = typw / cfg.loss.gradient(1.0, -typw, cfg.epsilon).max(1.0);
            1.0 / (eta0 * cfg.alpha)
        } else {
            0.0
        };
        let nf = schema.n_features();
        Ok(Self { schema, cfg, coef: vec![0.0; nf], scale: 1.0, intercept: 0.0, t: 1.0, optimal_init })
    }

    /// Weights of the model, one per feature.
    pub fn coef(&self) -> Vec<f64> {
        self.coef.iter().map(|w| w * self.scale).collect()
    }

    /// Intercept of the model (0 when `fit_intercept` is off).
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl Regressor for LinearRegressor {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        use crate::linear::LearningRate;
        if !(weight > 0.0) {
            return;
        }
        let cfg = &self.cfg;
        let p = self.predict(x);
        let eta = match cfg.learning_rate {
            LearningRate::Optimal => 1.0 / (cfg.alpha * (self.optimal_init + self.t - 1.0)),
            LearningRate::InvScaling { power_t } => cfg.eta0 / self.t.powf(power_t),
            _ => cfg.eta0,
        };
        let update = match cfg.learning_rate {
            LearningRate::PassiveAggressive1 | LearningRate::PassiveAggressive2 => {
                let sq_norm: f64 = x.iter().filter(|v| !v.is_nan()).map(|v| v * v).sum();
                if sq_norm == 0.0 {
                    return;
                }
                let loss = ((y - p).abs() - cfg.epsilon).max(0.0);
                let step = if cfg.learning_rate == LearningRate::PassiveAggressive1 {
                    cfg.eta0.min(loss / sq_norm)
                } else {
                    loss / (sq_norm + 0.5 / cfg.eta0)
                };
                if y - p < 0.0 { -step } else { step }
            }
            _ => -eta * cfg.loss.gradient(y, p, cfg.epsilon).clamp(-1e12, 1e12),
        } * weight;
        if cfg.l2 {
            self.scale *= (1.0 - eta * cfg.alpha).max(0.0);
            if self.scale < 1e-9 {
                let s = self.scale;
                self.coef.iter_mut().for_each(|c| *c *= s);
                self.scale = 1.0;
            }
        }
        if update != 0.0 {
            let step = update / self.scale;
            for (c, v) in self.coef.iter_mut().zip(x) {
                if !v.is_nan() {
                    *c += v * step;
                }
            }
            if cfg.fit_intercept {
                self.intercept += update;
            }
        }
        self.t += 1.0;
    }

    fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (w, v) in self.coef.iter().zip(x) {
            if !v.is_nan() {
                s += w * v;
            }
        }
        s * self.scale + self.intercept
    }

    fn reset(&mut self) {
        self.coef.fill(0.0);
        self.scale = 1.0;
        self.intercept = 0.0;
        self.t = 1.0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.coef.capacity() * 8
    }
}

/// Prequential regression metrics with MOA's definitions: the "relative"
/// measures and R² compare the model against the mean of the targets seen
/// *before* each instance (a prequential mean predictor), not against the
/// mean of the whole stream.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RegressionMetrics {
    n: f64,
    abs_error: f64,
    sq_error: f64,
    sum_target: f64,
    abs_target_error: f64,
    sq_target_error: f64,
}

impl RegressionMetrics {
    /// Empty metrics.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one target and the prediction that was made for it.
    pub fn update(&mut self, y: f64, prediction: f64) {
        let mean = if self.n != 0.0 { self.sum_target / self.n } else { 0.0 };
        self.sq_error += (y - prediction) * (y - prediction);
        self.abs_error += (y - prediction).abs();
        self.sq_target_error += (mean - y) * (mean - y);
        self.abs_target_error += (mean - y).abs();
        self.sum_target += y;
        self.n += 1.0;
    }

    /// Number of instances scored.
    pub fn instances(&self) -> u64 {
        self.n as u64
    }

    /// Mean absolute error (0 when empty).
    pub fn mae(&self) -> f64 {
        if self.n > 0.0 { self.abs_error / self.n } else { 0.0 }
    }

    /// Root mean squared error (0 when empty).
    pub fn rmse(&self) -> f64 {
        if self.n > 0.0 { (self.sq_error / self.n).sqrt() } else { 0.0 }
    }

    /// Relative mean absolute error.
    pub fn rmae(&self) -> f64 {
        self.abs_error / self.abs_target_error
    }

    /// Relative root mean squared error.
    pub fn rrmse(&self) -> f64 {
        (self.sq_error / self.sq_target_error).sqrt()
    }

    /// R²: 1 minus the squared error of the model divided by that of the prequential
    /// mean predictor.
    pub fn r2(&self) -> f64 {
        1.0 - self.sq_error / self.sq_target_error
    }

    /// Adjusted R². As in MOA, the number of predictors is taken to be the
    /// number of attributes *including the target* (`n_features + 1`).
    pub fn adjusted_r2(&self, n_features: usize) -> f64 {
        1.0 - (1.0 - self.r2()) * (self.n - 1.0) / (self.n - 1.0 - (n_features + 1) as f64)
    }
}

/// Test-then-train loop for regressors: cumulative metrics, metrics per
/// tumbling window, and optionally the predictions.
#[derive(Debug, Clone)]
pub struct RegressionEvaluator {
    cumulative: RegressionMetrics,
    window: RegressionMetrics,
    window_size: usize,
    windows: Vec<RegressionMetrics>,
    predictions: Option<Vec<f64>>,
    block: usize,
}

impl RegressionEvaluator {
    /// `window_size == 0` disables windowed metrics.
    pub fn new(window_size: usize) -> Self {
        Self { cumulative: RegressionMetrics::new(), window: RegressionMetrics::new(), window_size, windows: Vec::new(), predictions: None, block: 0 }
    }

    /// Evaluation in blocks: every row of a block of `size` rows is predicted
    /// before any of them is learned. 0 or 1 is plain test-then-train. Blocks
    /// are counted from the start of each call to [`process`](Self::process).
    pub fn with_block(mut self, size: usize) -> Self {
        self.block = size;
        self
    }

    /// Keeps every prediction when `store` is true (off by default). Calling it
    /// discards the predictions stored so far.
    pub fn store_predictions(mut self, store: bool) -> Self {
        self.predictions = store.then(Vec::new);
        self
    }

    /// Scores one prediction: adds it to the cumulative metrics, to the current
    /// window and, if they are kept, to the stored predictions.
    pub fn update(&mut self, y: f64, prediction: f64) {
        self.cumulative.update(y, prediction);
        if let Some(p) = self.predictions.as_mut() {
            p.push(prediction);
        }
        if self.window_size > 0 {
            self.window.update(y, prediction);
            if self.window.instances() as usize == self.window_size {
                self.windows.push(std::mem::take(&mut self.window));
            }
        }
    }

    /// Predict, score, then train on every row.
    pub fn process(&mut self, model: &mut dyn Regressor, xs: &[f64], ys: &[f64], weights: Option<&[f64]>) -> Result<()> {
        let nf = model.schema().n_features();
        if xs.len() != ys.len() * nf {
            return Err(Error::Shape { what: "feature values", expected: ys.len() * nf, got: xs.len() });
        }
        if let Some(bad) = ys.iter().position(|y| !y.is_finite()) {
            return Err(Error::InvalidWeight { index: bad, weight: ys[bad] });
        }
        model.schema().validate_features(xs)?;
        let mut preds = vec![0.0; ys.len()];
        if self.block > 1 {
            for (start, by) in ys.chunks(self.block).enumerate().map(|(i, by)| (i * self.block, by)) {
                let bx = &xs[start * nf..(start + by.len()) * nf];
                for (x, p) in bx.chunks_exact(nf).zip(&mut preds[start..start + by.len()]) {
                    *p = model.predict(x);
                }
                for (i, (x, &y)) in bx.chunks_exact(nf).zip(by).enumerate() {
                    model.learn(x, y, weights.map_or(1.0, |w| w[start + i]));
                }
            }
        } else {
            model.prequential_block(xs, ys, weights, &mut preds);
        }
        for (&y, &p) in ys.iter().zip(&preds) {
            self.update(y, p);
        }
        Ok(())
    }

    /// Metrics over everything scored so far.
    pub fn cumulative(&self) -> &RegressionMetrics {
        &self.cumulative
    }

    /// Metrics of each completed window of `window_size` instances, oldest first.
    pub fn windows(&self) -> &[RegressionMetrics] {
        &self.windows
    }

    /// The predictions in the order they were made, if they are stored.
    pub fn predictions(&self) -> Option<&[f64]> {
        self.predictions.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn schema(nf: usize) -> Arc<Schema> {
        Arc::new(Schema::regression(vec![FeatureKind::Numeric; nf]).unwrap())
    }

    #[test]
    fn baselines_and_metrics_by_hand() {
        let s = schema(1);
        let mut mean = TargetMean::new(s.clone());
        let mut fading = TargetMean::fading(s.clone(), 0.5).unwrap();
        let mut last = NoChangeRegressor::new(s.clone());
        assert!(TargetMean::fading(s, 0.0).is_err());
        assert_eq!((mean.predict(&[0.0]), last.predict(&[0.0])), (0.0, 0.0));
        for y in [2.0, 4.0, 9.0] {
            mean.learn(&[0.0], y, 1.0);
            fading.learn(&[0.0], y, 1.0);
            last.learn(&[0.0], y, 1.0);
        }
        assert_eq!(mean.predict(&[0.0]), 5.0);
        assert_eq!(last.predict(&[0.0]), 9.0);
        // (2*0.25 + 4*0.5 + 9) / (0.25 + 0.5 + 1)
        assert!((fading.predict(&[0.0]) - 11.5 / 1.75).abs() < 1e-12);

        // y = 1, 3, 5 predicted 0, 2, 7: errors 1, 1, 2.
        let mut m = RegressionMetrics::new();
        for (y, p) in [(1.0, 0.0), (3.0, 2.0), (5.0, 7.0)] {
            m.update(y, p);
        }
        assert!((m.mae() - 4.0 / 3.0).abs() < 1e-12);
        assert!((m.rmse() - (6.0f64 / 3.0).sqrt()).abs() < 1e-12);
        // Prequential mean predictor: 0, 1, 2 -> errors 1, 2, 3.
        assert!((m.rmae() - 4.0 / 6.0).abs() < 1e-12);
        assert!((m.r2() - (1.0 - 6.0 / 14.0)).abs() < 1e-12);
        assert!((m.rrmse() - (6.0f64 / 14.0).sqrt()).abs() < 1e-12);
        assert_eq!(m.instances(), 3);
    }

    #[test]
    fn knn_regressor_mean_and_median() {
        let s = schema(1);
        assert!(KnnRegressor::new(s.clone(), 0, 10, false).is_err());
        let mut mean = KnnRegressor::new(s.clone(), 3, 4, false).unwrap();
        let mut median = KnnRegressor::new(s, 3, 4, true).unwrap();
        for (x, y) in [(0.0, 100.0), (1.0, 1.0), (2.0, 2.0), (3.0, 30.0), (10.0, 5.0)] {
            mean.learn(&[x], y, 1.0);
            median.learn(&[x], y, 1.0);
        }
        // Window of 4: (1,1) (2,2) (3,30) (10,5); the first instance was evicted.
        assert_eq!(mean.len(), 4);
        assert!((mean.predict(&[2.1]) - 11.0).abs() < 1e-12);
        assert_eq!(median.predict(&[2.1]), 2.0);
    }

    /// y = 3 x0 - 2 x1 + 1 + noise: SGD and both PA rules must recover the
    /// coefficients (measured error below 0.05; the test allows 0.15).
    #[test]
    fn linear_models_recover_a_linear_function() {
        use crate::linear::LearningRate;
        let configs = [
            ("sgd", LinearRegressorConfig::sgd()),
            ("pa1", LinearRegressorConfig::passive_aggressive()),
            ("pa2", LinearRegressorConfig { learning_rate: LearningRate::PassiveAggressive2, ..LinearRegressorConfig::passive_aggressive() }),
            ("huber", LinearRegressorConfig { loss: RegressionLoss::Huber, epsilon: 1.0, ..LinearRegressorConfig::sgd() }),
            ("const", LinearRegressorConfig { learning_rate: LearningRate::Constant, eta0: 0.02, ..LinearRegressorConfig::sgd() }),
        ];
        for (name, cfg) in configs {
            let mut r = Rng::new(3);
            let mut m = LinearRegressor::new(schema(2), cfg).unwrap();
            let mut e = RegressionEvaluator::new(1000);
            for _ in 0..20_000 {
                let x = [r.gaussian(), r.gaussian()];
                let y = 3.0 * x[0] - 2.0 * x[1] + 1.0 + r.gaussian() * 0.05;
                e.update(y, m.predict(&x));
                m.learn(&x, y, 1.0);
            }
            let c = m.coef();
            let err = (c[0] - 3.0).abs().max((c[1] + 2.0).abs()).max((m.intercept() - 1.0).abs());
            assert!(err < 0.15, "{name}: coef {c:?} intercept {} (error {err})", m.intercept());
            assert!(e.windows().last().unwrap().r2() > 0.98, "{name}: r2 {}", e.windows().last().unwrap().r2());
            assert_eq!(e.windows().len(), 20);
        }
    }

    #[test]
    fn evaluator_rejects_bad_input() {
        let mut m = TargetMean::new(schema(2));
        let mut e = RegressionEvaluator::new(0).store_predictions(true);
        assert!(e.process(&mut m, &[1.0, 2.0, 3.0], &[1.0], None).is_err());
        assert!(e.process(&mut m, &[1.0, 2.0], &[f64::NAN], None).is_err());
        e.process(&mut m, &[1.0, 2.0, 3.0, 4.0], &[5.0, 7.0], None).unwrap();
        assert_eq!(e.predictions().unwrap(), &[0.0, 5.0]);
    }
}
