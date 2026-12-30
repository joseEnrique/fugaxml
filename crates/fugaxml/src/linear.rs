//! Linear classifiers trained by stochastic gradient descent, one instance
//! at a time: SGD with the usual losses and the Passive-Aggressive rules.
//!
//! The update rule, the learning-rate schedules and the one-vs-rest scheme
//! are those of scikit-learn's `SGDClassifier.partial_fit` called with one
//! instance per call and `shuffle=False`, which is what CapyMOA's
//! `SGDClassifier` and `PassiveAggressiveClassifier` wrap.
//!
//! Features are used as given (no scaling): categorical features enter as
//! their integer code and a missing value counts as 0.

use std::sync::Arc;

use crate::classifier::{argmax, Classifier};
use crate::error::{Error, Result};
use crate::schema::Schema;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// Loss whose gradient drives the SGD update of a linear classifier, for a label
/// `y = ±1` and a score `p`.
pub enum Loss {
    /// `max(0, 1 - y p)`: linear SVM.
    Hinge,
    /// Logistic regression.
    LogLoss,
    /// `max(0, 1 - y p)²` while `y p >= -1`, and `-4 y p` below: a squared hinge that
    /// grows linearly for badly misclassified instances.
    ModifiedHuber,
    /// `max(0, 1 - y p)²`.
    SquaredHinge,
    /// `max(0, -y p)`.
    Perceptron,
}

impl Loss {
    /// Derivative of the loss with respect to the score `p`, label `y = ±1`.
    #[inline]
    fn dloss(self, y: f64, p: f64) -> f64 {
        let z = p * y;
        match self {
            Loss::Hinge => if z <= 1.0 { -y } else { 0.0 },
            Loss::Perceptron => if z <= 0.0 { -y } else { 0.0 },
            Loss::LogLoss => {
                // expit(p) - [y > 0], evaluated as scikit-learn's
                // half-binomial loss does (exact for large |p|).
                let t = if y > 0.0 { 1.0 } else { 0.0 };
                if p > -37.0 {
                    let e = (-p).exp();
                    ((1.0 - t) - t * e) / (1.0 + e)
                } else {
                    p.exp() - t
                }
            }
            Loss::ModifiedHuber => {
                if z >= 1.0 {
                    0.0
                } else if z >= -1.0 {
                    2.0 * (1.0 - z) * -y
                } else {
                    -4.0 * y
                }
            }
            Loss::SquaredHinge => {
                let m = 1.0 - z;
                if m > 0.0 { -2.0 * y * m } else { 0.0 }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
/// How the step size of each update of a linear model is chosen: a learning-rate
/// schedule or one of the Passive-Aggressive rules.
pub enum LearningRate {
    /// `eta = eta0`.
    Constant,
    /// `eta = 1 / (alpha (t0 + t))` with Bottou's heuristic for `t0`.
    Optimal,
    /// `eta = eta0 / t^power_t`.
    InvScaling {
        /// Exponent of the instance counter `t` in the schedule.
        power_t: f64,
    },
    /// Passive-Aggressive I: step `min(eta0, hinge / |x|²)`.
    PassiveAggressive1,
    /// Passive-Aggressive II: step `hinge / (|x|² + 1 / (2 eta0))`.
    PassiveAggressive2,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// Configuration of a `LinearClassifier`.
pub struct LinearConfig {
    /// Loss of the SGD update. The Passive-Aggressive rules ignore it and use the hinge.
    pub loss: Loss,
    /// L2 regularisation strength; 0 disables it. Also sets the `Optimal` schedule.
    pub alpha: f64,
    /// Apply the L2 penalty (`false` = scikit-learn's `penalty=None`).
    pub l2: bool,
    /// Learning-rate schedule, or the Passive-Aggressive rule to use instead of SGD.
    pub learning_rate: LearningRate,
    /// Initial / constant learning rate, or the maximum step of the PA rules.
    pub eta0: f64,
    /// Learn an intercept for each hyperplane; `false` keeps it at 0.
    pub fit_intercept: bool,
}

impl LinearConfig {
    /// scikit-learn's `SGDClassifier` defaults: hinge loss, L2 with
    /// `alpha = 1e-4`, `Optimal` schedule.
    pub fn sgd() -> Self {
        Self { loss: Loss::Hinge, alpha: 1e-4, l2: true, learning_rate: LearningRate::Optimal, eta0: 0.01, fit_intercept: true }
    }

    /// Passive-Aggressive I with maximum step 1 (CapyMOA's default).
    pub fn passive_aggressive() -> Self {
        Self {
            loss: Loss::Hinge,
            alpha: 1.0,
            l2: false,
            learning_rate: LearningRate::PassiveAggressive1,
            eta0: 1.0,
            fit_intercept: true,
        }
    }
}

impl Default for LinearConfig {
    fn default() -> Self {
        Self::sgd()
    }
}

/// One-vs-rest linear classifier (a single hyperplane for two classes).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LinearClassifier {
    schema: Arc<Schema>,
    cfg: LinearConfig,
    /// Row-major, one row per hyperplane, stored divided by `scale` (as
    /// scikit-learn's `WeightVector` does, so that the L2 shrink is O(1) and
    /// the rounding is the same).
    coef: Vec<f64>,
    scale: Vec<f64>,
    intercept: Vec<f64>,
    /// Instance counter of the learning-rate schedule (starts at 1).
    t: f64,
    optimal_init: f64,
}

impl LinearClassifier {
    /// Builds an untrained classifier. Fails if `alpha` is negative, if `eta0` is not
    /// positive (unless the schedule is `Optimal`), or if `Optimal` is used with
    /// `alpha = 0`.
    pub fn new(schema: Arc<Schema>, cfg: LinearConfig) -> Result<Self> {
        if !(cfg.alpha >= 0.0 && cfg.alpha.is_finite()) {
            return Err(Error::InvalidConfig(format!("alpha must be >= 0, got {}", cfg.alpha)));
        }
        let needs_eta0 = !matches!(cfg.learning_rate, LearningRate::Optimal);
        if needs_eta0 && !(cfg.eta0 > 0.0 && cfg.eta0.is_finite()) {
            return Err(Error::InvalidConfig(format!("eta0 must be > 0, got {}", cfg.eta0)));
        }
        if cfg.learning_rate == LearningRate::Optimal && !(cfg.alpha > 0.0) {
            return Err(Error::InvalidConfig("the optimal learning rate needs alpha > 0".into()));
        }
        let planes = if schema.n_classes() == 2 { 1 } else { schema.n_classes() };
        let nf = schema.n_features();
        let optimal_init = if cfg.alpha > 0.0 {
            let typw = (1.0 / cfg.alpha.sqrt()).sqrt();
            let eta0 = typw / cfg.loss.dloss(1.0, -typw).max(1.0);
            1.0 / (eta0 * cfg.alpha)
        } else {
            0.0
        };
        Ok(Self { schema, cfg, coef: vec![0.0; planes * nf], scale: vec![1.0; planes], intercept: vec![0.0; planes], t: 1.0, optimal_init })
    }

    /// The configuration given at construction.
    pub fn config(&self) -> &LinearConfig {
        &self.cfg
    }

    /// Weights of hyperplane `i` (class `i`, or class 1 against class 0 when there are two classes).
    pub fn coef(&self, i: usize) -> Vec<f64> {
        self.raw(i).iter().map(|w| w * self.scale[i]).collect()
    }

    #[inline]
    fn raw(&self, i: usize) -> &[f64] {
        let nf = self.schema.n_features();
        &self.coef[i * nf..(i + 1) * nf]
    }

    /// Intercept of hyperplane `i`.
    pub fn intercept(&self, i: usize) -> f64 {
        self.intercept[i]
    }

    /// Number of hyperplanes: 1 for two classes, otherwise one per class.
    pub fn n_planes(&self) -> usize {
        self.intercept.len()
    }

    #[inline]
    fn score(&self, i: usize, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (w, v) in self.raw(i).iter().zip(x) {
            if !v.is_nan() {
                s += w * v;
            }
        }
        s * self.scale[i] + self.intercept[i]
    }

    /// Decision scores, one per hyperplane.
    pub fn decision_function(&self, x: &[f64], out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate().take(self.n_planes()) {
            *o = self.score(i, x);
        }
    }
}

impl Classifier for LinearClassifier {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let nf = self.schema.n_features();
        let cfg = &self.cfg;
        let eta = match cfg.learning_rate {
            LearningRate::Optimal => 1.0 / (cfg.alpha * (self.optimal_init + self.t - 1.0)),
            LearningRate::InvScaling { power_t } => cfg.eta0 / self.t.powf(power_t),
            _ => cfg.eta0,
        };
        let sq_norm: f64 = x.iter().filter(|v| !v.is_nan()).map(|v| v * v).sum();
        for i in 0..self.intercept.len() {
            let positive = if self.intercept.len() == 1 { y == 1 } else { y == i };
            let target = if positive { 1.0 } else { -1.0 };
            let p = self.score(i, x);
            let update = match cfg.learning_rate {
                LearningRate::PassiveAggressive1 | LearningRate::PassiveAggressive2 => {
                    if sq_norm == 0.0 {
                        continue;
                    }
                    let hinge = (1.0 - p * target).max(0.0);
                    let step = if cfg.learning_rate == LearningRate::PassiveAggressive1 {
                        cfg.eta0.min(hinge / sq_norm)
                    } else {
                        hinge / (sq_norm + 0.5 / cfg.eta0)
                    };
                    step * target
                }
                _ => -eta * cfg.loss.dloss(target, p).clamp(-1e12, 1e12),
            } * weight;
            let w = &mut self.coef[i * nf..(i + 1) * nf];
            if cfg.l2 {
                self.scale[i] *= (1.0 - eta * cfg.alpha).max(0.0);
                if self.scale[i] < 1e-9 {
                    w.iter_mut().for_each(|c| *c *= self.scale[i]);
                    self.scale[i] = 1.0;
                }
            }
            if update != 0.0 {
                let step = update / self.scale[i];
                for (c, v) in w.iter_mut().zip(x) {
                    if !v.is_nan() {
                        *c += v * step;
                    }
                }
                if cfg.fit_intercept {
                    self.intercept[i] += update;
                }
            }
        }
        self.t += 1.0;
    }

    /// A hard vote: all the mass on the class with the highest score (these
    /// models give scores, not probabilities). No vote before any training.
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        if self.t == 1.0 {
            return false;
        }
        let class = if self.intercept.len() == 1 {
            (self.score(0, x) > 0.0) as usize
        } else {
            self.decision_function(x, out);
            argmax(out)
        };
        out.fill(0.0);
        out[class] = 1.0;
        true
    }

    fn reset(&mut self) {
        self.coef.fill(0.0);
        self.scale.fill(1.0);
        self.intercept.fill(0.0);
        self.t = 1.0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.coef.capacity() + self.scale.capacity() + self.intercept.capacity()) * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn rejects_bad_parameters() {
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        assert!(LinearClassifier::new(s.clone(), LinearConfig { alpha: -1.0, ..LinearConfig::sgd() }).is_err());
        assert!(LinearClassifier::new(s.clone(), LinearConfig { alpha: 0.0, ..LinearConfig::sgd() }).is_err());
        assert!(LinearClassifier::new(s.clone(), LinearConfig { eta0: 0.0, ..LinearConfig::passive_aggressive() }).is_err());
        assert!(LinearClassifier::new(s, LinearConfig { learning_rate: LearningRate::Constant, eta0: 0.0, ..LinearConfig::sgd() }).is_err());
    }

    /// One Passive-Aggressive step by hand: w = 0, x = (3, 4), y = +1 ->
    /// hinge 1, |x|² 25, step min(1, 1/25) = 0.04.
    #[test]
    fn passive_aggressive_step_matches_the_formula() {
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        let mut m = LinearClassifier::new(s.clone(), LinearConfig::passive_aggressive()).unwrap();
        let mut p = [0.0; 2];
        assert!(!m.votes_into(&[3.0, 4.0], &mut p));
        m.learn(&[3.0, 4.0], 1, 1.0);
        assert_eq!(m.coef(0), [0.12, 0.16]);
        assert_eq!(m.intercept(0), 0.04);
        // Now the margin is 0.12*3 + 0.16*4 + 0.04 = 1.04 >= 1: no update.
        m.learn(&[3.0, 4.0], 1, 1.0);
        assert_eq!(m.coef(0), [0.12, 0.16]);
        // The step is capped by eta0: x = (0.1, 0), y = -1 -> hinge / |x|² = 101.6 > 1.
        m.learn(&[0.1, 0.0], 0, 1.0);
        assert!((m.coef(0)[0] - (0.12 - 0.1)).abs() < 1e-12 && (m.intercept(0) - (0.04 - 1.0)).abs() < 1e-12);
        // PA-II: step = hinge / (|x|² + 1/(2C)) = 1 / (25 + 0.5).
        let cfg = LinearConfig { learning_rate: LearningRate::PassiveAggressive2, ..LinearConfig::passive_aggressive() };
        let mut m2 = LinearClassifier::new(s, cfg).unwrap();
        m2.learn(&[3.0, 4.0], 1, 1.0);
        assert!((m2.intercept(0) - 1.0 / 25.5).abs() < 1e-15);
    }

    /// Linearly separable data (with a margin) in 2 and 4 classes: every
    /// loss must end with a low error on the last third of the stream.
    #[test]
    fn learns_linearly_separable_problems() {
        for k in [2usize, 4] {
            let schema = Arc::new(Schema::numeric(3, k).unwrap());
            let mut r = Rng::new(k as u64);
            let centers: Vec<[f64; 3]> = (0..k).map(|c| [(c % 2) as f64 * 4.0 - 2.0, (c / 2) as f64 * 4.0 - 2.0, 0.0]).collect();
            let mut configs = vec![("pa1", LinearConfig::passive_aggressive())];
            for loss in [Loss::Hinge, Loss::LogLoss, Loss::ModifiedHuber, Loss::SquaredHinge, Loss::Perceptron] {
                configs.push(("sgd", LinearConfig { loss, ..LinearConfig::sgd() }));
            }
            configs.push(("const", LinearConfig { learning_rate: LearningRate::Constant, eta0: 0.05, ..LinearConfig::sgd() }));
            configs.push(("inv", LinearConfig { learning_rate: LearningRate::InvScaling { power_t: 0.5 }, eta0: 0.5, ..LinearConfig::sgd() }));
            for (name, cfg) in configs {
                let loss = cfg.loss;
                let mut m = LinearClassifier::new(schema.clone(), cfg).unwrap();
                let (mut errors, mut n) = (0, 0);
                for i in 0..6000 {
                    let y = r.below(k as u32) as usize;
                    let x = [centers[y][0] + r.gaussian() * 0.5, centers[y][1] + r.gaussian() * 0.5, r.gaussian()];
                    if i >= 4000 {
                        errors += (m.predict(&x) != y) as usize;
                        n += 1;
                    }
                    m.learn(&x, y, 1.0);
                }
                let rate = errors as f64 / n as f64;
                assert!(rate < 0.03, "{name} {loss:?} k={k}: error {rate}");
                assert_eq!(m.n_planes(), if k == 2 { 1 } else { k });
            }
        }
    }

    #[test]
    fn missing_values_count_as_zero_and_reset_forgets() {
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        let mut a = LinearClassifier::new(s.clone(), LinearConfig::sgd()).unwrap();
        let mut b = LinearClassifier::new(s, LinearConfig::sgd()).unwrap();
        a.learn(&[1.0, f64::NAN], 1, 1.0);
        b.learn(&[1.0, 0.0], 1, 1.0);
        assert_eq!(a.coef(0), b.coef(0));
        a.reset();
        let mut p = [0.0; 2];
        assert!(!a.votes_into(&[1.0, 1.0], &mut p) && a.coef(0) == [0.0, 0.0]);
    }
}
