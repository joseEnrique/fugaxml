//! Online AutoML for regression (CapyMOA has none): successive halving, an
//! epsilon-greedy bandit and adaptive model selection over a pool of
//! regressors, ranking by RMSE (default), MAE or R².
//!
//! * [`SuccessiveHalvingRegressor`] and [`BanditRegressor`] follow the rules
//!   of the classifiers in [`crate::automl`] (themselves ports of CapyMOA's
//!   Python code) with a regression score: candidates are compared on their
//!   prequential RMSE / MAE (lower is better) or R² (higher is better, MOA's
//!   prequential definition); the bandit's reward is the score as "higher is
//!   better" (-RMSE, -MAE or R²) after the pull.
//! * [`AdaptiveModelSelectionRegressor`] is the regression form of
//!   [`crate::AdaptiveModelSelection`]: every candidate predicts and learns on
//!   every instance, the prediction comes from the best candidate on a
//!   drift-aware sliding window (or the inverse-error weighted mean of the
//!   `top_m` best), and an ADWIN on the selector's normalised absolute error
//!   `|e| / (|e| + r)` (`r` = fading mean, factor 0.999, of the previous
//!   absolute errors; scale-free and in `[0, 1)`) cuts the window when the
//!   error rises. Its first `min_window` predictions are the median of the
//!   candidates' predictions (robust to a candidate that diverges early).
//!
//! Execution as in the classifiers: whenever the learning candidates are known
//! in advance, each one walks a block of rows with its own
//! [`Regressor::prequential_block`] (one thread per candidate with `n_jobs`)
//! and the selection is replayed from the recorded predictions;
//! bit-identical to the per-instance API and to any thread count.

use crate::automl::BLOCK_ROWS;
use crate::automl_adaptive::top_members;
use crate::drift::Adwin;
use crate::ensemble::Executor;
use crate::error::{Error, Result};
use crate::regression::{RegressionMetrics, Regressor};
use crate::rng::Rng;
use crate::schema::Schema;

/// Metric used to rank regressors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RegressionSelectionMetric {
    /// Root mean squared error ("rmse"); lower is better.
    Rmse,
    /// Mean absolute error ("mae"); lower is better.
    Mae,
    /// Coefficient of determination ("r2"); higher is better.
    R2,
}

impl RegressionSelectionMetric {
    /// The metric named "rmse", "mae" or "r2"; `None` for any other name.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "rmse" => Self::Rmse,
            "mae" => Self::Mae,
            "r2" => Self::R2,
            _ => return None,
        })
    }
}

fn check_pool<R: Regressor>(models: &[R]) -> Result<()> {
    let first = models.first().ok_or_else(|| Error::InvalidConfig("at least one model is required".into()))?;
    let nf = first.schema().n_features();
    if models.iter().any(|m| m.schema().n_features() != nf) {
        return Err(Error::InvalidConfig("all models must share the same schema".into()));
    }
    Ok(())
}

/// Runs `prequential_block` of the selected models over the rows, in parallel.
fn run_models<R: Regressor>(
    exec: &Executor,
    models: &mut [R],
    active: &[bool],
    xs: &[f64],
    ys: &[f64],
    weights: Option<&[f64]>,
) -> Vec<Option<Vec<f64>>> {
    struct Work<'a, R> {
        i: usize,
        model: &'a mut R,
        preds: Vec<f64>,
    }
    let mut work: Vec<Work<'_, R>> = models
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| active[*i])
        .map(|(i, model)| Work { i, model, preds: vec![0.0; ys.len()] })
        .collect();
    exec.for_each(&mut work, |w| w.model.prequential_block(xs, ys, weights, &mut w.preds));
    let mut out: Vec<Option<Vec<f64>>> = (0..active.len()).map(|_| None).collect();
    for w in work {
        out[w.i] = Some(w.preds);
    }
    out
}

/// Cumulative prequential scores of each candidate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RScores {
    metric: RegressionSelectionMetric,
    m: Vec<RegressionMetrics>,
}

impl RScores {
    fn new(metric: RegressionSelectionMetric, n: usize) -> Self {
        Self { metric, m: vec![RegressionMetrics::new(); n] }
    }
    fn reset(&mut self) {
        self.m.iter_mut().for_each(|m| *m = RegressionMetrics::new());
    }
    fn record(&mut self, i: usize, y: f64, pred: f64) {
        self.m[i].update(y, pred);
    }
    fn seen(&self, i: usize) -> u64 {
        self.m[i].instances()
    }
    /// Metric value as reported (RMSE, MAE or R²).
    fn value(&self, i: usize) -> f64 {
        let m = &self.m[i];
        match self.metric {
            RegressionSelectionMetric::Rmse => m.rmse(),
            RegressionSelectionMetric::Mae => m.mae(),
            RegressionSelectionMetric::R2 => m.r2(),
        }
    }
    /// Higher is better; untested or undefined = -infinity.
    fn score(&self, i: usize) -> f64 {
        if self.seen(i) == 0 {
            return f64::NEG_INFINITY;
        }
        let v = match self.metric {
            RegressionSelectionMetric::R2 => self.value(i),
            _ => -self.value(i),
        };
        if v.is_nan() { f64::NEG_INFINITY } else { v }
    }
    fn better(&self, i: usize, j: usize) -> bool {
        self.seen(i) > 0 && (self.seen(j) == 0 || self.score(i) > self.score(j))
    }
    fn values(&self) -> Vec<f64> {
        (0..self.m.len()).map(|i| self.value(i)).collect()
    }
    fn rmses(&self) -> Vec<f64> {
        self.m.iter().map(|m| m.rmse()).collect()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn ceil_log(x: f64, base: f64) -> i64 {
    (x.ln() / base.ln()).ceil() as i64
}

// ---------------------------------------------------------------------------
// Successive halving
// ---------------------------------------------------------------------------

/// Successive halving over a pool of regressors: the rules of
/// [`crate::SuccessiveHalving`] (CapyMOA's algorithm) with a regression score.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SuccessiveHalvingRegressor<R> {
    models: Vec<R>,
    scores: RScores,
    max_instances: Option<u64>,
    budget: u64,
    eta: f64,
    min_models: usize,
    n_rungs: u64,
    iterations: u64,
    budget_used: i64,
    s: usize,
    r: i64,
    rankings: Vec<usize>,
    best: usize,
    exec: Executor,
}

impl<R: Regressor> SuccessiveHalvingRegressor<R> {
    /// `budget`: total model updates (default 10 000); ignored when `max_instances` is
    /// given (then `ceil(2 * n * max_instances / eta)`). `eta` (> 1): the share `1 / eta`
    /// of the active models survives a rung, never fewer than `min_models`. `n_jobs`:
    /// threads used to train the active models (1 = sequential, 0 = all cores). `metric`
    /// ranks the models.
    pub fn new(
        models: Vec<R>,
        max_instances: Option<u64>,
        budget: Option<u64>,
        eta: f64,
        min_models: usize,
        n_jobs: usize,
        metric: RegressionSelectionMetric,
    ) -> Result<Self> {
        check_pool(&models)?;
        if !(eta > 1.0 && eta.is_finite()) {
            return Err(Error::InvalidConfig(format!("eta must be > 1, got {eta}")));
        }
        let n = models.len();
        let budget = match max_instances {
            Some(mi) => (2.0 * n as f64 * mi as f64 / eta).ceil() as u64,
            None => budget.unwrap_or(10_000),
        };
        let mut sh = Self {
            scores: RScores::new(metric, n),
            models,
            max_instances,
            budget,
            eta,
            min_models,
            n_rungs: 0,
            iterations: 0,
            budget_used: 0,
            s: n,
            r: 0,
            rankings: (0..n).collect(),
            best: 0,
            exec: Executor::new(n_jobs)?,
        };
        sh.restart();
        Ok(sh)
    }

    fn restart(&mut self) {
        let n = self.models.len();
        self.scores.reset();
        self.n_rungs = 0;
        self.iterations = 0;
        self.budget_used = 0;
        self.s = n;
        self.rankings = (0..n).collect();
        self.best = 0;
        let rungs = ceil_log((n.max(2)) as f64, self.eta);
        self.r = (self.budget as f64 / (self.s as f64 * rungs as f64)).floor() as i64;
    }

    /// The whole pool, eliminated models included, in the order given to the constructor.
    pub fn models(&self) -> &[R] {
        &self.models
    }
    /// Index of the model the predictions come from.
    pub fn best_index(&self) -> usize {
        self.best
    }
    /// Models still tested and trained on each instance.
    pub fn n_active(&self) -> usize {
        self.s
    }
    /// Rungs closed so far.
    pub fn n_rungs(&self) -> u64 {
        self.n_rungs
    }
    /// Total budget in model updates (computed from `max_instances` when it was given).
    pub fn budget(&self) -> u64 {
        self.budget
    }
    /// Model updates spent in the rungs closed so far.
    pub fn budget_used(&self) -> i64 {
        self.budget_used
    }
    /// Instances seen since the last rung closed.
    pub fn iterations(&self) -> u64 {
        self.iterations
    }
    /// Instances the current rung lasts before the active models are ranked and cut.
    pub fn instances_per_rung(&self) -> i64 {
        self.r
    }
    /// Model indices; the first `n_active()` are the active models, in the order of the
    /// ranking made when the last rung closed (best first).
    pub fn rankings(&self) -> &[usize] {
        &self.rankings
    }
    /// Value of the selection metric of each model (RMSE, MAE or R²).
    pub fn scores(&self) -> Vec<f64> {
        self.scores.values()
    }
    /// Prequential RMSE of each model over the instances it was trained on.
    pub fn rmses(&self) -> Vec<f64> {
        self.scores.rmses()
    }
    /// Metric the models are ranked by.
    pub fn metric(&self) -> RegressionSelectionMetric {
        self.scores.metric
    }

    fn record(&mut self, i: usize, y: f64, pred: f64) {
        self.scores.record(i, y, pred);
        if self.scores.better(i, self.best) {
            self.best = i;
        }
    }

    fn end_instance(&mut self) {
        self.iterations += 1;
        if self.s > self.min_models && self.iterations as i64 >= self.r {
            self.n_rungs += 1;
            self.budget_used += self.s as i64 * self.r;
            let scores = &self.scores;
            self.rankings[..self.s].sort_by(|&a, &b| {
                if scores.better(b, a) {
                    std::cmp::Ordering::Greater
                } else if scores.better(a, b) {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            self.s = self.min_models.max((self.s as f64 / self.eta).ceil() as usize);
            let n = self.models.len();
            let remaining = 1.max(ceil_log(n as f64, self.eta) - self.n_rungs as i64);
            self.r = ((self.budget as i64 - self.budget_used) as f64 / (self.s as f64 * remaining as f64)).floor() as i64;
            self.iterations = 0;
        }
    }

    fn rows_until_rung(&self) -> usize {
        if self.s > self.min_models {
            (self.r - self.iterations as i64).max(1) as usize
        } else {
            usize::MAX
        }
    }
}

impl<R: Regressor> Regressor for SuccessiveHalvingRegressor<R> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }
    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        for j in 0..self.s {
            let i = self.rankings[j];
            let p = self.models[i].predict(x);
            self.models[i].learn(x, y, weight);
            self.record(i, y, p);
        }
        self.end_instance();
    }
    fn predict(&self, x: &[f64]) -> f64 {
        self.models[self.best].predict(x)
    }
    fn reset(&mut self) {
        self.models.iter_mut().for_each(|m| m.reset());
        self.restart();
    }
    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + self.models.len() * 64
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, preds_out: &mut [f64]) {
        let nf = self.schema().n_features();
        let n = self.models.len();
        let mut start = 0;
        while start < ys.len() {
            let len = self.rows_until_rung().min(BLOCK_ROWS).min(ys.len() - start);
            let end = start + len;
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let mut active = vec![false; n];
            for &i in &self.rankings[..self.s] {
                active[i] = true;
            }
            let preds = run_models(&self.exec, &mut self.models, &active, bx, by, bw);
            for t in 0..len {
                preds_out[start + t] = match &preds[self.best] {
                    Some(p) => p[t],
                    None => self.models[self.best].predict(&bx[t * nf..(t + 1) * nf]),
                };
                for j in 0..self.s {
                    let i = self.rankings[j];
                    self.record(i, by[t], preds[i].as_ref().expect("active model has a record")[t]);
                }
                self.end_instance();
            }
            start = end;
        }
    }
}

// ---------------------------------------------------------------------------
// Bandit
// ---------------------------------------------------------------------------

/// Epsilon-greedy bandit over a pool of regressors: the rules of
/// [`crate::BanditClassifier`] (burn-in in rounds, seeded) with reward = the
/// arm's score after the pull, "higher is better" (-RMSE, -MAE or R²). The
/// best arm is the pulled arm with the highest mean reward (arms never pulled
/// are ignored: with negative rewards their empty mean 0 would win).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BanditRegressor<R> {
    models: Vec<R>,
    scores: RScores,
    epsilon: f64,
    burn_in: u64,
    rewards: Vec<f64>,
    counts: Vec<u64>,
    total_pulls: u64,
    rounds: u64,
    best_model: usize,
    seed: u64,
    rng: Rng,
}

impl<R: Regressor> BanditRegressor<R> {
    /// A bandit over `models` rewarded by `metric`. `epsilon` (in `[0, 1]`): probability of
    /// pulling a random arm; `burn_in`: first rounds in which every arm is pulled; `seed`:
    /// seed of the policy's generator.
    pub fn new(models: Vec<R>, epsilon: f64, burn_in: u64, seed: u64, metric: RegressionSelectionMetric) -> Result<Self> {
        check_pool(&models)?;
        if !(0.0..=1.0).contains(&epsilon) {
            return Err(Error::InvalidConfig(format!("epsilon must be in [0, 1], got {epsilon}")));
        }
        let n = models.len();
        Ok(Self {
            models,
            scores: RScores::new(metric, n),
            epsilon,
            burn_in,
            rewards: vec![0.0; n],
            counts: vec![0; n],
            total_pulls: 0,
            rounds: 0,
            best_model: 0,
            seed,
            rng: Rng::new(seed),
        })
    }

    /// The arms, in the order given to the constructor.
    pub fn models(&self) -> &[R] {
        &self.models
    }
    /// Pulled arm with the best mean reward (used for predictions); 0 before any pull.
    pub fn best_arm(&self) -> usize {
        let mut best = 0;
        let mut best_v = f64::NEG_INFINITY;
        for (a, (&r, &c)) in self.rewards.iter().zip(&self.counts).enumerate() {
            if c == 0 {
                continue;
            }
            let v = r / c as f64;
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best
    }
    /// Model whose cumulative score most recently exceeded the previous best one's.
    pub fn best_model_index(&self) -> usize {
        self.best_model
    }
    /// Sum of the rewards of each arm.
    pub fn rewards(&self) -> &[f64] {
        &self.rewards
    }
    /// Pulls of each arm.
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }
    /// Pulls of all arms together.
    pub fn total_pulls(&self) -> u64 {
        self.total_pulls
    }
    /// Rounds played (training calls).
    pub fn rounds(&self) -> u64 {
        self.rounds
    }
    /// Value of the selection metric of each arm (RMSE, MAE or R²).
    pub fn scores(&self) -> Vec<f64> {
        self.scores.values()
    }
    /// Prequential RMSE of each arm over the instances it was pulled on.
    pub fn rmses(&self) -> Vec<f64> {
        self.scores.rmses()
    }

    fn round(&mut self, x: &[f64], y: f64, weight: f64) -> f64 {
        let best = self.best_arm();
        let pred = self.models[best].predict(x);
        let arms: Vec<usize> = if self.rounds < self.burn_in {
            (0..self.models.len()).collect()
        } else if self.rng.next_f64() < self.epsilon {
            vec![self.rng.below(self.models.len() as u32) as usize]
        } else {
            vec![best]
        };
        for a in arms {
            let p = if a == best { pred } else { self.models[a].predict(x) };
            self.models[a].learn(x, y, weight);
            self.scores.record(a, y, p);
            let s = self.scores.score(a);
            self.rewards[a] += if s.is_finite() { s } else { 0.0 };
            self.counts[a] += 1;
            self.total_pulls += 1;
            if self.scores.better(a, self.best_model) {
                self.best_model = a;
            }
        }
        self.rounds += 1;
        pred
    }
}

impl<R: Regressor> Regressor for BanditRegressor<R> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }
    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        self.round(x, y, weight);
    }
    fn predict(&self, x: &[f64]) -> f64 {
        self.models[self.best_arm()].predict(x)
    }
    fn reset(&mut self) {
        self.models.iter_mut().for_each(|m| m.reset());
        let n = self.models.len();
        self.scores.reset();
        self.rewards = vec![0.0; n];
        self.counts = vec![0; n];
        self.total_pulls = 0;
        self.rounds = 0;
        self.best_model = 0;
        self.rng = Rng::new(self.seed);
    }
    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + self.models.len() * 80
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, preds_out: &mut [f64]) {
        let nf = self.schema().n_features();
        for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
            preds_out[i] = self.round(x, y, weights.map_or(1.0, |w| w[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// Adaptive model selection
// ---------------------------------------------------------------------------

/// Settings of [`AdaptiveModelSelectionRegressor`] (as
/// [`crate::AdaptiveSelectionConfig`], with a regression metric).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveRegressionConfig {
    /// Longest horizons (instances) the candidates are ranked on, one per policy family.
    pub window_sizes: Vec<usize>,
    /// Vote sizes: 1 = the best candidate; m > 1 = weighted mean of the m best.
    pub top_ms: Vec<usize>,
    /// Metric the candidates and the policies are ranked by (default RMSE).
    pub metric: RegressionSelectionMetric,
    /// ADWIN confidence on the selector's normalised absolute error; `None` disables drift
    /// handling (the horizons are then plain sliding windows).
    pub drift_delta: Option<f64>,
    /// Shortest horizon after a drift; also the number of first predictions that are the
    /// median of the candidates.
    pub min_window: usize,
    /// Candidates reset at each detected drift (the worst on the new horizon).
    pub reset_worst: usize,
}

impl Default for AdaptiveRegressionConfig {
    fn default() -> Self {
        Self {
            window_sizes: vec![250, 500, 1000, 2000],
            top_ms: vec![1, 3, 5],
            metric: RegressionSelectionMetric::Rmse,
            drift_delta: Some(0.002),
            min_window: 50,
            reset_worst: 0,
        }
    }
}

impl AdaptiveRegressionConfig {
    /// One fixed policy (window `w`, vote size `m`).
    pub fn fixed(w: usize, m: usize) -> Self {
        Self { window_sizes: vec![w], top_ms: vec![m], ..Self::default() }
    }

    fn as_classification(&self) -> crate::AdaptiveSelectionConfig {
        crate::AdaptiveSelectionConfig {
            window_sizes: self.window_sizes.clone(),
            top_ms: self.top_ms.clone(),
            metric: crate::SelectionMetric::Accuracy,
            drift_delta: self.drift_delta,
            min_window: self.min_window,
            reset_worst: self.reset_worst,
        }
    }
}

/// Fading factor of the reference absolute error that normalises the
/// ADWIN input.
const ERROR_REF_FADING: f64 = 0.999;

/// Squared / absolute errors of every candidate over a variable horizon.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RWindow {
    metric: RegressionSelectionMetric,
    n: usize,
    cap: usize,
    ys: Vec<f64>,
    /// `preds[slot * n + i]`.
    preds: Vec<f64>,
    pos: usize,
    filled: usize,
    len: usize,
    sse: Vec<f64>,
    sae: Vec<f64>,
    sum_y: f64,
    sum_y2: f64,
    total_sse: Vec<f64>,
}

impl RWindow {
    fn new(metric: RegressionSelectionMetric, n: usize, cap: usize) -> Self {
        Self {
            metric,
            n,
            cap,
            ys: vec![0.0; cap],
            preds: vec![0.0; cap * n],
            pos: 0,
            filled: 0,
            len: 0,
            sse: vec![0.0; n],
            sae: vec![0.0; n],
            sum_y: 0.0,
            sum_y2: 0.0,
            total_sse: vec![0.0; n],
        }
    }

    fn apply(&mut self, slot: usize, sign: f64) {
        let y = self.ys[slot];
        self.sum_y += sign * y;
        self.sum_y2 += sign * y * y;
        for i in 0..self.n {
            let e = y - self.preds[slot * self.n + i];
            self.sse[i] += sign * e * e;
            self.sae[i] += sign * e.abs();
        }
    }

    /// Recomputes the sums of the last `h` rows exactly.
    fn rebuild(&mut self, h: usize) {
        self.sse.iter_mut().for_each(|v| *v = 0.0);
        self.sae.iter_mut().for_each(|v| *v = 0.0);
        self.sum_y = 0.0;
        self.sum_y2 = 0.0;
        for j in 0..h {
            let slot = (self.pos + self.cap - h + j) % self.cap;
            self.apply(slot, 1.0);
        }
        self.len = h;
    }

    fn push(&mut self, y: f64, preds: &[f64]) {
        if self.filled == self.cap && self.len == self.cap {
            self.apply(self.pos, -1.0);
        }
        let s = self.pos;
        self.ys[s] = y;
        self.preds[s * self.n..(s + 1) * self.n].copy_from_slice(preds);
        for (t, &p) in self.total_sse.iter_mut().zip(preds) {
            *t += (y - p) * (y - p);
        }
        self.apply(s, 1.0);
        self.pos = (self.pos + 1) % self.cap;
        self.filled = (self.filled + 1).min(self.cap);
        self.len = (self.len + 1).min(self.cap);
        if self.pos == 0 {
            // Bounds the rounding error of the running sums.
            self.rebuild(self.len);
        }
    }

    fn shrink(&mut self, h: usize) {
        let h = h.min(self.len);
        if h < self.len {
            self.rebuild(h);
        }
    }

    /// Metric value over the horizon (RMSE, MAE or R²; NaN when empty).
    fn value(&self, i: usize) -> f64 {
        if self.len == 0 {
            return f64::NAN;
        }
        let n = self.len as f64;
        let sse = self.sse[i].max(0.0);
        match self.metric {
            RegressionSelectionMetric::Rmse => (sse / n).sqrt(),
            RegressionSelectionMetric::Mae => self.sae[i].max(0.0) / n,
            RegressionSelectionMetric::R2 => {
                let sst = self.sum_y2 - self.sum_y * self.sum_y / n;
                if sst > 0.0 { 1.0 - sse / sst } else { f64::NAN }
            }
        }
    }

    /// Higher is better (SSE for an undefined R²; -infinity when empty).
    fn score(&self, i: usize) -> f64 {
        if self.len == 0 {
            return f64::NEG_INFINITY;
        }
        match self.metric {
            RegressionSelectionMetric::R2 => {
                let v = self.value(i);
                if v.is_nan() { -self.sse[i] } else { v }
            }
            _ => -self.value(i),
        }
    }

    /// Combination weight: inverse MSE / MAE, or R² clamped at 0.
    fn weight(&self, i: usize) -> f64 {
        let n = self.len.max(1) as f64;
        match self.metric {
            RegressionSelectionMetric::Rmse => 1.0 / (self.sse[i].max(0.0) / n + 1e-12),
            RegressionSelectionMetric::Mae => 1.0 / (self.sae[i].max(0.0) / n + 1e-12),
            RegressionSelectionMetric::R2 => self.value(i),
        }
    }

    fn ranking(&self) -> Vec<usize> {
        let s: Vec<f64> = (0..self.n).map(|i| self.score(i)).collect();
        let mut idx: Vec<usize> = (0..self.n).collect();
        idx.sort_by(|&a, &b| {
            s[b].partial_cmp(&s[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(self.total_sse[a].partial_cmp(&self.total_sse[b]).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.cmp(&b))
        });
        idx
    }
}

/// Adaptive model selection over regressors; see the module documentation.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct AdaptiveModelSelectionRegressor<R> {
    models: Vec<R>,
    cfg: AdaptiveRegressionConfig,
    wins: Vec<RWindow>,
    policies: Vec<(usize, usize)>,
    meta: RWindow,
    adwin: Option<Adwin>,
    err_ref: f64,
    seen: u64,
    n_drifts: u64,
    n_resets: u64,
    drift_points: Vec<u64>,
    exec: Executor,
}

impl<R: Regressor> AdaptiveModelSelectionRegressor<R> {
    /// A selector over `models` with the settings `cfg`; `n_jobs`: threads used to run the
    /// candidates over a block of rows (1 = sequential, 0 = all cores).
    pub fn new(models: Vec<R>, cfg: AdaptiveRegressionConfig, n_jobs: usize) -> Result<Self> {
        check_pool(&models)?;
        let n = models.len();
        let c = cfg.as_classification();
        c.check(n)?;
        let (ws, ms) = c.policies(n);
        let policies: Vec<(usize, usize)> = (0..ws.len()).flat_map(|w| ms.iter().map(move |&m| (w, m))).collect();
        Ok(Self {
            wins: ws.iter().map(|&w| RWindow::new(cfg.metric, n, w)).collect(),
            meta: RWindow::new(cfg.metric, policies.len(), *ws.last().expect("checked")),
            policies,
            adwin: cfg.drift_delta.map(|d| Adwin::new(d).expect("checked")),
            models,
            cfg,
            err_ref: 0.0,
            seen: 0,
            n_drifts: 0,
            n_resets: 0,
            drift_points: Vec::new(),
            exec: Executor::new(n_jobs)?,
        })
    }

    /// The candidates, in the order given to the constructor.
    pub fn models(&self) -> &[R] {
        &self.models
    }
    /// The settings given to the constructor.
    pub fn config(&self) -> &AdaptiveRegressionConfig {
        &self.cfg
    }
    /// Policy the next prediction comes from once warmed up (index into `policies()`).
    pub fn chosen_policy(&self) -> usize {
        self.meta.ranking()[0]
    }
    /// Policies as (window size, vote size).
    pub fn policies(&self) -> Vec<(usize, usize)> {
        self.policies.iter().map(|&(w, m)| (self.wins[w].cap, m)).collect()
    }
    /// Metric value of each policy's predictions over the policy horizon.
    pub fn policy_scores(&self) -> Vec<f64> {
        (0..self.policies.len()).map(|p| self.meta.value(p)).collect()
    }
    fn chosen_window(&self) -> &RWindow {
        &self.wins[self.policies[self.chosen_policy()].0]
    }
    /// Metric value of each candidate over the chosen policy's window.
    pub fn scores(&self) -> Vec<f64> {
        let w = self.chosen_window();
        (0..self.models.len()).map(|i| w.value(i)).collect()
    }
    /// RMSE of each candidate over the whole stream.
    pub fn rmses(&self) -> Vec<f64> {
        let n = self.seen.max(1) as f64;
        self.wins[0].total_sse.iter().map(|&s| (s / n).sqrt()).collect()
    }
    /// Candidates, best first, on the chosen policy's window.
    pub fn ranking(&self) -> Vec<usize> {
        self.chosen_window().ranking()
    }
    /// Best candidate on the chosen policy's window.
    pub fn best_index(&self) -> usize {
        self.ranking()[0]
    }
    /// Current horizon (instances) of the chosen policy's window.
    pub fn horizon(&self) -> usize {
        self.chosen_window().len
    }
    /// Drifts handled so far (ADWIN changes with a higher mean error).
    pub fn n_drifts(&self) -> u64 {
        self.n_drifts
    }
    /// Candidate resets done at drifts so far.
    pub fn n_resets(&self) -> u64 {
        self.n_resets
    }
    /// Instance counts (1-based) at which a drift was handled.
    pub fn drift_points(&self) -> &[u64] {
        &self.drift_points
    }
    /// Instances learned so far.
    pub fn seen(&self) -> u64 {
        self.seen
    }

    /// The first `min_window` predictions are the median of the candidates:
    /// a window of a few rows cannot tell candidates apart, and choosing one
    /// that diverges early (measured: a FIMTDD 477 off at row 3) dominates
    /// the RMSE of the whole run.
    fn warming_up(&self) -> bool {
        self.seen < self.cfg.min_window as u64
    }

    /// Vote members of every policy, and the chosen policy.
    fn plan(&self) -> (Vec<Vec<(usize, f64)>>, usize) {
        let mut members = Vec::with_capacity(self.policies.len());
        let mut cache: Option<(usize, Vec<usize>, Vec<f64>)> = None;
        for &(w, m) in &self.policies {
            if cache.as_ref().map(|c| c.0) != Some(w) {
                let win = &self.wins[w];
                cache = Some((w, win.ranking(), (0..self.models.len()).map(|i| win.weight(i)).collect()));
            }
            let c = cache.as_ref().expect("set above");
            members.push(if m == 1 { vec![(c.1[0], 1.0)] } else { top_members(&c.1, &c.2, m) });
        }
        (members, self.chosen_policy())
    }

    fn combine(members: &[(usize, f64)], pred: impl Fn(usize) -> f64) -> f64 {
        if members.len() == 1 {
            return pred(members[0].0);
        }
        let total: f64 = members.iter().map(|m| m.1).sum();
        members.iter().map(|&(i, w)| w / total * pred(i)).sum()
    }

    /// One row given every candidate's prediction; returns the selector's
    /// prediction and the candidates to reset.
    fn step(&mut self, y: f64, preds: &[f64]) -> (f64, Vec<usize>) {
        let (members, chosen) = self.plan();
        let policy_preds: Vec<f64> = members.iter().map(|m| Self::combine(m, |i| preds[i])).collect();
        let out = if self.warming_up() { median(preds.to_vec()) } else { policy_preds[chosen] };
        for w in &mut self.wins {
            w.push(y, preds);
        }
        self.meta.push(y, &policy_preds);
        let e = (y - out).abs();
        let v = if e == 0.0 { 0.0 } else { e / (e + self.err_ref) };
        self.err_ref = if self.seen == 0 { e } else { ERROR_REF_FADING * self.err_ref + (1.0 - ERROR_REF_FADING) * e };
        self.seen += 1;
        let mut reset = Vec::new();
        if let Some(ad) = self.adwin.as_mut() {
            let before = ad.mean();
            if ad.add(v) && ad.mean() > before {
                self.n_drifts += 1;
                self.drift_points.push(self.seen);
                let h = (ad.width() as usize).max(self.cfg.min_window);
                for w in &mut self.wins {
                    w.shrink(h);
                }
                self.meta.shrink(h);
                if self.cfg.reset_worst > 0 {
                    let order = self.ranking();
                    reset = order[order.len() - self.cfg.reset_worst..].to_vec();
                    reset.sort_unstable();
                    for &i in &reset {
                        self.models[i].reset();
                    }
                    self.n_resets += reset.len() as u64;
                }
            }
        }
        (out, reset)
    }
}

impl<R: Regressor> Regressor for AdaptiveModelSelectionRegressor<R> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }
    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        let preds: Vec<f64> = self
            .models
            .iter_mut()
            .map(|m| {
                let p = m.predict(x);
                m.learn(x, y, weight);
                p
            })
            .collect();
        self.step(y, &preds);
    }
    fn predict(&self, x: &[f64]) -> f64 {
        if self.warming_up() {
            return median(self.models.iter().map(|m| m.predict(x)).collect());
        }
        let (members, chosen) = self.plan();
        Self::combine(&members[chosen], |i| self.models[i].predict(x))
    }
    fn reset(&mut self) {
        self.models.iter_mut().for_each(|m| m.reset());
        self.wins.iter_mut().for_each(|w| *w = RWindow::new(w.metric, w.n, w.cap));
        self.meta = RWindow::new(self.meta.metric, self.meta.n, self.meta.cap);
        self.adwin = self.cfg.drift_delta.map(|d| Adwin::new(d).expect("checked"));
        self.err_ref = 0.0;
        self.seen = 0;
        self.n_drifts = 0;
        self.n_resets = 0;
        self.drift_points.clear();
    }
    fn model_bytes(&self) -> usize {
        let n = self.models.len();
        let wins: usize = self.wins.iter().chain(std::iter::once(&self.meta)).map(|w| w.cap * (w.n + 1) * 8).sum();
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + wins + n * 32
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, preds_out: &mut [f64]) {
        let nf = self.schema().n_features();
        let n = self.models.len();
        let all = vec![true; n];
        let mut start = 0;
        let mut row = vec![0.0; n];
        while start < ys.len() {
            let end = (start + BLOCK_ROWS).min(ys.len());
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let mut preds: Vec<Vec<f64>> =
                run_models(&self.exec, &mut self.models, &all, bx, by, bw).into_iter().map(|p| p.expect("all models run")).collect();
            for t in 0..by.len() {
                for i in 0..n {
                    row[i] = preds[i][t];
                }
                let (out, reset) = self.step(by[t], &row);
                preds_out[start + t] = out;
                if !reset.is_empty() && t + 1 < by.len() {
                    let mut mask = vec![false; n];
                    reset.iter().for_each(|&i| mask[i] = true);
                    let rest = run_models(&self.exec, &mut self.models, &mask, &bx[(t + 1) * nf..], &by[t + 1..], bw.map(|w| &w[t + 1..]));
                    for (i, r) in rest.into_iter().enumerate() {
                        if let Some(r) = r {
                            preds[i][t + 1..].copy_from_slice(&r);
                        }
                    }
                }
            }
            start = end;
        }
    }
}
