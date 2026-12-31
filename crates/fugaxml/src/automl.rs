//! Online AutoML: model selection over a pool of classifiers.
//!
//! * [`SuccessiveHalving`] and [`BanditClassifier`] (epsilon-greedy policy)
//!   port CapyMOA's `capymoa.automl` Python classes (BSD-3-Clause,
//!   `_successive_halving_classifier.py`, `_bandit_classifier.py`) to Rust.
//!   The algorithms are unchanged except for two defects of the bandit,
//!   documented in `docs/DECISIONS.md`: the burn-in counts rounds (training
//!   calls, as documented) instead of pulls, and the policy uses its own
//!   seeded generator instead of Python's unseeded global `random`.
//! * [`AutoClass`] (Bahri & Georgantas, IEEE BigData 2023) is implemented
//!   from the paper and from the confStream algorithm it builds on (Carnein
//!   et al., LION 2020); MOA's implementation was only observed as a black
//!   box. See the type documentation for the exact rules.
//!
//! # Execution model
//! Candidates never read each other's state. Whenever the set of models that
//! learn from an instance is known in advance (successive halving between
//! two rungs, AutoClass between two window ends), a block of instances is
//! processed model by model (optionally one thread per model), each model
//! recording its class probabilities for every row; the selection logic is
//! then replayed row by row from those records. Results are bit-identical
//! to the per-instance API and independent of the number of threads.

use std::sync::Arc;

use crate::arf_reg::{AdaptiveRandomForestRegressor, ArfRegConfig};
use crate::classifier::{argmax, normalize, Classifier};
use crate::ensemble::Executor;
use crate::error::{Error, Result};
use crate::eval::Metrics;
use crate::regression::Regressor;
use crate::rng::Rng;
use crate::schema::{FeatureKind, Schema};

/// Rows processed per model before the selection logic is replayed.
pub(crate) const BLOCK_ROWS: usize = 512;

/// `c1 / n1 > c2 / n2`, with an empty record counting as accuracy 0.
#[inline]
fn acc_gt(c1: u64, n1: u64, c2: u64, n2: u64) -> bool {
    match (n1, n2) {
        (0, _) => false,
        (_, 0) => c1 > 0,
        _ => (c1 as u128) * (n2 as u128) > (c2 as u128) * (n1 as u128),
    }
}

/// Accuracy in percent, computed as CapyMOA reports it.
#[inline]
fn acc_pct(c: u64, n: u64) -> f64 {
    if n == 0 {
        0.0
    } else {
        c as f64 / n as f64 * 100.0
    }
}

/// Metric used to rank the candidates. All are "higher is better" and are
/// computed prequentially over the instances each candidate was tested on.
/// Names as in CapyMOA's evaluators: "accuracy", "kappa", "kappa_t",
/// "kappa_m", "f1_score" (macro F1 over all classes), "precision" and
/// "recall" (macro averages). Kappa statistics are better suited than
/// accuracy to imbalanced or temporally dependent streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SelectionMetric {
    /// Share of correct predictions ("accuracy").
    Accuracy,
    /// Cohen's kappa: accuracy corrected for chance agreement ("kappa").
    Kappa,
    /// Kappa against the no-change classifier, which predicts the previous label ("kappa_t").
    KappaTemporal,
    /// Kappa against the majority-class classifier ("kappa_m").
    KappaM,
    /// Macro F1 over all classes ("f1_score").
    F1,
    /// Macro-averaged precision ("precision").
    Precision,
    /// Macro-averaged recall ("recall").
    Recall,
}

impl SelectionMetric {
    /// The metric of a CapyMOA evaluator name ("accuracy", "kappa", "kappa_t", "kappa_m",
    /// "f1_score" or "f1", "precision", "recall"); `None` for any other name.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "accuracy" => Self::Accuracy,
            "kappa" => Self::Kappa,
            "kappa_t" => Self::KappaTemporal,
            "kappa_m" => Self::KappaM,
            "f1_score" | "f1" => Self::F1,
            "precision" => Self::Precision,
            "recall" => Self::Recall,
            _ => return None,
        })
    }
}

/// Per-candidate prequential scores. Accuracy is kept as exact integer
/// counts (ties and comparisons identical to CapyMOA's); the other metrics
/// keep a full confusion matrix per candidate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Scores {
    metric: SelectionMetric,
    correct: Vec<u64>,
    seen: Vec<u64>,
    full: Vec<Metrics>,
}

impl Scores {
    fn new(metric: SelectionMetric, n: usize, k: usize) -> Self {
        let full = if metric == SelectionMetric::Accuracy { Vec::new() } else { vec![Metrics::new(k); n] };
        Self { metric, correct: vec![0; n], seen: vec![0; n], full }
    }

    fn reset(&mut self) {
        self.correct.iter_mut().for_each(|c| *c = 0);
        self.seen.iter_mut().for_each(|c| *c = 0);
        if let Some(k) = self.full.first().map(|m| m.n_classes()) {
            self.full.iter_mut().for_each(|m| *m = Metrics::new(k));
        }
    }

    #[inline]
    fn record(&mut self, i: usize, y: usize, pred: usize) {
        self.correct[i] += (pred == y) as u64;
        self.seen[i] += 1;
        if let Some(m) = self.full.get_mut(i) {
            m.update(y, pred, 1.0);
        }
    }

    /// Score in percent (0 for a candidate not tested yet or an undefined value).
    fn score(&self, i: usize) -> f64 {
        if self.metric == SelectionMetric::Accuracy {
            return acc_pct(self.correct[i], self.seen[i]);
        }
        if self.seen[i] == 0 {
            return 0.0;
        }
        let m = &self.full[i];
        let v = match self.metric {
            SelectionMetric::Accuracy => unreachable!("handled above"),
            SelectionMetric::Kappa => m.kappa(),
            SelectionMetric::KappaTemporal => m.kappa_temporal(),
            SelectionMetric::KappaM => m.kappa_m(),
            SelectionMetric::F1 => m.macro_f1_all_classes(),
            SelectionMetric::Precision => m.macro_precision(),
            SelectionMetric::Recall => m.macro_recall(),
        };
        if v.is_finite() { v * 100.0 } else { 0.0 }
    }

    /// Candidate `i` is strictly better than `j`.
    #[inline]
    fn better(&self, i: usize, j: usize) -> bool {
        if self.metric == SelectionMetric::Accuracy {
            return acc_gt(self.correct[i], self.seen[i], self.correct[j], self.seen[j]);
        }
        self.seen[i] > 0 && self.score(i) > self.score(j)
    }

    fn all(&self) -> Vec<f64> {
        (0..self.seen.len()).map(|i| self.score(i)).collect()
    }

    fn accuracies(&self) -> Vec<f64> {
        self.correct.iter().zip(&self.seen).map(|(&c, &n)| acc_pct(c, n)).collect()
    }
}

pub(crate) fn check_pool<'a>(mut schemas: impl Iterator<Item = &'a Schema>) -> Result<()> {
    let first = schemas.next().ok_or_else(|| Error::InvalidConfig("at least one model is required".into()))?;
    let (nf, k) = (first.n_features(), first.n_classes());
    for s in schemas {
        if s.n_features() != nf || s.n_classes() != k {
            return Err(Error::InvalidConfig("all models must share the same schema".into()));
        }
    }
    Ok(())
}

/// One work item of the parallel phase: a model and its probability record.
struct Work<'a, C> {
    model: &'a mut C,
    proba: Vec<f64>,
}

/// Runs `prequential_block` of each selected model over the rows, in parallel.
pub(crate) fn run_models<C: Classifier>(
    exec: &Executor,
    models: &mut [C],
    active: &[bool],
    xs: &[f64],
    ys: &[u32],
    weights: Option<&[f64]>,
    k: usize,
) -> Vec<Option<Vec<f64>>> {
    let n = ys.len();
    let mut idx = Vec::new();
    let mut work: Vec<Work<'_, C>> = Vec::new();
    for (i, m) in models.iter_mut().enumerate() {
        if active[i] {
            idx.push(i);
            work.push(Work { model: m, proba: vec![0.0; n * k] });
        }
    }
    exec.for_each(&mut work, |w| w.model.prequential_block(xs, ys, weights, &mut w.proba));
    let mut out: Vec<Option<Vec<f64>>> = (0..active.len()).map(|_| None).collect();
    for (i, w) in idx.into_iter().zip(work) {
        out[i] = Some(w.proba);
    }
    out
}

// ---------------------------------------------------------------------------
// Successive halving
// ---------------------------------------------------------------------------

/// Successive halving over a fixed pool (Jamieson & Talwalkar 2016), as in
/// CapyMOA's `SuccessiveHalvingClassifier`.
///
/// Every active model is tested then trained on each instance. After `r`
/// instances (a rung) the active models are ranked by cumulative accuracy
/// (stable, best first) and only `max(min_models, ceil(s / eta))` stay
/// active; `r` is recomputed so that the remaining budget is spread over the
/// remaining rungs. Predictions come from the model whose cumulative accuracy
/// most recently exceeded the previous best one's.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SuccessiveHalving<C> {
    models: Vec<C>,
    scores: Scores,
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

/// `math.ceil(math.log(x, base))` as Python computes it.
fn ceil_log(x: f64, base: f64) -> i64 {
    (x.ln() / base.ln()).ceil() as i64
}

impl<C: Classifier> SuccessiveHalving<C> {
    /// `budget`: total model updates (default 10 000); ignored when
    /// `max_instances` is given (then `ceil(2 * n * max_instances / eta)`).
    /// `n_jobs`: threads used to train the active models (1 = sequential,
    /// 0 = all cores); results do not depend on it.
    pub fn new(
        models: Vec<C>,
        max_instances: Option<u64>,
        budget: Option<u64>,
        eta: f64,
        min_models: usize,
        n_jobs: usize,
    ) -> Result<Self> {
        Self::with_metric(models, max_instances, budget, eta, min_models, n_jobs, SelectionMetric::Accuracy)
    }

    /// Like [`SuccessiveHalving::new`], ranking the models by `metric`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_metric(
        models: Vec<C>,
        max_instances: Option<u64>,
        budget: Option<u64>,
        eta: f64,
        min_models: usize,
        n_jobs: usize,
        metric: SelectionMetric,
    ) -> Result<Self> {
        check_pool(models.iter().map(|m| m.schema()))?;
        if !(eta > 1.0 && eta.is_finite()) {
            return Err(Error::InvalidConfig(format!("eta must be > 1, got {eta}")));
        }
        let n = models.len();
        let budget = match max_instances {
            Some(mi) => (2.0 * n as f64 * mi as f64 / eta).ceil() as u64,
            None => budget.unwrap_or(10_000),
        };
        let k = models[0].schema().n_classes();
        let mut sh = Self {
            scores: Scores::new(metric, n, k),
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
    pub fn models(&self) -> &[C] {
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
    /// The `max_instances` given to the constructor.
    pub fn max_instances(&self) -> Option<u64> {
        self.max_instances
    }
    /// Model indices; the first `n_active()` are the active models, in the order of the
    /// ranking made when the last rung closed (best first).
    pub fn rankings(&self) -> &[usize] {
        &self.rankings
    }
    /// Cumulative accuracy (percent) of each model over the instances it was trained on.
    pub fn accuracies(&self) -> Vec<f64> {
        self.scores.accuracies()
    }

    /// Selection metric of each model (percent), the one used for ranking.
    pub fn scores(&self) -> Vec<f64> {
        self.scores.all()
    }

    /// Metric the models are ranked by.
    pub fn metric(&self) -> SelectionMetric {
        self.scores.metric
    }

    #[inline]
    fn record(&mut self, i: usize, y: usize, pred: usize) {
        self.scores.record(i, y, pred);
        if self.scores.better(i, self.best) {
            self.best = i;
        }
    }

    /// End-of-instance bookkeeping: counts the instance and closes a rung when due.
    fn end_instance(&mut self) {
        self.iterations += 1;
        if self.s > self.min_models && self.iterations as i64 >= self.r {
            self.n_rungs += 1;
            self.budget_used += self.s as i64 * self.r;
            let scores = &self.scores;
            // Stable sort, best first (Python's `sorted(..., reverse=True)`).
            self.rankings[..self.s].sort_by(|&a, &b| {
                if scores.better(b, a) {
                    std::cmp::Ordering::Greater
                } else if scores.better(a, b) {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            let cutoff = self.min_models.max((self.s as f64 / self.eta).ceil() as usize);
            self.s = cutoff;
            let n = self.models.len();
            let remaining = 1.max(ceil_log(n as f64, self.eta) - self.n_rungs as i64);
            self.r = ((self.budget as i64 - self.budget_used) as f64 / (self.s as f64 * remaining as f64)).floor() as i64;
            self.iterations = 0;
        }
    }

    /// Rows that can be processed before the next rung can close.
    fn rows_until_rung(&self) -> usize {
        if self.s > self.min_models {
            (self.r - self.iterations as i64).max(1) as usize
        } else {
            usize::MAX
        }
    }
}

impl<C: Classifier> Classifier for SuccessiveHalving<C> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let k = self.schema().n_classes();
        let mut buf = vec![0.0; k];
        for j in 0..self.s {
            let i = self.rankings[j];
            let has = self.models[i].test_then_train(x, y, weight, &mut buf);
            let pred = if has { argmax(&buf) } else { 0 };
            self.record(i, y, pred);
        }
        self.end_instance();
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.models[self.best].votes_into(x, out)
    }

    fn reset(&mut self) {
        self.models.iter_mut().for_each(|m| m.reset());
        self.restart();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + self.models.len() * 24
    }

    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let nf = self.schema().n_features();
        let k = self.schema().n_classes();
        let n_models = self.models.len();
        let mut start = 0;
        while start < ys.len() {
            let len = self.rows_until_rung().min(BLOCK_ROWS).min(ys.len() - start);
            let end = start + len;
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let mut active = vec![false; n_models];
            for &i in &self.rankings[..self.s] {
                active[i] = true;
            }
            let probas = run_models(&self.exec, &mut self.models, &active, bx, by, bw, k);
            for t in 0..len {
                let out = &mut proba_out[(start + t) * k..(start + t + 1) * k];
                match &probas[self.best] {
                    Some(p) => out.copy_from_slice(&p[t * k..(t + 1) * k]),
                    None => self.models[self.best].predict_proba_into(&bx[t * nf..(t + 1) * nf], out),
                }
                let y = by[t] as usize;
                for j in 0..self.s {
                    let i = self.rankings[j];
                    let p = probas[i].as_ref().expect("active model has a record");
                    self.record(i, y, argmax(&p[t * k..(t + 1) * k]));
                }
                self.end_instance();
            }
            start = end;
        }
    }
}

// ---------------------------------------------------------------------------
// Bandit (epsilon-greedy)
// ---------------------------------------------------------------------------

/// Bandit model selection with CapyMOA's epsilon-greedy policy.
///
/// Each model is an arm. During the first `burn_in` rounds every arm is
/// tested and trained on each instance; afterwards one arm per instance:
/// a uniformly random one with probability `epsilon`, otherwise the arm
/// with the best mean reward. The reward of a pull is the arm's cumulative
/// accuracy (percent) after the pull; predictions come from the arm with the
/// best mean reward.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BanditClassifier<C> {
    models: Vec<C>,
    scores: Scores,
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

impl<C: Classifier> BanditClassifier<C> {
    /// A bandit over `models` rewarded by accuracy. `epsilon` (in `[0, 1]`): probability of
    /// pulling a random arm; `burn_in`: first rounds in which every arm is pulled; `seed`:
    /// seed of the policy's generator.
    pub fn new(models: Vec<C>, epsilon: f64, burn_in: u64, seed: u64) -> Result<Self> {
        Self::with_metric(models, epsilon, burn_in, seed, SelectionMetric::Accuracy)
    }

    /// Like [`BanditClassifier::new`]; the reward and the choice of the best
    /// arm use `metric`.
    pub fn with_metric(models: Vec<C>, epsilon: f64, burn_in: u64, seed: u64, metric: SelectionMetric) -> Result<Self> {
        check_pool(models.iter().map(|m| m.schema()))?;
        if !(0.0..=1.0).contains(&epsilon) {
            return Err(Error::InvalidConfig(format!("epsilon must be in [0, 1], got {epsilon}")));
        }
        let n = models.len();
        let k = models[0].schema().n_classes();
        Ok(Self {
            models,
            scores: Scores::new(metric, n, k),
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
    pub fn models(&self) -> &[C] {
        &self.models
    }
    /// Arm with the best mean reward (used for predictions).
    pub fn best_arm(&self) -> usize {
        let mut best = 0;
        let mut best_v = f64::NEG_INFINITY;
        for (a, (&r, &c)) in self.rewards.iter().zip(&self.counts).enumerate() {
            let v = r / c.max(1) as f64;
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best
    }
    /// Model whose cumulative accuracy most recently exceeded the previous best one's.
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
    /// Cumulative accuracy (percent) of each arm over the instances it was pulled on.
    pub fn accuracies(&self) -> Vec<f64> {
        self.scores.accuracies()
    }

    /// Selection metric of each arm (percent), the one used as reward.
    pub fn scores(&self) -> Vec<f64> {
        self.scores.all()
    }

    /// Metric used as reward and to choose the best model.
    pub fn metric(&self) -> SelectionMetric {
        self.scores.metric
    }

    /// Arms to pull this round: `None` = all of them.
    fn pull(&mut self) -> Option<usize> {
        if self.rounds < self.burn_in {
            return None;
        }
        if self.rng.next_f64() < self.epsilon {
            return Some(self.rng.below(self.models.len() as u32) as usize);
        }
        Some(self.best_arm())
    }

    /// Tests then trains arm `a`; writes its votes into `buf`, returns the flag.
    fn play(&mut self, a: usize, x: &[f64], y: usize, weight: f64, buf: &mut [f64]) -> bool {
        let has = self.models[a].test_then_train(x, y, weight, buf);
        let pred = if has { argmax(buf) } else { 0 };
        self.scores.record(a, y, pred);
        self.rewards[a] += self.scores.score(a);
        self.counts[a] += 1;
        self.total_pulls += 1;
        let b = self.best_model;
        if self.scores.better(a, b) {
            self.best_model = a;
        }
        has
    }

    /// One round; when `pred_out` is given, it receives the prediction made
    /// before training (arm `best_arm()`, uniform when it has no information).
    fn round(&mut self, x: &[f64], y: usize, weight: f64, mut pred_out: Option<&mut [f64]>) {
        let k = self.models[0].schema().n_classes();
        let best = self.best_arm();
        let arms = self.pull();
        let order: Vec<usize> = match arms {
            None => (0..self.models.len()).collect(),
            Some(a) => vec![a],
        };
        if let Some(o) = pred_out.as_deref_mut() {
            if !order.contains(&best) {
                self.models[best].predict_proba_into(x, o);
                pred_out = None;
            }
        }
        let mut buf = vec![0.0; k];
        for a in order {
            let has = self.play(a, x, y, weight, &mut buf);
            if a == best {
                if let Some(o) = pred_out.take() {
                    if has {
                        o.copy_from_slice(&buf);
                    } else {
                        o.fill(1.0 / k as f64);
                    }
                }
            }
        }
        self.rounds += 1;
    }
}

impl<C: Classifier> Classifier for BanditClassifier<C> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }
    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        self.round(x, y, weight, None);
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.models[self.best_arm()].votes_into(x, out)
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
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + self.models.len() * 40
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let nf = self.schema().n_features();
        let k = self.schema().n_classes();
        for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
            let w = weights.map_or(1.0, |w| w[i]);
            self.round(x, y as usize, w, Some(&mut proba_out[i * k..(i + 1) * k]));
        }
    }
}

// ---------------------------------------------------------------------------
// AutoClass
// ---------------------------------------------------------------------------

/// How a hyperparameter of a candidate algorithm is explored.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ParamKind {
    /// Integer in `[lo, hi]` (sampled values are rounded).
    Integer,
    /// Real number in `[lo, hi]`.
    Float,
    /// Kept at its default value.
    Fixed,
}

/// Kind, default value and range of one hyperparameter of a candidate algorithm.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ParamSpec {
    /// How the hyperparameter is explored.
    pub kind: ParamKind,
    /// Value in the default configuration of the algorithm; the only value used when `Fixed`.
    pub default: f64,
    /// Lowest value that can be sampled (inclusive).
    pub lo: f64,
    /// Highest value that can be sampled (inclusive).
    pub hi: f64,
}

/// A candidate algorithm: the hyperparameters passed to the model factory, in order.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlgorithmSpec {
    /// The hyperparameters, in the order the model factory receives their values.
    pub params: Vec<ParamSpec>,
}

/// Settings of [`AutoClass`]; names follow the JSON configuration of MOA's
/// `AutoClass` (`windowSize`, `ensembleSize`, ...).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AutoClassConfig {
    /// Instances between two window ends, and the length of the record of correct
    /// predictions kept for each member (default 1000).
    pub window_size: usize,
    /// Members the ensemble grows to before a new configuration must replace one (default 10).
    pub ensemble_size: usize,
    /// Configurations created at each window end (default 10).
    pub new_configurations: usize,
    /// Warm-start new configurations on the instances of the last window.
    pub keep_current_model: bool,
    /// Fading of the sampling standard deviation: `sigma <- sigma * 2^-lambda` per generation.
    pub lambda: f64,
    /// Never replace the last ensemble member of an algorithm.
    pub prevent_algorithm_death: bool,
    /// Never replace the member with the best accuracy on the last window.
    pub keep_global_incumbent: bool,
    /// Never replace the best member of each algorithm.
    pub keep_algorithm_incumbents: bool,
    /// Never replace the default configurations the ensemble started with.
    pub keep_initial_configurations: bool,
    /// New configurations run for one window in a test ensemble and enter
    /// the ensemble with their measured accuracy; otherwise they enter at
    /// once with the accuracy predicted by a per-algorithm ARF regressor.
    pub use_test_ensemble: bool,
    /// Probability, per tunable hyperparameter of a new configuration, that its sampling
    /// standard deviation goes back to `(hi - lo) / 2`; in `[0, 1]` (default 0.01).
    pub reset_probability: f64,
    /// Number of members whose votes form the prediction.
    pub active_classifiers: usize,
    /// Weight the votes of the active members by their window accuracy.
    pub weight_classifiers: bool,
    /// Seed of the generator that draws parents, hyperparameter values and replaced members.
    pub seed: u64,
    /// Threads used to run the members over a block of rows (1 = sequential, 0 = all cores).
    pub n_jobs: usize,
}

impl Default for AutoClassConfig {
    /// The values of CapyMOA's example `settings_autoclass.json`.
    fn default() -> Self {
        Self {
            window_size: 1000,
            ensemble_size: 10,
            new_configurations: 10,
            keep_current_model: true,
            lambda: 0.05,
            prevent_algorithm_death: true,
            keep_global_incumbent: true,
            keep_algorithm_incumbents: true,
            keep_initial_configurations: true,
            use_test_ensemble: true,
            reset_probability: 0.01,
            active_classifiers: 1,
            weight_classifiers: false,
            seed: 0,
            n_jobs: 1,
        }
    }
}

/// Builds the model of a configuration: `algorithm` indexes the algorithm
/// list, `params` follows its [`AlgorithmSpec`]. `None` = cannot be built
/// (the configuration is skipped).
pub trait ModelFactory<C>: Send + Sync {
    /// The model of algorithm `algorithm` with the hyperparameter values `params`, or `None`.
    fn build(&mut self, algorithm: usize, params: &[f64]) -> Option<C>;
}

impl<C, F: FnMut(usize, &[f64]) -> Option<C> + Send + Sync> ModelFactory<C> for F {
    fn build(&mut self, algorithm: usize, params: &[f64]) -> Option<C> {
        self(algorithm, params)
    }
}

/// Prequential correctness of a member over the last `window_size` instances.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct History {
    bits: Vec<bool>,
    pos: usize,
    correct: u32,
}

impl History {
    fn new(h: usize) -> Self {
        Self { bits: vec![false; h], pos: 0, correct: 0 }
    }
    #[inline]
    fn push(&mut self, ok: bool) {
        let old = std::mem::replace(&mut self.bits[self.pos], ok);
        self.correct = self.correct + ok as u32 - old as u32;
        self.pos += 1;
        if self.pos == self.bits.len() {
            self.pos = 0;
        }
    }
}

/// A configuration and its model.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Member<C> {
    model: C,
    algorithm: usize,
    params: Vec<f64>,
    sigma: Vec<f64>,
    is_default: bool,
    hist: History,
    perf: f64,
}

impl<C> Member<C> {
    /// The model trained with this configuration.
    pub fn model(&self) -> &C {
        &self.model
    }
    /// Index of its algorithm in the algorithm list.
    pub fn algorithm(&self) -> usize {
        self.algorithm
    }
    /// Hyperparameter values, in the order of the algorithm's `AlgorithmSpec`.
    pub fn params(&self) -> &[f64] {
        &self.params
    }
    /// Whether this is the default configuration of its algorithm (an initial member).
    pub fn is_default(&self) -> bool {
        self.is_default
    }
    /// Accuracy on the last complete window (0..1).
    pub fn performance(&self) -> f64 {
        self.perf
    }
    /// Correct predictions among the last `window_size` instances.
    pub fn window_correct(&self) -> u32 {
        self.hist.correct
    }
}

/// AutoClass: online algorithm selection and configuration
/// (Bahri & Georgantas, IEEE BigData 2023), an evolutionary ensemble of
/// configurations in the style of confStream (Carnein et al., LION 2020).
///
/// * The ensemble starts with the default configuration of every algorithm.
///   Every member (and every member of the test ensemble) is tested then
///   trained on each instance, and its correctness over the last
///   `window_size` instances is kept.
/// * Prediction: the `active_classifiers` ensemble members with the most
///   correct predictions in the last `window_size` instances (ties: lower
///   index) vote; with one active member its probabilities are returned.
/// * Every `window_size` instances: each member's performance is its
///   prequential accuracy on that window; the test ensemble (new
///   configurations created at the previous window end) is merged into the
///   ensemble; then `new_configurations` children are created. A parent is
///   drawn with probability proportional to its performance; the child keeps
///   the parent's algorithm and samples each tunable hyperparameter from a
///   normal distribution centred on the parent's value, truncated to the
///   range, with standard deviation `sigma_parent * 2^-lambda`
///   (initially `(hi - lo) / 2`; reset to that value with probability
///   `reset_probability`). With `keep_current_model` the child is trained on
///   the instances of the last window before it starts.
/// * Merging a configuration with performance `p`: it is appended while the
///   ensemble has fewer than `ensemble_size` members; otherwise it replaces a
///   member drawn among the unprotected ones with performance below `p`, with
///   probability proportional to `1 - performance` (worse members are more
///   likely to go); if there is none it is discarded. Protected: the global
///   incumbent, the best member of each algorithm, the initial (default)
///   configurations and the last member of an algorithm, each according to
///   its switch.
///
/// Differences from MOA's implementation observed as a black box (see
/// `docs/DECISIONS.md`): MOA scores a new configuration after training it on
/// the window it is scored on (which favours kNN with small `k`), copies the
/// parent's model and trains it again on instances it has already seen, and
/// ignores the random seed.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct AutoClass<C, F> {
    cfg: AutoClassConfig,
    algorithms: Vec<AlgorithmSpec>,
    ensemble: Vec<Member<C>>,
    candidates: Vec<Member<C>>,
    buf_x: Vec<f64>,
    buf_y: Vec<u32>,
    buf_pos: usize,
    buf_len: usize,
    seen: u64,
    windows: u64,
    surrogates: Vec<Option<AdaptiveRandomForestRegressor>>,
    rng: Rng,
    factory: F,
    nf: usize,
    k: usize,
    exec: Executor,
}

fn truncated_normal(rng: &mut Rng, mu: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
    if !(sigma > 0.0) || !(hi > lo) {
        return mu.clamp(lo, hi);
    }
    for _ in 0..100 {
        let v = mu + sigma * rng.gaussian();
        if v >= lo && v <= hi {
            return v;
        }
    }
    lo + (hi - lo) * rng.next_f64()
}

impl<C: Classifier, F: ModelFactory<C>> AutoClass<C, F> {
    /// An AutoClass over `algorithms` that starts with the default configuration of each
    /// one, built by `factory`. Fails on an empty list, a setting out of range, a default
    /// outside its range, a default configuration the factory cannot build, or models
    /// with different schemas.
    pub fn new(algorithms: Vec<AlgorithmSpec>, cfg: AutoClassConfig, factory: F) -> Result<Self> {
        if algorithms.is_empty() {
            return Err(Error::InvalidConfig("at least one algorithm is required".into()));
        }
        if cfg.window_size == 0 {
            return Err(Error::InvalidConfig("window_size must be >= 1".into()));
        }
        if cfg.active_classifiers == 0 {
            return Err(Error::InvalidConfig("active_classifiers must be >= 1".into()));
        }
        if !(0.0..=1.0).contains(&cfg.reset_probability) {
            return Err(Error::InvalidConfig("reset_probability must be in [0, 1]".into()));
        }
        if !cfg.lambda.is_finite() {
            return Err(Error::InvalidConfig("lambda must be finite".into()));
        }
        for a in &algorithms {
            for p in &a.params {
                if p.kind != ParamKind::Fixed && !(p.lo <= p.hi && p.default >= p.lo && p.default <= p.hi) {
                    return Err(Error::InvalidConfig(format!(
                        "parameter range [{}, {}] must contain its value {}",
                        p.lo, p.hi, p.default
                    )));
                }
            }
        }
        let exec = Executor::new(cfg.n_jobs)?;
        let mut ac = Self {
            rng: Rng::new(cfg.seed),
            cfg,
            surrogates: algorithms.iter().map(|_| None).collect(),
            algorithms,
            ensemble: Vec::new(),
            candidates: Vec::new(),
            buf_x: Vec::new(),
            buf_y: Vec::new(),
            buf_pos: 0,
            buf_len: 0,
            seen: 0,
            windows: 0,
            factory,
            nf: 0,
            k: 0,
            exec,
        };
        ac.init_ensemble()?;
        Ok(ac)
    }

    fn init_ensemble(&mut self) -> Result<()> {
        let h = self.cfg.window_size;
        self.ensemble.clear();
        for a in 0..self.algorithms.len() {
            let params: Vec<f64> = self.algorithms[a].params.iter().map(|p| p.default).collect();
            let sigma = self.algorithms[a].params.iter().map(|p| (p.hi - p.lo) / 2.0).collect();
            let model = self
                .factory
                .build(a, &params)
                .ok_or_else(|| Error::InvalidConfig(format!("cannot build the default configuration of algorithm {a}")))?;
            self.ensemble.push(Member { model, algorithm: a, params, sigma, is_default: true, hist: History::new(h), perf: 0.0 });
        }
        check_pool(self.ensemble.iter().map(|m| m.model.schema()))?;
        let s = self.ensemble[0].model.schema();
        self.nf = s.n_features();
        self.k = s.n_classes();
        self.buf_x = vec![0.0; h * self.nf];
        self.buf_y = vec![0; h];
        Ok(())
    }

    /// The settings given to the constructor.
    pub fn config(&self) -> &AutoClassConfig {
        &self.cfg
    }
    /// The candidate algorithms and their hyperparameters.
    pub fn algorithms(&self) -> &[AlgorithmSpec] {
        &self.algorithms
    }
    /// The ensemble: the configurations the prediction is chosen among.
    pub fn ensemble(&self) -> &[Member<C>] {
        &self.ensemble
    }
    /// The test ensemble: configurations created at the last window end, evaluated until
    /// the next one (empty without `use_test_ensemble`).
    pub fn candidates(&self) -> &[Member<C>] {
        &self.candidates
    }
    /// Instances learned so far.
    pub fn instances_seen(&self) -> u64 {
        self.seen
    }
    /// Window ends processed so far.
    pub fn windows(&self) -> u64 {
        self.windows
    }
    /// The model factory.
    pub fn factory(&self) -> &F {
        &self.factory
    }
    /// The model factory, mutable.
    pub fn factory_mut(&mut self) -> &mut F {
        &mut self.factory
    }

    /// Ensemble members that form the prediction (best window record first).
    pub fn active_members(&self) -> Vec<usize> {
        let a = self.cfg.active_classifiers;
        if a == 1 {
            return vec![self.incumbent()];
        }
        let mut idx: Vec<usize> = (0..self.ensemble.len()).collect();
        idx.sort_by(|&x, &y| self.ensemble[y].hist.correct.cmp(&self.ensemble[x].hist.correct));
        idx.truncate(a);
        idx
    }

    /// Index of the best member (the incumbent).
    pub fn incumbent(&self) -> usize {
        let mut best = 0;
        for (i, m) in self.ensemble.iter().enumerate() {
            if m.hist.correct > self.ensemble[best].hist.correct {
                best = i;
            }
        }
        best
    }

    /// Combines the votes of the active members (`vote(i, out) -> has`).
    /// With several active members, `vote` must give probabilities
    /// (uniform when a member has no information).
    fn combine(&self, out: &mut [f64], mut vote: impl FnMut(usize, &mut [f64]) -> bool) -> bool {
        if self.cfg.active_classifiers == 1 {
            return vote(self.incumbent(), out);
        }
        let active = self.active_members();
        let h = self.cfg.window_size as f64;
        let mut tmp = vec![0.0; self.k];
        out.fill(0.0);
        let mut any = false;
        for i in active {
            if vote(i, &mut tmp) {
                let w = if self.cfg.weight_classifiers { self.ensemble[i].hist.correct as f64 / h } else { 1.0 };
                for (o, v) in out.iter_mut().zip(&tmp) {
                    *o += w * v;
                }
                any = true;
            }
        }
        any && normalize(out)
    }

    fn push_buffer(&mut self, x: &[f64], y: u32) {
        let h = self.cfg.window_size;
        self.buf_x[self.buf_pos * self.nf..(self.buf_pos + 1) * self.nf].copy_from_slice(x);
        self.buf_y[self.buf_pos] = y;
        self.buf_pos = (self.buf_pos + 1) % h;
        self.buf_len = (self.buf_len + 1).min(h);
    }

    /// Indices of the buffered instances in arrival order.
    fn buffer_order(&self) -> impl Iterator<Item = usize> {
        let h = self.cfg.window_size;
        let start = if self.buf_len < h { 0 } else { self.buf_pos };
        let len = self.buf_len;
        (0..len).map(move |i| (start + i) % h)
    }

    fn end_instance(&mut self) {
        self.seen += 1;
        if self.seen % self.cfg.window_size as u64 == 0 {
            self.window_end();
        }
    }

    fn protected(&self) -> Vec<bool> {
        let n = self.ensemble.len();
        let mut prot = vec![false; n];
        if n == 0 {
            return prot;
        }
        if self.cfg.keep_global_incumbent {
            let mut best = 0;
            for i in 1..n {
                if self.ensemble[i].perf > self.ensemble[best].perf {
                    best = i;
                }
            }
            prot[best] = true;
        }
        let na = self.algorithms.len();
        if self.cfg.keep_algorithm_incumbents {
            let mut best: Vec<Option<usize>> = vec![None; na];
            for (i, m) in self.ensemble.iter().enumerate() {
                let b = &mut best[m.algorithm];
                if b.map_or(true, |j| m.perf > self.ensemble[j].perf) {
                    *b = Some(i);
                }
            }
            best.into_iter().flatten().for_each(|i| prot[i] = true);
        }
        if self.cfg.prevent_algorithm_death {
            let mut count = vec![0usize; na];
            self.ensemble.iter().for_each(|m| count[m.algorithm] += 1);
            for (i, m) in self.ensemble.iter().enumerate() {
                if count[m.algorithm] == 1 {
                    prot[i] = true;
                }
            }
        }
        if self.cfg.keep_initial_configurations {
            for (i, m) in self.ensemble.iter().enumerate() {
                if m.is_default {
                    prot[i] = true;
                }
            }
        }
        prot
    }

    /// Offers a configuration with performance `member.perf` to the ensemble.
    fn integrate(&mut self, member: Member<C>) {
        if self.ensemble.len() < self.cfg.ensemble_size {
            self.ensemble.push(member);
            return;
        }
        let prot = self.protected();
        let p = member.perf;
        let pool: Vec<usize> = (0..self.ensemble.len()).filter(|&i| !prot[i] && self.ensemble[i].perf < p).collect();
        if pool.is_empty() {
            return;
        }
        let weights: Vec<f64> = pool.iter().map(|&i| 1.0 - self.ensemble[i].perf + 1e-9).collect();
        let total: f64 = weights.iter().sum();
        let mut u = self.rng.next_f64() * total;
        let mut victim = *pool.last().expect("non-empty");
        for (&i, &w) in pool.iter().zip(&weights) {
            if u < w {
                victim = i;
                break;
            }
            u -= w;
        }
        self.ensemble[victim] = member;
    }

    fn sample_parent(&mut self) -> usize {
        let total: f64 = self.ensemble.iter().map(|m| m.perf).sum();
        let n = self.ensemble.len();
        if !(total > 0.0) {
            return self.rng.below(n as u32) as usize;
        }
        let mut u = self.rng.next_f64() * total;
        for (i, m) in self.ensemble.iter().enumerate() {
            if u < m.perf {
                return i;
            }
            u -= m.perf;
        }
        n - 1
    }

    fn normalised(spec: &AlgorithmSpec, params: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = spec
            .params
            .iter()
            .zip(params)
            .filter(|(s, _)| s.kind != ParamKind::Fixed)
            .map(|(s, &x)| if s.hi > s.lo { (x - s.lo) / (s.hi - s.lo) } else { 0.0 })
            .collect();
        if v.is_empty() {
            v.push(0.0);
        }
        v
    }

    fn surrogate(&mut self, a: usize) -> &mut AdaptiveRandomForestRegressor {
        if self.surrogates[a].is_none() {
            let d = Self::normalised(&self.algorithms[a], &self.algorithms[a].params.iter().map(|p| p.default).collect::<Vec<_>>()).len();
            let schema = Arc::new(Schema::regression(vec![FeatureKind::Numeric; d]).expect("at least one feature"));
            let cfg = ArfRegConfig { n_trees: 10, seed: self.cfg.seed.wrapping_add(a as u64), ..ArfRegConfig::default() };
            self.surrogates[a] = Some(AdaptiveRandomForestRegressor::new(schema, cfg).expect("valid surrogate config"));
        }
        self.surrogates[a].as_mut().expect("just built")
    }

    fn window_end(&mut self) {
        self.windows += 1;
        let h = self.cfg.window_size as f64;
        for m in self.ensemble.iter_mut().chain(self.candidates.iter_mut()) {
            m.perf = m.hist.correct as f64 / h;
        }
        for c in std::mem::take(&mut self.candidates) {
            self.integrate(c);
        }
        if !self.cfg.use_test_ensemble {
            for i in 0..self.ensemble.len() {
                let a = self.ensemble[i].algorithm;
                let x = Self::normalised(&self.algorithms[a], &self.ensemble[i].params);
                let perf = self.ensemble[i].perf;
                self.surrogate(a).learn(&x, perf, 1.0);
            }
        }
        let order: Vec<usize> = self.buffer_order().collect();
        let mut children = Vec::with_capacity(self.cfg.new_configurations);
        for _ in 0..self.cfg.new_configurations {
            let p = self.sample_parent();
            let a = self.ensemble[p].algorithm;
            let spec = self.algorithms[a].clone();
            let mut params = self.ensemble[p].params.clone();
            let mut sigma = self.ensemble[p].sigma.clone();
            let fade = 2f64.powf(-self.cfg.lambda);
            for (j, s) in spec.params.iter().enumerate() {
                if s.kind == ParamKind::Fixed {
                    continue;
                }
                sigma[j] *= fade;
                if self.rng.next_f64() < self.cfg.reset_probability {
                    sigma[j] = (s.hi - s.lo) / 2.0;
                }
                let v = truncated_normal(&mut self.rng, params[j], sigma[j], s.lo, s.hi);
                params[j] = if s.kind == ParamKind::Integer { v.round().clamp(s.lo, s.hi) } else { v };
            }
            let Some(mut model) = self.factory.build(a, &params) else { continue };
            if self.cfg.keep_current_model {
                for &i in &order {
                    model.learn(&self.buf_x[i * self.nf..(i + 1) * self.nf], self.buf_y[i] as usize, 1.0);
                }
            }
            let mut child = Member {
                model,
                algorithm: a,
                params,
                sigma,
                is_default: false,
                hist: History::new(self.cfg.window_size),
                perf: 0.0,
            };
            if !self.cfg.use_test_ensemble {
                let x = Self::normalised(&spec, &child.params);
                child.perf = self.surrogate(a).predict(&x);
            }
            children.push(child);
        }
        if self.cfg.use_test_ensemble {
            self.candidates = children;
        } else {
            for c in children {
                self.integrate(c);
            }
        }
    }

    fn rows_until_window_end(&self) -> usize {
        let h = self.cfg.window_size as u64;
        (h - self.seen % h) as usize
    }
}

impl<C: Classifier, F: ModelFactory<C>> Classifier for AutoClass<C, F> {
    fn schema(&self) -> &Schema {
        self.ensemble[0].model.schema()
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let mut buf = vec![0.0; self.k];
        for m in self.ensemble.iter_mut().chain(self.candidates.iter_mut()) {
            let has = m.model.test_then_train(x, y, weight, &mut buf);
            m.hist.push(has && argmax(&buf) == y || !has && y == 0);
        }
        self.push_buffer(x, y as u32);
        self.end_instance();
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        if self.cfg.active_classifiers == 1 {
            return self.ensemble[self.incumbent()].model.votes_into(x, out);
        }
        self.combine(out, |i, o| {
            self.ensemble[i].model.predict_proba_into(x, o);
            true
        })
    }

    fn reset(&mut self) {
        self.candidates.clear();
        self.surrogates.iter_mut().for_each(|s| *s = None);
        self.buf_pos = 0;
        self.buf_len = 0;
        self.seen = 0;
        self.windows = 0;
        self.rng = Rng::new(self.cfg.seed);
        self.init_ensemble().expect("the default configurations were built before");
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.ensemble.iter().chain(&self.candidates).map(|m| m.model.model_bytes() + m.hist.bits.len() + 64).sum::<usize>()
            + self.buf_x.len() * 8
            + self.buf_y.len() * 4
            + self.surrogates.iter().flatten().map(|s| s.model_bytes()).sum::<usize>()
    }

    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let (nf, k) = (self.nf, self.k);
        let mut start = 0;
        while start < ys.len() {
            let len = self.rows_until_window_end().min(BLOCK_ROWS).min(ys.len() - start);
            let end = start + len;
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let ne = self.ensemble.len();
            // Run ensemble and test ensemble together, model by model.
            let mut work: Vec<(&mut Member<C>, Vec<f64>)> =
                self.ensemble.iter_mut().chain(self.candidates.iter_mut()).map(|m| (m, vec![0.0; len * k])).collect();
            self.exec.for_each(&mut work, |(m, p)| m.model.prequential_block(bx, by, bw, p));
            let probas: Vec<Vec<f64>> = work.into_iter().map(|(_, p)| p).collect();
            for t in 0..len {
                let out = &mut proba_out[(start + t) * k..(start + t + 1) * k];
                let has = self.combine(out, |i, o| {
                    o.copy_from_slice(&probas[i][t * k..(t + 1) * k]);
                    true
                });
                if !has {
                    out.fill(1.0 / k as f64);
                }
                let y = by[t] as usize;
                for (i, m) in self.ensemble.iter_mut().chain(self.candidates.iter_mut()).enumerate() {
                    m.hist.push(argmax(&probas[i][t * k..(t + 1) * k]) == y);
                }
                self.push_buffer(&bx[t * nf..(t + 1) * nf], by[t]);
                self.seen += 1;
            }
            debug_assert_eq!(ne, self.ensemble.len());
            if self.seen % self.cfg.window_size as u64 == 0 {
                self.window_end();
            }
            start = end;
        }
    }
}
