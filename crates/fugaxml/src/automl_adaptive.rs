//! Adaptive model selection: every candidate is tested and trained on every
//! instance, the prediction comes from the best candidate(s) on a sliding
//! window of recent instances, and an ADWIN on the selector's own error
//! shortens that window when the error rises (a concept drift), so that old
//! performance does not lock the choice.
//!
//! This is fugaxml's own selector (no MOA/CapyMOA counterpart). It
//! exploits that a Rust candidate is cheap: no bandit sampling or racing,
//! all candidates learn from everything and are scored prequentially.
//!
//! # Algorithm (per instance `x, y`)
//! A *policy* is a pair (window size `w`, vote size `m`); the selector runs
//! every pair of `window_sizes` x `top_ms` on the same candidate predictions.
//! 1. For each window size, rank the candidates by the selection metric over
//!    its horizon (the last `h <= w` instances; ties: more correct
//!    predictions over the whole stream, then lower index).
//! 2. Policy (w, m) predicts: m == 1 the best candidate's probabilities;
//!    m > 1 the weighted mean of the probabilities of the m best, weight =
//!    the candidate's metric over the horizon (negative values count as 0;
//!    all zero: equal weights).
//! 3. The selector predicts with the policy that has the best metric over
//!    the last `h <= max(window_sizes)` instances (ties: more correct
//!    predictions over the stream, then the first pair in the order
//!    window_sizes x top_ms). With one window size and one vote size this is
//!    a plain fixed-policy selector.
//! 4. Test then train every candidate on `(x, y)`; append the row to every
//!    window (each horizon grows by one up to its size).
//! 5. Feed the selector's 0/1 error to an ADWIN (`drift_delta`). When it
//!    signals a change **and** its mean error increased, every horizon is cut
//!    to the instances ADWIN kept (at least `min_window`), and the
//!    `reset_worst` lowest-ranked candidates (ranking of the chosen policy's
//!    window, after the cut; never one of its m best) are reset to an
//!    untrained state.
//!
//! # Execution
//! Candidates never read each other's state, so a block of rows is processed
//! candidate by candidate (one thread per candidate with `n_jobs`), each
//! recording its probabilities; the selection is replayed row by row from the
//! records. A reset at row `t` only changes the reset candidates from row
//! `t + 1` on, and a reset candidate's state then depends only on those rows:
//! they are run again over the rest of the block from scratch. Results are
//! bit-identical to the per-instance API and to any thread count.

use crate::automl::{check_pool, run_models, SelectionMetric, BLOCK_ROWS};
use crate::classifier::{argmax, Classifier};
use crate::drift::Adwin;
use crate::ensemble::Executor;
use crate::error::{Error, Result};
use crate::schema::Schema;

/// Settings of [`AdaptiveModelSelection`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveSelectionConfig {
    /// Longest horizons (instances) the candidates are ranked on, one per policy family.
    pub window_sizes: Vec<usize>,
    /// Vote sizes: 1 = the best candidate; m > 1 = weighted vote of the m best.
    pub top_ms: Vec<usize>,
    /// Metric the candidates and the policies are ranked by (default accuracy).
    pub metric: SelectionMetric,
    /// ADWIN confidence on the selector's error; `None` disables drift handling
    /// (the horizons are then plain sliding windows).
    pub drift_delta: Option<f64>,
    /// Shortest horizon after a drift.
    pub min_window: usize,
    /// Candidates reset at each detected drift (the worst on the new horizon).
    pub reset_worst: usize,
}

impl Default for AdaptiveSelectionConfig {
    fn default() -> Self {
        Self {
            window_sizes: vec![250, 500, 1000, 2000],
            top_ms: vec![1, 3, 5],
            metric: SelectionMetric::Accuracy,
            drift_delta: Some(0.002),
            min_window: 50,
            reset_worst: 0,
        }
    }
}

impl AdaptiveSelectionConfig {
    /// One fixed policy (window `w`, vote size `m`).
    pub fn fixed(w: usize, m: usize) -> Self {
        Self { window_sizes: vec![w], top_ms: vec![m], ..Self::default() }
    }

    /// Distinct window sizes (ascending) and vote sizes clamped to the pool.
    pub(crate) fn policies(&self, n_models: usize) -> (Vec<usize>, Vec<usize>) {
        let mut w = self.window_sizes.clone();
        w.sort_unstable();
        w.dedup();
        let mut m: Vec<usize> = Vec::new();
        for &v in &self.top_ms {
            let v = v.min(n_models);
            if !m.contains(&v) {
                m.push(v);
            }
        }
        (w, m)
    }

    pub(crate) fn check(&self, n_models: usize) -> Result<()> {
        if self.window_sizes.is_empty() || self.window_sizes.contains(&0) {
            return Err(Error::InvalidConfig("window_sizes must be non-empty and >= 1".into()));
        }
        if self.top_ms.is_empty() || self.top_ms.contains(&0) {
            return Err(Error::InvalidConfig("top_m values must be >= 1".into()));
        }
        let max_m = self.top_ms.iter().map(|&m| m.min(n_models)).max().unwrap_or(1);
        if self.reset_worst + max_m > n_models {
            return Err(Error::InvalidConfig("reset_worst + top_m must not exceed the number of models".into()));
        }
        if let Some(d) = self.drift_delta {
            Adwin::new(d)?;
        }
        Ok(())
    }
}

/// Classification scores of every candidate over a variable horizon (the
/// last `len` rows of a ring of `cap` rows), maintained incrementally.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct WindowScores {
    metric: SelectionMetric,
    n: usize,
    k: usize,
    cap: usize,
    ys: Vec<u32>,
    /// bit 0: the no-change classifier was right; bit 1: the majority one.
    flags: Vec<u8>,
    /// `preds[slot * n + i]`.
    preds: Vec<u32>,
    pos: usize,
    filled: usize,
    len: usize,
    correct: Vec<u64>,
    /// `conf[(i * k + truth) * k + pred]`, only for kappa / F1 / precision / recall.
    conf: Vec<u64>,
    truth: Vec<u64>,
    nc_correct: u64,
    maj_correct: u64,
    last_y: u32,
    total_correct: Vec<u64>,
}

impl WindowScores {
    fn new(metric: SelectionMetric, n: usize, k: usize, cap: usize) -> Self {
        let full = !matches!(metric, SelectionMetric::Accuracy | SelectionMetric::KappaTemporal | SelectionMetric::KappaM);
        Self {
            metric,
            n,
            k,
            cap,
            ys: vec![0; cap],
            flags: vec![0; cap],
            preds: vec![0; cap * n],
            pos: 0,
            filled: 0,
            len: 0,
            correct: vec![0; n],
            conf: if full { vec![0; n * k * k] } else { Vec::new() },
            truth: vec![0; k],
            nc_correct: 0,
            maj_correct: 0,
            last_y: 0,
            total_correct: vec![0; n],
        }
    }

    fn clear(&mut self) {
        *self = Self::new(self.metric, self.n, self.k, self.cap);
    }

    /// Adds (`sign = 1`) or removes (`sign = -1`) the row of `slot`.
    fn apply(&mut self, slot: usize, add: bool) {
        let y = self.ys[slot] as usize;
        let f = self.flags[slot];
        let op = |v: &mut u64| if add { *v += 1 } else { *v -= 1 };
        op(&mut self.truth[y]);
        if f & 1 != 0 {
            op(&mut self.nc_correct);
        }
        if f & 2 != 0 {
            op(&mut self.maj_correct);
        }
        let (n, k) = (self.n, self.k);
        let full = !self.conf.is_empty();
        for i in 0..n {
            let p = self.preds[slot * n + i] as usize;
            if p == y {
                op(&mut self.correct[i]);
            }
            if full {
                op(&mut self.conf[(i * k + y) * k + p]);
            }
        }
    }

    /// Appends a row; `preds[i]` = candidate `i`'s predicted class.
    fn push(&mut self, y: usize, preds: &[u32]) {
        if self.filled == self.cap && self.len == self.cap {
            self.apply(self.pos, false);
        }
        // Reference classifiers, judged before the row is added.
        let mut maj = 0;
        for c in 1..self.k {
            if self.truth[c] > self.truth[maj] {
                maj = c;
            }
        }
        let flags = (self.last_y as usize == y) as u8 | (((maj == y) as u8) << 1);
        self.last_y = y as u32;
        let s = self.pos;
        self.ys[s] = y as u32;
        self.flags[s] = flags;
        self.preds[s * self.n..(s + 1) * self.n].copy_from_slice(preds);
        for (t, &p) in self.total_correct.iter_mut().zip(preds) {
            *t += (p as usize == y) as u64;
        }
        self.apply(s, true);
        self.pos = (self.pos + 1) % self.cap;
        self.filled = (self.filled + 1).min(self.cap);
        self.len = (self.len + 1).min(self.cap);
    }

    /// Keeps only the last `h` rows in the horizon.
    fn shrink(&mut self, h: usize) {
        let h = h.min(self.len);
        if h == self.len {
            return;
        }
        self.correct.iter_mut().for_each(|v| *v = 0);
        self.conf.iter_mut().for_each(|v| *v = 0);
        self.truth.iter_mut().for_each(|v| *v = 0);
        self.nc_correct = 0;
        self.maj_correct = 0;
        for j in 0..h {
            let slot = (self.pos + self.cap - h + j) % self.cap;
            self.apply(slot, true);
        }
        self.len = h;
    }

    /// Metric of candidate `i` over the horizon (a fraction; 0 when undefined).
    fn score(&self, i: usize) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        let n = self.len as f64;
        let acc = self.correct[i] as f64 / n;
        let k = self.k;
        let kappa_against = |pc: f64| (acc - pc) / (1.0 - pc);
        let v = match self.metric {
            SelectionMetric::Accuracy => acc,
            SelectionMetric::KappaTemporal => kappa_against(self.nc_correct as f64 / n),
            SelectionMetric::KappaM => kappa_against(self.maj_correct as f64 / n),
            m => {
                let conf = &self.conf[i * k * k..(i + 1) * k * k];
                let pred_count = |c: usize| (0..k).map(|t| conf[t * k + c]).sum::<u64>();
                let prec = |c: usize| {
                    let p = pred_count(c);
                    if p == 0 { 0.0 } else { conf[c * k + c] as f64 / p as f64 }
                };
                let rec = |c: usize| {
                    let t = self.truth[c];
                    if t == 0 { 0.0 } else { conf[c * k + c] as f64 / t as f64 }
                };
                match m {
                    SelectionMetric::Kappa => {
                        let pc: f64 = (0..k).map(|c| (pred_count(c) as f64 / n) * (self.truth[c] as f64 / n)).sum();
                        kappa_against(pc)
                    }
                    SelectionMetric::Precision => (0..k).map(prec).sum::<f64>() / k as f64,
                    SelectionMetric::Recall => (0..k).map(rec).sum::<f64>() / k as f64,
                    _ => {
                        (0..k)
                            .map(|c| {
                                let (p, r) = (prec(c), rec(c));
                                if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) }
                            })
                            .sum::<f64>()
                            / k as f64
                    }
                }
            }
        };
        if v.is_finite() { v } else { 0.0 }
    }

    /// Candidates, best first.
    fn ranking(&self, scores: &[f64]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.n).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(self.total_correct[b].cmp(&self.total_correct[a]))
                .then(a.cmp(&b))
        });
        idx
    }

    fn best(&self, scores: &[f64]) -> usize {
        let mut best = 0;
        for i in 1..self.n {
            let better = scores[i] > scores[best] || (scores[i] == scores[best] && self.total_correct[i] > self.total_correct[best]);
            if better {
                best = i;
            }
        }
        best
    }
}

/// Members and weights of the prediction, given the scores.
pub(crate) fn top_members(order: &[usize], scores: &[f64], m: usize) -> Vec<(usize, f64)> {
    let mut sel: Vec<(usize, f64)> = order[..m].iter().map(|&i| (i, scores[i].max(0.0))).collect();
    let total: f64 = sel.iter().map(|s| s.1).sum();
    if !(total > 0.0 && total.is_finite()) {
        sel.iter_mut().for_each(|s| s.1 = 1.0);
    }
    sel
}

/// Online model selection with every candidate evaluated on every instance,
/// ranking on drift-aware sliding windows, optional weighted vote of the best
/// candidates, and online choice of the (window, vote size) policy. See the
/// module documentation for the exact rules.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct AdaptiveModelSelection<C> {
    models: Vec<C>,
    cfg: AdaptiveSelectionConfig,
    /// One window per distinct window size (ascending).
    wins: Vec<WindowScores>,
    /// Policies as (window index, vote size), in the order windows x vote sizes.
    policies: Vec<(usize, usize)>,
    /// Scores of the policies' own predictions.
    meta: WindowScores,
    adwin: Option<Adwin>,
    seen: u64,
    correct: u64,
    n_drifts: u64,
    n_resets: u64,
    drift_points: Vec<u64>,
    exec: Executor,
}

/// What a set of windows says about the next instance: per policy, the
/// candidates and weights of its vote.
struct Plan {
    members: Vec<Vec<(usize, f64)>>,
    chosen: usize,
}

impl<C: Classifier> AdaptiveModelSelection<C> {
    /// A selector over `models` with the settings `cfg`; `n_jobs`: threads used to run the
    /// candidates over a block of rows (1 = sequential, 0 = all cores).
    pub fn new(models: Vec<C>, cfg: AdaptiveSelectionConfig, n_jobs: usize) -> Result<Self> {
        check_pool(models.iter().map(|m| m.schema()))?;
        cfg.check(models.len())?;
        let (n, k) = (models.len(), models[0].schema().n_classes());
        let (ws, ms) = cfg.policies(n);
        let policies: Vec<(usize, usize)> = (0..ws.len()).flat_map(|w| ms.iter().map(move |&m| (w, m))).collect();
        Ok(Self {
            wins: ws.iter().map(|&w| WindowScores::new(cfg.metric, n, k, w)).collect(),
            meta: WindowScores::new(cfg.metric, policies.len(), k, *ws.last().expect("checked")),
            policies,
            adwin: cfg.drift_delta.map(|d| Adwin::new(d).expect("checked")),
            models,
            cfg,
            seen: 0,
            correct: 0,
            n_drifts: 0,
            n_resets: 0,
            drift_points: Vec::new(),
            exec: Executor::new(n_jobs)?,
        })
    }

    /// The candidates, in the order given to the constructor.
    pub fn models(&self) -> &[C] {
        &self.models
    }
    /// The settings given to the constructor.
    pub fn config(&self) -> &AdaptiveSelectionConfig {
        &self.cfg
    }
    fn window_scores(&self, w: usize) -> Vec<f64> {
        (0..self.models.len()).map(|i| self.wins[w].score(i)).collect()
    }
    /// Policy the next prediction comes from (index into [`policies`](Self::policies)).
    pub fn chosen_policy(&self) -> usize {
        let s: Vec<f64> = (0..self.policies.len()).map(|p| self.meta.score(p)).collect();
        self.meta.best(&s)
    }
    /// Policies as (window size, vote size).
    pub fn policies(&self) -> Vec<(usize, usize)> {
        self.policies.iter().map(|&(w, m)| (self.wins[w].cap, m)).collect()
    }
    /// Metric of each policy's predictions over the policy horizon (percent).
    pub fn policy_scores(&self) -> Vec<f64> {
        (0..self.policies.len()).map(|p| self.meta.score(p) * 100.0).collect()
    }
    /// Metric of each candidate over the horizon of the chosen policy's window (percent).
    pub fn scores(&self) -> Vec<f64> {
        let w = self.policies[self.chosen_policy()].0;
        self.window_scores(w).into_iter().map(|v| v * 100.0).collect()
    }
    /// Accuracy of each candidate over the whole stream (percent).
    pub fn accuracies(&self) -> Vec<f64> {
        let t = &self.wins[0].total_correct;
        t.iter().map(|&c| if self.seen == 0 { 0.0 } else { c as f64 / self.seen as f64 * 100.0 }).collect()
    }
    /// Candidates, best first, on the chosen policy's window.
    pub fn ranking(&self) -> Vec<usize> {
        let w = self.policies[self.chosen_policy()].0;
        self.wins[w].ranking(&self.window_scores(w))
    }
    /// Best candidate on the chosen policy's window.
    pub fn best_index(&self) -> usize {
        let w = self.policies[self.chosen_policy()].0;
        self.wins[w].best(&self.window_scores(w))
    }
    /// Current horizon of the chosen policy's window.
    pub fn horizon(&self) -> usize {
        self.wins[self.policies[self.chosen_policy()].0].len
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
    /// Accuracy of the selector's own predictions so far (percent).
    pub fn accuracy(&self) -> f64 {
        if self.seen == 0 { 0.0 } else { self.correct as f64 / self.seen as f64 * 100.0 }
    }

    /// Vote members of every policy, and the chosen policy.
    fn plan(&self) -> Plan {
        let mut members = Vec::with_capacity(self.policies.len());
        let mut cache: Option<(usize, Vec<f64>, Option<Vec<usize>>)> = None;
        for &(w, m) in &self.policies {
            if cache.as_ref().map(|c| c.0) != Some(w) {
                cache = Some((w, self.window_scores(w), None));
            }
            let c = cache.as_mut().expect("set above");
            if m == 1 {
                members.push(vec![(self.wins[w].best(&c.1), 1.0)]);
            } else {
                if c.2.is_none() {
                    c.2 = Some(self.wins[w].ranking(&c.1));
                }
                members.push(top_members(c.2.as_ref().expect("set above"), &c.1, m));
            }
        }
        Plan { members, chosen: self.chosen_policy() }
    }

    fn vote<'a>(members: &[(usize, f64)], probas: impl Fn(usize) -> &'a [f64], out: &mut [f64]) {
        if members.len() == 1 {
            out.copy_from_slice(probas(members[0].0));
            return;
        }
        out.fill(0.0);
        let total: f64 = members.iter().map(|m| m.1).sum();
        for &(i, w) in members {
            for (o, p) in out.iter_mut().zip(probas(i)) {
                *o += w / total * p;
            }
        }
    }

    /// One row given every candidate's probabilities (`probas(i)`); writes the
    /// selector's prediction into `out` and returns the candidates to reset.
    fn step<'a>(&mut self, y: usize, probas: impl Fn(usize) -> &'a [f64] + Copy, out: &mut [f64]) -> Vec<usize> {
        let plan = self.plan();
        let k = out.len();
        let mut buf = vec![0.0; k];
        let mut policy_preds = vec![0u32; self.policies.len()];
        for (p, members) in plan.members.iter().enumerate() {
            if p == plan.chosen {
                Self::vote(members, probas, out);
                policy_preds[p] = argmax(out) as u32;
            } else {
                Self::vote(members, probas, &mut buf);
                policy_preds[p] = argmax(&buf) as u32;
            }
        }
        let pred = argmax(out);
        let preds: Vec<u32> = (0..self.models.len()).map(|i| argmax(probas(i)) as u32).collect();
        for w in &mut self.wins {
            w.push(y, &preds);
        }
        self.meta.push(y, &policy_preds);
        self.seen += 1;
        self.correct += (pred == y) as u64;
        let mut reset = Vec::new();
        if let Some(ad) = self.adwin.as_mut() {
            let before = ad.mean();
            if ad.add((pred != y) as u8 as f64) && ad.mean() > before {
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
        reset
    }
}

impl<C: Classifier> Classifier for AdaptiveModelSelection<C> {
    fn schema(&self) -> &Schema {
        self.models[0].schema()
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let k = self.schema().n_classes();
        let n = self.models.len();
        let mut probas = vec![0.0; n * k];
        for (m, p) in self.models.iter_mut().zip(probas.chunks_exact_mut(k)) {
            if !m.test_then_train(x, y, weight, p) {
                p.fill(1.0 / k as f64);
            }
        }
        let mut out = vec![0.0; k];
        self.step(y, |i| &probas[i * k..(i + 1) * k], &mut out);
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        let plan = self.plan();
        let members = &plan.members[plan.chosen];
        if members.len() == 1 {
            return self.models[members[0].0].votes_into(x, out);
        }
        let k = out.len();
        let mut buf = vec![0.0; k];
        out.fill(0.0);
        let total: f64 = members.iter().map(|m| m.1).sum();
        for &(i, w) in members {
            self.models[i].predict_proba_into(x, &mut buf);
            for (o, p) in out.iter_mut().zip(&buf) {
                *o += w / total * p;
            }
        }
        true
    }

    fn reset(&mut self) {
        self.models.iter_mut().for_each(|m| m.reset());
        self.wins.iter_mut().for_each(|w| w.clear());
        self.meta.clear();
        self.adwin = self.cfg.drift_delta.map(|d| Adwin::new(d).expect("checked"));
        self.seen = 0;
        self.correct = 0;
        self.n_drifts = 0;
        self.n_resets = 0;
        self.drift_points.clear();
    }

    fn model_bytes(&self) -> usize {
        let n = self.models.len();
        let wins: usize = self.wins.iter().chain(std::iter::once(&self.meta)).map(|w| w.cap * (w.n * 4 + 5) + w.conf.len() * 8).sum();
        std::mem::size_of::<Self>() + self.models.iter().map(|m| m.model_bytes()).sum::<usize>() + wins + n * 24
    }

    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let nf = self.schema().n_features();
        let k = self.schema().n_classes();
        let n = self.models.len();
        let all = vec![true; n];
        let mut start = 0;
        while start < ys.len() {
            let end = (start + BLOCK_ROWS).min(ys.len());
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let mut probas: Vec<Vec<f64>> =
                run_models(&self.exec, &mut self.models, &all, bx, by, bw, k).into_iter().map(|p| p.expect("all models run")).collect();
            for t in 0..by.len() {
                let out = &mut proba_out[(start + t) * k..(start + t + 1) * k];
                let reset = self.step(by[t] as usize, |i| &probas[i][t * k..(t + 1) * k], out);
                if !reset.is_empty() && t + 1 < by.len() {
                    // Reset candidates restart from scratch on the remaining rows.
                    let mut mask = vec![false; n];
                    reset.iter().for_each(|&i| mask[i] = true);
                    let rest = run_models(
                        &self.exec,
                        &mut self.models,
                        &mask,
                        &bx[(t + 1) * nf..],
                        &by[t + 1..],
                        bw.map(|w| &w[t + 1..]),
                        k,
                    );
                    for (i, r) in rest.into_iter().enumerate() {
                        if let Some(r) = r {
                            probas[i][(t + 1) * k..].copy_from_slice(&r);
                        }
                    }
                }
            }
            start = end;
        }
    }
}
