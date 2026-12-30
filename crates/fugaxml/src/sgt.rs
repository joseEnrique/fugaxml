//! Stochastic Gradient Trees (Gouk, Pfahringer & Frank, "Stochastic Gradient
//! Trees", ACML 2019), for classification and regression.
//!
//! An incremental decision tree whose only source of supervision is the
//! gradient and Hessian of a loss with respect to the tree's own predictions.
//! Every node accumulates, per output, the mean, variance and covariance of
//! the gradients `g` and Hessians `h` it has seen, in total and per bin of
//! every attribute. A candidate change of the tree (split a leaf, or update its
//! value when no split is possible) moves the prediction of each new leaf by
//! `δ = -G / (H + λ n)`, and its effect on each instance's loss is estimated by
//! the second-order expansion `l_i = Σ_k g_ik δ_k + ½ h_ik δ_k²`. Every
//! `grace_period` instances a leaf takes its best candidate (the lowest mean of
//! `l_i`) when a one-sided t-test says that mean is below zero at level
//! `confidence`.
//!
//! Numeric attributes are discretised into 64 equal-width bins whose range is
//! fitted, per attribute, on the first `warm_start` instances (which are not
//! used otherwise); numeric splits are binary at a bin boundary, nominal splits
//! have one branch per value. Missing values update no bin and follow the
//! first branch.
//!
//! Two choices go beyond the paper. (1) The mean loss of a candidate is
//! corrected for the optimism of fitting `δ` on the same gradients it is
//! evaluated on (see `loss_of`); without it, splits on nominal attributes with
//! hundreds of values win by fitting noise (measured on airlines, 50 000
//! instances: 63.1 % accuracy without, 66.3 % with). (2) Resplits: unless
//! `disable_resplits`, an internal node keeps statistics of the gradients at
//! its own (former leaf) value and of the loss change its subtree brings; when
//! the best one-level split beats the whole subtree (one-sided t-test on the
//! difference, variances added, at level `confidence`) the subtree is
//! replaced. Comparing against the current split only, with gradients at the
//! leaves, wiped useful subtrees (SEA: 73.7 % against 84.0 %).
//!
//! Losses: logistic (one logit) for two classes, softmax with one output per
//! class for more (the variance of `l_i` then ignores the covariance between
//! outputs, as the diagonal Hessian already does), squared error for
//! regression.
//!
//! Differences with MOA's `StochasticGradientTree` (found by black-box
//! probing, see `docs/DECISIONS.md`): MOA shares one discretiser between all
//! attributes (all use the global min/max of the warm-start instances); MOA's
//! pooled variance of a split uses `n·M` where `n·M²` belongs; MOA uses a normal
//! instead of a Student t distribution; MOA uses two outputs for binary
//! problems (measured worse here); MOA has no update-without-split step (it
//! allows splits with an empty side, which act as one) and no bias
//! correction; MOA's resplit rule differs.

use std::sync::Arc;

use crate::classifier::Classifier;
use crate::error::{Error, Result};
use crate::regression::Regressor;
use crate::schema::{FeatureKind, Schema};
use crate::stats::beta_inc;

/// Number of equal-width bins of each numeric attribute.
pub const SGT_BINS: usize = 64;

/// Parameters of the Stochastic Gradient Trees. See the module documentation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SgtConfig {
    /// Instances a node observes between split attempts.
    pub grace_period: u32,
    /// L2 regularisation λ of the leaf updates (per instance).
    pub lambda: f64,
    /// Instances used only to fit the discretisers.
    pub warm_start: u32,
    /// Significance level of the split test.
    pub confidence: f64,
    /// Internal nodes never replace their split.
    pub disable_resplits: bool,
}

impl Default for SgtConfig {
    /// CapyMOA's defaults.
    fn default() -> Self {
        Self { grace_period: 200, lambda: 0.1, warm_start: 1000, confidence: 1e-6, disable_resplits: false }
    }
}

impl SgtConfig {
    fn validate(&self) -> Result<()> {
        if self.grace_period == 0 {
            return Err(Error::InvalidConfig("grace_period must be >= 1".into()));
        }
        if !(self.lambda >= 0.0 && self.lambda.is_finite()) {
            return Err(Error::InvalidConfig("lambda must be finite and >= 0".into()));
        }
        if !(self.confidence > 0.0 && self.confidence < 1.0) {
            return Err(Error::InvalidConfig("confidence must be in (0, 1)".into()));
        }
        Ok(())
    }
}

/// Lower tail of Student's t distribution with `df` degrees of freedom.
fn t_cdf_lower(t: f64, df: f64) -> f64 {
    if t.is_nan() {
        return 1.0;
    }
    if t == f64::NEG_INFINITY {
        return 0.0;
    }
    let tail = 0.5 * beta_inc(0.5 * df, 0.5, df / (df + t * t));
    if t < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

// --- gradient statistics ---------------------------------------------------
//
// A block of `1 + 5K` values: weight `n`, then per output the means of g and
// h, the sums of squared deviations of g and h, and their co-moment.

#[inline]
fn stride(k: usize) -> usize {
    1 + 5 * k
}

fn stats_add(s: &mut [f64], g: &[f64], h: &[f64], w: f64) {
    let n = s[0] + w;
    s[0] = n;
    let r = w / n;
    for k in 0..g.len() {
        let b = &mut s[1 + 5 * k..6 + 5 * k];
        let dg = g[k] - b[0];
        let dh = h[k] - b[1];
        b[0] += dg * r;
        b[1] += dh * r;
        b[2] += w * dg * (g[k] - b[0]);
        b[3] += w * dh * (h[k] - b[1]);
        b[4] += w * dg * (h[k] - b[1]);
    }
}

/// `acc += other` (Chan et al.'s parallel update).
fn stats_merge(acc: &mut [f64], other: &[f64]) {
    let nb = other[0];
    if nb <= 0.0 {
        return;
    }
    let na = acc[0];
    if na <= 0.0 {
        acc.copy_from_slice(other);
        return;
    }
    let n = na + nb;
    let f = na * nb / n;
    acc[0] = n;
    for (a, b) in acc[1..].chunks_exact_mut(5).zip(other[1..].chunks_exact(5)) {
        let dg = b[0] - a[0];
        let dh = b[1] - a[1];
        a[0] += dg * nb / n;
        a[1] += dh * nb / n;
        a[2] += b[2] + dg * dg * f;
        a[3] += b[3] + dh * dh * f;
        a[4] += b[4] + dg * dh * f;
    }
}

/// Mean and sample variance of the per-instance loss change, and the deltas.
#[derive(Debug, Clone, Copy, Default)]
struct Loss {
    n: f64,
    mean: f64,
    var: f64,
}

fn deltas_into(s: &[f64], lambda: f64, out: &mut [f64]) {
    let n = s[0];
    for (k, d) in out.iter_mut().enumerate() {
        let b = &s[1 + 5 * k..6 + 5 * k];
        // δ = -G / (H + λn) = -mean_g / (mean_h + λ)
        let den = b[1] + lambda;
        *d = if n > 0.0 && den > 0.0 { -b[0] / den } else { 0.0 };
    }
}

/// Loss change of a group of instances when its prediction moves by the
/// deltas `d` fitted on the same statistics (`deltas_into` with `lambda`).
///
/// The mean of `l_i` is optimistic, because `d` was fitted to the very
/// gradients it is evaluated on: with `δ = -ḡ/(h̄+λ)`, the in-sample mean is
/// `-ḡ²(h̄+2λ)/(2(h̄+λ)²)` and `E[ḡ²] = μ² + σ²/n`. The returned mean replaces
/// `ḡ²` by the unbiased `ḡ² - s²/n` (and is 0 for a single instance), so that
/// a split into many small groups (a nominal attribute with hundreds of
/// values) is not preferred for fitting noise. The variance is that of `l_i`.
fn loss_of(s: &[f64], d: &[f64], lambda: f64) -> Loss {
    let n = s[0];
    if n <= 0.0 {
        return Loss::default();
    }
    let mut mean = 0.0;
    let mut var = 0.0;
    let dof = n - 1.0;
    for (k, &dk) in d.iter().enumerate() {
        let b = &s[1 + 5 * k..6 + 5 * k];
        mean += b[0] * dk + 0.5 * b[1] * dk * dk;
        if dof > 0.0 {
            let d2 = dk * dk;
            var += (d2 * b[2] + 0.25 * d2 * d2 * b[3] + d2 * dk * b[4]) / dof;
            let den = b[1] + lambda;
            if den > 0.0 {
                mean += b[2] / dof / n * (b[1] + 2.0 * lambda) / (2.0 * den * den);
            }
        }
    }
    if dof <= 0.0 {
        mean = 0.0;
    }
    Loss { n, mean, var: var.max(0.0) }
}

/// Pools the losses of disjoint groups of instances.
fn pool(parts: &[Loss]) -> Loss {
    let n: f64 = parts.iter().map(|p| p.n).sum();
    if n <= 0.0 {
        return Loss::default();
    }
    let mean = parts.iter().map(|p| p.n * p.mean).sum::<f64>() / n;
    let var = if n > 1.0 {
        parts.iter().map(|p| (p.n - 1.0).max(0.0) * p.var + p.n * (p.mean - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    Loss { n, mean, var }
}

/// One-sided p-value of "mean < 0" (Student t, n - 1 degrees of freedom).
fn p_value(mean: f64, var: f64, n: f64) -> f64 {
    if !(mean < 0.0) || n < 2.0 {
        return 1.0;
    }
    if var <= 0.0 {
        return 0.0;
    }
    t_cdf_lower(mean / (var / n).sqrt(), n - 1.0)
}

// --- tree ------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum SplitKind {
    /// Bins `0..=threshold` go left.
    Numeric(u16),
    Nominal,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Split {
    attribute: usize,
    kind: SplitKind,
    children: Vec<Node>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct NodeStats {
    total: Vec<f64>,
    /// Per attribute, its bins' statistics back to back.
    bins: Vec<Vec<f64>>,
    /// Instances since the last split attempt.
    since_check: u32,
    /// Internal nodes: weight, mean and sum of squared deviations of the
    /// loss change that the current subtree brings over the node's own value.
    subtree: [f64; 3],
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Node {
    values: Vec<f64>,
    stats: Option<NodeStats>,
    split: Option<Split>,
}

/// A candidate: what a node becomes.
struct Candidate {
    attribute: usize,
    /// `None` = update the leaf value without splitting.
    kind: Option<SplitKind>,
    loss: Loss,
    /// One delta vector per child (one in total for an update).
    deltas: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Core {
    schema: Arc<Schema>,
    cfg: SgtConfig,
    outputs: usize,
    /// Bins per attribute (`SGT_BINS` numeric, cardinality nominal).
    n_bins: Vec<usize>,
    /// Per numeric attribute (min, max) seen during the warm start.
    ranges: Vec<(f64, f64)>,
    seen: u64,
    root: Node,
}

impl Core {
    fn new(schema: Arc<Schema>, cfg: SgtConfig, outputs: usize) -> Result<Self> {
        cfg.validate()?;
        let n_bins = schema
            .kinds()
            .iter()
            .map(|k| match k {
                FeatureKind::Numeric => SGT_BINS,
                FeatureKind::Categorical(c) => *c as usize,
            })
            .collect();
        let ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); schema.n_features()];
        let mut c = Self { schema, cfg, outputs, n_bins, ranges, seen: 0, root: Node::leaf(vec![]) };
        c.root = c.new_leaf(vec![0.0; outputs]);
        Ok(c)
    }

    fn new_stats(&self) -> NodeStats {
        let st = stride(self.outputs);
        NodeStats {
            total: vec![0.0; st],
            bins: self.n_bins.iter().map(|&b| vec![0.0; b * st]).collect(),
            since_check: 0,
            subtree: [0.0; 3],
        }
    }

    fn new_leaf(&self, values: Vec<f64>) -> Node {
        Node { values, stats: Some(self.new_stats()), split: None }
    }

    /// Bin of feature `f`, `None` when missing.
    #[inline]
    fn bin(&self, f: usize, v: f64) -> Option<usize> {
        if v.is_nan() {
            return None;
        }
        match self.schema.kind(f) {
            FeatureKind::Categorical(c) => {
                let i = v as usize;
                (i < c as usize).then_some(i)
            }
            FeatureKind::Numeric => {
                let (lo, hi) = self.ranges[f];
                if !(hi > lo) {
                    return Some(0);
                }
                let b = ((v - lo) / (hi - lo) * SGT_BINS as f64).floor();
                Some(if b <= 0.0 { 0 } else { (b as usize).min(SGT_BINS - 1) })
            }
        }
    }

    /// Child index of an internal node for `x` (missing values go to child 0).
    #[inline]
    fn child_of(&self, s: &Split, x: &[f64]) -> usize {
        match (s.kind, self.bin(s.attribute, x[s.attribute])) {
            (SplitKind::Numeric(t), Some(b)) => (b > t as usize) as usize,
            (SplitKind::Nominal, Some(b)) => b,
            (_, None) => 0,
        }
    }

    fn leaf_values(&self, x: &[f64]) -> &[f64] {
        let mut n = &self.root;
        while let Some(s) = &n.split {
            n = &s.children[self.child_of(s, x)];
        }
        &n.values
    }

    /// Learns from one instance whose gradients are computed by `grad` from
    /// the leaf's raw values.
    fn learn(&mut self, x: &[f64], weight: f64, grad: &dyn Fn(&[f64], &mut [f64], &mut [f64])) {
        if !(weight > 0.0) {
            return;
        }
        self.seen += 1;
        if self.seen <= self.cfg.warm_start as u64 {
            for (f, &v) in x.iter().enumerate() {
                if matches!(self.schema.kind(f), FeatureKind::Numeric) && !v.is_nan() {
                    let r = &mut self.ranges[f];
                    r.0 = r.0.min(v);
                    r.1 = r.1.max(v);
                }
            }
            return;
        }
        let k = self.outputs;
        let leaf = self.leaf_values(x).to_vec();
        let bins: Vec<Option<usize>> = x.iter().enumerate().map(|(f, &v)| self.bin(f, v)).collect();
        let mut scratch = vec![0.0; 2 * k];
        let mut root = std::mem::replace(&mut self.root, Node::leaf(vec![]));
        self.visit(&mut root, &bins, &leaf, grad, &mut scratch, weight);
        self.root = root;
    }

    /// Updates the statistics of `node` and of its descendants on the path of
    /// the instance. Gradients are taken at the node's own value: for a leaf
    /// that is the prediction, for an internal node the value it had as a
    /// leaf, against which its subtree and its alternative splits are judged.
    fn visit(
        &self,
        node: &mut Node,
        bins: &[Option<usize>],
        leaf: &[f64],
        grad: &dyn Fn(&[f64], &mut [f64], &mut [f64]),
        scratch: &mut [f64],
        w: f64,
    ) {
        let st = stride(self.outputs);
        if let Some(s) = node.stats.as_mut() {
            let (g, h) = scratch.split_at_mut(self.outputs);
            grad(&node.values, g, h);
            if node.split.is_some() {
                // second-order loss change of the subtree's prediction
                let mut l = 0.0;
                for k in 0..g.len() {
                    let d = leaf[k] - node.values[k];
                    l += g[k] * d + 0.5 * h[k] * d * d;
                }
                let t = &mut s.subtree;
                t[0] += w;
                let dl = l - t[1];
                t[1] += dl * w / t[0];
                t[2] += w * dl * (l - t[1]);
            }
            let (g, h) = (&*g, &*h);
            stats_add(&mut s.total, g, h, w);
            for (f, b) in bins.iter().enumerate() {
                if let Some(b) = *b {
                    stats_add(&mut s.bins[f][b * st..(b + 1) * st], g, h, w);
                }
            }
            s.since_check += 1;
        }
        let due = node.stats.as_ref().is_some_and(|s| s.since_check >= self.cfg.grace_period);
        if due {
            node.stats.as_mut().expect("stats").since_check = 0;
            if self.try_change(node) {
                return;
            }
        }
        if let Some(s) = node.split.as_mut() {
            let c = match (s.kind, bins[s.attribute]) {
                (SplitKind::Numeric(t), Some(b)) => (b > t as usize) as usize,
                (SplitKind::Nominal, Some(b)) => b,
                (_, None) => 0,
            };
            self.visit(&mut s.children[c], bins, leaf, grad, scratch, w);
        }
    }

    /// Split attempt at `node`; returns whether the node changed.
    fn try_change(&self, node: &mut Node) -> bool {
        let stats = node.stats.as_ref().expect("stats");
        let n = stats.total[0];
        let current = node.split.as_ref().map(|s| (s.attribute, s.kind));
        let mut best: Option<Candidate> = None;
        for f in 0..self.n_bins.len() {
            self.candidates(stats, f, |c| {
                if best.as_ref().is_none_or(|b| c.loss.mean < b.loss.mean) {
                    best = Some(c);
                }
            });
        }
        match current {
            None => {
                if best.is_none() {
                    // No valid split: the only possible change is an update.
                    let mut d = vec![0.0; self.outputs];
                    deltas_into(&stats.total, self.cfg.lambda, &mut d);
                    let loss = loss_of(&stats.total, &d, self.cfg.lambda);
                    best = Some(Candidate { attribute: 0, kind: None, loss, deltas: vec![d] });
                }
                let c = best.expect("candidate");
                if p_value(c.loss.mean, c.loss.var, n) >= self.cfg.confidence {
                    return false;
                }
                self.apply(node, c);
                true
            }
            Some(cur) => {
                let Some(c) = best else { return false };
                if c.kind == Some(cur.1) && c.attribute == cur.0 {
                    return false;
                }
                // The new split must beat the whole current subtree. Paired
                // instances: Var(a - b) <= Var(a) + Var(b) when they are
                // positively correlated, so this test is conservative.
                let t = stats.subtree;
                let sub_var = if t[0] > 1.0 { t[2] / (t[0] - 1.0) } else { 0.0 };
                if p_value(c.loss.mean - t[1], c.loss.var + sub_var, n) >= self.cfg.confidence {
                    return false;
                }
                self.apply(node, c);
                true
            }
        }
    }

    fn apply(&self, node: &mut Node, c: Candidate) {
        match c.kind {
            None => {
                for (v, d) in node.values.iter_mut().zip(&c.deltas[0]) {
                    *v += d;
                }
                node.stats = Some(self.new_stats());
            }
            Some(kind) => {
                let children = c
                    .deltas
                    .iter()
                    .map(|d| self.new_leaf(node.values.iter().zip(d).map(|(v, d)| v + d).collect()))
                    .collect();
                node.split = Some(Split { attribute: c.attribute, kind, children });
                node.stats = (!self.cfg.disable_resplits).then(|| self.new_stats());
            }
        }
    }

    /// Calls `emit` with every valid split of attribute `f`.
    fn candidates(&self, stats: &NodeStats, f: usize, mut emit: impl FnMut(Candidate)) {
        let k = self.outputs;
        let st = stride(k);
        let lambda = self.cfg.lambda;
        let bins = &stats.bins[f];
        let nb = self.n_bins[f];
        match self.schema.kind(f) {
            FeatureKind::Categorical(_) => {
                let mut parts = Vec::with_capacity(nb);
                let mut deltas = Vec::with_capacity(nb);
                let mut non_empty = 0;
                for b in 0..nb {
                    let s = &bins[b * st..(b + 1) * st];
                    let mut d = vec![0.0; k];
                    deltas_into(s, lambda, &mut d);
                    non_empty += (s[0] > 0.0) as usize;
                    parts.push(loss_of(s, &d, lambda));
                    deltas.push(d);
                }
                if non_empty >= 2 {
                    emit(Candidate { attribute: f, kind: Some(SplitKind::Nominal), loss: pool(&parts), deltas });
                }
            }
            FeatureKind::Numeric => {
                // suffix[b] = bins b.. merged
                let mut suffix = vec![0.0; (nb + 1) * st];
                for b in (0..nb).rev() {
                    let (head, tail) = suffix.split_at_mut((b + 1) * st);
                    let acc = &mut head[b * st..];
                    acc.copy_from_slice(&tail[..st]);
                    stats_merge(acc, &bins[b * st..(b + 1) * st]);
                }
                let mut left = vec![0.0; st];
                let mut dl = vec![0.0; k];
                let mut dr = vec![0.0; k];
                for t in 0..nb - 1 {
                    stats_merge(&mut left, &bins[t * st..(t + 1) * st]);
                    let right = &suffix[(t + 1) * st..(t + 2) * st];
                    if left[0] <= 0.0 || right[0] <= 0.0 || bins[t * st] <= 0.0 {
                        // empty side, or same partition as the previous threshold
                        continue;
                    }
                    deltas_into(&left, lambda, &mut dl);
                    deltas_into(right, lambda, &mut dr);
                    let loss = pool(&[loss_of(&left, &dl, lambda), loss_of(right, &dr, lambda)]);
                    emit(Candidate {
                        attribute: f,
                        kind: Some(SplitKind::Numeric(t as u16)),
                        loss,
                        deltas: vec![dl.clone(), dr.clone()],
                    });
                }
            }
        }
    }

    fn reset(&mut self) {
        self.ranges.fill((f64::INFINITY, f64::NEG_INFINITY));
        self.seen = 0;
        self.root = self.new_leaf(vec![0.0; self.outputs]);
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.root.bytes() + self.ranges.len() * 16 + self.n_bins.len() * 8
    }

    fn counts(&self) -> (usize, usize, usize) {
        let mut c = (0, 0, 0);
        self.root.count(1, &mut c);
        c
    }
}

impl Node {
    fn leaf(values: Vec<f64>) -> Self {
        Node { values, stats: None, split: None }
    }

    fn bytes(&self) -> usize {
        let mut b = std::mem::size_of::<Self>() + self.values.len() * 8;
        if let Some(s) = &self.stats {
            b += s.total.len() * 8 + s.bins.iter().map(|v| v.len() * 8 + 24).sum::<usize>();
        }
        if let Some(s) = &self.split {
            b += s.children.iter().map(Node::bytes).sum::<usize>();
        }
        b
    }

    /// (nodes, leaves, depth)
    fn count(&self, depth: usize, c: &mut (usize, usize, usize)) {
        c.0 += 1;
        c.2 = c.2.max(depth);
        match &self.split {
            None => c.1 += 1,
            Some(s) => s.children.iter().for_each(|ch| ch.count(depth + 1, c)),
        }
    }
}

// --- public models -----------------------------------------------------------

/// Stochastic Gradient Tree classifier (logistic loss for two classes,
/// softmax for more). See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StochasticGradientTree {
    core: Core,
}

impl StochasticGradientTree {
    /// A single-leaf tree; fails when the schema has fewer than two classes or a parameter
    /// of `cfg` is out of range.
    pub fn new(schema: Arc<Schema>, cfg: SgtConfig) -> Result<Self> {
        if schema.n_classes() < 2 {
            return Err(Error::InvalidConfig("StochasticGradientTree needs a classification schema".into()));
        }
        let outputs = if schema.n_classes() == 2 { 1 } else { schema.n_classes() };
        Ok(Self { core: Core::new(schema, cfg, outputs)? })
    }

    /// Configuration the tree was built with.
    pub fn config(&self) -> &SgtConfig {
        &self.core.cfg
    }

    /// (nodes, leaves, depth) of the tree.
    pub fn node_counts(&self) -> (usize, usize, usize) {
        self.core.counts()
    }

    fn proba_from(values: &[f64], out: &mut [f64]) {
        if values.len() == 1 {
            let p1 = 1.0 / (1.0 + (-values[0]).exp());
            out[0] = 1.0 - p1;
            out[1] = p1;
        } else {
            let m = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut s = 0.0;
            for (o, v) in out.iter_mut().zip(values) {
                *o = (v - m).exp();
                s += *o;
            }
            out.iter_mut().for_each(|o| *o /= s);
        }
    }
}

impl Classifier for StochasticGradientTree {
    fn schema(&self) -> &Schema {
        &self.core.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let nc = self.core.schema.n_classes();
        self.core.learn(x, weight, &|v, g, h| {
            if v.len() == 1 {
                let p = 1.0 / (1.0 + (-v[0]).exp());
                g[0] = p - (y == 1) as u8 as f64;
                h[0] = p * (1.0 - p);
            } else {
                let mut p = vec![0.0; nc];
                Self::proba_from(v, &mut p);
                for c in 0..nc {
                    g[c] = p[c] - (c == y) as u8 as f64;
                    h[c] = p[c] * (1.0 - p[c]);
                }
            }
        });
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        if self.core.seen == 0 {
            return false;
        }
        Self::proba_from(self.core.leaf_values(x), out);
        true
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn model_bytes(&self) -> usize {
        self.core.bytes()
    }
}

/// Stochastic Gradient Tree regressor (squared error). See the module
/// documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SgtRegressor {
    core: Core,
}

impl SgtRegressor {
    /// A single-leaf tree; fails when a parameter of `cfg` is out of range.
    pub fn new(schema: Arc<Schema>, cfg: SgtConfig) -> Result<Self> {
        Ok(Self { core: Core::new(schema, cfg, 1)? })
    }

    /// Configuration the tree was built with.
    pub fn config(&self) -> &SgtConfig {
        &self.core.cfg
    }

    /// (nodes, leaves, depth) of the tree.
    pub fn node_counts(&self) -> (usize, usize, usize) {
        self.core.counts()
    }
}

impl Regressor for SgtRegressor {
    fn schema(&self) -> &Schema {
        &self.core.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        self.core.learn(x, weight, &|v, g, h| {
            g[0] = v[0] - y;
            h[0] = 1.0;
        });
    }

    fn predict(&self, x: &[f64]) -> f64 {
        self.core.leaf_values(x)[0]
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn model_bytes(&self) -> usize {
        self.core.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_cdf_matches_known_values() {
        // scipy.stats.t.cdf(-2.0, 10) = 0.036694017385370196
        assert!((t_cdf_lower(-2.0, 10.0) - 0.036694017385370196).abs() < 1e-12);
        assert!((t_cdf_lower(2.0, 10.0) - (1.0 - 0.036694017385370196)).abs() < 1e-12);
    }

    #[test]
    fn stats_merge_equals_sequential() {
        let k = 2;
        let rows: Vec<([f64; 2], [f64; 2])> =
            (0..9).map(|i| ([i as f64 * 0.3 - 1.0, (i * i) as f64 * 0.1], [0.2 + i as f64 * 0.01, 1.0])).collect();
        let mut all = vec![0.0; stride(k)];
        let mut a = vec![0.0; stride(k)];
        let mut b = vec![0.0; stride(k)];
        for (i, (g, h)) in rows.iter().enumerate() {
            stats_add(&mut all, g, h, 1.0);
            stats_add(if i < 4 { &mut a } else { &mut b }, g, h, 1.0);
        }
        stats_merge(&mut a, &b);
        for (x, y) in a.iter().zip(&all) {
            assert!((x - y).abs() < 1e-9, "{x} {y}");
        }
    }

    #[test]
    fn loss_matches_direct_computation() {
        // per-instance l_i = g d + h d^2 / 2, mean and sample variance
        let g = [0.5, -0.2, 0.9, 0.1];
        let h = [1.0, 0.5, 0.25, 0.75];
        let mut s = vec![0.0; stride(1)];
        for i in 0..4 {
            stats_add(&mut s, &[g[i]], &[h[i]], 1.0);
        }
        let d = [-0.3];
        let l: Vec<f64> = (0..4).map(|i| g[i] * d[0] + 0.5 * h[i] * d[0] * d[0]).collect();
        let m = l.iter().sum::<f64>() / 4.0;
        let v = l.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 3.0;
        let r = loss_of(&s, &d, 0.0);
        // bias correction: s_g^2 / n * h / (2 h^2) with lambda = 0
        let gm = g.iter().sum::<f64>() / 4.0;
        let hm = h.iter().sum::<f64>() / 4.0;
        let sg = g.iter().map(|x| (x - gm).powi(2)).sum::<f64>() / 3.0;
        let corr = sg / 4.0 / (2.0 * hm);
        assert!((r.mean - (m + corr)).abs() < 1e-12 && (r.var - v).abs() < 1e-12);
        // pooling two halves equals the loss over all four instances
        let (mut a, mut b) = (vec![0.0; stride(1)], vec![0.0; stride(1)]);
        for i in 0..4 {
            stats_add(if i < 2 { &mut a } else { &mut b }, &[g[i]], &[h[i]], 1.0);
        }
        let (la, lb) = (loss_of(&a, &d, 0.0), loss_of(&b, &d, 0.0));
        // without the bias correction, pooling two halves gives the loss over all four instances
        let strip = |l: Loss, s: &[f64]| Loss { mean: l.mean - s[3] / (l.n - 1.0) / l.n / (2.0 * s[2]), ..l };
        let p = pool(&[strip(la, &a), strip(lb, &b)]);
        assert!((p.mean - m).abs() < 1e-12 && (p.var - v).abs() < 1e-12);
    }

    #[test]
    fn learns_a_threshold() {
        let schema = Arc::new(Schema::numeric(2, 2).unwrap());
        let cfg = SgtConfig { warm_start: 100, grace_period: 50, ..SgtConfig::default() };
        let mut m = StochasticGradientTree::new(schema, cfg).unwrap();
        let mut r = crate::Rng::new(3);
        let mut correct = 0;
        for i in 0..5000 {
            let x = [r.next_f64(), r.next_f64()];
            let y = (x[0] > 0.5) as usize;
            if i >= 4000 {
                correct += (m.predict(&x) == y) as usize;
            }
            m.learn(&x, y, 1.0);
        }
        assert!(correct > 950, "{correct}");
    }

    #[test]
    fn regression_learns_a_step() {
        let schema = Arc::new(Schema::regression(vec![FeatureKind::Numeric, FeatureKind::Categorical(3)]).unwrap());
        let cfg = SgtConfig { warm_start: 50, grace_period: 50, ..SgtConfig::default() };
        let mut m = SgtRegressor::new(schema, cfg).unwrap();
        let mut r = crate::Rng::new(5);
        let mut err = 0.0;
        for i in 0..6000 {
            let x = [r.next_f64(), r.below(3) as f64];
            let y = 10.0 + 5.0 * x[1] + if x[0] > 0.3 { 2.0 } else { 0.0 };
            if i >= 5000 {
                err += (m.predict(&x) - y).powi(2);
            }
            m.learn(&x, y, 1.0);
        }
        assert!((err / 1000.0).sqrt() < 0.5, "{}", (err / 1000.0).sqrt());
    }

    #[test]
    fn persist_round_trip_and_reset() {
        use crate::Persist;
        let schema = Arc::new(Schema::numeric(2, 3).unwrap());
        let cfg = SgtConfig { warm_start: 20, grace_period: 20, ..SgtConfig::default() };
        let mut m = StochasticGradientTree::new(schema, cfg).unwrap();
        let mut r = crate::Rng::new(1);
        for _ in 0..2000 {
            let x = [r.next_f64(), r.next_f64()];
            m.learn(&x, (x[0] * 3.0) as usize, 1.0);
        }
        assert!(m.node_counts().0 > 1);
        let back = StochasticGradientTree::from_bytes(&m.to_bytes().unwrap()).unwrap();
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        for _ in 0..50 {
            let x = [r.next_f64(), r.next_f64()];
            assert!(m.votes_into(&x, &mut a) && back.votes_into(&x, &mut b));
            assert_eq!(a, b);
        }
        m.reset();
        assert_eq!(m.node_counts(), (1, 1, 1));
        assert!(!m.votes_into(&[0.5, 0.5], &mut a));
    }
}
