//! FIMT-DD: Fast Incremental Model Trees with Drift Detection (Ikonomovska,
//! Gama & Džeroski, "Learning model trees from evolving data streams", Data
//! Mining and Knowledge Discovery 23(1), 2011).
//!
//! A Hoeffding-style regression tree:
//! * every leaf keeps one extended binary search tree (E-BST) per numeric
//!   attribute and, every `grace_period` instances, evaluates the reduction
//!   of the target's variance of every observed cut point. It splits when
//!   the ratio between the second-best and the best attribute is below
//!   `1 - ε` (ε = Hoeffding bound for range 1) or when ε < `tie_threshold`;
//! * leaves predict with a perceptron trained by the delta rule on inputs
//!   and target normalised with the statistics of the whole stream
//!   (`(v - mean) / (3 sd)`); children inherit the weights of their parent;
//! * every split node runs a Page-Hinkley test on the normalised absolute
//!   error of the instances that cross it. On an alarm it grows an alternate
//!   subtree, which replaces the original one if its faded squared error
//!   becomes lower (checked every `alternate_tree_t_min` instances) and is
//!   discarded if it has not done so after `alternate_tree_time` instances.
//!
//! Implemented from the paper, with two deliberate deviations: the split
//! criterion is the reduction of the variance (not of the standard
//! deviation), and the pruning of "bad" E-BST nodes is not implemented.
//!
//! Missing values: a missing value is skipped by the statistics, counts as 0
//! for the perceptron and follows the branch that has seen more instances.
//!
//! The same tree, with option nodes, is [`Orto`]; with random subspaces and
//! mean-predicting leaves it is [`ArfFimtdd`], the base learner of
//! [`crate::AdaptiveRandomForestRegressor`].
//!
//! Nominal attributes are ignored (never split on, never used by the
//! perceptron).

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::regression::Regressor;
use crate::schema::{FeatureKind, Schema};

/// 48-bit linear congruential generator (the one of `java.util.Random`),
/// used for the initial perceptron weights and the random subspaces.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct JavaRandom {
    state: u64,
}

impl JavaRandom {
    const MULT: u64 = 0x5_DEEC_E66D;
    const MASK: u64 = (1 << 48) - 1;

    pub(crate) fn new(seed: u64) -> Self {
        Self { state: (seed ^ Self::MULT) & Self::MASK }
    }

    fn next(&mut self, bits: u32) -> u64 {
        self.state = (self.state.wrapping_mul(Self::MULT).wrapping_add(0xB)) & Self::MASK;
        self.state >> (48 - bits)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next(26) << 27) + self.next(27)) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// `nextInt(bound)` for `bound > 0`.
    pub(crate) fn next_below(&mut self, bound: u32) -> u32 {
        let b = bound as i64;
        if bound & (bound - 1) == 0 {
            return ((b * self.next(31) as i64) >> 31) as u32;
        }
        loop {
            let bits = self.next(31) as i64;
            let val = bits % b;
            if bits - val + (b - 1) < (1i64 << 31) {
                return val as u32;
            }
        }
    }
}

/// FIMT-DD parameters. Defaults equal CapyMOA's.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FimtddConfig {
    /// Instances a leaf observes between split attempts.
    pub grace_period: u32,
    /// δ of the Hoeffding bound.
    pub split_confidence: f64,
    /// Split anyway once the Hoeffding bound falls below this value.
    pub tie_threshold: f64,
    /// α of the Page-Hinkley test (tolerated error increase).
    pub page_hinckley_alpha: f64,
    /// λ of the Page-Hinkley test (alarm threshold).
    pub page_hinckley_threshold: f64,
    /// Fading factor of the squared errors that compare a subtree with its alternate.
    pub alternate_tree_fading_factor: f64,
    /// Instances between two comparisons of a subtree with its alternate.
    pub alternate_tree_t_min: u32,
    /// Instances after which an alternate subtree that has not won is discarded.
    pub alternate_tree_time: u32,
    /// Leaves predict the mean target instead of a perceptron.
    pub regression_tree: bool,
    /// Initial learning rate of the perceptrons.
    pub learning_ratio: f64,
    /// The learning rate is `learning_ratio / (1 + n * decay)`, `n` being the
    /// instances seen by the leaf.
    pub learning_ratio_decay_factor: f64,
    /// Keep the learning rate constant.
    pub learning_ratio_const: bool,
    /// Seed of the initial perceptron weights (uniform in [-1, 1)).
    pub seed: u64,
}

impl Default for FimtddConfig {
    /// CapyMOA's defaults.
    fn default() -> Self {
        Self {
            grace_period: 200,
            split_confidence: 1e-7,
            tie_threshold: 0.05,
            page_hinckley_alpha: 0.005,
            page_hinckley_threshold: 50.0,
            alternate_tree_fading_factor: 0.995,
            alternate_tree_t_min: 150,
            alternate_tree_time: 1500,
            regression_tree: false,
            learning_ratio: 0.02,
            learning_ratio_decay_factor: 0.001,
            learning_ratio_const: false,
            seed: 1,
        }
    }
}

impl FimtddConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.grace_period == 0 {
            return Err(Error::InvalidConfig("grace_period must be >= 1".into()));
        }
        if !(self.split_confidence > 0.0 && self.split_confidence <= 1.0) {
            return Err(Error::InvalidConfig(format!("split_confidence must be in (0, 1], got {}", self.split_confidence)));
        }
        if !(self.tie_threshold >= 0.0 && self.tie_threshold <= 1.0) {
            return Err(Error::InvalidConfig(format!("tie_threshold must be in [0, 1], got {}", self.tie_threshold)));
        }
        if !(self.page_hinckley_alpha >= 0.0 && self.page_hinckley_alpha <= 1.0) || !(self.page_hinckley_threshold >= 0.0) {
            return Err(Error::InvalidConfig("page_hinckley_alpha must be in [0, 1] and page_hinckley_threshold >= 0".into()));
        }
        if !(self.alternate_tree_fading_factor >= 0.0 && self.alternate_tree_fading_factor <= 1.0) {
            return Err(Error::InvalidConfig("alternate_tree_fading_factor must be in [0, 1]".into()));
        }
        if !(self.learning_ratio >= 0.0 && self.learning_ratio.is_finite()) || !(self.learning_ratio_decay_factor >= 0.0) {
            return Err(Error::InvalidConfig("learning_ratio and learning_ratio_decay_factor must be >= 0".into()));
        }
        Ok(())
    }
}

/// Hoeffding bound for a variable of range 1.
#[inline]
pub(crate) fn hoeffding_bound_unit(confidence: f64, n: f64) -> f64 {
    ((1.0 / confidence).ln() / (2.0 * n)).sqrt()
}

/// Standard deviation from (sum of squares, sum, weight); 0 for a single
/// instance. A tiny negative variance (rounding) gives NaN.
#[inline]
pub(crate) fn compute_sd(sq: f64, sum: f64, n: f64) -> f64 {
    if n > 1.0 {
        ((sq - (sum * sum) / n) / n).sqrt()
    } else {
        0.0
    }
}

/// Statistics of the whole stream, used to normalise inputs and target.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Norm {
    pub(crate) n: f64,
    pub(crate) sum: f64,
    pub(crate) sq: f64,
    attr_sum: Vec<f64>,
    attr_sq: Vec<f64>,
    /// Weight of the instances in which each attribute was missing.
    attr_missing: Vec<f64>,
    numeric: Vec<bool>,
}

impl Norm {
    pub(crate) fn new(schema: &Schema) -> Self {
        let nf = schema.n_features();
        Self {
            n: 0.0,
            sum: 0.0,
            sq: 0.0,
            attr_sum: vec![0.0; nf],
            attr_sq: vec![0.0; nf],
            attr_missing: vec![0.0; nf],
            numeric: schema.kinds().iter().map(|k| matches!(k, FeatureKind::Numeric)).collect(),
        }
    }

    pub(crate) fn update(&mut self, x: &[f64], y: f64, w: f64) {
        self.n += w;
        self.sum += w * y;
        self.sq += w * y * y;
        for (k, &v) in x.iter().enumerate() {
            if v.is_nan() {
                self.attr_missing[k] += w;
            } else {
                self.attr_sum[k] += w * v;
                self.attr_sq[k] += w * v * v;
            }
        }
    }

    #[inline]
    pub(crate) fn is_numeric(&self, k: usize) -> bool {
        self.numeric[k]
    }

    /// `(v - mean) / (3 sd)` of the target; 0 while the deviation is 0.
    #[inline]
    pub(crate) fn target(&self, v: f64) -> f64 {
        if self.n > 1.0 {
            let sd = compute_sd(self.sq, self.sum, self.n);
            let mean = self.sum / self.n;
            if sd > 0.0 {
                return (v - mean) / (3.0 * sd);
            }
        }
        0.0
    }

    /// Absolute error in normalised units.
    #[inline]
    pub(crate) fn error(&self, y: f64, prediction: f64) -> f64 {
        (self.target(y) - self.target(prediction)).abs()
    }

    /// Normalised value of attribute `k`; 0 for nominal attributes, missing
    /// values and attributes without variance.
    #[inline]
    pub(crate) fn attribute(&self, k: usize, v: f64) -> f64 {
        if !self.numeric[k] || !(self.n > 1.0) {
            return 0.0;
        }
        let n = self.n - self.attr_missing[k];
        let mean = self.attr_sum[k] / n;
        let sd = compute_sd(self.attr_sq[k], self.attr_sum[k], n);
        let z = (v - mean) / (3.0 * sd);
        // No deviation yet (or a missing value): the attribute is ignored.
        if z.is_finite() {
            z
        } else {
            0.0
        }
    }

    /// Output of a perceptron with weights `w` (`w[nf]` is the bias), in
    /// normalised units. No weights (untrained perceptron) gives 0.
    #[inline]
    pub(crate) fn perceptron_output(&self, w: &[f64], x: &[f64]) -> f64 {
        if w.is_empty() {
            return 0.0;
        }
        let mut p = 0.0;
        for (k, &v) in x.iter().enumerate() {
            p += w[k] * self.attribute(k, v);
        }
        // The bias input is 0 until two instances have been seen.
        p + w[x.len()] * if self.n > 1.0 { 1.0 } else { 0.0 }
    }

    /// Back to the units of the target; 0 before the second instance.
    #[inline]
    pub(crate) fn denormalise(&self, p: f64) -> f64 {
        if self.n > 1.0 {
            p * compute_sd(self.sq, self.sum, self.n) * 3.0 + self.sum / self.n
        } else {
            0.0
        }
    }

    fn bytes(&self) -> usize {
        self.attr_sum.capacity() * 24 + self.numeric.capacity()
    }
}

const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct EbstNode {
    cut: f64,
    /// Weight, sum and sum of squares of the targets of the instances with a
    /// value `<= cut` that reached this node.
    le: [f64; 3],
    left: u32,
    right: u32,
}

/// Extended binary search tree: one node per distinct value of the
/// attribute, each with the target statistics of the values at or below it
/// within its subtree. Not balanced (values arrive in stream order).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Ebst {
    nodes: Vec<EbstNode>,
}

impl Ebst {
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn insert(&mut self, v: f64, y: f64, w: f64) {
        let add = [w, y * w, y * y * w];
        let leaf = EbstNode { cut: v, le: add, left: NONE, right: NONE };
        if self.nodes.is_empty() {
            self.nodes.push(leaf);
            return;
        }
        let new_index = self.nodes.len() as u32;
        let mut i = 0usize;
        loop {
            let node = &mut self.nodes[i];
            if v == node.cut {
                for k in 0..3 {
                    node.le[k] += add[k];
                }
                return;
            }
            let next = if v < node.cut {
                for k in 0..3 {
                    node.le[k] += add[k];
                }
                &mut node.left
            } else {
                &mut node.right
            };
            if *next == NONE {
                *next = new_index;
                self.nodes.push(leaf);
                return;
            }
            i = *next as usize;
        }
    }

    /// Best cut point `(merit, cut, statistics of the two sides)` by
    /// `merit(left, right)`: in-order walk keeping the running statistics of
    /// both sides. Ties keep the lowest cut point.
    pub(crate) fn best_split(&self, pre: [f64; 3], merit: impl Fn(&[f64; 3], &[f64; 3]) -> f64) -> Option<(f64, f64, [f64; 3], [f64; 3])> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut left = [0.0f64; 3];
        let mut right = pre;
        let mut best: Option<(f64, f64, [f64; 3], [f64; 3])> = None;
        // (node, false) = entering; (node, true) = left subtree done.
        let mut stack: Vec<(u32, u8)> = vec![(0, 0)];
        while let Some((i, phase)) = stack.pop() {
            let node = &self.nodes[i as usize];
            match phase {
                0 => {
                    stack.push((i, 1));
                    if node.left != NONE {
                        stack.push((node.left, 0));
                    }
                }
                1 => {
                    for k in 0..3 {
                        left[k] += node.le[k];
                        right[k] -= node.le[k];
                    }
                    let m = merit(&left, &right);
                    if best.as_ref().map_or(true, |b| m > b.0) {
                        best = Some((m, node.cut, left, right));
                    }
                    stack.push((i, 2));
                    if node.right != NONE {
                        stack.push((node.right, 0));
                    }
                }
                _ => {
                    for k in 0..3 {
                        left[k] -= node.le[k];
                        right[k] += node.le[k];
                    }
                }
            }
        }
        best
    }

    fn bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<EbstNode>()
    }
}

#[inline]
fn variance(d: &[f64; 3]) -> f64 {
    (d[2] - (d[1] * d[1]) / d[0]) / d[0]
}

/// Variance reduction of a binary split; 0 unless both sides hold a weight
/// of at least 5 (on variances, not standard deviations as in the paper).
#[inline]
pub(crate) fn variance_reduction(left: &[f64; 3], right: &[f64; 3]) -> f64 {
    if left[0] >= 5.0 && right[0] >= 5.0 {
        let pre = [left[0] + right[0], left[1] + right[1], left[2] + right[2]];
        variance(&pre) - (left[0] / pre[0]) * variance(left) - (right[0] / pre[0]) * variance(right)
    } else {
        0.0
    }
}

/// Option-tree parameters of [`Orto`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OrtoConfig {
    /// Maximum number of trees the option tree may represent.
    pub max_trees: u32,
    /// Option nodes are only created below fewer than this many option nodes.
    pub max_option_level: u32,
    /// At option level `l` at most `candidates * decay^l` options are kept.
    pub option_decay_factor: f64,
    /// Fading factor of the squared error that ranks the options of a node.
    pub option_fading_factor: f64,
    /// How an option node combines the predictions of its options (default: their mean).
    pub aggregation: OptionAggregation,
}

/// How an option node combines the predictions of its options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OptionAggregation {
    /// Mean of the options (ORTO-A).
    Average,
    /// The option with the lowest faded mean squared error (ORTO-BT).
    BestTree,
}

impl Default for OrtoConfig {
    /// CapyMOA's defaults.
    fn default() -> Self {
        Self {
            max_trees: 10,
            max_option_level: 10,
            option_decay_factor: 0.9,
            option_fading_factor: 0.9995,
            aggregation: OptionAggregation::Average,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Leaf {
    n: f64,
    sum: f64,
    sq: f64,
    abs_err: f64,
    n_at_last_attempt: f64,
    change_detection: bool,
    /// Perceptron weights, bias last; empty until the first instance.
    weights: Vec<f64>,
    /// Instances seen by the perceptron (restarts in every new leaf).
    perceptron_n: f64,
    observers: Vec<Ebst>,
    /// Random subspace of the leaf (empty = every attribute).
    attrs: Vec<u32>,
    /// Mean target of this branch when the parent split (regression trees
    /// predict it until the leaf sees its first instance).
    fallback: f64,
    /// Centroid of the leaf (SOKNL): per numeric attribute, the sum of its
    /// observed values followed by their count (one per instance, whatever
    /// its weight). Empty unless the tree keeps centroids.
    #[serde(default)]
    centroid: Vec<f64>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Split {
    n: f64,
    sum: f64,
    sq: f64,
    abs_err: f64,
    change_detection: bool,
    feature: u32,
    threshold: f64,
    left: Box<Node>,
    right: Box<Node>,
    ph_sum: f64,
    ph_min: f64,
    alternate: Option<Box<Node>>,
    loss_n: f64,
    faded_original: f64,
    faded_alternate: f64,
    last_test: f64,
}

/// Several splits of the same leaf kept side by side.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct OptionNode {
    options: Vec<Node>,
    /// Faded sum of squared errors and faded count, per option.
    faded_sq: Vec<f64>,
    faded_n: Vec<f64>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum Node {
    Leaf(Leaf),
    Split(Split),
    Option(OptionNode),
}

struct Env<'a> {
    cfg: &'a FimtddConfig,
    norm: &'a Norm,
    rng: &'a mut JavaRandom,
    orto: Option<&'a OrtoConfig>,
    /// Size of the random subspace of every leaf (0 = all attributes).
    subspace: usize,
    /// Trees currently represented (1 + extra options).
    trees: &'a mut u32,
    /// Leaves keep the centroid of their instances (SOKNL).
    centroids: bool,
}

struct Candidate {
    merit: f64,
    feature: u32,
    cut: f64,
    left: [f64; 3],
    right: [f64; 3],
}

impl Leaf {
    fn new() -> Self {
        Self {
            n: 0.0,
            sum: 0.0,
            sq: 0.0,
            abs_err: 0.0,
            n_at_last_attempt: 0.0,
            change_detection: true,
            weights: Vec::new(),
            perceptron_n: 0.0,
            observers: Vec::new(),
            attrs: Vec::new(),
            fallback: 0.0,
            centroid: Vec::new(),
        }
    }

    fn predict(&self, x: &[f64], norm: &Norm, cfg: &FimtddConfig) -> f64 {
        if cfg.regression_tree {
            if self.n > 0.0 {
                self.sum / self.n
            } else {
                self.fallback
            }
        } else {
            norm.denormalise(norm.perceptron_output(&self.weights, x))
        }
    }

    /// Learns one instance; returns the node that must replace the leaf if
    /// it decided to split. `option_level` is the number of option nodes
    /// above the leaf, `None` where option nodes may not be created.
    fn learn(&mut self, env: &mut Env, x: &[f64], y: f64, w: f64, growth_allowed: bool, option_level: Option<u32>) -> Option<Node> {
        let (cfg, norm) = (env.cfg, env.norm);
        self.n += w;
        self.sum += w * y;
        self.sq += w * y * y;
        let prediction = self.predict(x, norm, cfg);
        self.abs_err += w * norm.error(y, prediction);
        if !cfg.regression_tree {
            if self.weights.is_empty() {
                self.weights = (0..=x.len()).map(|_| 2.0 * env.rng.next_f64() - 1.0).collect();
            }
            self.perceptron_n += w;
            let rate = if cfg.learning_ratio_const {
                cfg.learning_ratio
            } else {
                cfg.learning_ratio / (1.0 + self.perceptron_n * cfg.learning_ratio_decay_factor)
            };
            let delta = norm.target(y) - norm.perceptron_output(&self.weights, x);
            let step = delta * rate * w;
            for (k, &v) in x.iter().enumerate() {
                self.weights[k] += norm.attribute(k, v) * step;
            }
            self.weights[x.len()] += if norm.n > 1.0 { 1.0 } else { 0.0 } * step;
        }
        if self.observers.is_empty() {
            self.observers = vec![Ebst::default(); x.len()];
            if env.subspace > 0 {
                // Distinct attributes drawn one by one.
                let k = env.subspace.min(x.len());
                while self.attrs.len() < k {
                    let a = env.rng.next_below(x.len() as u32);
                    if !self.attrs.contains(&a) {
                        self.attrs.push(a);
                    }
                }
            }
        }
        if self.attrs.is_empty() {
            for (k, &v) in x.iter().enumerate() {
                if norm.is_numeric(k) && !v.is_nan() {
                    self.observers[k].insert(v, y, w);
                }
            }
        } else {
            for &k in &self.attrs {
                let v = x[k as usize];
                if norm.is_numeric(k as usize) && !v.is_nan() {
                    self.observers[k as usize].insert(v, y, w);
                }
            }
        }
        if env.centroids {
            let m = x.len();
            if self.centroid.is_empty() {
                self.centroid = vec![0.0; 2 * m];
            }
            for (k, &v) in x.iter().enumerate() {
                if norm.is_numeric(k) && !v.is_nan() {
                    self.centroid[k] += v;
                    self.centroid[m + k] += 1.0;
                }
            }
        }
        if growth_allowed && self.n - self.n_at_last_attempt >= cfg.grace_period as f64 {
            self.n_at_last_attempt = self.n;
            return self.attempt_split(env, option_level);
        }
        None
    }

    /// Best cut point of every observed attribute, sorted by merit. Among
    /// equal merits the attribute with the highest index comes last (the
    /// sort is stable), and the last one is the best.
    fn candidates(&self) -> Vec<Candidate> {
        let pre = [self.n, self.sum, self.sq];
        let mut c: Vec<Candidate> = self
            .observers
            .iter()
            .enumerate()
            .filter_map(|(k, o)| {
                o.best_split(pre, variance_reduction).map(|(merit, cut, left, right)| Candidate { merit, feature: k as u32, cut, left, right })
            })
            .collect();
        c.sort_by(|a, b| a.merit.total_cmp(&b.merit));
        c
    }

    fn attempt_split(&self, env: &mut Env, option_level: Option<u32>) -> Option<Node> {
        let cfg = env.cfg;
        let candidates = self.candidates();
        let best = candidates.last()?;
        let bound = hoeffding_bound_unit(cfg.split_confidence, self.n);
        // A single candidate is always accepted.
        if candidates.len() < 2 || candidates[candidates.len() - 2].merit / best.merit < 1.0 - bound || bound < cfg.tie_threshold {
            return Some(Node::Split(self.split_on(best)));
        }
        let (orto, level) = (env.orto?, option_level?);
        if level >= orto.max_option_level || !(best.merit > 0.0) {
            return None;
        }
        // The attributes the bound cannot tell apart from the best one.
        let ambiguous = candidates.iter().filter(|c| c.merit / best.merit >= 1.0 - bound).count();
        let allowed = (ambiguous as f64 * orto.option_decay_factor.powi(level as i32)).floor() as usize;
        let budget = orto.max_trees.saturating_sub(*env.trees) as usize + 1;
        let k = allowed.min(budget);
        if k < 2 {
            return None;
        }
        *env.trees += k as u32 - 1;
        Some(Node::Option(OptionNode {
            options: candidates.iter().rev().take(k).map(|c| Node::Split(self.split_on(c))).collect(),
            faded_sq: vec![0.0; k],
            faded_n: vec![0.0; k],
        }))
    }

    fn split_on(&self, c: &Candidate) -> Split {
        let child = |side: &[f64; 3]| {
            let mut l = Leaf::new();
            l.weights = self.weights.clone();
            l.change_detection = self.change_detection;
            l.fallback = if side[0] > 0.0 { side[1] / side[0] } else { self.sum / self.n };
            Box::new(Node::Leaf(l))
        };
        Split {
            n: self.n,
            sum: self.sum,
            sq: self.sq,
            abs_err: self.abs_err,
            change_detection: self.change_detection,
            feature: c.feature,
            threshold: c.cut,
            left: child(&c.left),
            right: child(&c.right),
            ph_sum: 0.0,
            ph_min: f64::MAX,
            alternate: None,
            loss_n: 0.0,
            faded_original: 0.0,
            faded_alternate: 0.0,
            last_test: 0.0,
        }
    }
}

impl Split {
    #[inline]
    fn goes_left(&self, x: &[f64]) -> bool {
        let v = x[self.feature as usize];
        if v.is_nan() {
            self.left.n() >= self.right.n()
        } else {
            v <= self.threshold
        }
    }

    #[inline]
    fn child(&self, x: &[f64]) -> &Node {
        if self.goes_left(x) {
            &self.left
        } else {
            &self.right
        }
    }

    #[inline]
    fn child_mut(&mut self, x: &[f64]) -> &mut Node {
        if self.goes_left(x) {
            &mut self.left
        } else {
            &mut self.right
        }
    }

    fn restart_change_detection(&mut self) {
        self.change_detection = true;
        self.ph_sum = 0.0;
        self.ph_min = i32::MAX as f64;
        self.left.set_change_detection(true);
        self.right.set_change_detection(true);
    }
}

impl OptionNode {
    fn predict(&self, x: &[f64], norm: &Norm, cfg: &FimtddConfig, aggregation: OptionAggregation) -> f64 {
        match aggregation {
            OptionAggregation::Average => {
                self.options.iter().map(|o| o.predict(x, norm, cfg, aggregation)).sum::<f64>() / self.options.len() as f64
            }
            OptionAggregation::BestTree => {
                let mut best = 0;
                let mut best_loss = f64::INFINITY;
                for i in 0..self.options.len() {
                    let loss = if self.faded_n[i] > 0.0 { self.faded_sq[i] / self.faded_n[i] } else { f64::INFINITY };
                    if loss < best_loss {
                        best = i;
                        best_loss = loss;
                    }
                }
                self.options[best].predict(x, norm, cfg, aggregation)
            }
        }
    }
}

impl Node {
    fn n(&self) -> f64 {
        match self {
            Node::Leaf(l) => l.n,
            Node::Split(s) => s.n,
            Node::Option(o) => o.options.first().map_or(0.0, Node::n),
        }
    }

    /// The leaf that `x` reaches (`None` below an option node).
    fn leaf(&self, x: &[f64]) -> Option<&Leaf> {
        let mut node = self;
        loop {
            match node {
                Node::Leaf(l) => return Some(l),
                Node::Split(s) => node = s.child(x),
                Node::Option(_) => return None,
            }
        }
    }

    fn predict(&self, x: &[f64], norm: &Norm, cfg: &FimtddConfig, aggregation: OptionAggregation) -> f64 {
        let mut node = self;
        loop {
            match node {
                Node::Leaf(l) => return l.predict(x, norm, cfg),
                Node::Split(s) => node = s.child(x),
                Node::Option(o) => return o.predict(x, norm, cfg, aggregation),
            }
        }
    }

    /// Enables (and restarts) or disables change detection in the subtree.
    /// A split node that is being challenged by an alternate subtree is not
    /// restarted, and neither is anything below it.
    fn set_change_detection(&mut self, on: bool) {
        match self {
            Node::Leaf(l) => l.change_detection = on,
            Node::Split(s) => {
                if on && s.alternate.is_some() {
                    return;
                }
                s.change_detection = on;
                if on {
                    s.ph_sum = 0.0;
                    // Any value above every reachable sum.
                    s.ph_min = i32::MAX as f64;
                }
                s.left.set_change_detection(on);
                s.right.set_change_detection(on);
            }
            Node::Option(o) => o.options.iter_mut().for_each(|c| c.set_change_detection(on)),
        }
    }

    /// Trees added by the option nodes of the subtree.
    fn extra_trees(&self) -> u32 {
        match self {
            Node::Leaf(_) => 0,
            Node::Split(s) => s.left.extra_trees() + s.right.extra_trees() + s.alternate.as_ref().map_or(0, |a| a.extra_trees()),
            Node::Option(o) => o.options.len() as u32 - 1 + o.options.iter().map(Node::extra_trees).sum::<u32>(),
        }
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Node>()
            + match self {
                Node::Leaf(l) => {
                    l.weights.capacity() * 8
                        + l.centroid.capacity() * 8
                        + l.attrs.capacity() * 4
                        + l.observers.capacity() * std::mem::size_of::<Ebst>()
                        + l.observers.iter().map(Ebst::bytes).sum::<usize>()
                }
                Node::Split(s) => s.left.bytes() + s.right.bytes() + s.alternate.as_ref().map_or(0, |a| a.bytes()),
                Node::Option(o) => o.options.iter().map(Node::bytes).sum::<usize>() + o.options.len() * 16,
            }
    }

    fn count(&self, c: &mut NodeCounts) {
        match self {
            Node::Leaf(_) => c.leaves += 1,
            Node::Split(s) => {
                c.splits += 1;
                s.left.count(c);
                s.right.count(c);
                if let Some(a) = &s.alternate {
                    c.alternates += 1;
                    a.count(c);
                }
            }
            Node::Option(o) => {
                c.options += 1;
                o.options.iter().for_each(|n| n.count(c));
            }
        }
    }

    fn describe(&self, depth: usize, out: &mut String) {
        use std::fmt::Write;
        match self {
            Node::Leaf(l) => {
                let _ = writeln!(
                    out,
                    "{depth}|L|cd={};n={:?};sum={:?};sq={:?};abs={:?};last={:?};pn={:?};w={:?};ebst={:?};attrs={:?}",
                    l.change_detection as u8,
                    l.n,
                    l.sum,
                    l.sq,
                    l.abs_err,
                    l.n_at_last_attempt,
                    l.perceptron_n,
                    l.weights,
                    l.observers.iter().map(Ebst::len).collect::<Vec<_>>(),
                    l.attrs
                );
            }
            Node::Split(s) => {
                let _ = writeln!(
                    out,
                    "{depth}|S|cd={};n={:?};sum={:?};sq={:?};abs={:?};att={};thr={:?};phsum={:?};phmin={:?};alt={};lossn={:?};fo={:?};fa={:?};pw={:?}",
                    s.change_detection as u8,
                    s.n,
                    s.sum,
                    s.sq,
                    s.abs_err,
                    s.feature,
                    s.threshold,
                    s.ph_sum,
                    s.ph_min,
                    s.alternate.is_some() as u8,
                    s.loss_n,
                    s.faded_original,
                    s.faded_alternate,
                    s.last_test
                );
                s.left.describe(depth + 1, out);
                s.right.describe(depth + 1, out);
                if let Some(a) = &s.alternate {
                    let _ = writeln!(out, "{}|A|", depth + 1);
                    a.describe(depth + 2, out);
                }
            }
            Node::Option(o) => {
                let _ = writeln!(out, "{depth}|O|k={};fsq={:?};fn={:?}", o.options.len(), o.faded_sq, o.faded_n);
                o.options.iter().for_each(|n| n.describe(depth + 1, out));
            }
        }
    }
}

/// Sends one instance down the subtree at `node`. `prediction` is the
/// prediction of the tree (of the option, below an option node) and `error`
/// its normalised absolute error. `option_level` is the number of option
/// nodes above `node`; `None` inside alternate subtrees and in plain FIMT-DD.
#[allow(clippy::too_many_arguments)]
fn process(
    node: &mut Node,
    env: &mut Env,
    x: &[f64],
    y: f64,
    w: f64,
    prediction: f64,
    error: f64,
    mut growth_allowed: bool,
    in_alternate: bool,
    option_level: Option<u32>,
) {
    let cfg = env.cfg;
    let mut cur = node;
    loop {
        match cur {
            Node::Leaf(leaf) => {
                if let Some(new) = leaf.learn(env, x, y, w, growth_allowed, option_level) {
                    *cur = new;
                }
                return;
            }
            Node::Option(o) => {
                let aggregation = env.orto.map_or(OptionAggregation::Average, |c| c.aggregation);
                let fading = env.orto.map_or(1.0, |c| c.option_fading_factor);
                for (i, option) in o.options.iter_mut().enumerate() {
                    let p = option.predict(x, env.norm, cfg, aggregation);
                    o.faded_sq[i] = fading * o.faded_sq[i] + (y - p) * (y - p);
                    o.faded_n[i] = fading * o.faded_n[i] + 1.0;
                    process(option, env, x, y, w, p, env.norm.error(y, p), growth_allowed, in_alternate, option_level.map(|l| l + 1));
                }
                return;
            }
            Node::Split(_) => {}
        }
        let Node::Split(s) = cur else { unreachable!() };
        s.n += w;
        s.abs_err += w * error;
        let mut promoted = false;
        if !in_alternate {
            if let Some(alt) = s.alternate.as_mut() {
                let loss_original = (y - prediction) * (y - prediction);
                let p_alt = alt.predict(x, env.norm, cfg, OptionAggregation::Average);
                let loss_alternate = (y - p_alt) * (y - p_alt);
                // An instance of weight w advances the comparison w steps
                // (a fractional weight is rounded up).
                let repeats = w.ceil().max(1.0) as u32;
                for _ in 0..repeats {
                    s.faded_original = loss_original + cfg.alternate_tree_fading_factor * s.faded_original;
                    s.faded_alternate = loss_alternate + cfg.alternate_tree_fading_factor * s.faded_alternate;
                    s.loss_n += 1.0;
                }
                // Q = ln(faded loss of the original / faded loss of the alternate).
                let qi = (s.faded_original / s.faded_alternate).ln();
                let mut keep = true;
                if s.loss_n - s.last_test >= cfg.alternate_tree_t_min as f64 {
                    s.last_test = s.loss_n;
                    if qi > 0.0 {
                        promoted = true;
                        keep = false;
                    } else if s.loss_n >= cfg.alternate_tree_time as f64 {
                        // The alternate ran out of time. (The paper also
                        // discards it when the mean of Q decreases after
                        // 10 T_min; with the default parameters, where
                        // 10 T_min equals `alternate_tree_time`, it could
                        // not matter.)
                        s.alternate = None;
                        keep = false;
                        if growth_allowed {
                            s.restart_change_detection();
                        }
                    }
                }
                if keep {
                    // The original subtree stops growing while it is challenged.
                    growth_allowed = false;
                    if let Some(alt) = s.alternate.as_mut() {
                        process(alt, env, x, y, w, prediction, error, true, true, None);
                    }
                }
            }
        }
        if promoted {
            let alt = match cur {
                Node::Split(s) => s.alternate.take().expect("promoted alternate"),
                _ => unreachable!(),
            };
            *env.trees -= cur.extra_trees();
            *cur = *alt;
            if growth_allowed {
                cur.set_change_detection(true);
            }
            // The root of the promoted subtree does not count this
            // instance if it is a split node.
            cur = match cur {
                Node::Split(ns) => ns.child_mut(x),
                other => other,
            };
            continue;
        }
        let Node::Split(s) = cur else { unreachable!() };
        if s.change_detection && !in_alternate {
            // Page-Hinkley test on the error relative to the node's mean error.
            s.ph_sum += error - s.abs_err / s.n - cfg.page_hinckley_alpha;
            if s.ph_sum < s.ph_min {
                s.ph_min = s.ph_sum;
            }
            if s.ph_sum - s.ph_min > cfg.page_hinckley_threshold {
                s.alternate = Some(Box::new(Node::Leaf(Leaf::new())));
                s.loss_n = 0.0;
                s.faded_original = 0.0;
                s.faded_alternate = 0.0;
                s.last_test = 0.0;
                s.change_detection = false;
                s.left.set_change_detection(false);
                s.right.set_change_detection(false);
            }
        }
        cur = s.child_mut(x);
    }
}

/// Number of nodes of each kind; leaves and split nodes of alternate
/// subtrees and of every option are included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeCounts {
    /// Leaves.
    pub leaves: usize,
    /// Split nodes.
    pub splits: usize,
    /// Split nodes that have an alternate subtree growing beside them.
    pub alternates: usize,
    /// Option nodes (only an [`Orto`] tree has them).
    pub options: usize,
}

/// FIMT-DD regression (model) tree. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Fimtdd {
    schema: Arc<Schema>,
    cfg: FimtddConfig,
    orto: Option<OrtoConfig>,
    subspace: usize,
    trees: u32,
    norm: Norm,
    rng: JavaRandom,
    root: Option<Box<Node>>,
    /// Leaves keep centroids (SOKNL).
    #[serde(default)]
    centroids: bool,
}

impl Fimtdd {
    /// Untrained tree; fails when `cfg` is invalid.
    pub fn new(schema: Arc<Schema>, cfg: FimtddConfig) -> Result<Self> {
        Self::build(schema, cfg, None, 0)
    }

    fn build(schema: Arc<Schema>, cfg: FimtddConfig, orto: Option<OrtoConfig>, subspace: usize) -> Result<Self> {
        cfg.validate()?;
        let norm = Norm::new(&schema);
        let rng = JavaRandom::new(cfg.seed);
        Ok(Self { schema, cfg, orto, subspace, trees: 1, norm, rng, root: None, centroids: false })
    }

    /// The parameters the tree was built with.
    pub fn config(&self) -> &FimtddConfig {
        &self.cfg
    }

    /// Number of nodes of each kind in the tree (all zero before the first instance).
    pub fn node_counts(&self) -> NodeCounts {
        let mut c = NodeCounts::default();
        if let Some(r) = &self.root {
            r.count(&mut c);
        }
        c
    }

    /// One line per node (pre-order) with its internal statistics; meant for
    /// tests that compare the tree with another implementation.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        if let Some(r) = &self.root {
            r.describe(0, &mut out);
        }
        out
    }

    /// Absolute error of `prediction` in units of three standard deviations
    /// of the targets seen so far.
    pub fn normalised_error(&self, y: f64, prediction: f64) -> f64 {
        self.norm.error(y, prediction)
    }

    fn aggregation(&self) -> OptionAggregation {
        self.orto.as_ref().map_or(OptionAggregation::Average, |o| o.aggregation)
    }

    fn reset_with_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
        Regressor::reset(self);
    }
}

impl Regressor for Fimtdd {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.norm.update(x, y, weight);
        let aggregation = self.aggregation();
        let root = self.root.get_or_insert_with(|| Box::new(Node::Leaf(Leaf::new())));
        let prediction = root.predict(x, &self.norm, &self.cfg, aggregation);
        let error = self.norm.error(y, prediction);
        let option_level = self.orto.as_ref().map(|_| 0);
        let mut env = Env {
            cfg: &self.cfg,
            norm: &self.norm,
            rng: &mut self.rng,
            orto: self.orto.as_ref(),
            subspace: self.subspace,
            trees: &mut self.trees,
            centroids: self.centroids,
        };
        process(root, &mut env, x, y, weight, prediction, error, true, false, option_level);
    }

    fn predict(&self, x: &[f64]) -> f64 {
        match &self.root {
            Some(r) => r.predict(x, &self.norm, &self.cfg, self.aggregation()),
            None => 0.0,
        }
    }

    fn reset(&mut self) {
        self.norm = Norm::new(&self.schema);
        self.rng = JavaRandom::new(self.cfg.seed);
        self.root = None;
        self.trees = 1;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.norm.bytes() + self.root.as_ref().map_or(0, |r| r.bytes())
    }
}

/// ORTO: option trees for regression (Ikonomovska, Gama, Ženko & Džeroski,
/// "Speeding-up Hoeffding-based regression trees with options", ICML 2011).
///
/// A FIMT-DD tree that, when a split attempt cannot single out the best
/// attribute, does not wait for more data: it creates an *option node* with
/// one split per attribute that the Hoeffding bound cannot tell apart from
/// the best one (merit ratio `>= 1 - ε`). An instance that reaches an option
/// node follows all its options; the prediction is their mean (ORTO-A) or
/// that of the option with the lowest faded squared error (ORTO-BT).
///
/// Limits: an option node at option level `l` (number of option nodes above
/// it) keeps at most `floor(candidates * option_decay_factor^l)` options,
/// none is created at level `max_option_level` or deeper, and the options of
/// the whole tree never represent more than `max_trees` trees (an option
/// node with `k` options adds `k - 1`). Alternate subtrees grown after a
/// Page-Hinkley alarm do not create option nodes until they are promoted.
///
/// CapyMOA's `ORTO` predicts 0 for an instance that reaches an option
/// node, and even without option nodes its R² was negative on every stream
/// we tried (see `docs/DECISIONS.md`); this implementation follows the paper.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Orto(Fimtdd);

impl Orto {
    /// Untrained option tree; fails when `cfg` or `orto` is invalid.
    pub fn new(schema: Arc<Schema>, cfg: FimtddConfig, orto: OrtoConfig) -> Result<Self> {
        if orto.max_trees == 0 {
            return Err(Error::InvalidConfig("max_trees must be >= 1".into()));
        }
        if !(orto.option_decay_factor >= 0.0 && orto.option_decay_factor <= 1.0)
            || !(orto.option_fading_factor > 0.0 && orto.option_fading_factor <= 1.0)
        {
            return Err(Error::InvalidConfig("option_decay_factor must be in [0, 1] and option_fading_factor in (0, 1]".into()));
        }
        Ok(Self(Fimtdd::build(schema, cfg, Some(orto), 0)?))
    }

    /// Trees currently represented by the option tree.
    pub fn n_trees(&self) -> u32 {
        self.0.trees
    }

    /// Number of nodes of each kind in the tree (all zero before the first instance).
    pub fn node_counts(&self) -> NodeCounts {
        self.0.node_counts()
    }

    /// One line per node (pre-order) with its internal statistics; meant for tests.
    pub fn describe(&self) -> String {
        self.0.describe()
    }
}

/// The base learner of the Adaptive Random Forest for regression (Gomes et
/// al. 2018): a FIMT-DD *regression* tree (leaves predict their mean
/// target, there are no perceptrons) in which every leaf observes only its
/// own random subset of `subspace_size` attributes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ArfFimtdd(Fimtdd);

impl ArfFimtdd {
    /// `cfg.regression_tree` is forced on; `cfg.seed` seeds the subspaces.
    pub fn new(schema: Arc<Schema>, cfg: FimtddConfig, subspace_size: usize) -> Result<Self> {
        if subspace_size == 0 {
            return Err(Error::InvalidConfig("subspace_size must be >= 1".into()));
        }
        Ok(Self(Fimtdd::build(schema, FimtddConfig { regression_tree: true, ..cfg }, None, subspace_size)?))
    }

    /// Number of nodes of each kind in the tree (all zero before the first instance).
    pub fn node_counts(&self) -> NodeCounts {
        self.0.node_counts()
    }

    /// One line per node (pre-order) with its internal statistics; meant for tests.
    pub fn describe(&self) -> String {
        self.0.describe()
    }

    /// Absolute difference between `y` and `prediction` in the tree's normalised target units.
    pub fn normalised_error(&self, y: f64, prediction: f64) -> f64 {
        self.0.normalised_error(y, prediction)
    }

    /// Forgets everything and restarts with another subspace seed.
    pub fn reset_with_seed(&mut self, seed: u64) {
        self.0.reset_with_seed(seed)
    }

    /// Makes the leaves keep the centroid of the instances they learn (used
    /// by [`crate::Soknl`]); survives `reset`. Leaves that already exist
    /// start their centroid with the next instance.
    pub fn keep_centroids(&mut self) {
        self.0.centroids = true;
    }

    /// Prediction for `x` and Euclidean distance from `x` to the centroid of
    /// the leaf it reaches, over the numeric attributes that are present in
    /// `x` and observed in the leaf. The distance is `None` when the leaf
    /// keeps no centroid or has not learnt any instance yet.
    pub fn predict_with_distance(&self, x: &[f64]) -> (f64, Option<f64>) {
        let Some(root) = &self.0.root else { return (0.0, None) };
        let Some(leaf) = root.leaf(x) else { return (self.predict(x), None) };
        let p = leaf.predict(x, &self.0.norm, &self.0.cfg);
        let m = x.len();
        if leaf.centroid.len() != 2 * m {
            return (p, None);
        }
        let (mut d2, mut used) = (0.0, false);
        for (k, &v) in x.iter().enumerate() {
            let c = leaf.centroid[m + k];
            if c > 0.0 && !v.is_nan() {
                let diff = v - leaf.centroid[k] / c;
                d2 += diff * diff;
                used = true;
            }
        }
        (p, used.then(|| d2.sqrt()))
    }
}

macro_rules! delegate_regressor {
    ($($ty:ident),*) => {$(
        impl Regressor for $ty {
            fn schema(&self) -> &Schema {
                self.0.schema()
            }
            fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
                self.0.learn(x, y, weight)
            }
            fn predict(&self, x: &[f64]) -> f64 {
                self.0.predict(x)
            }
            fn reset(&mut self) {
                self.0.reset()
            }
            fn model_bytes(&self) -> usize {
                self.0.model_bytes()
            }
        }
    )*};
}
delegate_regressor!(Orto, ArfFimtdd);

#[cfg(test)]
mod tests {
    use super::*;

    /// First values of `new java.util.Random(1)`.
    #[test]
    fn java_random_sequence() {
        let mut r = JavaRandom::new(1);
        assert_eq!(r.next_f64(), 0.7308781907032909);
        assert_eq!(r.next_f64(), 0.41008081149220166);
        let mut r = JavaRandom::new(1);
        let ints: Vec<u32> = (0..8).map(|_| r.next_below(6)).collect();
        assert_eq!(ints, [3, 4, 1, 3, 2, 4, 2, 4]);
    }

    /// Targets 0 for x < 5 and 10 from 5 on: the best cut is at 4, and the
    /// variance (25) is removed completely.
    #[test]
    fn ebst_finds_the_cut_by_hand() {
        let mut t = Ebst::default();
        let (mut sum, mut sq) = (0.0, 0.0);
        for x in [3, 7, 1, 9, 5, 0, 8, 2, 6, 4, 3, 7] {
            let y = if x < 5 { 0.0 } else { 10.0 };
            t.insert(x as f64, y, 1.0);
            sum += y;
            sq += y * y;
        }
        assert_eq!(t.len(), 10);
        let (merit, cut, left, right) = t.best_split([12.0, sum, sq], variance_reduction).unwrap();
        assert_eq!(cut, 4.0);
        assert_eq!((left, right), ([6.0, 0.0, 0.0], [6.0, 60.0, 600.0]));
        assert!((merit - 25.0).abs() < 1e-12);
        // Fewer than 5 instances on a side: no merit.
        assert_eq!(variance_reduction(&[4.0, 0.0, 0.0], &[8.0, 80.0, 800.0]), 0.0);
        assert!(Ebst::default().best_split([0.0; 3], variance_reduction).is_none());
        assert!((hoeffding_bound_unit(1e-7, 200.0) - 0.20073674085078647).abs() < 1e-15);
    }
}
