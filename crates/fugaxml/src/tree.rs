//! Hoeffding Tree (VFDT) with MOA-compatible defaults and decisions.
//!
//! Layout: split nodes live in an index arena (`nodes`), leaves in a second
//! arena (`leaves`) referenced by index. Children of a split are contiguous,
//! so routing an instance is a tight loop over 32-byte nodes.

use std::sync::Arc;

use crate::classifier::{argmax, ln_scores_to_proba, normalize, Classifier};
use crate::error::{Error, Result};
use crate::naive_bayes::ln_posteriors;
use crate::observers::{GaussCell, ObservedFeature, ObserverSet};
use crate::rng::Rng;
use crate::schema::Schema;

/// Merit a Hoeffding tree uses to compare candidate splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SplitCriterion {
    /// Information gain: the entropy before the split minus the weighted entropy after it.
    InfoGain,
    /// Gini: one minus the weighted Gini impurity of the branches after the split.
    Gini,
}

/// How a leaf of a Hoeffding tree predicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LeafPrediction {
    /// The class frequencies the leaf has observed.
    MajorityClass,
    /// Naive Bayes over the leaf's statistics once the leaf has seen weight `nb_threshold`;
    /// the class frequencies before that.
    NaiveBayes,
    /// Per leaf, use Naive Bayes only while it has been at least as accurate
    /// as the majority class on the instances seen by that leaf.
    NaiveBayesAdaptive,
}

/// What to do with an instance whose value for a split node's test feature
/// is missing (or is a category the split has no branch for).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MissingSplit {
    /// MOA: routing stops at the split node. The prediction is the class
    /// distribution the node had when it was split and the instance is not
    /// used for training.
    Stop,
    /// Follow the branch that received the most weight when the node was
    /// split, for prediction and for training.
    MostCommon,
    /// Default. Prediction: average the predictions of all branches,
    /// weighted by the weight each received when the node was split (as in
    /// C4.5). Training: follow the heaviest branch.
    Weighted,
}

/// Hoeffding Tree parameters. Defaults equal MOA's `HoeffdingTree` defaults.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HoeffdingTreeConfig {
    /// Weight a leaf must accumulate between split attempts (MOA `-g`).
    pub grace_period: f64,
    /// Allowed error `delta` of the Hoeffding bound (MOA `-c`).
    pub split_confidence: f64,
    /// Bound below which ties are broken by splitting anyway (MOA `-t`).
    pub tie_threshold: f64,
    /// Merit used to compare candidate splits (default: information gain).
    pub split_criterion: SplitCriterion,
    /// How leaves predict (default: adaptive Naive Bayes).
    pub leaf_prediction: LeafPrediction,
    /// Leaf weight required before Naive Bayes is used in `NaiveBayes` mode (MOA `-q`).
    pub nb_threshold: f64,
    /// Only binary splits on categorical features (MOA `-b`).
    pub binary_splits: bool,
    /// Disable the "do not split" candidate (MOA `-p`).
    pub no_pre_prune: bool,
    /// Candidate thresholds per numeric feature (Gaussian observer `numBins`).
    pub numeric_bins: u32,
    /// Info-gain only: minimum weight fraction in at least two branches.
    pub min_branch_fraction: f64,
    /// Additive smoothing for categorical likelihoods in NB leaves.
    pub nb_smoothing: f64,
    /// What a Naive Bayes leaf does when every class has zero likelihood
    /// for an instance (typical in young leaves, where estimators still have
    /// zero variance). `true` (default): fall back to the leaf's majority
    /// class, both for the prediction and for the NB-adaptive bookkeeping.
    /// `false`: MOA's behaviour — the leaf casts no vote (a lone tree then
    /// predicts class 0, an ensemble skips the tree) and NB is scored as
    /// having predicted class 0.
    pub nb_zero_fallback: bool,
    /// Handling of missing values at split nodes. `Stop` = MOA.
    pub missing_split: MissingSplit,
    /// Memory budget in bytes for the whole tree (MOA `-m`, 32 MiB). `None` = unlimited.
    pub max_bytes: Option<usize>,
    /// Instances between memory checks (MOA `-e`). 0 disables the checks.
    pub memory_estimate_period: u64,
    /// When the budget is hit, stop growing instead of deactivating leaves (MOA `-z`).
    pub stop_mem_management: bool,
    /// Leaves at this depth are never split (root = depth 0). `None` = unlimited.
    pub max_depth: Option<u32>,
    /// Number of features observed by each leaf, drawn at random per leaf
    /// (ARF trees). `None` = all features.
    pub subspace_size: Option<usize>,
    /// Draw the feature subspace once per tree instead of once per leaf
    /// (Streaming Random Patches): every leaf observes the same features.
    pub subspace_per_tree: bool,
    /// Seed for the feature subspaces.
    pub seed: u64,
}

impl Default for HoeffdingTreeConfig {
    fn default() -> Self {
        Self {
            grace_period: 200.0,
            split_confidence: 1e-7,
            tie_threshold: 0.05,
            split_criterion: SplitCriterion::InfoGain,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            nb_threshold: 0.0,
            binary_splits: false,
            no_pre_prune: false,
            numeric_bins: 10,
            min_branch_fraction: 0.01,
            nb_smoothing: 1.0,
            nb_zero_fallback: true,
            missing_split: MissingSplit::Weighted,
            max_bytes: Some(32 * 1024 * 1024),
            memory_estimate_period: 1_000_000,
            stop_mem_management: false,
            max_depth: None,
            subspace_size: None,
            subspace_per_tree: false,
            seed: 1,
        }
    }
}

impl HoeffdingTreeConfig {
    /// Checks that every parameter is in its valid range; the error names the first that is not.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidConfig(m));
        if !(self.grace_period >= 0.0 && self.grace_period.is_finite()) {
            return bad(format!("grace_period must be >= 0, got {}", self.grace_period));
        }
        if !(self.split_confidence > 0.0 && self.split_confidence <= 1.0) {
            return bad(format!("split_confidence must be in (0, 1], got {}", self.split_confidence));
        }
        if !(self.tie_threshold >= 0.0 && self.tie_threshold.is_finite()) {
            return bad(format!("tie_threshold must be >= 0, got {}", self.tie_threshold));
        }
        if !(self.nb_threshold >= 0.0) {
            return bad(format!("nb_threshold must be >= 0, got {}", self.nb_threshold));
        }
        if self.numeric_bins == 0 {
            return bad("numeric_bins must be >= 1".into());
        }
        if !(0.0..=0.5).contains(&self.min_branch_fraction) {
            return bad(format!("min_branch_fraction must be in [0, 0.5], got {}", self.min_branch_fraction));
        }
        if !(self.nb_smoothing >= 0.0 && self.nb_smoothing.is_finite()) {
            return bad(format!("nb_smoothing must be >= 0, got {}", self.nb_smoothing));
        }
        if self.subspace_size == Some(0) {
            return bad("subspace_size must be >= 1".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum SplitTest {
    /// Branch 0 when `value <= threshold`, else 1.
    NumericLe(f64),
    /// Branch 0 when `value == category`, else 1.
    NominalEq(u32),
    /// Branch = category index.
    NominalMulti,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
enum Node {
    Leaf(u32),
    Split { feature: u32, test: SplitTest, first_child: u32, n_children: u32, dist_off: u32 },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Leaf {
    /// Weighted class counts (length `n_classes`).
    dist: Box<[f64]>,
    /// Attribute statistics; created lazily on the first instance, dropped
    /// when the leaf is deactivated.
    obs: Option<ObserverSet>,
    weight_seen: f64,
    weight_last_eval: f64,
    mc_correct: f64,
    nb_correct: f64,
    depth: u32,
    /// 1 + highest class index seen on the path (MOA's class-vector length;
    /// it sets the range of the information gain).
    dist_len: u32,
    active: bool,
}

impl Leaf {
    fn new(dist: Box<[f64]>, depth: u32, dist_len: u32) -> Self {
        let w: f64 = dist.iter().sum();
        Self {
            dist,
            obs: None,
            weight_seen: w,
            weight_last_eval: w,
            mc_correct: 0.0,
            nb_correct: 0.0,
            depth,
            dist_len,
            active: true,
        }
    }

    fn heap_bytes(&self) -> usize {
        self.dist.len() * 8 + self.obs.as_ref().map_or(0, |o| o.heap_bytes())
    }

    /// Weight not belonging to the majority class (MOA `calculatePromise`).
    fn promise(&self) -> f64 {
        let max = self.dist.iter().cloned().fold(0.0, f64::max);
        if self.weight_seen > 0.0 {
            self.weight_seen - max
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) merit: f64,
    /// `u32::MAX` encodes the "do not split" candidate.
    pub(crate) feature: u32,
    pub(crate) test: SplitTest,
}

const NO_FEATURE: u32 = u32::MAX;

enum Found {
    Leaf { node: u32, leaf: u32 },
    /// Routing stopped at a split node (missing value on its test feature).
    Split { dist_off: u32 },
}

/// Hoeffding Tree classifier.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HoeffdingTree {
    schema: Arc<Schema>,
    cfg: HoeffdingTreeConfig,
    nodes: Vec<Node>,
    leaves: Vec<Leaf>,
    free_leaves: Vec<u32>,
    /// Class distributions of split nodes at split time, `n_classes` each.
    split_dists: Vec<f64>,
    /// Per split node (index `dist_off / n_classes`): offset into `branch_w`.
    split_branch_off: Vec<u32>,
    /// Weight each branch of a split received at split time.
    branch_w: Vec<f64>,
    /// The tree's feature subspace when `subspace_per_tree` is set.
    tree_features: Option<Vec<u32>>,
    rng: Rng,
    instances_seen: u64,
    decision_nodes: u32,
    active_leaves: u32,
    inactive_leaves: u32,
    active_leaf_bytes: f64,
    inactive_leaf_bytes: f64,
    overhead_fraction: f64,
    growth_allowed: bool,
    // Reusable buffers (no allocation on the hot path).
    scratch: Vec<f64>,
    post: Vec<f64>,
    feat_buf: Vec<u32>,
}

impl HoeffdingTree {
    /// Untrained tree (a single leaf); fails when `cfg` is invalid.
    pub fn new(schema: Arc<Schema>, cfg: HoeffdingTreeConfig) -> Result<Self> {
        cfg.validate()?;
        let k = schema.n_classes();
        let rng = Rng::new(cfg.seed);
        let mut t = Self {
            schema,
            cfg,
            nodes: Vec::new(),
            leaves: Vec::new(),
            free_leaves: Vec::new(),
            split_dists: Vec::new(),
            split_branch_off: Vec::new(),
            branch_w: Vec::new(),
            tree_features: None,
            rng,
            instances_seen: 0,
            decision_nodes: 0,
            active_leaves: 0,
            inactive_leaves: 0,
            active_leaf_bytes: 0.0,
            inactive_leaf_bytes: 0.0,
            overhead_fraction: 1.0,
            growth_allowed: true,
            scratch: vec![0.0; k],
            post: Vec::new(),
            feat_buf: Vec::new(),
        };
        t.init_root();
        Ok(t)
    }

    fn init_root(&mut self) {
        let k = self.schema.n_classes();
        self.nodes.clear();
        self.leaves.clear();
        self.free_leaves.clear();
        self.split_dists.clear();
        self.split_branch_off.clear();
        self.branch_w.clear();
        self.tree_features = None;
        self.leaves.push(Leaf::new(vec![0.0; k].into_boxed_slice(), 0, 0));
        self.nodes.push(Node::Leaf(0));
        self.instances_seen = 0;
        self.decision_nodes = 0;
        self.active_leaves = 1;
        self.inactive_leaves = 0;
        self.active_leaf_bytes = 0.0;
        self.inactive_leaf_bytes = 0.0;
        self.overhead_fraction = 1.0;
        self.growth_allowed = true;
    }

    /// Resets the model and reseeds the feature-subspace generator.
    pub fn reset_with_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
        self.rng = Rng::new(seed);
        self.init_root();
    }

    /// Fixes the features every leaf of this (untrained) tree observes;
    /// `features` must be sorted and unique. Cleared by a reset.
    pub(crate) fn set_tree_features(&mut self, features: Vec<u32>) {
        self.tree_features = Some(features);
    }

    /// The tree's own feature subset, if it has one (`subspace_per_tree`).
    pub fn tree_features(&self) -> Option<&[u32]> {
        self.tree_features.as_deref()
    }

    /// The parameters the tree was built with (the seed changes with `reset_with_seed`).
    pub fn config(&self) -> &HoeffdingTreeConfig {
        &self.cfg
    }

    /// Split nodes plus leaves.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Split nodes.
    pub fn n_decision_nodes(&self) -> usize {
        self.decision_nodes as usize
    }

    /// Leaves that keep split statistics and may still be split.
    pub fn n_active_leaves(&self) -> usize {
        self.active_leaves as usize
    }

    /// Leaves deactivated to stay within the memory budget: they still count classes and
    /// predict, but keep no split statistics.
    pub fn n_inactive_leaves(&self) -> usize {
        self.inactive_leaves as usize
    }

    /// Active plus inactive leaves.
    pub fn n_leaves(&self) -> usize {
        (self.active_leaves + self.inactive_leaves) as usize
    }

    /// Instances learned with positive weight since creation or the last reset.
    pub fn instances_seen(&self) -> u64 {
        self.instances_seen
    }

    /// False once the memory budget was hit with `stop_mem_management`: no more splits.
    pub fn growth_allowed(&self) -> bool {
        self.growth_allowed
    }

    /// Depth of the deepest leaf (a lone root has depth 0).
    pub fn depth(&self) -> u32 {
        self.live_leaves().map(|(_, l)| l.depth).max().unwrap_or(0)
    }

    /// Features used by split nodes, in node order (for tests/inspection).
    pub fn split_features(&self) -> Vec<usize> {
        self.nodes
            .iter()
            .filter_map(|n| match n {
                Node::Split { feature, .. } => Some(*feature as usize),
                Node::Leaf(_) => None,
            })
            .collect()
    }

    /// `(feature, threshold)` of the root if it is a numeric split.
    pub fn root_numeric_split(&self) -> Option<(usize, f64)> {
        match self.nodes[0] {
            Node::Split { feature, test: SplitTest::NumericLe(t), .. } => Some((feature as usize, t)),
            _ => None,
        }
    }

    fn live_leaves(&self) -> impl Iterator<Item = (u32, &Leaf)> {
        self.nodes.iter().filter_map(move |n| match n {
            Node::Leaf(id) => Some((*id, &self.leaves[*id as usize])),
            _ => None,
        })
    }

    #[inline]
    fn sort(&self, x: &[f64]) -> Found {
        let mut id = 0u32;
        loop {
            match self.nodes[id as usize] {
                Node::Leaf(leaf) => return Found::Leaf { node: id, leaf },
                Node::Split { feature, test, first_child, n_children, dist_off } => {
                    let v = x[feature as usize];
                    if v.is_nan() {
                        return Found::Split { dist_off };
                    }
                    let branch = match test {
                        SplitTest::NumericLe(t) => (v > t) as u32,
                        SplitTest::NominalEq(c) => (v as u32 != c) as u32,
                        SplitTest::NominalMulti => {
                            let b = v as u32;
                            if b >= n_children {
                                return Found::Split { dist_off };
                            }
                            b
                        }
                    };
                    id = first_child + branch;
                }
            }
        }
    }

    /// Weights the branches of a split received when it was made.
    #[inline]
    fn branch_weights(&self, dist_off: u32, n_children: u32) -> &[f64] {
        let off = self.split_branch_off[dist_off as usize / self.schema.n_classes()] as usize;
        &self.branch_w[off..off + n_children as usize]
    }

    /// Branch of a split for value `v`, `None` when the value is missing or
    /// has no branch.
    #[inline]
    fn branch_of(test: SplitTest, n_children: u32, v: f64) -> Option<u32> {
        if v.is_nan() {
            return None;
        }
        match test {
            SplitTest::NumericLe(t) => Some((v > t) as u32),
            SplitTest::NominalEq(c) => Some((v as u32 != c) as u32),
            SplitTest::NominalMulti => Some(v as u32).filter(|b| *b < n_children),
        }
    }

    /// Like `sort`, but an instance that cannot be routed at a split follows
    /// its heaviest branch, so it always reaches a leaf.
    fn sort_most_common(&self, x: &[f64]) -> (u32, u32) {
        let mut id = 0u32;
        loop {
            match self.nodes[id as usize] {
                Node::Leaf(leaf) => return (id, leaf),
                Node::Split { feature, test, first_child, n_children, dist_off } => {
                    let branch = Self::branch_of(test, n_children, x[feature as usize])
                        .unwrap_or_else(|| argmax(self.branch_weights(dist_off, n_children)) as u32);
                    id = first_child + branch;
                }
            }
        }
    }

    /// Adds to `acc` the votes of the subtree at `id`, scaled by `w`; at a
    /// split the instance cannot be routed through, every branch contributes
    /// in proportion to its weight. `tmp` is a scratch buffer.
    fn mix_votes(&self, id: u32, x: &[f64], w: f64, acc: &mut [f64], tmp: &mut [f64]) {
        match self.nodes[id as usize] {
            Node::Leaf(leaf) => {
                if self.leaf_votes(&self.leaves[leaf as usize], x, tmp) {
                    for (a, t) in acc.iter_mut().zip(tmp.iter()) {
                        *a += w * t;
                    }
                }
            }
            Node::Split { feature, test, first_child, n_children, dist_off } => {
                match Self::branch_of(test, n_children, x[feature as usize]) {
                    Some(b) => self.mix_votes(first_child + b, x, w, acc, tmp),
                    None => {
                        let total: f64 = self.branch_weights(dist_off, n_children).iter().sum();
                        for b in 0..n_children {
                            let bw = self.branch_weights(dist_off, n_children)[b as usize];
                            if bw > 0.0 {
                                self.mix_votes(first_child + b, x, w * bw / total, acc, tmp);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Votes for an instance that `sort` could not route to a leaf.
    #[cold]
    fn unroutable_votes(&self, x: &[f64], dist_off: u32, out: &mut [f64]) -> bool {
        match self.cfg.missing_split {
            MissingSplit::Stop => {
                let k = out.len();
                out.copy_from_slice(&self.split_dists[dist_off as usize..dist_off as usize + k]);
            }
            MissingSplit::MostCommon => {
                let (_, leaf) = self.sort_most_common(x);
                return self.leaf_votes(&self.leaves[leaf as usize], x, out);
            }
            MissingSplit::Weighted => {
                let mut tmp = vec![0.0; out.len()];
                out.fill(0.0);
                self.mix_votes(0, x, 1.0, out, &mut tmp);
            }
        }
        normalize(out)
    }

    /// Training for an instance that `sort` could not route to a leaf.
    #[cold]
    fn unroutable_learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if self.cfg.missing_split != MissingSplit::Stop {
            let (node, leaf) = self.sort_most_common(x);
            self.learn_at_leaf(leaf, x, y, weight, None);
            self.after_leaf_update(node, leaf);
        }
    }

    fn new_observers(&mut self) -> ObserverSet {
        let nf = self.schema.n_features();
        if let Some(f) = &self.tree_features {
            return ObserverSet::subset(&self.schema, f);
        }
        match self.cfg.subspace_size {
            Some(m) if m < nf => {
                // Partial Fisher–Yates: m distinct features, then sorted so
                // candidates are evaluated in feature order.
                self.feat_buf.clear();
                self.feat_buf.extend(0..nf as u32);
                for i in 0..m {
                    let j = i + self.rng.below((nf - i) as u32) as usize;
                    self.feat_buf.swap(i, j);
                }
                self.feat_buf.truncate(m);
                self.feat_buf.sort_unstable();
                if self.cfg.subspace_per_tree {
                    self.tree_features = Some(self.feat_buf.clone());
                }
                ObserverSet::subset(&self.schema, &self.feat_buf)
            }
            _ => ObserverSet::full(&self.schema),
        }
    }

    #[inline]
    fn learn_at_leaf(&mut self, leaf_id: u32, x: &[f64], y: usize, weight: f64, nb_pred: Option<usize>) {
        // A leaf without statistics yet: Naive Bayes can only use the class
        // priors, i.e. it predicts the majority class (as in MOA, where the
        // attribute observers do not exist until the first instance).
        let fresh = self.leaves[leaf_id as usize].obs.is_none();
        if self.leaves[leaf_id as usize].active && fresh {
            let obs = self.new_observers();
            self.leaves[leaf_id as usize].obs = Some(obs);
        }
        let leaf = &mut self.leaves[leaf_id as usize];
        if self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive && leaf.active {
            // Score both predictors on this instance before learning from it.
            let mc = argmax(&leaf.dist);
            let nb = match nb_pred {
                Some(p) => p,
                None if fresh => mc,
                None => {
                    let obs = leaf.obs.as_ref().expect("active leaf has observers");
                    ln_posteriors(&leaf.dist, obs, self.cfg.nb_smoothing, x, &mut self.scratch);
                    nb_argmax(&self.scratch, if self.cfg.nb_zero_fallback { mc } else { 0 })
                }
            };
            if mc == y {
                leaf.mc_correct += weight;
            }
            if nb == y {
                leaf.nb_correct += weight;
            }
        }
        leaf.dist[y] += weight;
        leaf.weight_seen += weight;
        leaf.dist_len = leaf.dist_len.max(y as u32 + 1);
        if let Some(obs) = leaf.obs.as_mut() {
            obs.observe(x, y, weight);
        }
    }

    /// Split attempt bookkeeping after a leaf absorbed an instance.
    #[inline]
    fn after_leaf_update(&mut self, node: u32, leaf: u32) {
        let l = &self.leaves[leaf as usize];
        if self.growth_allowed && l.active && l.weight_seen - l.weight_last_eval >= self.cfg.grace_period {
            let weight_seen = l.weight_seen;
            if self.cfg.max_depth.map_or(true, |d| l.depth < d) {
                self.attempt_split(node, leaf);
            }
            // If the node is still this leaf (no split happened), remember the attempt.
            if let Node::Leaf(id) = self.nodes[node as usize] {
                self.leaves[id as usize].weight_last_eval = weight_seen;
            }
        }
    }

    #[inline]
    fn count_instance(&mut self) {
        self.instances_seen += 1;
        let period = self.cfg.memory_estimate_period;
        if period > 0 && self.instances_seen % period == 0 {
            self.estimate_model_byte_sizes();
        }
    }

    #[inline]
    fn leaf_votes(&self, leaf: &Leaf, x: &[f64], out: &mut [f64]) -> bool {
        if !(leaf.weight_seen > 0.0) {
            return false;
        }
        let use_nb = match self.cfg.leaf_prediction {
            LeafPrediction::MajorityClass => false,
            LeafPrediction::NaiveBayes => leaf.weight_seen >= self.cfg.nb_threshold,
            LeafPrediction::NaiveBayesAdaptive => leaf.mc_correct <= leaf.nb_correct,
        };
        if use_nb {
            if let Some(obs) = leaf.obs.as_ref() {
                ln_posteriors(&leaf.dist, obs, self.cfg.nb_smoothing, x, out);
                if ln_scores_to_proba(out) {
                    return true;
                }
                if !self.cfg.nb_zero_fallback {
                    return false;
                }
            }
        }
        out.copy_from_slice(&leaf.dist);
        normalize(out)
    }

    fn attempt_split(&mut self, node_id: u32, leaf_id: u32) {
        let k = self.schema.n_classes();
        let leaf = &self.leaves[leaf_id as usize];
        if leaf.dist.iter().filter(|v| **v != 0.0).count() < 2 {
            return;
        }
        let Some(obs) = leaf.obs.as_ref() else { return };
        let mut post = std::mem::take(&mut self.post);
        let cfg = &self.cfg;
        let pre: &[f64] = &leaf.dist;
        let pre_entropy = match cfg.split_criterion {
            SplitCriterion::InfoGain => entropy(pre),
            SplitCriterion::Gini => 0.0,
        };

        // Emulates MOA: suggestions are sorted by merit with a stable sort and
        // the last one wins, i.e. later candidates win ties.
        let mut best: Option<Candidate> = None;
        let mut second = f64::NEG_INFINITY;
        let mut n_suggestions = 0usize;
        let mut push = |c: Candidate, best: &mut Option<Candidate>| {
            n_suggestions += 1;
            match best {
                Some(b) if c.merit < b.merit => {
                    if c.merit >= second {
                        second = c.merit;
                    }
                }
                Some(b) => {
                    second = b.merit;
                    *best = Some(c);
                }
                None => *best = Some(c),
            }
        };

        if !cfg.no_pre_prune {
            post.clear();
            post.extend_from_slice(pre);
            let merit = merit_of_split(cfg, pre_entropy, &post, k);
            push(Candidate { merit, feature: NO_FEATURE, test: SplitTest::NominalMulti }, &mut best);
        }
        for feat in obs.features() {
            let mut attr_best: Option<Candidate> = None;
            let mut consider = |merit: f64, feature: u32, test: SplitTest| {
                if attr_best.map_or(true, |b| merit > b.merit) {
                    attr_best = Some(Candidate { merit, feature, test });
                }
            };
            match feat {
                ObservedFeature::Numeric { feature, cells } => {
                    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
                    for c in cells.iter().filter(|c| c.weight > 0.0) {
                        min = min.min(c.min);
                        max = max.max(c.max);
                    }
                    if min < f64::INFINITY {
                        let range = max - min;
                        let bins = cfg.numeric_bins as f64;
                        let mut last = f64::NAN;
                        for i in 0..cfg.numeric_bins {
                            let thr = range / (bins + 1.0) * (i as f64 + 1.0) + min;
                            if thr > min && thr < max && thr != last {
                                last = thr;
                                numeric_post(cells, thr, &mut post);
                                consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NumericLe(thr));
                            }
                        }
                    }
                }
                ObservedFeature::Categorical { feature, card, counts } => {
                    if !cfg.binary_splits {
                        nominal_multi_post(counts, card, k, &mut post);
                        consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NominalMulti);
                    }
                    for val in 0..card {
                        nominal_eq_post(counts, card, k, val, &mut post);
                        consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NominalEq(val));
                    }
                }
            }
            if let Some(c) = attr_best {
                push(c, &mut best);
            }
        }

        let should_split = if n_suggestions < 2 {
            n_suggestions > 0
        } else {
            let range = match cfg.split_criterion {
                SplitCriterion::InfoGain => (leaf.dist_len.max(2) as f64).log2(),
                SplitCriterion::Gini => 1.0,
            };
            let bound = hoeffding_bound(range, cfg.split_confidence, leaf.weight_seen);
            let b = best.expect("at least two suggestions").merit;
            (b - second > bound) || (bound < cfg.tie_threshold)
        };

        if should_split {
            let decision = best.expect("a suggestion exists when splitting");
            if decision.feature == NO_FEATURE {
                self.post = post;
                self.deactivate_leaf(leaf_id);
            } else {
                // Recompute the winner's branch distributions to seed the children.
                let f = obs
                    .features()
                    .find(|f| match f {
                        ObservedFeature::Numeric { feature, .. } | ObservedFeature::Categorical { feature, .. } => {
                            *feature == decision.feature
                        }
                    })
                    .expect("winning feature is observed");
                let child_lens = branch_dist_lens(&f, decision.test, post_branches(&f, decision.test));
                match (f, decision.test) {
                    (ObservedFeature::Numeric { cells, .. }, SplitTest::NumericLe(t)) => numeric_post(cells, t, &mut post),
                    (ObservedFeature::Categorical { card, counts, .. }, SplitTest::NominalEq(v)) => {
                        nominal_eq_post(counts, card, k, v, &mut post)
                    }
                    (ObservedFeature::Categorical { card, counts, .. }, SplitTest::NominalMulti) => {
                        nominal_multi_post(counts, card, k, &mut post)
                    }
                    _ => unreachable!("test kind matches feature kind"),
                }
                self.post = post;
                self.apply_split(node_id, leaf_id, decision, &child_lens);
            }
            self.enforce_tracker_limit();
        } else {
            self.post = post;
        }
    }

    /// Replaces leaf `leaf_id` (at `node_id`) by a split whose children are
    /// seeded with the distributions in `self.post`.
    fn apply_split(&mut self, node_id: u32, leaf_id: u32, decision: Candidate, child_lens: &[u32]) {
        let k = self.schema.n_classes();
        let n_children = (self.post.len() / k) as u32;
        let depth = self.leaves[leaf_id as usize].depth;
        let dist_off = self.split_dists.len() as u32;
        self.split_dists.extend_from_slice(&self.leaves[leaf_id as usize].dist);
        self.split_branch_off.push(self.branch_w.len() as u32);
        for b in 0..n_children as usize {
            self.branch_w.push(self.post[b * k..(b + 1) * k].iter().sum());
        }
        let first_child = self.nodes.len() as u32;
        // The parent's leaf slot is recycled by the first child.
        self.free_leaves.push(leaf_id);
        for b in 0..n_children as usize {
            let dist: Box<[f64]> = self.post[b * k..(b + 1) * k].into();
            let leaf = Leaf::new(dist, depth + 1, child_lens[b]);
            let id = match self.free_leaves.pop() {
                Some(id) => {
                    self.leaves[id as usize] = leaf;
                    id
                }
                None => {
                    self.leaves.push(leaf);
                    (self.leaves.len() - 1) as u32
                }
            };
            self.nodes.push(Node::Leaf(id));
        }
        self.nodes[node_id as usize] =
            Node::Split { feature: decision.feature, test: decision.test, first_child, n_children, dist_off };
        self.active_leaves += n_children - 1;
        self.decision_nodes += 1;
    }

    fn deactivate_leaf(&mut self, leaf_id: u32) {
        let l = &mut self.leaves[leaf_id as usize];
        if l.active {
            l.active = false;
            l.obs = None;
            self.active_leaves -= 1;
            self.inactive_leaves += 1;
        }
    }

    fn activate_leaf(&mut self, leaf_id: u32) {
        let l = &mut self.leaves[leaf_id as usize];
        if !l.active {
            l.active = true;
            l.weight_last_eval = l.weight_seen;
            l.mc_correct = 0.0;
            l.nb_correct = 0.0;
            self.active_leaves += 1;
            self.inactive_leaves -= 1;
        }
    }

    fn estimated_leaf_bytes(&self) -> f64 {
        (self.active_leaves as f64 * self.active_leaf_bytes + self.inactive_leaves as f64 * self.inactive_leaf_bytes)
            * self.overhead_fraction
    }

    /// MOA `enforceTrackerLimit`: keep the most promising leaves active
    /// within the byte budget, deactivate the rest.
    fn enforce_tracker_limit(&mut self) {
        let Some(max_bytes) = self.cfg.max_bytes else { return };
        let max_bytes = max_bytes as f64;
        if !(self.inactive_leaves > 0 || self.estimated_leaf_bytes() > max_bytes) {
            return;
        }
        if self.cfg.stop_mem_management {
            self.growth_allowed = false;
            return;
        }
        let mut learning: Vec<(f64, u32)> = self.live_leaves().map(|(id, l)| (l.promise(), id)).collect();
        learning.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = learning.len();
        let mut max_active = 0usize;
        while max_active < n {
            max_active += 1;
            let est = (max_active as f64 * self.active_leaf_bytes + (n - max_active) as f64 * self.inactive_leaf_bytes)
                * self.overhead_fraction;
            if est > max_bytes {
                max_active -= 1;
                break;
            }
        }
        let cutoff = n - max_active;
        for &(_, id) in &learning[..cutoff] {
            self.deactivate_leaf(id);
        }
        for &(_, id) in &learning[cutoff..] {
            self.activate_leaf(id);
        }
    }

    /// MOA `estimateModelByteSizes`, using this crate's own byte accounting.
    fn estimate_model_byte_sizes(&mut self) {
        let leaf_struct = std::mem::size_of::<Leaf>();
        let (mut active, mut inactive) = (0usize, 0usize);
        for (_, l) in self.live_leaves() {
            if l.active {
                active += leaf_struct + l.heap_bytes();
            } else {
                inactive += leaf_struct + l.heap_bytes();
            }
        }
        if active > 0 {
            self.active_leaf_bytes = active as f64 / self.active_leaves as f64;
        }
        if inactive > 0 {
            self.inactive_leaf_bytes = inactive as f64 / self.inactive_leaves as f64;
        }
        let actual = self.model_bytes();
        let estimated = self.active_leaves as f64 * self.active_leaf_bytes
            + self.inactive_leaves as f64 * self.inactive_leaf_bytes;
        if estimated > 0.0 {
            self.overhead_fraction = actual as f64 / estimated;
        }
        if self.cfg.max_bytes.is_some_and(|m| actual > m) {
            self.enforce_tracker_limit();
        }
    }
}

/// Branch a value takes at a split with `n_children` branches; `None` when
/// the value is missing or has no branch.
#[inline]
pub(crate) fn branch_of(test: SplitTest, n_children: u32, v: f64) -> Option<u32> {
    if v.is_nan() {
        return None;
    }
    match test {
        SplitTest::NumericLe(t) => Some((v > t) as u32),
        SplitTest::NominalEq(c) => Some((v as u32 != c) as u32),
        SplitTest::NominalMulti => Some(v as u32).filter(|b| *b < n_children),
    }
}

/// Best split candidate of every observed feature (in feature order) for a
/// node with class distribution `pre`; features without a valid candidate
/// are skipped. Shared by the tree variants that re-evaluate splits.
pub(crate) fn best_per_feature(cfg: &HoeffdingTreeConfig, obs: &ObserverSet, pre: &[f64]) -> Vec<Candidate> {
    let k = pre.len();
    let pre_entropy = match cfg.split_criterion {
        SplitCriterion::InfoGain => entropy(pre),
        SplitCriterion::Gini => 0.0,
    };
    let mut post = Vec::new();
    let mut out = Vec::new();
    for feat in obs.features() {
        let mut best: Option<Candidate> = None;
        let mut consider = |merit: f64, feature: u32, test: SplitTest| {
            if best.map_or(true, |b| merit > b.merit) {
                best = Some(Candidate { merit, feature, test });
            }
        };
        match feat {
            ObservedFeature::Numeric { feature, cells } => {
                let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
                for c in cells.iter().filter(|c| c.weight > 0.0) {
                    min = min.min(c.min);
                    max = max.max(c.max);
                }
                if min < f64::INFINITY {
                    let range = max - min;
                    let bins = cfg.numeric_bins as f64;
                    let mut last = f64::NAN;
                    for i in 0..cfg.numeric_bins {
                        let thr = range / (bins + 1.0) * (i as f64 + 1.0) + min;
                        if thr > min && thr < max && thr != last {
                            last = thr;
                            numeric_post(cells, thr, &mut post);
                            consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NumericLe(thr));
                        }
                    }
                }
            }
            ObservedFeature::Categorical { feature, card, counts } => {
                if !cfg.binary_splits {
                    nominal_multi_post(counts, card, k, &mut post);
                    consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NominalMulti);
                }
                for val in 0..card {
                    nominal_eq_post(counts, card, k, val, &mut post);
                    consider(merit_of_split(cfg, pre_entropy, &post, k), feature, SplitTest::NominalEq(val));
                }
            }
        }
        if let Some(c) = best {
            out.push(c);
        }
    }
    out
}

/// Class distributions (row-major, one row of `k` per branch) and class
/// vector lengths of the children a split on `cand` would create.
pub(crate) fn split_children(obs: &ObserverSet, cand: Candidate, k: usize) -> (Vec<f64>, Vec<u32>) {
    let f = obs
        .features()
        .find(|f| match f {
            ObservedFeature::Numeric { feature, .. } | ObservedFeature::Categorical { feature, .. } => *feature == cand.feature,
        })
        .expect("candidate feature is observed");
    let lens = branch_dist_lens(&f, cand.test, post_branches(&f, cand.test));
    let mut post = Vec::new();
    match (f, cand.test) {
        (ObservedFeature::Numeric { cells, .. }, SplitTest::NumericLe(t)) => numeric_post(cells, t, &mut post),
        (ObservedFeature::Categorical { card, counts, .. }, SplitTest::NominalEq(v)) => nominal_eq_post(counts, card, k, v, &mut post),
        (ObservedFeature::Categorical { card, counts, .. }, SplitTest::NominalMulti) => nominal_multi_post(counts, card, k, &mut post),
        _ => unreachable!("test kind matches feature kind"),
    }
    (post, lens)
}

fn post_branches(f: &ObservedFeature<'_>, test: SplitTest) -> usize {
    match (f, test) {
        (ObservedFeature::Categorical { card, .. }, SplitTest::NominalMulti) => *card as usize,
        _ => 2,
    }
}

/// Length of each child's class vector right after a split, as MOA builds
/// it: one past the highest class index that contributes an entry (even a
/// zero one) to that branch. It matters because the range of the
/// information gain in the Hoeffding bound is `log2` of this length: a
/// branch that only holds low-index classes splits again much sooner than
/// one that inherits the parent's full class range.
fn branch_dist_lens(f: &ObservedFeature<'_>, test: SplitTest, n_branches: usize) -> Vec<u32> {
    let mut lens = vec![0u32; n_branches];
    let mut touch = |b: usize, c: usize| lens[b] = lens[b].max(c as u32 + 1);
    match (f, test) {
        (ObservedFeature::Numeric { cells, .. }, SplitTest::NumericLe(t)) => {
            for (c, cell) in cells.iter().enumerate().filter(|(_, cell)| cell.weight > 0.0) {
                if t < cell.min {
                    touch(1, c);
                } else if t >= cell.max {
                    touch(0, c);
                } else {
                    touch(0, c);
                    touch(1, c);
                }
            }
        }
        (ObservedFeature::Categorical { card, counts, .. }, test) => {
            let card = *card as usize;
            for (c, row) in counts.chunks_exact(card + 1).enumerate() {
                // Highest category this class has been seen with.
                let Some(top) = (0..card).rev().find(|v| row[*v] > 0.0) else { continue };
                match test {
                    SplitTest::NominalMulti => (0..=top).for_each(|v| touch(v, c)),
                    SplitTest::NominalEq(val) => {
                        if top >= val as usize {
                            touch(0, c);
                        }
                        if top >= 1 || val != 0 {
                            touch(1, c);
                        }
                    }
                    SplitTest::NumericLe(_) => unreachable!("test kind matches feature kind"),
                }
            }
        }
        _ => unreachable!("test kind matches feature kind"),
    }
    lens
}

/// Class with the highest log posterior, or `fallback` (the majority class)
/// when every class has zero likelihood.
#[inline]
pub(crate) fn nb_argmax(ln_scores: &[f64], fallback: usize) -> usize {
    if ln_scores.iter().any(|v| *v > f64::NEG_INFINITY) {
        argmax(ln_scores)
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn hoeffding_bound(range: f64, confidence: f64, n: f64) -> f64 {
    ((range * range * (1.0 / confidence).ln()) / (2.0 * n)).sqrt()
}

/// MOA `InfoGainSplitCriterion.computeEntropy` (bits).
#[inline]
fn entropy(dist: &[f64]) -> f64 {
    let (mut e, mut sum) = (0.0, 0.0);
    for &d in dist {
        if d > 0.0 {
            e -= d * d.log2();
            sum += d;
        }
    }
    if sum > 0.0 {
        (e + sum * sum.log2()) / sum
    } else {
        0.0
    }
}

/// Merit of a split into the branch distributions in `post` (row-major, `k`
/// per branch). `pre_entropy` is the entropy of the node's distribution,
/// computed once per split attempt (unused by Gini). `NaN` merits are mapped to `-inf`.
fn merit_of_split(cfg: &HoeffdingTreeConfig, pre_entropy: f64, post: &[f64], k: usize) -> f64 {
    let total: f64 = post.iter().sum();
    let merit = match cfg.split_criterion {
        SplitCriterion::InfoGain => {
            let mut n_big = 0;
            let mut post_entropy = 0.0;
            for branch in post.chunks_exact(k) {
                let w: f64 = branch.iter().sum();
                if w / total > cfg.min_branch_fraction {
                    n_big += 1;
                }
                post_entropy += w * entropy(branch);
            }
            if n_big < 2 {
                return f64::NEG_INFINITY;
            }
            pre_entropy - post_entropy / total
        }
        SplitCriterion::Gini => {
            let mut gini = 0.0;
            for branch in post.chunks_exact(k) {
                let w: f64 = branch.iter().sum();
                if w > 0.0 {
                    let mut g = 1.0;
                    for &d in branch {
                        let rel = d / w;
                        g -= rel * rel;
                    }
                    gini += w / total * g;
                }
            }
            1.0 - gini
        }
    };
    if merit.is_nan() {
        f64::NEG_INFINITY
    } else {
        merit
    }
}

/// Class distributions `[<= thr | > thr]` estimated from per-class Gaussians
/// (MOA `getClassDistsResultingFromBinarySplit`).
fn numeric_post(cells: &[GaussCell], thr: f64, post: &mut Vec<f64>) {
    let k = cells.len();
    post.clear();
    post.resize(2 * k, 0.0);
    let (lhs, rhs) = post.split_at_mut(k);
    for (c, cell) in cells.iter().enumerate() {
        if cell.weight > 0.0 {
            if thr < cell.min {
                rhs[c] = cell.weight;
            } else if thr >= cell.max {
                lhs[c] = cell.weight;
            } else {
                let (le, gt) = cell.weight_le_gt(thr);
                lhs[c] = le;
                rhs[c] = gt;
            }
        }
    }
}

fn nominal_multi_post(counts: &[f64], card: u32, k: usize, post: &mut Vec<f64>) {
    let card = card as usize;
    post.clear();
    post.resize(card * k, 0.0);
    for (c, row) in counts.chunks_exact(card + 1).enumerate() {
        for v in 0..card {
            post[v * k + c] = row[v];
        }
    }
}

fn nominal_eq_post(counts: &[f64], card: u32, k: usize, val: u32, post: &mut Vec<f64>) {
    let card = card as usize;
    post.clear();
    post.resize(2 * k, 0.0);
    for (c, row) in counts.chunks_exact(card + 1).enumerate() {
        let eq = row[val as usize];
        post[c] = eq;
        post[k + c] = row[card] - eq;
    }
}

impl Classifier for HoeffdingTree {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        match self.sort(x) {
            Found::Leaf { node, leaf } => {
                self.learn_at_leaf(leaf, x, y, weight, None);
                self.after_leaf_update(node, leaf);
            }
            Found::Split { .. } => self.unroutable_learn(x, y, weight),
        }
        self.count_instance();
    }

    fn test_then_train(&mut self, x: &[f64], y: usize, weight: f64, out: &mut [f64]) -> bool {
        let (node, leaf_id) = match self.sort(x) {
            Found::Leaf { node, leaf } => (node, leaf),
            Found::Split { dist_off } => {
                let has = self.unroutable_votes(x, dist_off, out);
                if weight > 0.0 {
                    self.unroutable_learn(x, y, weight);
                    self.count_instance();
                }
                return has;
            }
        };
        let leaf = &self.leaves[leaf_id as usize];
        let nba = self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive;
        let vote_nb = leaf.weight_seen > 0.0
            && match self.cfg.leaf_prediction {
                LeafPrediction::MajorityClass => false,
                LeafPrediction::NaiveBayes => leaf.weight_seen >= self.cfg.nb_threshold,
                LeafPrediction::NaiveBayesAdaptive => leaf.mc_correct <= leaf.nb_correct,
            };
        let score_for_learning = nba && leaf.active && weight > 0.0;
        // One Naive Bayes evaluation serves both the vote and the
        // NB-adaptive bookkeeping done while learning.
        let mut nb_pred = None;
        let mut voted = false;
        let mut no_vote = false;
        if let Some(obs) = leaf.obs.as_ref().filter(|_| vote_nb || score_for_learning) {
            ln_posteriors(&leaf.dist, obs, self.cfg.nb_smoothing, x, &mut self.scratch);
            let fallback = if self.cfg.nb_zero_fallback { argmax(&leaf.dist) } else { 0 };
            nb_pred = Some(nb_argmax(&self.scratch, fallback));
            if vote_nb {
                out.copy_from_slice(&self.scratch);
                voted = ln_scores_to_proba(out);
                no_vote = !voted && !self.cfg.nb_zero_fallback;
            }
        } else if score_for_learning {
            // No statistics yet: Naive Bayes degenerates to the majority class.
            nb_pred = Some(argmax(&leaf.dist));
        }
        let has = if voted {
            true
        } else if no_vote {
            false
        } else if leaf.weight_seen > 0.0 {
            out.copy_from_slice(&leaf.dist);
            normalize(out)
        } else {
            false
        };
        if weight > 0.0 {
            self.learn_at_leaf(leaf_id, x, y, weight, nb_pred);
            self.after_leaf_update(node, leaf_id);
            self.count_instance();
        }
        has
    }

    #[inline]
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        match self.sort(x) {
            Found::Leaf { leaf, .. } => self.leaf_votes(&self.leaves[leaf as usize], x, out),
            Found::Split { dist_off } => self.unroutable_votes(x, dist_off, out),
        }
    }

    fn reset(&mut self) {
        self.rng = Rng::new(self.cfg.seed);
        self.init_root();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.nodes.capacity() * std::mem::size_of::<Node>()
            + self.leaves.capacity() * std::mem::size_of::<Leaf>()
            + self.leaves.iter().map(Leaf::heap_bytes).sum::<usize>()
            + self.split_dists.capacity() * 8
            + self.split_branch_off.capacity() * 4
            + self.branch_w.capacity() * 8
            + self.free_leaves.capacity() * 4
            + (self.scratch.capacity() + self.post.capacity()) * 8
            + self.feat_buf.capacity() * 4
    }
}
