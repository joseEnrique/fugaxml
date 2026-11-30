//! Extremely Fast Decision Tree (Manapragada, Webb & Salehi 2018), also
//! known as Hoeffding Anytime Tree.
//!
//! Differences from the Hoeffding Tree:
//! * a leaf splits as soon as its best attribute beats **not splitting**
//!   (instead of beating the second-best attribute), so it splits earlier;
//! * split nodes keep learning statistics and are re-evaluated every
//!   `min_samples_reevaluate` instances: if another attribute is now better
//!   than the current one by more than the Hoeffding bound, the subtree is
//!   replaced by a split on that attribute.
//!
//! As in MOA's `EFDT`, merits are compared through their averages over the
//! split attempts of the node. Not implemented: MOA's memory management and
//! the pruning of a subtree back to a leaf (which MOA only does when
//! pre-pruning is enabled; CapyMOA disables it by default).

use std::sync::Arc;

use crate::classifier::{argmax, ln_scores_to_proba, normalize, Classifier};
use crate::error::{Error, Result};
use crate::naive_bayes::ln_posteriors;
use crate::observers::ObserverSet;
use crate::schema::Schema;
use crate::tree::{
    best_per_feature, branch_of, hoeffding_bound, nb_argmax, split_children, Candidate, HoeffdingTreeConfig, LeafPrediction,
    SplitCriterion, SplitTest,
};

/// What every node, leaf or split, learns from the instances that reach it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Stats {
    dist: Vec<f64>,
    obs: ObserverSet,
    weight: f64,
    dist_len: u32,
    mc_correct: f64,
    nb_correct: f64,
    /// Instances seen by this node.
    time: u64,
    /// Sum over split attempts of each feature's best merit.
    merit_sum: Vec<f64>,
    attempts: u64,
}

impl Stats {
    fn new(schema: &Schema, dist: Vec<f64>, dist_len: u32) -> Self {
        let weight = dist.iter().sum();
        Self {
            dist,
            obs: ObserverSet::full(schema),
            weight,
            dist_len,
            mc_correct: 0.0,
            nb_correct: 0.0,
            time: 0,
            merit_sum: vec![0.0; schema.n_features()],
            attempts: 0,
        }
    }

    fn observe(&mut self, x: &[f64], y: usize, weight: f64) {
        self.dist[y] += weight;
        self.weight += weight;
        self.dist_len = self.dist_len.max(y as u32 + 1);
        self.obs.observe(x, y, weight);
        self.time += 1;
    }

    /// Evaluates the split candidates, adds their merits to the running
    /// sums and returns the best one by current merit (the last on ties, as
    /// MOA's stable sort gives) together with the number of candidates.
    fn attempt(&mut self, cfg: &HoeffdingTreeConfig) -> (Option<Candidate>, usize) {
        let cands = best_per_feature(cfg, &self.obs, &self.dist);
        self.attempts += 1;
        let mut best: Option<Candidate> = None;
        for c in &cands {
            self.merit_sum[c.feature as usize] += c.merit;
            if best.map_or(true, |b| c.merit >= b.merit) {
                best = Some(*c);
            }
        }
        (best, cands.len())
    }

    fn average_merit(&self, feature: u32) -> f64 {
        self.merit_sum[feature as usize] / self.attempts as f64
    }

    fn bound(&self, cfg: &HoeffdingTreeConfig) -> f64 {
        let range = match cfg.split_criterion {
            SplitCriterion::InfoGain => (self.dist_len.max(2) as f64).log2(),
            SplitCriterion::Gini => 1.0,
        };
        hoeffding_bound(range, cfg.split_confidence, self.weight)
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.dist.capacity() * 8 + self.obs.heap_bytes() + self.merit_sum.capacity() * 8
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum Node {
    Leaf(Stats),
    Split { stats: Stats, feature: u32, test: SplitTest, children: Vec<Node> },
}

/// Extremely Fast Decision Tree classifier.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Efdt {
    schema: Arc<Schema>,
    cfg: HoeffdingTreeConfig,
    min_samples_reevaluate: u64,
    root: Node,
    instances: u64,
    n_replacements: u64,
    scratch: Vec<f64>,
}

/// Context passed down the recursion.
struct Ctx<'a> {
    schema: &'a Schema,
    cfg: &'a HoeffdingTreeConfig,
    reevaluate: bool,
    replacements: u64,
    scratch: &'a mut [f64],
}

fn should_switch(delta: f64, bound: f64, tie: f64) -> bool {
    delta > bound || (bound < tie && delta > tie / 2.0)
}

fn children_for(schema: &Schema, stats: &Stats, cand: Candidate) -> Vec<Node> {
    let k = schema.n_classes();
    let (post, lens) = split_children(&stats.obs, cand, k);
    post.chunks_exact(k).zip(lens).map(|(d, len)| Node::Leaf(Stats::new(schema, d.to_vec(), len))).collect()
}

fn learn(node: &mut Node, ctx: &mut Ctx<'_>, x: &[f64], y: usize, weight: f64) {
    match node {
        Node::Leaf(stats) => {
            if ctx.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive {
                let mc = argmax(&stats.dist);
                let nb = if stats.time == 0 {
                    mc
                } else {
                    ln_posteriors(&stats.dist, &stats.obs, ctx.cfg.nb_smoothing, x, ctx.scratch);
                    nb_argmax(ctx.scratch, if ctx.cfg.nb_zero_fallback { mc } else { 0 })
                };
                if mc == y {
                    stats.mc_correct += weight;
                }
                if nb == y {
                    stats.nb_correct += weight;
                }
            }
            stats.observe(x, y, weight);
            let grace = ctx.cfg.grace_period.max(1.0) as u64;
            if stats.time % grace == 0 && stats.dist.iter().filter(|v| **v != 0.0).count() >= 2 {
                let (best, n) = stats.attempt(ctx.cfg);
                let Some(best) = best else { return };
                // "Not splitting" has merit 0.
                let bound = stats.bound(ctx.cfg);
                let split = n < 2 || stats.average_merit(best.feature) > bound || bound < ctx.cfg.tie_threshold;
                if split && best.merit > f64::NEG_INFINITY {
                    let children = children_for(ctx.schema, stats, best);
                    let stats = std::mem::replace(stats, Stats::new(ctx.schema, Vec::new(), 0));
                    *node = Node::Split { stats, feature: best.feature, test: best.test, children };
                }
            }
        }
        Node::Split { stats, feature, test, children } => {
            stats.observe(x, y, weight);
            if ctx.reevaluate {
                let (best, n) = stats.attempt(ctx.cfg);
                if let Some(best) = best.filter(|b| n >= 2 && b.feature != *feature && b.merit > f64::NEG_INFINITY) {
                    let delta = stats.average_merit(best.feature) - stats.average_merit(*feature);
                    if should_switch(delta, stats.bound(ctx.cfg), ctx.cfg.tie_threshold) {
                        *children = children_for(ctx.schema, stats, best);
                        *feature = best.feature;
                        *test = best.test;
                        ctx.replacements += 1;
                    }
                }
            }
            if let Some(b) = branch_of(*test, children.len() as u32, x[*feature as usize]) {
                learn(&mut children[b as usize], ctx, x, y, weight);
            }
        }
    }
}

impl Efdt {
    /// `cfg` carries the tree parameters shared with [`crate::HoeffdingTree`]
    /// (grace period, split confidence, tie threshold, criterion, leaf
    /// prediction, ...); its memory and subspace settings are ignored.
    pub fn new(schema: Arc<Schema>, cfg: HoeffdingTreeConfig, min_samples_reevaluate: u64) -> Result<Self> {
        cfg.validate()?;
        if min_samples_reevaluate == 0 {
            return Err(Error::InvalidConfig("min_samples_reevaluate must be >= 1".into()));
        }
        let k = schema.n_classes();
        let root = Node::Leaf(Stats::new(&schema, vec![0.0; k], 0));
        Ok(Self { schema, cfg, min_samples_reevaluate, root, instances: 0, n_replacements: 0, scratch: vec![0.0; k] })
    }

    fn count(node: &Node, depth: u32, nodes: &mut usize, leaves: &mut usize, max_depth: &mut u32) {
        *nodes += 1;
        *max_depth = (*max_depth).max(depth);
        match node {
            Node::Leaf(_) => *leaves += 1,
            Node::Split { children, .. } => children.iter().for_each(|c| Self::count(c, depth + 1, nodes, leaves, max_depth)),
        }
    }

    /// `(nodes, leaves, depth)`.
    pub fn shape(&self) -> (usize, usize, u32) {
        let (mut n, mut l, mut d) = (0, 0, 0);
        Self::count(&self.root, 0, &mut n, &mut l, &mut d);
        (n, l, d)
    }

    /// Number of subtrees replaced by a split on a different attribute.
    pub fn n_replacements(&self) -> u64 {
        self.n_replacements
    }

    /// Features tested by the split nodes, depth first.
    pub fn split_features(&self) -> Vec<usize> {
        fn walk(n: &Node, out: &mut Vec<usize>) {
            if let Node::Split { feature, children, .. } = n {
                out.push(*feature as usize);
                children.iter().for_each(|c| walk(c, out));
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }

    fn bytes(node: &Node) -> usize {
        match node {
            Node::Leaf(s) => s.bytes(),
            Node::Split { stats, children, .. } => stats.bytes() + children.iter().map(Self::bytes).sum::<usize>(),
        }
    }
}

impl Classifier for Efdt {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.instances += 1;
        let mut ctx = Ctx {
            schema: &self.schema,
            cfg: &self.cfg,
            reevaluate: self.instances % self.min_samples_reevaluate == 0,
            replacements: 0,
            scratch: &mut self.scratch,
        };
        learn(&mut self.root, &mut ctx, x, y, weight);
        self.n_replacements += ctx.replacements;
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        let mut node = &self.root;
        loop {
            match node {
                Node::Split { stats, feature, test, children } => {
                    match branch_of(*test, children.len() as u32, x[*feature as usize]) {
                        Some(b) => node = &children[b as usize],
                        // Unroutable instance: the split node's own class counts.
                        None => {
                            out.copy_from_slice(&stats.dist);
                            return normalize(out);
                        }
                    }
                }
                Node::Leaf(stats) => {
                    if !(stats.weight > 0.0) {
                        return false;
                    }
                    let use_nb = stats.time > 0
                        && match self.cfg.leaf_prediction {
                            LeafPrediction::MajorityClass => false,
                            LeafPrediction::NaiveBayes => stats.weight >= self.cfg.nb_threshold,
                            LeafPrediction::NaiveBayesAdaptive => stats.mc_correct <= stats.nb_correct,
                        };
                    if use_nb {
                        ln_posteriors(&stats.dist, &stats.obs, self.cfg.nb_smoothing, x, out);
                        if ln_scores_to_proba(out) {
                            return true;
                        }
                        if !self.cfg.nb_zero_fallback {
                            return false;
                        }
                    }
                    out.copy_from_slice(&stats.dist);
                    return normalize(out);
                }
            }
        }
    }

    fn reset(&mut self) {
        let k = self.schema.n_classes();
        self.root = Node::Leaf(Stats::new(&self.schema, vec![0.0; k], 0));
        self.instances = 0;
        self.n_replacements = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + Self::bytes(&self.root)
    }
}
