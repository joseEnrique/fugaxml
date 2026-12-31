//! Hoeffding Adaptive Tree (Bifet & Gavaldà 2009), following MOA's
//! `HoeffdingAdaptiveTree`.
//!
//! A Hoeffding Tree where every node monitors, with ADWIN, the error of the
//! predictions made for the instances that pass through it. When the error
//! at a split node increases significantly, an alternate subtree starts
//! growing next to it; once both have seen enough instances, the alternate
//! replaces the original if it is significantly more accurate, or is
//! discarded if it is significantly worse.
//!
//! As in MOA, each leaf trains with the instance weighted by a Poisson(1)
//! draw (an online bootstrap), so results depend on the seed. Memory
//! management is not implemented.

use std::sync::Arc;

use crate::classifier::{argmax, ln_scores_to_proba, normalize, Classifier};
use crate::drift::Adwin;
use crate::error::Result;
use crate::naive_bayes::ln_posteriors;
use crate::observers::ObserverSet;
use crate::rng::Rng;
use crate::schema::Schema;
use crate::tree::{
    best_per_feature, branch_of, hoeffding_bound, nb_argmax, split_children, HoeffdingTreeConfig, LeafPrediction,
    SplitCriterion, SplitTest,
};

/// Instances both subtrees must have seen before they are compared.
const MIN_WIDTH: u64 = 300;
/// Confidence of the comparison between a subtree and its alternate.
const SWITCH_DELTA: f64 = 0.05;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Leaf {
    dist: Vec<f64>,
    obs: Option<ObserverSet>,
    weight: f64,
    weight_last_eval: f64,
    dist_len: u32,
    mc_correct: f64,
    nb_correct: f64,
    adwin: Option<Adwin>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Split {
    feature: u32,
    test: SplitTest,
    children: Vec<Node>,
    /// Class counts when the node was split (answer for unroutable instances).
    dist: Vec<f64>,
    adwin: Option<Adwin>,
    alternate: Option<Box<Node>>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum Node {
    Leaf(Leaf),
    Split(Split),
}

impl Leaf {
    fn new(dist: Vec<f64>, dist_len: u32) -> Self {
        let weight: f64 = dist.iter().sum();
        Self { dist, obs: None, weight, weight_last_eval: weight, dist_len, mc_correct: 0.0, nb_correct: 0.0, adwin: None }
    }

    fn votes(&self, cfg: &HoeffdingTreeConfig, x: &[f64], out: &mut [f64]) -> bool {
        if !(self.weight > 0.0) {
            return false;
        }
        let use_nb = match cfg.leaf_prediction {
            LeafPrediction::MajorityClass => false,
            LeafPrediction::NaiveBayes => self.weight >= cfg.nb_threshold,
            LeafPrediction::NaiveBayesAdaptive => self.mc_correct <= self.nb_correct,
        };
        if use_nb {
            if let Some(obs) = &self.obs {
                ln_posteriors(&self.dist, obs, cfg.nb_smoothing, x, out);
                if ln_scores_to_proba(out) {
                    return true;
                }
                if !cfg.nb_zero_fallback {
                    return false;
                }
            }
        }
        out.copy_from_slice(&self.dist);
        normalize(out)
    }
}

impl Node {
    fn adwin(&self) -> Option<&Adwin> {
        match self {
            Node::Leaf(l) => l.adwin.as_ref(),
            Node::Split(s) => s.adwin.as_ref(),
        }
    }

    /// Votes of the leaf an instance reaches in this subtree (alternates are
    /// never consulted); `false` when there is no information.
    fn votes(&self, cfg: &HoeffdingTreeConfig, x: &[f64], out: &mut [f64]) -> bool {
        let mut node = self;
        loop {
            match node {
                Node::Leaf(l) => return l.votes(cfg, x, out),
                Node::Split(s) => match branch_of(s.test, s.children.len() as u32, x[s.feature as usize]) {
                    Some(b) => node = &s.children[b as usize],
                    None => {
                        out.copy_from_slice(&s.dist);
                        return normalize(out);
                    }
                },
            }
        }
    }

    /// Class predicted for the ADWIN bookkeeping (0 without information or
    /// when the instance cannot be routed to a leaf, as in MOA).
    fn predicted(&self, cfg: &HoeffdingTreeConfig, x: &[f64], scratch: &mut [f64]) -> usize {
        let mut node = self;
        loop {
            match node {
                Node::Leaf(l) => return if l.votes(cfg, x, scratch) { argmax(scratch) } else { 0 },
                Node::Split(s) => match branch_of(s.test, s.children.len() as u32, x[s.feature as usize]) {
                    Some(b) => node = &s.children[b as usize],
                    None => return 0,
                },
            }
        }
    }

    fn count(&self, depth: u32, acc: &mut (usize, usize, u32, usize)) {
        acc.0 += 1;
        acc.2 = acc.2.max(depth);
        match self {
            Node::Leaf(_) => acc.1 += 1,
            Node::Split(s) => {
                acc.3 += s.alternate.is_some() as usize;
                s.children.iter().for_each(|c| c.count(depth + 1, acc));
            }
        }
    }

    fn bytes(&self) -> usize {
        let adwin = self.adwin().map_or(0, |a| crate::drift::DriftDetector::bytes(a));
        std::mem::size_of::<Node>()
            + adwin
            + match self {
                Node::Leaf(l) => l.dist.capacity() * 8 + l.obs.as_ref().map_or(0, |o| o.heap_bytes()),
                Node::Split(s) => {
                    s.dist.capacity() * 8
                        + s.children.iter().map(Node::bytes).sum::<usize>()
                        + s.alternate.as_ref().map_or(0, |a| a.bytes())
                }
            }
    }
}

/// Counters of the adaptation mechanism.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HatCounters {
    /// Alternate subtrees started.
    pub alternates: u64,
    /// Alternates that replaced their original subtree.
    pub switched: u64,
    /// Alternates discarded for being worse.
    pub pruned: u64,
}

/// Hoeffding Adaptive Tree classifier.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HoeffdingAdaptiveTree {
    schema: Arc<Schema>,
    cfg: HoeffdingTreeConfig,
    root: Node,
    rng: Rng,
    counters: HatCounters,
    scratch: Vec<f64>,
}

struct Ctx<'a> {
    schema: &'a Schema,
    cfg: &'a HoeffdingTreeConfig,
    rng: &'a mut Rng,
    counters: &'a mut HatCounters,
    scratch: &'a mut [f64],
}

/// Feeds the node's ADWIN with the outcome of its prediction; `true` when a
/// change was detected and the error went up.
fn monitor(adwin: &mut Option<Adwin>, correct: bool) -> bool {
    let a = adwin.get_or_insert_with(|| Adwin::new(0.002).expect("valid delta"));
    let before = a.mean();
    a.add(if correct { 0.0 } else { 1.0 }) && a.mean() >= before
}

fn learn(node: &mut Node, ctx: &mut Ctx<'_>, x: &[f64], y: usize, weight: f64) {
    let correct = node.predicted(ctx.cfg, x, ctx.scratch) == y;
    match node {
        Node::Leaf(leaf) => {
            // Online bootstrap: only leaves weight the instance (MOA's split
            // nodes draw the Poisson value too, but do not apply it).
            let k = ctx.rng.poisson(1.0);
            let weighted = if k > 0 { weight * k as f64 } else { weight };
            monitor(&mut leaf.adwin, correct);
            // Naive Bayes adaptive bookkeeping, then the statistics.
            let fresh = leaf.obs.is_none();
            if ctx.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive {
                let mc = argmax(&leaf.dist);
                let nb = match &leaf.obs {
                    None => mc,
                    Some(obs) => {
                        ln_posteriors(&leaf.dist, obs, ctx.cfg.nb_smoothing, x, ctx.scratch);
                        nb_argmax(ctx.scratch, if ctx.cfg.nb_zero_fallback { mc } else { 0 })
                    }
                };
                if mc == y {
                    leaf.mc_correct += weighted;
                }
                if nb == y {
                    leaf.nb_correct += weighted;
                }
            }
            if fresh {
                leaf.obs = Some(ObserverSet::full(ctx.schema));
            }
            leaf.dist[y] += weighted;
            leaf.weight += weighted;
            leaf.dist_len = leaf.dist_len.max(y as u32 + 1);
            leaf.obs.as_mut().expect("just created").observe(x, y, weighted);
            if leaf.weight - leaf.weight_last_eval >= ctx.cfg.grace_period {
                leaf.weight_last_eval = leaf.weight;
                if let Some(split) = try_split(leaf, ctx) {
                    *node = Node::Split(split);
                }
            }
        }
        Node::Split(split) => {
            if monitor(&mut split.adwin, correct) {
                let k = ctx.schema.n_classes();
                split.alternate = Some(Box::new(Node::Leaf(Leaf::new(vec![0.0; k], 0))));
                ctx.counters.alternates += 1;
            } else if let (Some(mine), Some(alt)) = (split.adwin.as_ref(), split.alternate.as_ref().and_then(|a| a.adwin())) {
                if mine.width() > MIN_WIDTH && alt.width() > MIN_WIDTH {
                    let (old, new) = (mine.mean(), alt.mean());
                    let n = 1.0 / alt.width() as f64 + 1.0 / mine.width() as f64;
                    let bound = (2.0 * old * (1.0 - old) * (2.0 / SWITCH_DELTA).ln() * n).sqrt();
                    if bound < old - new {
                        ctx.counters.switched += 1;
                        let alt = split.alternate.take().expect("checked above");
                        *node = *alt;
                        // The promoted subtree still learns this instance.
                        return learn(node, ctx, x, y, weight);
                    } else if bound < new - old {
                        split.alternate = None;
                        ctx.counters.pruned += 1;
                    }
                }
            }
            if let Some(alt) = split.alternate.as_mut() {
                learn(alt, ctx, x, y, weight);
            }
            if let Some(b) = branch_of(split.test, split.children.len() as u32, x[split.feature as usize]) {
                learn(&mut split.children[b as usize], ctx, x, y, weight);
            }
        }
    }
}

/// The Hoeffding Tree's split decision: best against second-best attribute.
fn try_split(leaf: &Leaf, ctx: &Ctx<'_>) -> Option<Split> {
    if leaf.dist.iter().filter(|v| **v != 0.0).count() < 2 {
        return None;
    }
    let obs = leaf.obs.as_ref()?;
    let cands = best_per_feature(ctx.cfg, obs, &leaf.dist);
    // The last maximum wins, as MOA's stable sort gives.
    let mut best = *cands.first()?;
    let mut second = f64::NEG_INFINITY;
    for c in &cands[1..] {
        if c.merit >= best.merit {
            second = best.merit;
            best = *c;
        } else if c.merit > second {
            second = c.merit;
        }
    }
    if !ctx.cfg.no_pre_prune {
        // "Do not split" competes with merit 0 under the Gini criterion and
        // can never win under information gain (MOA gives it -inf).
        let null = match ctx.cfg.split_criterion {
            SplitCriterion::InfoGain => f64::NEG_INFINITY,
            SplitCriterion::Gini => 0.0,
        };
        if null > best.merit {
            return None;
        }
        second = second.max(null);
    }
    let split = if cands.len() < 2 && ctx.cfg.no_pre_prune {
        true
    } else {
        let range = match ctx.cfg.split_criterion {
            SplitCriterion::InfoGain => (leaf.dist_len.max(2) as f64).log2(),
            SplitCriterion::Gini => 1.0,
        };
        let bound = hoeffding_bound(range, ctx.cfg.split_confidence, leaf.weight);
        best.merit - second > bound || bound < ctx.cfg.tie_threshold
    };
    if !split || best.merit == f64::NEG_INFINITY {
        return None;
    }
    let k = ctx.schema.n_classes();
    let (post, lens) = split_children(obs, best, k);
    let children = post.chunks_exact(k).zip(lens).map(|(d, len)| Node::Leaf(Leaf::new(d.to_vec(), len))).collect();
    Some(Split { feature: best.feature, test: best.test, children, dist: leaf.dist.clone(), adwin: None, alternate: None })
}

impl HoeffdingAdaptiveTree {
    /// `cfg` carries the parameters shared with [`crate::HoeffdingTree`];
    /// its memory and subspace settings are ignored. `cfg.seed` seeds the
    /// Poisson weights.
    pub fn new(schema: Arc<Schema>, cfg: HoeffdingTreeConfig) -> Result<Self> {
        cfg.validate()?;
        let k = schema.n_classes();
        let rng = Rng::new(cfg.seed);
        Ok(Self { schema, cfg, root: Node::Leaf(Leaf::new(vec![0.0; k], 0)), rng, counters: HatCounters::default(), scratch: vec![0.0; k] })
    }

    /// `(nodes, leaves, depth, alternate subtrees alive)` of the main tree.
    pub fn shape(&self) -> (usize, usize, u32, usize) {
        let mut acc = (0, 0, 0, 0);
        self.root.count(0, &mut acc);
        acc
    }

    /// Counts of alternate subtrees started, switched in and pruned so far.
    pub fn counters(&self) -> HatCounters {
        self.counters
    }
}

impl Classifier for HoeffdingAdaptiveTree {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let mut ctx = Ctx {
            schema: &self.schema,
            cfg: &self.cfg,
            rng: &mut self.rng,
            counters: &mut self.counters,
            scratch: &mut self.scratch,
        };
        learn(&mut self.root, &mut ctx, x, y, weight);
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.root.votes(&self.cfg, x, out)
    }

    fn reset(&mut self) {
        let k = self.schema.n_classes();
        self.root = Node::Leaf(Leaf::new(vec![0.0; k], 0));
        self.rng = Rng::new(self.cfg.seed);
        self.counters = HatCounters::default();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.root.bytes()
    }
}
