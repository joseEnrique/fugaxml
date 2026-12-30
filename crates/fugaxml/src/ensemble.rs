//! Ensembles: Online Bagging (OzaBag) and Adaptive Random Forest (ARF).
//!
//! # Execution model
//! Every member owns its random generator, detectors and vote buffer, and
//! members never read each other's state. Therefore, for a block of
//! instances, "for each instance, for each member" and "for each member, for
//! each instance" produce exactly the same member states and votes. The
//! block API ([`Classifier::prequential_block`]) uses the second order: each
//! member walks the block (vote, then train, per instance) while its nodes
//! stay hot in cache, optionally on its own thread, and the per-instance
//! votes are then summed in member order. Results are bit-identical between
//! the per-sample API, the block API, and any number of threads.

use std::sync::Arc;

use crate::classifier::{argmax, normalize, with_scratch, Classifier};
use crate::drift::{AdwinChangeDetector, DriftDetector};
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;
use crate::tree::{HoeffdingTree, HoeffdingTreeConfig, LeafPrediction};

/// Rows processed per member before moving to the next member.
const BLOCK_ROWS: usize = 256;

/// Thread budget of an ensemble.
#[derive(Clone)]
pub(crate) struct Executor {
    #[cfg(feature = "parallel")]
    pool: Option<Arc<rayon::ThreadPool>>,
    n_jobs: usize,
}

impl std::fmt::Debug for Executor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Executor(n_jobs={})", self.n_jobs)
    }
}

// Only the thread budget is persisted; the pool is rebuilt on load.
impl serde::Serialize for Executor {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        (self.n_jobs as u64).serialize(s)
    }
}

impl<'de> serde::Deserialize<'de> for Executor {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let n = <u64 as serde::Deserialize>::deserialize(d)? as usize;
        Executor::new(n.max(1)).map_err(serde::de::Error::custom)
    }
}

impl Default for Executor {
    fn default() -> Self {
        Self::new(1).expect("a sequential executor needs no pool")
    }
}

impl Executor {
    /// Per row, the sum over `members`, in their order, of the value each
    /// one writes for it into a buffer of `n_rows`. The members run on the
    /// threads there are; the sums are added in the same order either way.
    pub(crate) fn sum_per_row<T: Send>(&self, members: &mut [T], n_rows: usize, f: impl Fn(&mut T, &mut [f64]) + Sync + Send) -> Vec<f64> {
        let mut out = vec![0.0; n_rows];
        #[cfg(feature = "parallel")]
        if self.pool.is_some() {
            let mut work: Vec<(&mut T, Vec<f64>)> = members.iter_mut().map(|m| (m, vec![0.0; n_rows])).collect();
            self.for_each(&mut work, |(member, buf)| f(member, buf));
            for (_, buf) in &work {
                out.iter_mut().zip(buf).for_each(|(sum, v)| *sum += v);
            }
            return out;
        }
        let mut buf = vec![0.0; n_rows];
        for member in members {
            f(member, &mut buf);
            out.iter_mut().zip(&buf).for_each(|(sum, v)| *sum += v);
        }
        out
    }

    /// `n_jobs`: 1 = sequential, 0 = one thread per available core, `n` = `n` threads.
    pub(crate) fn new(n_jobs: usize) -> Result<Self> {
        #[cfg(feature = "parallel")]
        {
            if n_jobs == 1 {
                return Ok(Self { pool: None, n_jobs: 1 });
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_jobs)
                .thread_name(|i| format!("fugaxml-{i}"))
                .build()
                .map_err(|e| Error::InvalidConfig(format!("cannot build thread pool: {e}")))?;
            let n = pool.current_num_threads();
            Ok(Self { pool: Some(Arc::new(pool)), n_jobs: n })
        }
        #[cfg(not(feature = "parallel"))]
        {
            if n_jobs != 1 {
                return Err(Error::InvalidConfig(
                    "n_jobs != 1 requires the `parallel` feature".into(),
                ));
            }
            Ok(Self { n_jobs: 1 })
        }
    }

    #[inline]
    pub(crate) fn for_each<T: Send>(&self, items: &mut [T], f: impl Fn(&mut T) + Sync + Send) {
        #[cfg(feature = "parallel")]
        if let Some(pool) = &self.pool {
            use rayon::prelude::*;
            pool.install(|| items.par_iter_mut().for_each(&f));
            return;
        }
        items.iter_mut().for_each(f);
    }
}

/// Sums per-member vote buffers (member order) into normalised probabilities.
fn combine_votes<'a>(bufs: impl Iterator<Item = &'a [f64]> + Clone, k: usize, proba_out: &mut [f64]) {
    for (i, p) in proba_out.chunks_exact_mut(k).enumerate() {
        p.fill(0.0);
        for buf in bufs.clone() {
            for (o, v) in p.iter_mut().zip(&buf[i * k..(i + 1) * k]) {
                *o += *v;
            }
        }
        if !normalize(p) {
            p.fill(1.0 / k as f64);
        }
    }
}

// ---------------------------------------------------------------------------
// Online Bagging
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct BagMember<C> {
    model: C,
    rng: Rng,
    #[serde(skip)]
    buf: Vec<f64>,
}

/// Online Bagging (Oza & Russell): each member learns every instance with
/// weight `w * Poisson(lambda)`; predictions are the sum of the members'
/// normalised votes.
///
/// Works with any [`Classifier`] that is `Clone` (Naive Bayes, Hoeffding
/// Tree, ...). Each member has its own generator derived from the seed.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OzaBag<C> {
    schema: Arc<Schema>,
    members: Vec<BagMember<C>>,
    prototype: C,
    lambda: f64,
    seed: u64,
    exec: Executor,
}

impl<C: Classifier + Clone> OzaBag<C> {
    /// `base` must be untrained; it is cloned `n_members` times.
    pub fn new(schema: Arc<Schema>, base: C, n_members: usize, lambda: f64, seed: u64) -> Result<Self> {
        Self::with_jobs(schema, base, n_members, lambda, seed, 1)
    }

    /// Like `new`, with `n_jobs` threads for block operations (1 = sequential, 0 = all cores).
    pub fn with_jobs(
        schema: Arc<Schema>,
        base: C,
        n_members: usize,
        lambda: f64,
        seed: u64,
        n_jobs: usize,
    ) -> Result<Self> {
        if n_members == 0 {
            return Err(Error::InvalidConfig("ensemble needs at least one member".into()));
        }
        if !(lambda > 0.0 && lambda.is_finite()) {
            return Err(Error::InvalidConfig(format!("lambda must be > 0, got {lambda}")));
        }
        if base.schema() != &*schema {
            return Err(Error::InvalidConfig("base learner schema differs from ensemble schema".into()));
        }
        let members = (0..n_members)
            .map(|i| BagMember { model: base.clone(), rng: Rng::derive(seed, i as u64), buf: Vec::new() })
            .collect();
        Ok(Self { schema, members, prototype: base, lambda, seed, exec: Executor::new(n_jobs)? })
    }

    /// Number of members of the ensemble.
    pub fn n_members(&self) -> usize {
        self.members.len()
    }

    /// The model of member `i`; panics when `i` is out of range.
    pub fn member(&self, i: usize) -> &C {
        &self.members[i].model
    }
}

impl<C: Classifier + Clone> Classifier for OzaBag<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let lambda = self.lambda;
        for m in &mut self.members {
            let k = m.rng.poisson(lambda);
            if k > 0 {
                m.model.learn(x, y, weight * k as f64);
            }
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        with_scratch(out.len(), |tmp| {
            for m in &self.members {
                if m.model.votes_into(x, tmp) {
                    for (o, v) in out.iter_mut().zip(tmp.iter()) {
                        *o += *v;
                    }
                }
            }
        });
        normalize(out)
    }

    fn reset(&mut self) {
        for (i, m) in self.members.iter_mut().enumerate() {
            m.model = self.prototype.clone();
            m.rng = Rng::derive(self.seed, i as u64);
        }
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.members.iter().map(|m| m.model.model_bytes() + m.buf.capacity() * 8 + 32).sum::<usize>()
    }

    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let nf = self.schema.n_features();
        let k = self.schema.n_classes();
        let lambda = self.lambda;
        let mut start = 0;
        while start < ys.len() {
            let end = (start + BLOCK_ROWS).min(ys.len());
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            self.exec.for_each(&mut self.members, |m| {
                m.buf.clear();
                m.buf.resize(by.len() * k, 0.0);
                for (i, (x, &y)) in bx.chunks_exact(nf).zip(by).enumerate() {
                    let slot = &mut m.buf[i * k..(i + 1) * k];
                    // The Poisson draw does not depend on the vote, so it can
                    // come first and both steps can share the tree traversal.
                    let n = m.rng.poisson(lambda);
                    let weight = bw.map_or(1.0, |w| w[i]) * n as f64;
                    if !m.model.test_then_train(x, y as usize, weight, slot) {
                        slot.fill(0.0);
                    }
                }
            });
            combine_votes(self.members.iter().map(|m| m.buf.as_slice()), k, &mut proba_out[start * k..end * k]);
            start = end;
        }
    }
}

// ---------------------------------------------------------------------------
// Adaptive Random Forest
// ---------------------------------------------------------------------------

/// How many features each leaf of an ARF tree observes (`M` = total features).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MaxFeatures {
    /// `round(sqrt(M)) + 1` (the ARF paper's choice).
    Sqrt,
    /// `round(M * fraction)` (CapyMOA's default is 0.6).
    Fraction(f64),
    /// Exactly this many.
    Fixed(usize),
    /// All features (plain bagging of Hoeffding trees with drift handling).
    All,
}

/// Adaptive Random Forest parameters. Defaults equal CapyMOA's
/// `AdaptiveRandomForestClassifier` (trees with grace period 50, split
/// confidence 0.01, memory estimate period 2 000 000).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArfConfig {
    /// Trees in the forest (default 100).
    pub n_trees: usize,
    /// Features each leaf (each tree with `subspace_per_tree`) observes; default 60 % of them.
    pub max_features: MaxFeatures,
    /// Poisson parameter of the online bootstrap.
    pub lambda: f64,
    /// ADWIN delta of the drift detector (tree replacement).
    pub drift_delta: f64,
    /// ADWIN delta of the warning detector (background tree start).
    pub warning_delta: f64,
    /// Weight each tree's vote by its prequential accuracy since creation.
    pub weighted_vote: bool,
    /// Disable to turn ARF into a random forest without adaptation.
    pub drift_detection: bool,
    /// Disable to reset trees on drift instead of swapping in a background tree.
    pub background_learner: bool,
    /// Base tree parameters; `subspace_size` and `seed` are set by the forest.
    pub tree: HoeffdingTreeConfig,
    /// 1 = sequential, 0 = all cores, `n` = `n` threads.
    pub n_jobs: usize,
    /// Seeds the bootstrap weights and the feature subspaces of every tree (default 1).
    pub seed: u64,
    /// Draw one feature subspace per tree instead of one per leaf. With the
    /// detector deltas of [`ArfConfig::streaming_random_patches`] this is
    /// Streaming Random Patches (Gomes, Read & Bifet 2019).
    pub subspace_per_tree: bool,
}

impl ArfConfig {
    /// Streaming Random Patches with CapyMOA's defaults: 100 Hoeffding trees
    /// (grace period 50, split confidence 0.01), each trained on its own
    /// random 60 % of the features with Poisson(6) weights; ADWIN with delta
    /// 1e-5 (drift) and 1e-4 (warning); background learners; votes weighted
    /// by accuracy. A replacement tree draws a new feature subset.
    pub fn streaming_random_patches() -> Self {
        Self { drift_delta: 1e-5, warning_delta: 1e-4, subspace_per_tree: true, ..Self::default() }
    }
}

impl Default for ArfConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_features: MaxFeatures::Fraction(0.6),
            lambda: 6.0,
            drift_delta: 1e-3,
            warning_delta: 1e-2,
            weighted_vote: true,
            drift_detection: true,
            background_learner: true,
            tree: HoeffdingTreeConfig {
                grace_period: 50.0,
                split_confidence: 0.01,
                tie_threshold: 0.05,
                leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
                memory_estimate_period: 2_000_000,
                // In a forest a leaf without usable Naive Bayes information
                // abstains instead of voting its majority class:
                // the other trees decide. Measured on Airlines (50k, 2 seeds):
                // 0.6670 against 0.6485 with the majority-class fallback;
                // within 0.003 either way on five other data sets.
                nb_zero_fallback: false,
                ..HoeffdingTreeConfig::default()
            },
            n_jobs: 1,
            seed: 1,
            subspace_per_tree: false,
        }
    }
}

/// All `k`-subsets of `0..n` in lexicographic order, or `None` when there
/// are more than `limit` of them.
fn combinations(n: usize, k: usize, limit: usize) -> Option<Vec<Vec<u32>>> {
    let mut count = 1usize;
    for i in 0..k.min(n - k) {
        count = count.checked_mul(n - i)? / (i + 1);
        if count > limit {
            return None;
        }
    }
    let mut out = Vec::with_capacity(count);
    let mut cur: Vec<u32> = (0..k as u32).collect();
    loop {
        out.push(cur.clone());
        // Rightmost position that can still be advanced.
        let Some(i) = (0..k).rev().find(|&i| cur[i] as usize != i + n - k) else { break };
        cur[i] += 1;
        for j in i + 1..k {
            cur[j] = cur[j - 1] + 1;
        }
    }
    Some(out)
}

/// Public per-tree counters.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArfTreeInfo {
    /// Drifts detected by this member: times its tree was replaced or reset.
    pub n_drifts: u32,
    /// Warnings raised by this member: times a background tree was started.
    pub n_warnings: u32,
    /// Ensemble instance count when the active tree was created.
    pub created_on: u64,
    /// Ensemble instance count at the last drift (0 if none yet).
    pub last_drift_on: u64,
    /// Ensemble instance count at the last warning (0 if none yet).
    pub last_warning_on: u64,
    /// Whether a background tree is being trained beside the active one.
    pub has_background: bool,
    /// Instances the background tree has been trained on (0 if none).
    pub background_instances: u64,
    /// Instances the active tree has been trained on.
    pub tree_instances: u64,
    /// Prequential accuracy of the active tree since its creation.
    pub accuracy: f64,
    /// Nodes (split nodes plus leaves) of the active tree.
    pub n_nodes: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ArfMember {
    tree: HoeffdingTree,
    background: Option<Box<HoeffdingTree>>,
    #[serde(with = "crate::drift::boxed::option")]
    drift: Option<Box<dyn DriftDetector>>,
    #[serde(with = "crate::drift::boxed::option")]
    warning: Option<Box<dyn DriftDetector>>,
    rng: Rng,
    correct: f64,
    seen: f64,
    info: ArfTreeInfo,
    #[serde(skip)]
    buf: Vec<f64>,
}

/// Parameters shared by all members while training.
struct ArfShared<'a> {
    lambda: f64,
    weighted_vote: bool,
    drift_proto: &'a dyn DriftDetector,
    warning_proto: &'a dyn DriftDetector,
}

impl ArfMember {
    /// Multiplier of this tree's normalised vote: the accuracy in percent
    /// when it is positive, 1 (vote unscaled) otherwise.
    #[inline]
    fn vote_weight(&self, weighted: bool) -> f64 {
        if weighted && self.seen > 0.0 && self.correct > 0.0 {
            100.0 * self.correct / self.seen
        } else {
            1.0
        }
    }

    /// The whole training step of one tree, given the
    /// class this tree predicted for the instance *before* training.
    #[inline]
    fn train(&mut self, sh: &ArfShared<'_>, x: &[f64], y: usize, weight: f64, predicted: usize, instances_seen: u64) {
        let k = self.rng.poisson(sh.lambda);
        if k > 0 {
            self.tree.learn(x, y, weight * k as f64);
        }
        self.after_tree_update(sh, x, y, weight, predicted, k, instances_seen);
    }

    /// The part of the per-tree step that follows the (optional) training
    /// of the active tree with `weight * k`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn after_tree_update(
        &mut self,
        sh: &ArfShared<'_>,
        x: &[f64],
        y: usize,
        weight: f64,
        predicted: usize,
        k: u32,
        instances_seen: u64,
    ) {
        self.seen += weight;
        if predicted == y {
            self.correct += weight;
        }
        if k == 0 {
            return;
        }
        if let Some(b) = self.background.as_mut() {
            // The background tree learns the unweighted instance.
            b.learn(x, y, weight);
        }
        let Some(drift) = self.drift.as_mut() else { return };
        let error = (self.tree.predict(x) != y) as u8 as f64;
        if let Some(warning) = self.warning.as_mut() {
            if warning.update(error) {
                self.info.n_warnings += 1;
                self.info.last_warning_on = instances_seen;
                let mut bkg = Box::new(self.tree.clone());
                let seed = self.rng.next_u64();
                bkg.reset_with_seed(seed);
                self.background = Some(bkg);
                *warning = sh.warning_proto.fresh();
            }
        }
        if drift.update(error) {
            self.info.n_drifts += 1;
            self.info.last_drift_on = instances_seen;
            match self.background.take() {
                Some(b) => self.tree = *b,
                None => {
                    let seed = self.rng.next_u64();
                    self.tree.reset_with_seed(seed);
                }
            }
            self.info.created_on = instances_seen;
            *drift = sh.drift_proto.fresh();
            if let Some(w) = self.warning.as_mut() {
                *w = sh.warning_proto.fresh();
            }
            self.correct = 0.0;
            self.seen = 0.0;
        }
    }
}

/// Adaptive Random Forest (Gomes et al. 2017).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct AdaptiveRandomForest {
    schema: Arc<Schema>,
    cfg: ArfConfig,
    subspace_size: usize,
    members: Vec<ArfMember>,
    #[serde(with = "crate::drift::boxed")]
    drift_proto: Box<dyn DriftDetector>,
    #[serde(with = "crate::drift::boxed")]
    warning_proto: Box<dyn DriftDetector>,
    instances_seen: u64,
    exec: Executor,
}

impl AdaptiveRandomForest {
    /// ARF with ADWIN warning/drift detectors (`cfg.warning_delta`, `cfg.drift_delta`).
    pub fn new(schema: Arc<Schema>, cfg: ArfConfig) -> Result<Self> {
        let drift = AdwinChangeDetector::new(cfg.drift_delta)?;
        let warning = AdwinChangeDetector::new(cfg.warning_delta)?;
        Self::with_detectors(schema, cfg, Box::new(drift), Box::new(warning))
    }

    /// ARF with custom detector prototypes; each tree gets fresh copies.
    pub fn with_detectors(
        schema: Arc<Schema>,
        cfg: ArfConfig,
        drift: Box<dyn DriftDetector>,
        warning: Box<dyn DriftDetector>,
    ) -> Result<Self> {
        if cfg.n_trees == 0 {
            return Err(Error::InvalidConfig("n_trees must be >= 1".into()));
        }
        if !(cfg.lambda > 0.0 && cfg.lambda.is_finite()) {
            return Err(Error::InvalidConfig(format!("lambda must be > 0, got {}", cfg.lambda)));
        }
        cfg.tree.validate()?;
        let m = schema.n_features();
        let subspace = match cfg.max_features {
            MaxFeatures::Sqrt => (m as f64).sqrt().round() as usize + 1,
            MaxFeatures::Fraction(f) => {
                if !(f > 0.0 && f <= 1.0) {
                    return Err(Error::InvalidConfig(format!("max_features fraction must be in (0, 1], got {f}")));
                }
                (m as f64 * f).round() as usize
            }
            MaxFeatures::Fixed(n) => n,
            MaxFeatures::All => m,
        }
        .clamp(1, m);
        let use_drift = cfg.drift_detection;
        let use_bkg = use_drift && cfg.background_learner;
        let mut members = Vec::with_capacity(cfg.n_trees);
        for i in 0..cfg.n_trees {
            let mut rng = Rng::derive(cfg.seed, i as u64);
            let tree_seed = rng.next_u64();
            let tree_cfg = HoeffdingTreeConfig {
                subspace_size: (subspace < m).then_some(subspace),
                subspace_per_tree: cfg.subspace_per_tree,
                seed: tree_seed,
                ..cfg.tree.clone()
            };
            members.push(ArfMember {
                tree: HoeffdingTree::new(schema.clone(), tree_cfg)?,
                background: None,
                drift: use_drift.then(|| drift.fresh()),
                warning: use_bkg.then(|| warning.fresh()),
                rng,
                correct: 0.0,
                seen: 0.0,
                info: ArfTreeInfo {
                    n_drifts: 0,
                    n_warnings: 0,
                    created_on: 0,
                    last_drift_on: 0,
                    last_warning_on: 0,
                    has_background: false,
                    background_instances: 0,
                    tree_instances: 0,
                    accuracy: 0.0,
                    n_nodes: 0,
                },
                buf: Vec::new(),
            });
        }
        if cfg.subspace_per_tree && subspace < m {
            // With few features, give every tree a different subset for as
            // long as there are subsets left (all combinations, shuffled,
            // dealt in turn): a
            // purely random draw can leave the informative subsets
            // under-represented. Replacement trees draw at random.
            if let Some(mut combos) = combinations(m, subspace, 5_000) {
                let mut rng = Rng::derive(cfg.seed, u64::MAX);
                for i in (1..combos.len()).rev() {
                    combos.swap(i, rng.below(i as u32 + 1) as usize);
                }
                for (i, member) in members.iter_mut().enumerate() {
                    member.tree.set_tree_features(combos[i % combos.len()].clone());
                }
            }
        }
        let exec = Executor::new(cfg.n_jobs)?;
        Ok(Self {
            schema,
            subspace_size: subspace,
            members,
            drift_proto: drift,
            warning_proto: warning,
            instances_seen: 0,
            exec,
            cfg,
        })
    }

    /// The parameters the forest was built with.
    pub fn config(&self) -> &ArfConfig {
        &self.cfg
    }

    /// Number of trees in the forest.
    pub fn n_trees(&self) -> usize {
        self.members.len()
    }

    /// Features observed per leaf.
    pub fn subspace_size(&self) -> usize {
        self.subspace_size
    }

    /// Threads used by block operations.
    pub fn n_jobs(&self) -> usize {
        self.exec.n_jobs
    }

    /// Instances learned with positive weight since creation or the last reset.
    pub fn instances_seen(&self) -> u64 {
        self.instances_seen
    }

    /// The active tree of member `i`; panics when `i` is out of range.
    pub fn tree(&self, i: usize) -> &HoeffdingTree {
        &self.members[i].tree
    }

    /// Drift counters, accuracy and size of member `i`; panics when `i` is out of range.
    pub fn tree_info(&self, i: usize) -> ArfTreeInfo {
        let m = &self.members[i];
        ArfTreeInfo {
            has_background: m.background.is_some(),
            background_instances: m.background.as_ref().map_or(0, |b| b.instances_seen()),
            tree_instances: m.tree.instances_seen(),
            accuracy: if m.seen > 0.0 { m.correct / m.seen } else { 0.0 },
            n_nodes: m.tree.n_nodes(),
            ..m.info
        }
    }

    /// Whether every detector is one of the built-in, serialisable ones.
    pub(crate) fn detectors_are_serialisable(&self) -> bool {
        self.drift_proto.snapshot().is_some()
            && self.warning_proto.snapshot().is_some()
            && self.members.iter().all(|m| {
                m.drift.as_ref().map_or(true, |d| d.snapshot().is_some())
                    && m.warning.as_ref().map_or(true, |d| d.snapshot().is_some())
            })
    }

    /// Total drifts (tree replacements) over all trees.
    pub fn n_drifts(&self) -> u64 {
        self.members.iter().map(|m| m.info.n_drifts as u64).sum()
    }

    /// Total warnings (background trees started) over all trees.
    pub fn n_warnings(&self) -> u64 {
        self.members.iter().map(|m| m.info.n_warnings as u64).sum()
    }
}

impl Classifier for AdaptiveRandomForest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.instances_seen += 1;
        let seen = self.instances_seen;
        let sh = ArfShared {
            lambda: self.cfg.lambda,
            weighted_vote: self.cfg.weighted_vote,
            drift_proto: &*self.drift_proto,
            warning_proto: &*self.warning_proto,
        };
        // Sequential on purpose: per-instance fan-out costs more than it
        // saves. Use `prequential_block` / `learn_block` for parallelism.
        for m in &mut self.members {
            let predicted = m.tree.predict(x);
            m.train(&sh, x, y, weight, predicted, seen);
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        let weighted = self.cfg.weighted_vote;
        with_scratch(out.len(), |tmp| {
            for m in &self.members {
                if m.tree.votes_into(x, tmp) {
                    let w = m.vote_weight(weighted);
                    for (o, v) in out.iter_mut().zip(tmp.iter()) {
                        *o += *v * w;
                    }
                }
            }
        });
        normalize(out)
    }

    fn reset(&mut self) {
        let fresh = Self::with_detectors(
            self.schema.clone(),
            self.cfg.clone(),
            self.drift_proto.fresh(),
            self.warning_proto.fresh(),
        )
        .expect("configuration was validated");
        *self = fresh;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .members
                .iter()
                .map(|m| {
                    std::mem::size_of::<ArfMember>()
                        + m.tree.model_bytes()
                        + m.background.as_ref().map_or(0, |b| b.model_bytes())
                        + m.drift.as_ref().map_or(0, |d| d.bytes())
                        + m.warning.as_ref().map_or(0, |d| d.bytes())
                        + m.buf.capacity() * 8
                })
                .sum::<usize>()
    }

    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>, proba_out: &mut [f64]) {
        let nf = self.schema.n_features();
        let k = self.schema.n_classes();
        let sh = ArfShared {
            lambda: self.cfg.lambda,
            weighted_vote: self.cfg.weighted_vote,
            drift_proto: &*self.drift_proto,
            warning_proto: &*self.warning_proto,
        };
        let mut start = 0;
        while start < ys.len() {
            let end = (start + BLOCK_ROWS).min(ys.len());
            let (bx, by) = (&xs[start * nf..end * nf], &ys[start..end]);
            let bw = weights.map(|w| &w[start..end]);
            let base_seen = self.instances_seen;
            self.exec.for_each(&mut self.members, |m| {
                m.buf.clear();
                m.buf.resize(by.len() * k, 0.0);
                let mut seen = base_seen;
                for (i, (x, &y)) in bx.chunks_exact(nf).zip(by).enumerate() {
                    let weight = bw.map_or(1.0, |w| w[i]);
                    let vote_weight = m.vote_weight(sh.weighted_vote);
                    let slot = &mut m.buf[i * k..(i + 1) * k];
                    // One tree evaluation serves both the ensemble vote and
                    // the tree's own prequential accuracy.
                    // The Poisson draw is independent of the vote, so the tree
                    // can vote and train in one pass over its leaf.
                    let n = if weight > 0.0 { m.rng.poisson(sh.lambda) } else { 0 };
                    let predicted = if m.tree.test_then_train(x, y as usize, weight * n as f64, slot) {
                        let p = argmax(slot);
                        slot.iter_mut().for_each(|v| *v *= vote_weight);
                        p
                    } else {
                        slot.fill(0.0);
                        0
                    };
                    if weight > 0.0 {
                        seen += 1;
                        m.after_tree_update(&sh, x, y as usize, weight, predicted, n, seen);
                    }
                }
            });
            self.instances_seen += match bw {
                Some(w) => w.iter().filter(|w| **w > 0.0).count() as u64,
                None => by.len() as u64,
            };
            combine_votes(self.members.iter().map(|m| m.buf.as_slice()), k, &mut proba_out[start * k..end * k]);
            start = end;
        }
    }
}
