//! Isolation-forest detectors for streams: [`StreamingIsolationForest`]
//! (Liu et al., PAKDD 2025), [`IForestAsd`] (Ding & Fei 2013) and
//! [`AdaptiveIsolationForest`] (Liu et al., DS 2025).
//!
//! Ports of CapyMOA's own Python implementations
//! (`capymoa/anomaly/_streaming_isolation_forest.py`, `_iforest_asd.py`,
//! `_adaptive_isolation_forest.py`, BSD-3-Clause). The random draws come from
//! this crate's generator, so results agree with CapyMOA in distribution,
//! not value by value.
//!
//! All three score like Isolation Forest (Liu, Ting & Zhou 2008):
//! `2^(-E[path length] / c(n))`, in `(0, 1)`, higher = more anomalous, and
//! 0.5 until the first trees exist. As in CapyMOA the path length counts the
//! nodes visited (root and leaf included), one more than the number of edges.

use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

/// Average path length of an unsuccessful search in a binary search tree of
/// `n` points (the Isolation Forest normaliser), with CapyMOA's constant.
pub(crate) fn c(n: f64) -> f64 {
    2.0 * ((n - 1.0).ln() + 0.5772156649) - 2.0 * (n - 1.0) / n
}

/// Picks the split of an isolation-tree node over the rows `idx` of `data`:
/// a uniformly chosen feature among those that are not constant, and a
/// uniform value in its range. `None` if every feature is constant.
fn pick_split(data: &[f64], d: usize, idx: &[u32], rng: &mut Rng) -> Option<(u32, f64, f64, f64)> {
    let mut candidates: Vec<u32> = (0..d as u32).collect();
    while !candidates.is_empty() {
        let pos = rng.below(candidates.len() as u32) as usize;
        let f = candidates[pos] as usize;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in idx {
            let v = data[i as usize * d + f];
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if lo != hi {
            return Some((f as u32, lo + (hi - lo) * rng.next_f64(), lo, hi));
        }
        candidates.remove(pos);
    }
    None
}

// ---------------------------------------------------------------------------
// Static isolation tree (IForestASD, AdaptiveIsolationForest)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum IsoNode {
    Leaf { mass: u32 },
    Branch { feature: u32, split: f64, left: u32, right: u32 },
}

/// Isolation tree built once from a sample; node 0 is the root.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct IsoTree {
    nodes: Vec<IsoNode>,
    max_mass: u32,
}

impl IsoTree {
    fn build(data: &[f64], d: usize, idx: Vec<u32>, height: u32, rng: &mut Rng) -> Self {
        fn grow(t: &mut IsoTree, data: &[f64], d: usize, idx: Vec<u32>, height: u32, rng: &mut Rng) -> u32 {
            let me = t.nodes.len() as u32;
            t.nodes.push(IsoNode::Leaf { mass: idx.len() as u32 });
            if height == 0 || idx.len() <= 1 {
                t.max_mass = t.max_mass.max(idx.len() as u32);
                return me;
            }
            let Some((feature, split, _, _)) = pick_split(data, d, &idx, rng) else {
                t.max_mass = t.max_mass.max(idx.len() as u32);
                return me;
            };
            let (l, r): (Vec<u32>, Vec<u32>) = idx.iter().partition(|i| data[**i as usize * d + feature as usize] < split);
            drop(idx);
            let left = grow(t, data, d, l, height - 1, rng);
            let right = grow(t, data, d, r, height - 1, rng);
            t.nodes[me as usize] = IsoNode::Branch { feature, split, left, right };
            me
        }
        let mut t = IsoTree { nodes: Vec::new(), max_mass: 0 };
        grow(&mut t, data, d, idx, height, rng);
        t
    }

    /// Nodes visited by `x`, plus `c(mass)` if its leaf holds several points.
    fn path_length(&self, x: &[f64]) -> f64 {
        let (mut i, mut visited) = (0usize, 1.0);
        loop {
            match &self.nodes[i] {
                IsoNode::Branch { feature, split, left, right } => {
                    i = if x[*feature as usize] < *split { *left } else { *right } as usize;
                    visited += 1.0;
                }
                IsoNode::Leaf { mass } => return visited + if *mass > 1 { c(*mass as f64) } else { 0.0 },
            }
        }
    }
}

fn check(schema: &Schema, window_size: usize, n_trees: usize) -> Result<()> {
    if window_size < 2 || n_trees == 0 {
        return Err(Error::InvalidConfig("window_size must be >= 2 and n_trees >= 1".into()));
    }
    if schema.n_features() == 0 {
        return Err(Error::InvalidConfig("at least one feature is required".into()));
    }
    Ok(())
}

fn default_height(n: usize) -> u32 {
    (n as f64).log2().ceil() as u32
}

fn forest_score(total_path: f64, n_trees: usize, n: usize) -> f64 {
    2f64.powf(-(total_path / n_trees as f64) / c(n as f64))
}

/// iForestASD (`capymoa.anomaly.IForestASD`): an Isolation Forest rebuilt
/// from scratch every `window_size` instances (non-overlapping windows),
/// each tree from `sample_size` instances drawn without replacement from the
/// window. Like CapyMOA's, it has no drift test (the paper's forest is only
/// rebuilt when the anomaly rate of a window exceeds a threshold).
///
/// One difference from CapyMOA, on purpose: CapyMOA re-seeds its generator
/// with `random_state` at every rebuild, so every window draws the same
/// sample positions; here every rebuild continues with fresh draws.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IForestAsd {
    schema: Arc<Schema>,
    window_size: usize,
    n_trees: usize,
    sample_size: usize,
    height: u32,
    seed: u64,
    rebuilds: u64,
    buffer: Vec<f64>,
    trees: Vec<IsoTree>,
}

impl IForestAsd {
    /// CapyMOA defaults: window 2048, 100 trees, sample 256, height
    /// `ceil(log2(sample_size))` (`height = None`).
    pub fn new(schema: Arc<Schema>, window_size: usize, n_trees: usize, sample_size: usize, height: Option<u32>, seed: u64) -> Result<Self> {
        check(&schema, window_size, n_trees)?;
        if sample_size < 2 || sample_size > window_size {
            return Err(Error::InvalidConfig(format!("sample_size must be in 2..=window_size, got {sample_size}")));
        }
        let height = height.unwrap_or_else(|| default_height(sample_size));
        Ok(Self { schema, window_size, n_trees, sample_size, height, seed, rebuilds: 0, buffer: Vec::new(), trees: Vec::new() })
    }

    /// Trees of the current forest (0 until the first window is complete).
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl AnomalyDetector for IForestAsd {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        self.buffer.extend_from_slice(x);
        let d = x.len();
        if self.buffer.len() < self.window_size * d {
            return;
        }
        let mut rng = Rng::derive(self.seed, self.rebuilds);
        self.rebuilds += 1;
        let mut positions: Vec<u32> = (0..self.window_size as u32).collect();
        let trees = (0..self.n_trees)
            .map(|_| {
                // Partial Fisher-Yates: the first `sample_size` positions are the sample.
                for i in 0..self.sample_size {
                    let j = i + rng.below((self.window_size - i) as u32) as usize;
                    positions.swap(i, j);
                }
                IsoTree::build(&self.buffer, d, positions[..self.sample_size].to_vec(), self.height, &mut rng)
            })
            .collect();
        self.trees = trees;
        self.buffer.clear();
    }

    fn score(&self, x: &[f64]) -> f64 {
        if self.trees.is_empty() {
            return 0.5;
        }
        forest_score(self.trees.iter().map(|t| t.path_length(x)).sum(), self.trees.len(), self.sample_size)
    }

    fn reset(&mut self) {
        self.rebuilds = 0;
        self.buffer.clear();
        self.trees.clear();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buffer.capacity() * 8
            + self.trees.iter().map(|t| t.nodes.capacity() * std::mem::size_of::<IsoNode>()).sum::<usize>()
    }
}

/// Adaptive Isolation Forest (`capymoa.anomaly.AdaptiveIsolationForest`).
///
/// The first full window builds `n_trees` isolation trees, each from the
/// whole window. Every later window builds `m_trees` candidates and swaps
/// the best of them in. Trees are ranked by a quality score that mixes, with
/// weight `weights`, how small the tree is and how large its biggest leaf
/// is (both min-max normalised over candidates and current trees). The
/// candidate replaces the worst current tree if it beats it, otherwise the
/// oldest tree.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveIsolationForest {
    schema: Arc<Schema>,
    window_size: usize,
    n_trees: usize,
    height: u32,
    m_trees: usize,
    weights: f64,
    seed: u64,
    rng: Rng,
    buffer: Vec<f64>,
    trees: Vec<IsoTree>,
}

impl AdaptiveIsolationForest {
    /// CapyMOA defaults: window 256, 100 trees, height
    /// `ceil(log2(window_size))`, 10 candidates, weight 0.5.
    pub fn new(schema: Arc<Schema>, window_size: usize, n_trees: usize, height: Option<u32>, m_trees: usize, weights: f64, seed: u64) -> Result<Self> {
        check(&schema, window_size, n_trees)?;
        if m_trees == 0 || !(0.0..=1.0).contains(&weights) {
            return Err(Error::InvalidConfig("m_trees must be >= 1 and weights in [0, 1]".into()));
        }
        let height = height.unwrap_or_else(|| default_height(window_size));
        Ok(Self { schema, window_size, n_trees, height, m_trees, weights, seed, rng: Rng::new(seed), buffer: Vec::new(), trees: Vec::new() })
    }

    /// Trees of the current forest (0 until the first window is complete).
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Quality of each tree among `trees` (higher is better).
    fn quality(&self, trees: &[&IsoTree]) -> Vec<f64> {
        let sizes: Vec<f64> = trees.iter().map(|t| t.nodes.len() as f64).collect();
        let masses: Vec<f64> = trees.iter().map(|t| t.max_mass as f64).collect();
        let range = |v: &[f64]| (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let ((s_lo, s_hi), (m_lo, m_hi)) = (range(&sizes), range(&masses));
        (0..trees.len())
            .map(|i| {
                let size = if s_hi == s_lo { 0.0 } else { (s_hi - sizes[i]) / (s_hi - s_lo) };
                let mass = if m_hi == m_lo { 0.0 } else { (masses[i] - m_lo) / (m_hi - m_lo) };
                self.weights * size + (1.0 - self.weights) * mass
            })
            .collect()
    }
}

impl AnomalyDetector for AdaptiveIsolationForest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        self.buffer.extend_from_slice(x);
        let d = x.len();
        if self.buffer.len() < self.window_size * d {
            return;
        }
        let all: Vec<u32> = (0..self.window_size as u32).collect();
        if self.trees.is_empty() {
            for _ in 0..self.n_trees {
                self.trees.push(IsoTree::build(&self.buffer, d, all.clone(), self.height, &mut self.rng));
            }
        } else {
            let mut candidates: Vec<IsoTree> =
                (0..self.m_trees).map(|_| IsoTree::build(&self.buffer, d, all.clone(), self.height, &mut self.rng)).collect();
            let everyone: Vec<&IsoTree> = candidates.iter().chain(self.trees.iter()).collect();
            let q = self.quality(&everyone);
            // First maximum among the candidates, first minimum among the current trees.
            let (mut best, mut worst) = (0, 0);
            for i in 1..self.m_trees {
                if q[i] > q[best] {
                    best = i;
                }
            }
            for i in 1..self.trees.len() {
                if q[self.m_trees + i] < q[self.m_trees + worst] {
                    worst = i;
                }
            }
            let replaced = if q[best] > q[self.m_trees + worst] { worst } else { 0 };
            self.trees.remove(replaced);
            self.trees.push(candidates.swap_remove(best));
        }
        self.buffer.clear();
    }

    fn score(&self, x: &[f64]) -> f64 {
        if self.trees.is_empty() {
            return 0.5;
        }
        forest_score(self.trees.iter().map(|t| t.path_length(x)).sum(), self.trees.len(), self.window_size)
    }

    fn reset(&mut self) {
        self.rng = Rng::new(self.seed);
        self.buffer.clear();
        self.trees.clear();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buffer.capacity() * 8
            + self.trees.iter().map(|t| t.nodes.capacity() * std::mem::size_of::<IsoNode>()).sum::<usize>()
    }
}

// ---------------------------------------------------------------------------
// Streaming Isolation Forest
// ---------------------------------------------------------------------------

/// Node of a streaming isolation tree. Every node keeps the reservoir slots
/// of the instances below it, so that a subtree can be regrown in place.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum SiNode {
    Leaf {
        slots: Vec<u32>,
    },
    Branch {
        feature: u32,
        split: f64,
        /// Range of `feature` over `slots` when the node was built; the
        /// subtree is regrown as soon as the range of its instances differs.
        lo: f64,
        hi: f64,
        slots: Vec<u32>,
        left: Box<SiNode>,
        right: Box<SiNode>,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SiTree {
    rng: Rng,
    /// The tree's reservoir: `window_size` instances, `d` values each.
    data: Vec<f64>,
    /// Instances seen so far (reservoir sampling).
    seen: u64,
    root: SiNode,
}

fn si_build(data: &[f64], d: usize, slots: Vec<u32>, height: u32, rng: &mut Rng) -> SiNode {
    if height == 0 || slots.len() <= 1 {
        return SiNode::Leaf { slots };
    }
    let Some((feature, split, lo, hi)) = pick_split(data, d, &slots, rng) else {
        return SiNode::Leaf { slots };
    };
    let (l, r): (Vec<u32>, Vec<u32>) = slots.iter().partition(|i| data[**i as usize * d + feature as usize] < split);
    let left = Box::new(si_build(data, d, l, height - 1, rng));
    let right = Box::new(si_build(data, d, r, height - 1, rng));
    SiNode::Branch { feature, split, lo, hi, slots, left, right }
}

fn range_of(data: &[f64], d: usize, slots: &[u32], feature: u32) -> (f64, f64) {
    slots.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| {
        let v = data[*i as usize * d + feature as usize];
        (lo.min(v), hi.max(v))
    })
}

fn drop_slot(slots: &mut Vec<u32>, slot: u32) {
    if let Some(p) = slots.iter().position(|s| *s == slot) {
        slots.swap_remove(p);
    }
}

impl SiTree {
    /// Removes `slot` (whose values are still in `data`) from the path it
    /// follows. Returns true if the caller's node must be regrown because
    /// the leaf below became empty.
    fn remove(node: &mut SiNode, data: &[f64], d: usize, slot: u32, height: u32, rng: &mut Rng) -> bool {
        match node {
            SiNode::Leaf { slots } => {
                drop_slot(slots, slot);
                slots.is_empty()
            }
            SiNode::Branch { feature, split, lo, hi, slots, left, right } => {
                drop_slot(slots, slot);
                // `lo` and `hi` are values of instances below the node (a value outside them
                // regrows it), so the range can only have shrunk if the one removed had one of them.
                let gone = data[slot as usize * d + *feature as usize];
                let mut regrow = (gone <= *lo || gone >= *hi) && {
                    let (now_lo, now_hi) = range_of(data, d, slots, *feature);
                    now_lo > *lo || now_hi < *hi
                };
                if !regrow {
                    let child = if data[slot as usize * d + *feature as usize] < *split { left } else { right };
                    regrow = Self::remove(child, data, d, slot, height - 1, rng);
                }
                if regrow {
                    let slots = std::mem::take(slots);
                    *node = si_build(data, d, slots, height, rng);
                }
                false
            }
        }
    }

    /// Inserts `slot` (already written to `data`). `height` is the height
    /// left below `node` (0 at the deepest level).
    fn insert(node: &mut SiNode, data: &[f64], d: usize, slot: u32, height: u32, rng: &mut Rng) {
        match node {
            SiNode::Leaf { slots } => {
                slots.push(slot);
                if height > 0 {
                    let slots = std::mem::take(slots);
                    *node = si_build(data, d, slots, height, rng);
                }
            }
            SiNode::Branch { feature, split, lo, hi, slots, left, right } => {
                slots.push(slot);
                let v = data[slot as usize * d + *feature as usize];
                if v < *lo || v > *hi {
                    let slots = std::mem::take(slots);
                    *node = si_build(data, d, slots, height, rng);
                } else {
                    let child = if v < *split { left } else { right };
                    Self::insert(child, data, d, slot, height - 1, rng);
                }
            }
        }
    }

    fn learn(&mut self, x: &[f64], height: u32) {
        let d = x.len();
        let k = (self.data.len() / d) as u64;
        // Reservoir sampling: a uniform position in 0..=seen replaces a slot if it is one.
        let i = ((self.seen + 1) as f64 * self.rng.next_f64()) as u64;
        self.seen += 1;
        if i >= k {
            return;
        }
        let slot = i as u32;
        // An empty root leaf (only possible when every stored instance is identical) is kept as a leaf.
        Self::remove(&mut self.root, &self.data, d, slot, height, &mut self.rng);
        self.data[i as usize * d..(i as usize + 1) * d].copy_from_slice(x);
        Self::insert(&mut self.root, &self.data, d, slot, height, &mut self.rng);
    }

    fn path_length(&self, x: &[f64]) -> f64 {
        let (mut node, mut visited) = (&self.root, 1.0);
        loop {
            match node {
                SiNode::Branch { feature, split, left, right, .. } => {
                    node = if x[*feature as usize] < *split { left } else { right };
                    visited += 1.0;
                }
                SiNode::Leaf { slots } => return visited + if slots.len() > 1 { c(slots.len() as f64) } else { 0.0 },
            }
        }
    }

    fn bytes(node: &SiNode) -> usize {
        std::mem::size_of::<SiNode>()
            + match node {
                SiNode::Leaf { slots } => slots.capacity() * 4,
                SiNode::Branch { slots, left, right, .. } => slots.capacity() * 4 + Self::bytes(left) + Self::bytes(right),
            }
    }
}

/// Streaming Isolation Forest (`capymoa.anomaly.StreamingIsolationForest`).
///
/// The first `window_size` instances build every tree (all from the same
/// instances). From then on each tree keeps its own reservoir sample of the
/// stream: instance number `n` replaces a random stored instance with
/// probability `window_size / (n + 1)`, and the tree is repaired by
/// regrowing only the subtree whose range of the split feature changed (or
/// the leaf that received the instance). Being a reservoir, the sample
/// covers the whole stream uniformly: the forest adapts ever more slowly.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamingIsolationForest {
    schema: Arc<Schema>,
    window_size: usize,
    n_trees: usize,
    height: u32,
    seed: u64,
    buffer: Vec<f64>,
    trees: Vec<SiTree>,
    /// Threads of the block route; not saved (see `AnomalyDetector::set_jobs`).
    #[serde(skip)]
    jobs: crate::ensemble::Executor,
}

impl StreamingIsolationForest {
    /// CapyMOA defaults: window 256, 100 trees, height
    /// `ceil(log2(window_size))` (`height = None`).
    pub fn new(schema: Arc<Schema>, window_size: usize, n_trees: usize, height: Option<u32>, seed: u64) -> Result<Self> {
        check(&schema, window_size, n_trees)?;
        let height = height.unwrap_or_else(|| default_height(window_size));
        Ok(Self { schema, window_size, n_trees, height, seed, buffer: Vec::new(), trees: Vec::new(), jobs: Default::default() })
    }

    /// Trees of the current forest (0 until the first window is complete).
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl AnomalyDetector for StreamingIsolationForest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        if !self.trees.is_empty() {
            let height = self.height;
            self.trees.iter_mut().for_each(|t| t.learn(x, height));
            return;
        }
        self.buffer.extend_from_slice(x);
        let d = x.len();
        if self.buffer.len() == self.window_size * d {
            let all: Vec<u32> = (0..self.window_size as u32).collect();
            for t in 0..self.n_trees {
                let mut rng = Rng::derive(self.seed, t as u64);
                let root = si_build(&self.buffer, d, all.clone(), self.height, &mut rng);
                self.trees.push(SiTree { rng, data: self.buffer.clone(), seen: self.window_size as u64, root });
            }
            self.buffer = Vec::new();
        }
    }

    fn score(&self, x: &[f64]) -> f64 {
        if self.trees.is_empty() {
            return 0.5;
        }
        forest_score(self.trees.iter().map(|t| t.path_length(x)).sum(), self.trees.len(), self.window_size)
    }

    /// Once the trees exist, tree by tree: they do not depend on each other,
    /// and each row still adds its trees in the same order.
    fn score_then_learn_rows(&mut self, rows: &[f64], n_features: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows.len() / n_features);
        let mut rest = rows;
        while self.trees.is_empty() && !rest.is_empty() {
            let (x, tail) = rest.split_at(n_features);
            out.push(self.score_then_learn(x));
            rest = tail;
        }
        let height = self.height;
        for block in rest.chunks(crate::anomaly::FOREST_ROWS * n_features) {
            let paths = self.jobs.sum_per_row(&mut self.trees, block.len() / n_features, |tree, buf| {
                for (path, x) in buf.iter_mut().zip(block.chunks_exact(n_features)) {
                    *path = tree.path_length(x);
                    tree.learn(x, height);
                }
            });
            out.extend(paths.into_iter().map(|path| forest_score(path, self.n_trees, self.window_size)));
        }
        out
    }

    fn set_jobs(&mut self, n_jobs: usize) -> Result<()> {
        self.jobs = crate::ensemble::Executor::new(n_jobs)?;
        Ok(())
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.trees.clear();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buffer.capacity() * 8
            + self.trees.iter().map(|t| t.data.capacity() * 8 + SiTree::bytes(&t.root)).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn normaliser_by_hand() {
        // c(2) = 2 (ln 1 + gamma) - 2 * 1 / 2 = 2 gamma - 1.
        assert!((c(2.0) - (2.0 * 0.5772156649 - 1.0)).abs() < 1e-15);
        // c(256) = 2 (ln 255 + gamma) - 2 * 255 / 256.
        assert!((c(256.0) - (2.0 * (255f64.ln() + 0.5772156649) - 510.0 / 256.0)).abs() < 1e-12);
    }

    #[test]
    fn rejects_bad_parameters() {
        assert!(StreamingIsolationForest::new(schema(2), 1, 10, None, 1).is_err());
        assert!(StreamingIsolationForest::new(schema(2), 16, 0, None, 1).is_err());
        assert!(IForestAsd::new(schema(2), 64, 10, 65, None, 1).is_err());
        assert!(IForestAsd::new(schema(2), 64, 10, 1, None, 1).is_err());
        assert!(AdaptiveIsolationForest::new(schema(2), 64, 10, None, 0, 0.5, 1).is_err());
        assert!(AdaptiveIsolationForest::new(schema(2), 64, 10, None, 3, 1.5, 1).is_err());
    }

    /// Four points on a line, one feature: whatever the random splits, the
    /// tree isolates every point; the path of the leftmost point visits
    /// between 2 nodes (isolated at the root) and 4.
    #[test]
    fn static_tree_by_hand() {
        let data = [0.0, 1.0, 2.0, 3.0];
        for seed in 0..50 {
            let t = IsoTree::build(&data, 1, vec![0, 1, 2, 3], 10, &mut Rng::new(seed));
            assert_eq!(t.nodes.len(), 7, "4 leaves and 3 branches");
            assert_eq!(t.max_mass, 1);
            let p = t.path_length(&[0.0]);
            assert!((2.0..=4.0).contains(&p) && p.fract() == 0.0, "{p}");
        }
        // Height 0: a single leaf of mass 4; path = 1 + c(4).
        let t = IsoTree::build(&data, 1, vec![0, 1, 2, 3], 0, &mut Rng::new(1));
        assert_eq!((t.nodes.len(), t.max_mass), (1, 4));
        assert_eq!(t.path_length(&[9.0]), 1.0 + c(4.0));
        // Identical points cannot be split.
        let t = IsoTree::build(&[5.0; 6], 2, vec![0, 1, 2], 4, &mut Rng::new(1));
        assert_eq!((t.nodes.len(), t.max_mass), (1, 3));
    }

    fn check_tree(node: &SiNode, data: &[f64], d: usize, height: u32) -> Vec<u32> {
        match node {
            SiNode::Leaf { slots } => {
                assert!(!slots.is_empty());
                if slots.len() > 1 && height > 0 {
                    // Several points above the deepest level only if they are identical.
                    for s in slots {
                        assert_eq!(data[*s as usize * d..][..d], data[slots[0] as usize * d..][..d]);
                    }
                }
                slots.clone()
            }
            SiNode::Branch { feature, split, lo, hi, slots, left, right } => {
                assert!(height > 0);
                assert_eq!(range_of(data, d, slots, *feature), (*lo, *hi), "stored range is the real one");
                let (l, r) = (check_tree(left, data, d, height - 1), check_tree(right, data, d, height - 1));
                assert!(l.iter().all(|s| data[*s as usize * d + *feature as usize] < *split));
                assert!(r.iter().all(|s| data[*s as usize * d + *feature as usize] >= *split));
                let mut below: Vec<u32> = l.into_iter().chain(r).collect();
                let mut here = slots.clone();
                below.sort_unstable();
                here.sort_unstable();
                assert_eq!(below, here);
                here
            }
        }
    }

    /// After many replacements every tree is still a valid isolation tree of
    /// exactly its reservoir.
    #[test]
    fn streaming_tree_stays_consistent() {
        let mut m = StreamingIsolationForest::new(schema(3), 32, 5, None, 7).unwrap();
        let mut r = Rng::new(3);
        for i in 0..3000 {
            // Some repeated instances to exercise leaves with several identical points.
            let x = if i % 7 == 0 { [0.5, 0.5, 0.5] } else { [r.next_f64(), r.next_f64(), r.next_f64()] };
            m.learn(&x);
            if i >= 31 && i % 50 == 0 {
                for t in &m.trees {
                    let slots = check_tree(&t.root, &t.data, 3, m.height);
                    assert_eq!(slots.len(), 32);
                }
            }
        }
        assert_eq!(m.trees[0].seen, 3000);
        assert_eq!(m.height, 5);
    }

    #[test]
    fn warm_up_scores() {
        let mut a = StreamingIsolationForest::new(schema(2), 16, 5, None, 1).unwrap();
        let mut b = IForestAsd::new(schema(2), 16, 5, 8, None, 1).unwrap();
        let mut c = AdaptiveIsolationForest::new(schema(2), 16, 5, None, 3, 0.5, 1).unwrap();
        let mut r = Rng::new(1);
        for i in 0..40 {
            let x = [r.next_f64(), r.next_f64()];
            for m in [&mut a as &mut dyn AnomalyDetector, &mut b, &mut c] {
                assert_eq!(m.score(&x) == 0.5, i < 16, "instance {i}");
                m.learn(&x);
            }
        }
        // 40 instances = 2 full windows: 5 initial trees, then one replaced (still 5).
        assert_eq!((a.n_trees(), b.n_trees(), c.n_trees()), (5, 5, 5));
        a.reset();
        b.reset();
        c.reset();
        assert_eq!((a.score(&[0.1, 0.1]), b.score(&[0.1, 0.1]), c.score(&[0.1, 0.1])), (0.5, 0.5, 0.5));
    }

    /// Measured AUC over seeds 1-5 (default parameters, warm-up not counted):
    /// streaming 0.995-0.999, ASD 0.996-1.000, adaptive 0.996-0.998.
    #[test]
    fn separate_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut sif = StreamingIsolationForest::new(schema(3), 256, 100, None, seed).unwrap();
            let mut asd = IForestAsd::new(schema(3), 2048, 100, 256, None, seed).unwrap();
            let mut aif = AdaptiveIsolationForest::new(schema(3), 256, 100, None, 10, 0.5, seed).unwrap();
            let (a, b, c) = (auc_on_cluster(&mut sif, seed, 256), auc_on_cluster(&mut asd, seed, 2048), auc_on_cluster(&mut aif, seed, 256));
            println!("seed {seed}: sif {a:.4} asd {b:.4} aif {c:.4}");
            assert!(a > 0.99 && b > 0.99 && c > 0.99, "seed {seed}: {a} {b} {c}");
        }
    }
}
