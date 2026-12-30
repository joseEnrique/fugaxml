//! Online Isolation Forest (Leveni, Cassales, Pfahringer, Bifet & Boracchi,
//! ICML 2024).
//!
//! Port of CapyMOA's own Python implementation
//! (`capymoa/anomaly/_online_isolation_forest.py`, BSD-3-Clause), one
//! instance at a time. The random draws are the same kind and in the same
//! order as there, but from this crate's generator, so results agree with
//! CapyMOA in distribution, not value by value.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Split {
    feature: u32,
    /// `branching_factor - 1` sorted split values.
    values: Vec<f64>,
    children: Vec<Node>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Node {
    /// Instances counted in this node. It can become negative in a leaf:
    /// when a leaf splits its children are filled with synthetic points, so
    /// their counts need not match the real points that are later forgotten.
    data_size: i64,
    depth: u32,
    min: Vec<f64>,
    max: Vec<f64>,
    split: Option<Split>,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Params {
    max_leaf_samples: u32,
    adaptive: bool,
    subsample: f64,
    branching_factor: u32,
}

impl Params {
    /// Expected depth still to go below a node holding `n` instances.
    fn random_path_length(&self, n: f64) -> f64 {
        let m = self.max_leaf_samples as f64;
        if n < m {
            0.0
        } else {
            (n / m).ln() / (2.0 * self.branching_factor as f64).ln()
        }
    }

    /// Number of instances a node at `depth` needs before it splits.
    fn split_threshold(&self, depth: u32) -> f64 {
        let multiplier = if self.adaptive { 2f64.powi(depth as i32) } else { 1.0 };
        self.max_leaf_samples as f64 * multiplier
    }
}

impl Split {
    /// Child that `x` falls into: the number of split values `<= x[feature]`.
    #[inline]
    fn child(&self, x: &[f64]) -> usize {
        let v = x[self.feature as usize];
        self.values.iter().take_while(|s| **s <= v).count()
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Tree {
    rng: Rng,
    data_size: i64,
    depth_limit: f64,
    root: Option<Node>,
}

impl Tree {
    fn learn(&mut self, x: &[f64], p: &Params) {
        if self.rng.next_f64() >= p.subsample {
            return;
        }
        self.data_size += 1;
        self.depth_limit = p.random_path_length(self.data_size as f64);
        match &mut self.root {
            None => self.root = Some(build(x.to_vec(), x.len(), 0, self.depth_limit, p, &mut self.rng)),
            Some(root) => learn_rec(root, x, self.depth_limit, p, &mut self.rng),
        }
    }

    fn unlearn(&mut self, x: &[f64], p: &Params) {
        if self.rng.next_f64() >= p.subsample {
            return;
        }
        self.data_size -= 1;
        self.depth_limit = p.random_path_length(self.data_size as f64);
        if let Some(root) = &mut self.root {
            unlearn_rec(root, x, p);
        }
    }

    fn depth(&self, x: &[f64], p: &Params) -> f64 {
        let Some(mut node) = self.root.as_ref() else { return 0.0 };
        while let Some(s) = &node.split {
            node = &s.children[s.child(x)];
        }
        node.depth as f64 + p.random_path_length(node.data_size as f64)
    }
}

fn bounds(rows: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut min, mut max) = (vec![f64::INFINITY; d], vec![f64::NEG_INFINITY; d]);
    for row in rows.chunks_exact(d) {
        for f in 0..d {
            min[f] = min[f].min(row[f]);
            max[f] = max[f].max(row[f]);
        }
    }
    (min, max)
}

/// Builds a subtree from `rows` (flat, `d` values per row).
fn build(rows: Vec<f64>, d: usize, depth: u32, depth_limit: f64, p: &Params, rng: &mut Rng) -> Node {
    let n = rows.len() / d;
    let (min, max) = bounds(&rows, d);
    if (n as f64) < p.split_threshold(depth) || depth as f64 >= depth_limit {
        return Node { data_size: n as i64, depth, min, max, split: None };
    }
    let feature = rng.below(d as u32);
    let (lo, hi) = (min[feature as usize], max[feature as usize]);
    let mut values: Vec<f64> = (1..p.branching_factor).map(|_| lo + (hi - lo) * rng.next_f64()).collect();
    values.sort_by(f64::total_cmp);
    let mut split = Split { feature, values, children: Vec::new() };
    let mut parts = vec![Vec::new(); p.branching_factor as usize];
    for row in rows.chunks_exact(d) {
        parts[split.child(row)].extend_from_slice(row);
    }
    drop(rows);
    split.children = parts.into_iter().map(|part| build(part, d, depth + 1, depth_limit, p, rng)).collect();
    Node { data_size: n as i64, depth, min, max, split: Some(split) }
}

fn learn_rec(node: &mut Node, x: &[f64], depth_limit: f64, p: &Params, rng: &mut Rng) {
    node.data_size += 1;
    for f in 0..x.len() {
        node.min[f] = node.min[f].min(x[f]);
        node.max[f] = node.max[f].max(x[f]);
    }
    match &mut node.split {
        Some(s) => {
            let c = s.child(x);
            learn_rec(&mut s.children[c], x, depth_limit, p, rng);
        }
        None => {
            if node.data_size as f64 >= p.split_threshold(node.depth) && (node.depth as f64) < depth_limit {
                // The leaf does not keep its points: it splits on points drawn
                // uniformly from the bounding box of what it has seen.
                let d = x.len();
                let mut rows = Vec::with_capacity(node.data_size as usize * d);
                for _ in 0..node.data_size {
                    for f in 0..d {
                        rows.push(node.min[f] + (node.max[f] - node.min[f]) * rng.next_f64());
                    }
                }
                *node = build(rows, d, node.depth, depth_limit, p, rng);
            }
        }
    }
}

fn hull_of_children(node: &mut Node) {
    let Some(s) = &node.split else { return };
    for f in 0..node.min.len() {
        node.min[f] = s.children.iter().map(|c| c.min[f]).fold(f64::INFINITY, f64::min);
        node.max[f] = s.children.iter().map(|c| c.max[f]).fold(f64::NEG_INFINITY, f64::max);
    }
}

fn unlearn_rec(node: &mut Node, x: &[f64], p: &Params) {
    node.data_size -= 1;
    if node.split.is_none() {
        return;
    }
    if (node.data_size as f64) < p.split_threshold(node.depth) {
        unbuild(node);
    } else {
        let s = node.split.as_mut().expect("checked above");
        let c = s.child(x);
        unlearn_rec(&mut s.children[c], x, p);
        hull_of_children(node);
    }
}

/// Collapses a subtree into a leaf whose box is the hull of its leaves.
fn unbuild(node: &mut Node) {
    if let Some(s) = &mut node.split {
        s.children.iter_mut().for_each(unbuild);
        hull_of_children(node);
        node.split = None;
    }
}

fn count_nodes(node: &Node) -> usize {
    1 + node.split.as_ref().map_or(0, |s| s.children.iter().map(count_nodes).sum())
}

/// Online Isolation Forest (`capymoa.anomaly.OnlineIsolationForest`).
///
/// Each tree is a multi-resolution histogram: a leaf counts the instances
/// that fall in it and keeps their bounding box; when it has seen enough
/// (`max_leaf_samples`, times `2^depth` with the adaptive criterion) it
/// splits at a random point of a random feature of that box. Instances
/// leaving the sliding window are subtracted and under-populated branches
/// collapse back into leaves. The score is `2^(-mean depth / normaliser)`:
/// in `(0, 1]`, higher for instances that end in shallow, sparse leaves. It
/// is 1.0 until the trees have their first split.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OnlineIsolationForest {
    schema: Arc<Schema>,
    params: Params,
    /// 0 = no forgetting.
    window_size: usize,
    seed: u64,
    trees: Vec<Tree>,
    window: VecDeque<f64>,
    data_size: usize,
    normalization: f64,
}

impl OnlineIsolationForest {
    /// CapyMOA defaults: 32 trees, 32 samples per leaf, adaptive growth,
    /// subsample 1.0, window 2048, branching factor 2.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        schema: Arc<Schema>,
        n_trees: usize,
        max_leaf_samples: u32,
        adaptive: bool,
        subsample: f64,
        window_size: usize,
        branching_factor: u32,
        seed: u64,
    ) -> Result<Self> {
        if n_trees == 0 || max_leaf_samples == 0 || branching_factor < 2 {
            return Err(Error::InvalidConfig("n_trees and max_leaf_samples must be >= 1 and branching_factor >= 2".into()));
        }
        if !(subsample > 0.0 && subsample <= 1.0) {
            return Err(Error::InvalidConfig(format!("subsample must be in (0, 1], got {subsample}")));
        }
        if schema.n_features() == 0 {
            return Err(Error::InvalidConfig("at least one feature is required".into()));
        }
        let mut s = Self {
            schema,
            params: Params { max_leaf_samples, adaptive, subsample, branching_factor },
            window_size,
            seed,
            trees: vec![Tree { rng: Rng::new(0), data_size: 0, depth_limit: 0.0, root: None }; n_trees],
            window: VecDeque::new(),
            data_size: 0,
            normalization: 0.0,
        };
        AnomalyDetector::reset(&mut s);
        Ok(s)
    }

    /// Number of trees in the forest.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Total number of nodes over all trees.
    pub fn n_nodes(&self) -> usize {
        self.trees.iter().filter_map(|t| t.root.as_ref()).map(count_nodes).sum()
    }
}

impl AnomalyDetector for OnlineIsolationForest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        let p = self.params;
        self.data_size += 1;
        for t in &mut self.trees {
            t.learn(x, &p);
        }
        if self.window_size > 0 {
            self.window.extend(x.iter().copied());
            if self.data_size > self.window_size {
                let old: Vec<f64> = self.window.drain(..x.len()).collect();
                self.data_size = self.window_size;
                for t in &mut self.trees {
                    t.unlearn(&old, &p);
                }
            }
        }
        self.normalization = p.random_path_length(self.data_size as f64 * p.subsample);
    }

    fn score(&self, x: &[f64]) -> f64 {
        let mean = self.trees.iter().map(|t| t.depth(x, &self.params)).sum::<f64>() / self.trees.len() as f64;
        2f64.powf(-mean / (self.normalization + f64::EPSILON))
    }

    fn reset(&mut self) {
        let seed = self.seed;
        for (i, t) in self.trees.iter_mut().enumerate() {
            *t = Tree { rng: Rng::derive(seed, i as u64), data_size: 0, depth_limit: 0.0, root: None };
        }
        self.window.clear();
        self.data_size = 0;
        self.normalization = 0.0;
    }

    fn model_bytes(&self) -> usize {
        let per_node = std::mem::size_of::<Node>() + 2 * self.schema.n_features() * 8 + std::mem::size_of::<Split>();
        std::mem::size_of::<Self>() + self.n_nodes() * per_node + self.window.capacity() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn rejects_bad_parameters() {
        assert!(OnlineIsolationForest::new(schema(2), 0, 32, true, 1.0, 2048, 2, 1).is_err());
        assert!(OnlineIsolationForest::new(schema(2), 32, 0, true, 1.0, 2048, 2, 1).is_err());
        assert!(OnlineIsolationForest::new(schema(2), 32, 32, true, 0.0, 2048, 2, 1).is_err());
        assert!(OnlineIsolationForest::new(schema(2), 32, 32, true, 1.0, 2048, 1, 1).is_err());
    }

    /// Hand-checked start: nothing splits before 33 instances, so the score
    /// is exactly 1; from then on the normaliser is ln(n / 32) / ln 4.
    #[test]
    fn first_instances_by_hand() {
        let mut m = OnlineIsolationForest::new(schema(2), 4, 32, true, 1.0, 2048, 2, 1).unwrap();
        let mut r = Rng::new(5);
        for i in 0..40 {
            let x = [r.next_f64(), r.next_f64()];
            if i <= 32 {
                assert_eq!(m.score(&x), 1.0, "instance {i}");
                assert_eq!(m.n_nodes(), i.min(1) * 4);
            }
            m.learn(&x);
        }
        // 33rd instance: every root (depth 0, 33 >= 32 instances, depth limit > 0) has split in two.
        assert_eq!(m.n_nodes(), 4 * 3);
        assert!((m.normalization - (40f64 / 32.0).ln() / 4f64.ln()).abs() < 1e-15);
        let s = m.score(&[0.5, 0.5]);
        assert!(s > 0.0 && s < 1.0);
    }

    /// With a window, forgetting brings the counts back: after the window
    /// has slid over a second, distant cluster the first one looks anomalous.
    #[test]
    fn forgets_what_left_the_window() {
        let mut m = OnlineIsolationForest::new(schema(2), 32, 32, true, 1.0, 512, 2, 3).unwrap();
        let mut r = Rng::new(9);
        let mut point = |c: f64| [c + 0.02 * r.gaussian(), c + 0.02 * r.gaussian()];
        for _ in 0..2000 {
            let x = point(0.2);
            m.learn(&x);
        }
        let before = m.score(&[0.2, 0.2]);
        for _ in 0..2000 {
            let x = point(0.8);
            m.learn(&x);
        }
        let (old, new) = (m.score(&[0.2, 0.2]), m.score(&[0.8, 0.8]));
        println!("before {before:.3} old {old:.3} new {new:.3}");
        assert!(old > new + 0.05 && old > before + 0.05, "before {before} old {old} new {new}");
        assert_eq!(m.data_size, 512);
        assert_eq!(m.trees[0].data_size, 512);
    }

    /// Measured AUC over seeds 1-5 (default parameters, first 300 instances not counted): 0.986-0.997.
    #[test]
    fn separates_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut m = OnlineIsolationForest::new(schema(3), 32, 32, true, 1.0, 2048, 2, seed).unwrap();
            let a = auc_on_cluster(&mut m, seed, 300);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.97, "seed {seed}: auc {a}");
        }
    }
}
