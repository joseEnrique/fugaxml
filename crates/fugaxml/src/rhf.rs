//! StreamRHF: streaming Random Histogram Forest (Nesic, Putina, Bahri, Huet,
//! Navarro, Rossi & Sozio, AICCSA 2022).
//!
//! Port of CapyMOA's own Python implementation
//! (`capymoa/anomaly/_stream_rhf.py`, BSD-3-Clause). The random draws come
//! from this crate's generator, so results agree with CapyMOA in
//! distribution, not value by value. Two defects of that implementation are
//! not reproduced: CapyMOA recomputes the kurtosis of a branch from the new
//! instance alone (which always selects the last feature), and inserts the
//! instance that completes a window twice.

use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RhNode {
    height: u32,
    /// Position in the complete binary tree (root 1, children `2i`, `2i + 1`): selects the node's random numbers.
    id: u32,
    /// Leaf: the instances it holds (flat). Empty in a branch.
    data: Vec<f64>,
    split: Option<RhSplit>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RhSplit {
    feature: u32,
    value: f64,
    left: Box<RhNode>,
    right: Box<RhNode>,
}

/// `ln(kurtosis + 1)` of every feature of `rows`, with CapyMOA's
/// regularisation: `m4 / (variance + 1e-10)^2`.
fn log_kurtosis(rows: &[f64], d: usize) -> Vec<f64> {
    let n = (rows.len() / d) as f64;
    (0..d)
        .map(|f| {
            if n == 0.0 {
                return 0.0;
            }
            let mean = rows.iter().skip(f).step_by(d).sum::<f64>() / n;
            let (mut m2, mut m4) = (0.0, 0.0);
            for v in rows.iter().skip(f).step_by(d) {
                let sq = (v - mean) * (v - mean);
                m2 += sq;
                m4 += sq * sq;
            }
            ((m4 / n) / ((m2 / n + 1e-10) * (m2 / n + 1e-10)) + 1.0).ln()
        })
        .collect()
}

/// Feature drawn with probability proportional to its log-kurtosis, using
/// the node's fixed uniform number `u`.
fn choose_feature(kurt: &[f64], u: f64) -> u32 {
    let r = u * kurt.iter().sum::<f64>();
    let mut cumulative = 0.0;
    for (i, k) in kurt.iter().enumerate() {
        cumulative += k;
        if cumulative > r {
            return i as u32;
        }
    }
    (kurt.len() - 1) as u32
}

/// Per-node random numbers of one tree: (feature draw, split draw).
type Draws = [(f64, f64)];

fn build(rows: Vec<f64>, d: usize, height: u32, max_height: u32, draws: &Draws, id: u32) -> RhNode {
    let n = rows.len() / d;
    if height == max_height || n <= 1 {
        return RhNode { height, id, data: rows, split: None };
    }
    let (u_feature, u_split) = draws[id as usize];
    let feature = choose_feature(&log_kurtosis(&rows, d), u_feature);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in rows.iter().skip(feature as usize).step_by(d) {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let value = lo + (hi - lo) * u_split;
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for row in rows.chunks_exact(d) {
        if row[feature as usize] <= value { &mut l } else { &mut r }.extend_from_slice(row);
    }
    drop(rows);
    let left = Box::new(build(l, d, height + 1, max_height, draws, 2 * id));
    let right = Box::new(build(r, d, height + 1, max_height, draws, 2 * id + 1));
    RhNode { height, id, data: Vec::new(), split: Some(RhSplit { feature, value, left, right }) }
}

fn collect(node: &RhNode, out: &mut Vec<f64>) {
    out.extend_from_slice(&node.data);
    if let Some(s) = &node.split {
        collect(&s.left, out);
        collect(&s.right, out);
    }
}

fn insert(node: &mut RhNode, x: &[f64], max_height: u32, draws: &Draws) {
    let d = x.len();
    if node.split.is_none() {
        node.data.extend_from_slice(x);
        if node.height < max_height {
            let rows = std::mem::take(&mut node.data);
            *node = build(rows, d, node.height, max_height, draws, node.id);
        }
        return;
    }
    let mut rows = Vec::new();
    collect(node, &mut rows);
    rows.extend_from_slice(x);
    let feature = choose_feature(&log_kurtosis(&rows, d), draws[node.id as usize].0);
    let split = node.split.as_mut().expect("branch");
    if split.feature != feature {
        *node = build(rows, d, node.height, max_height, draws, node.id);
    } else if x[feature as usize] <= split.value {
        insert(&mut split.left, x, max_height, draws);
    } else {
        insert(&mut split.right, x, max_height, draws);
    }
}

fn leaf_size(mut node: &RhNode, x: &[f64]) -> usize {
    while let Some(s) = &node.split {
        node = if x[s.feature as usize] <= s.value { &s.left } else { &s.right };
    }
    node.data.len() / x.len()
}

/// The information content of the leaf `x` falls in, scaled to `[0, 1]`.
fn leaf_score(tree: &RhNode, x: &[f64], total: f64) -> f64 {
    let min = (total / (total + 1e-10 * total)).ln();
    let max = (total / (1.0 + 1e-10 * total)).ln();
    let size = leaf_size(tree, x) as f64;
    if size == 0.0 {
        1.0
    } else if size == total {
        0.0
    } else {
        ((1.0 / (size / total + 1e-10)).ln() - min) / (max - min + 1e-10)
    }
}

fn count(node: &RhNode) -> usize {
    1 + node.split.as_ref().map_or(0, |s| count(&s.left) + count(&s.right))
}

/// StreamRHF (`capymoa.anomaly.StreamRHF`).
///
/// Each tree of height at most `max_height` splits a node on a feature
/// drawn with probability proportional to the logarithm of its kurtosis
/// (plus one), at a uniform value in the feature's range. The random
/// numbers of each node are fixed per tree, so inserting an instance only
/// changes a split when the kurtoses change enough to select another
/// feature; then the subtree is rebuilt. Every `window_size` instances the
/// forest is rebuilt from the last window (the reference window) and then
/// grows with the instances of the current one.
///
/// The score is the information content of the leaf the instance falls in,
/// `ln(1 / P)` with `P = leaf size / (2 * window_size)`, scaled to `[0, 1]`
/// and averaged over the trees: higher = more anomalous; an empty leaf
/// scores 1.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamRhf {
    schema: Arc<Schema>,
    max_height: u32,
    window_size: usize,
    seed: u64,
    /// Per tree, the random numbers of each node position.
    draws: Vec<Vec<(f64, f64)>>,
    trees: Vec<RhNode>,
    current: Vec<f64>,
    /// Threads of the block route; not saved (see `AnomalyDetector::set_jobs`).
    #[serde(skip)]
    jobs: crate::ensemble::Executor,
}

impl StreamRhf {
    /// CapyMOA defaults: height 5, 100 trees, window 20.
    pub fn new(schema: Arc<Schema>, max_height: u32, n_trees: usize, window_size: usize, seed: u64) -> Result<Self> {
        if n_trees == 0 || window_size == 0 {
            return Err(Error::InvalidConfig("n_trees and window_size must be >= 1".into()));
        }
        if max_height > 20 {
            return Err(Error::InvalidConfig(format!("max_height must be <= 20, got {max_height}")));
        }
        if schema.n_features() == 0 {
            return Err(Error::InvalidConfig("at least one feature is required".into()));
        }
        let mut s = Self { schema, max_height, window_size, seed, draws: vec![Vec::new(); n_trees], trees: Vec::new(), current: Vec::new(), jobs: Default::default() };
        AnomalyDetector::reset(&mut s);
        Ok(s)
    }

    /// Number of trees in the forest.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Total number of nodes over all trees.
    pub fn n_nodes(&self) -> usize {
        self.trees.iter().map(count).sum()
    }
}

impl AnomalyDetector for StreamRhf {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        let d = x.len();
        self.current.extend_from_slice(x);
        let mut rebuilt = false;
        if self.current.len() >= self.window_size * d {
            let reference = std::mem::take(&mut self.current);
            for (tree, draws) in self.trees.iter_mut().zip(&self.draws) {
                *tree = build(reference.clone(), d, 0, self.max_height, draws, 1);
            }
            rebuilt = true;
        }
        if !rebuilt {
            for (tree, draws) in self.trees.iter_mut().zip(&self.draws) {
                insert(tree, x, self.max_height, draws);
            }
        }
    }

    fn score(&self, x: &[f64]) -> f64 {
        let total = 2.0 * self.window_size as f64;
        let sum: f64 = self.trees.iter().map(|t| leaf_score(t, x, total)).sum();
        sum / self.trees.len() as f64
    }

    /// Tree by tree: each one scores and takes in the rows of a block, with
    /// the same window ends as row by row.
    fn score_then_learn_rows(&mut self, rows: &[f64], d: usize) -> Vec<f64> {
        let (window, max_height, total, trees) = (self.window_size, self.max_height, 2.0 * self.window_size as f64, self.trees.len() as f64);
        let mut out = Vec::with_capacity(rows.len() / d);
        for block in rows.chunks(crate::anomaly::FOREST_ROWS * d) {
            // The rows since the last rebuild, then the block.
            let before = self.current.len() / d;
            let mut stream = std::mem::take(&mut self.current);
            stream.extend_from_slice(block);
            let n = block.len() / d;
            let mut members: Vec<(&mut RhNode, &Vec<(f64, f64)>)> = self.trees.iter_mut().zip(&self.draws).collect();
            let sums = self.jobs.sum_per_row(&mut members, n, |(tree, draws), buf| {
                let mut start = 0; // the first row not yet in a reference window
                for (i, value) in buf.iter_mut().enumerate() {
                    let at = before + i;
                    let x = &stream[at * d..(at + 1) * d];
                    *value = leaf_score(tree, x, total);
                    if at + 1 - start >= window {
                        **tree = build(stream[start * d..(at + 1) * d].to_vec(), d, 0, max_height, draws, 1);
                        start = at + 1;
                    } else {
                        insert(tree, x, max_height, draws);
                    }
                }
            });
            out.extend(sums.into_iter().map(|sum| sum / trees));
            self.current = stream[(before + n) / window * window * d..].to_vec();
        }
        out
    }

    fn set_jobs(&mut self, n_jobs: usize) -> Result<()> {
        self.jobs = crate::ensemble::Executor::new(n_jobs)?;
        Ok(())
    }


    fn reset(&mut self) {
        // Like CapyMOA, each node position gets a seed below 10 000 that fixes its two random numbers.
        let mut rng = Rng::new(self.seed);
        let positions = 1usize << (self.max_height + 1);
        for draws in &mut self.draws {
            *draws = (0..positions)
                .map(|_| {
                    let mut node = Rng::new(rng.below(10_000) as u64);
                    (node.next_f64(), node.next_f64())
                })
                .collect();
        }
        self.trees = (0..self.draws.len()).map(|_| RhNode { height: 0, id: 1, data: Vec::new(), split: None }).collect();
        self.current.clear();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.draws.iter().map(|d| d.capacity() * 16).sum::<usize>()
            + self.n_nodes() * std::mem::size_of::<RhNode>()
            + (self.trees.len() * 2 * self.window_size + self.window_size) * self.schema.n_features() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn rejects_bad_parameters() {
        assert!(StreamRhf::new(schema(2), 5, 0, 20, 1).is_err());
        assert!(StreamRhf::new(schema(2), 5, 10, 0, 1).is_err());
        assert!(StreamRhf::new(schema(2), 21, 10, 20, 1).is_err());
    }

    #[test]
    fn kurtosis_by_hand() {
        // Feature 0: values 0, 0, 0, 4: mean 1, m2 = (1+1+1+9)/4 = 3, m4 = (1+1+1+81)/4 = 21: kurtosis 21/9.
        // Feature 1: constant: m4 = 0, kurtosis 0, ln(1) = 0.
        let k = log_kurtosis(&[0.0, 7.0, 0.0, 7.0, 0.0, 7.0, 4.0, 7.0], 2);
        assert!((k[0] - (21.0f64 / 9.0 + 1.0).ln()).abs() < 1e-9, "{k:?}");
        assert_eq!(k[1], 0.0);
        // Proportional choice with the node's number u: cumulative weights 1, 3, 6.
        let w = [1.0, 2.0, 3.0];
        assert_eq!((choose_feature(&w, 0.0), choose_feature(&w, 0.2), choose_feature(&w, 0.4), choose_feature(&w, 0.99)), (0, 1, 1, 2));
        // All-zero weights select the last feature (what CapyMOA's insertion always gets).
        assert_eq!(choose_feature(&[0.0, 0.0, 0.0], 0.3), 2);
        assert_eq!(log_kurtosis(&[0.3, 0.9], 2), vec![0.0, 0.0]);
    }

    fn check(node: &RhNode, d: usize, max_height: u32) -> usize {
        match &node.split {
            None => node.data.len() / d,
            Some(s) => {
                assert!(node.data.is_empty() && node.height < max_height);
                assert_eq!((s.left.id, s.right.id, s.left.height), (2 * node.id, 2 * node.id + 1, node.height + 1));
                let (mut l, mut r) = (Vec::new(), Vec::new());
                collect(&s.left, &mut l);
                collect(&s.right, &mut r);
                assert!(l.chunks_exact(d).all(|row| row[s.feature as usize] <= s.value));
                assert!(r.chunks_exact(d).all(|row| row[s.feature as usize] > s.value));
                check(&s.left, d, max_height) + check(&s.right, d, max_height)
            }
        }
    }

    /// Trees hold the reference window plus the current one, and stay valid.
    #[test]
    fn trees_hold_reference_and_current_windows() {
        {
            let mut m = StreamRhf::new(schema(3), 4, 6, 10, 2).unwrap();
            let mut r = Rng::new(8);
            assert_eq!(m.score(&[0.5, 0.5, 0.5]), 1.0, "empty trees: every leaf is empty");
            for i in 1..=95usize {
                m.learn(&[r.next_f64(), r.next_f64(), r.next_f64()]);
                let expected = if i < 10 { i } else { 10 + i % 10 };
                for t in &m.trees {
                    assert_eq!(check(t, 3, 4), expected, "after {i} instances");
                }
            }
            let s = m.score(&[0.5, 0.5, 0.5]);
            assert!((0.0..=1.0).contains(&s));
        }
    }

    /// Right after a rebuild (no insertion yet) the trees equal a batch build.
    #[test]
    fn modes_agree_right_after_a_rebuild() {
        let mut a = StreamRhf::new(schema(2), 5, 8, 20, 4).unwrap();
        let mut r = Rng::new(1);
        let xs: Vec<[f64; 2]> = (0..20).map(|_| [r.next_f64(), r.gaussian()]).collect();
        xs.iter().for_each(|x| a.learn(x));
        // A batch build from the same 20 instances with the same draws.
        let rows: Vec<f64> = xs.iter().flatten().copied().collect();
        for (t, draws) in a.trees.iter().zip(&a.draws) {
            let batch = build(rows.clone(), 2, 0, 5, draws, 1);
            assert_eq!(format!("{t:?}"), format!("{batch:?}"));
        }
        // Score by hand for one tree: leaf of size k out of 40 -> ln(40 / k) / ln(40), up to the 1e-10 terms.
        let one = StreamRhf { trees: vec![a.trees[0].clone()], draws: vec![a.draws[0].clone()], ..a.clone() };
        let k = leaf_size(&one.trees[0], &xs[0]) as f64;
        assert!(k >= 1.0);
        assert!((one.score(&xs[0]) - (40.0 / k).ln() / 40f64.ln()).abs() < 1e-7);
    }

    /// Measured AUC over seeds 1-5 (25 trees, first window not counted): 0.944-0.960.
    #[test]
    fn separates_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut m = StreamRhf::new(schema(3), 5, 25, 20, seed).unwrap();
            let a = auc_on_cluster(&mut m, seed, 20);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.92, "seed {seed}: auc {a}");
        }
    }
}
