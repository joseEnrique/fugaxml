//! Robust Random Cut Forest (Guha, Mishra, Roy & Schrijvers, ICML 2016).
//!
//! Port of CapyMOA's own Python implementation
//! (`capymoa/anomaly/_robust_random_cut_forest.py`, BSD-3-Clause, itself
//! adapted from the MIT-licensed `rrcf` package). The random draws come from
//! this crate's generator, so results agree with CapyMOA in distribution,
//! not value by value.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RcNode {
    parent: u32,
    /// `NONE` in a leaf.
    left: u32,
    right: u32,
    feature: u32,
    split: f64,
    /// Points below the node; in a leaf, the number of identical points it stands for.
    mass: u32,
}

/// One random cut tree over the last `tree_size` points. Nodes live in an
/// arena; node `i` owns `lo[i*d..]` / `hi[i*d..]`, its bounding box (for a
/// leaf, both are the point).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RcTree {
    rng: Rng,
    /// Changes with every update: scoring derives its random cuts from it.
    salt: u64,
    nodes: Vec<RcNode>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    free: Vec<u32>,
    root: u32,
    /// Leaf of each stored point, oldest first.
    order: VecDeque<u32>,
}

/// Where a new point would be cut off from the tree.
struct Cut {
    /// Node that becomes the new leaf's sibling.
    sibling: u32,
    feature: u32,
    value: f64,
    /// True if the new leaf goes to the left of the new branch.
    leaf_left: bool,
}

impl RcTree {
    fn new(rng: Rng) -> Self {
        let mut rng = rng;
        let salt = rng.next_u64();
        Self { rng, salt, nodes: Vec::new(), lo: Vec::new(), hi: Vec::new(), free: Vec::new(), root: NONE, order: VecDeque::new() }
    }

    fn alloc(&mut self, d: usize) -> u32 {
        if let Some(i) = self.free.pop() {
            return i;
        }
        self.nodes.push(RcNode { parent: NONE, left: NONE, right: NONE, feature: 0, split: 0.0, mass: 0 });
        self.lo.resize(self.nodes.len() * d, 0.0);
        self.hi.resize(self.nodes.len() * d, 0.0);
        (self.nodes.len() - 1) as u32
    }

    #[inline]
    fn is_leaf(&self, i: u32) -> bool {
        self.nodes[i as usize].left == NONE
    }

    /// Leaf reached by `x` following the cuts.
    fn query(&self, x: &[f64]) -> u32 {
        let mut i = self.root;
        while !self.is_leaf(i) {
            let n = &self.nodes[i as usize];
            i = if x[n.feature as usize] <= n.split { n.left } else { n.right };
        }
        i
    }

    fn is_point(&self, leaf: u32, x: &[f64]) -> bool {
        let d = x.len();
        self.lo[leaf as usize * d..][..d] == *x
    }

    /// Random cut that separates `x` from a subtree, walking down from the
    /// root: at each node a cut is drawn uniformly over the side lengths of
    /// the node's box extended with `x`; if it falls outside the box it
    /// isolates `x` there, otherwise the walk follows `x` down.
    fn find_cut(&self, x: &[f64], rng: &mut Rng) -> Cut {
        let d = x.len();
        let mut node = self.root;
        let mut side = vec![0.0; d]; // the sides of the extended box, computed once per node
        loop {
            let (lo, hi) = (&self.lo[node as usize * d..][..d], &self.hi[node as usize * d..][..d]);
            let mut total = 0.0;
            for j in 0..d {
                side[j] = hi[j].max(x[j]) - lo[j].min(x[j]);
                total += side[j];
            }
            let r = total * rng.next_f64();
            let (mut cum, mut dim) = (0.0, d - 1);
            for j in 0..d {
                cum += side[j];
                if cum >= r {
                    dim = j;
                    break;
                }
            }
            let value = lo[dim].min(x[dim]) + cum - r;
            let leaf_left = value <= lo[dim];
            // A leaf is always separated from a different finite point; the second test only
            // matters for non-finite values, which must not walk past a leaf.
            if leaf_left || value >= hi[dim] || self.is_leaf(node) {
                return Cut { sibling: node, feature: dim as u32, value, leaf_left };
            }
            let n = &self.nodes[node as usize];
            node = if x[n.feature as usize] <= n.split { n.left } else { n.right };
        }
    }

    fn add_mass(&mut self, mut node: u32, by: i32) {
        while node != NONE {
            let n = &mut self.nodes[node as usize];
            n.mass = (n.mass as i32 + by) as u32;
            node = n.parent;
        }
    }

    fn set_box_from_children(&mut self, node: u32, d: usize) {
        let (l, r) = (self.nodes[node as usize].left as usize, self.nodes[node as usize].right as usize);
        for j in 0..d {
            let (a, b) = (self.lo[l * d + j].min(self.lo[r * d + j]), self.hi[l * d + j].max(self.hi[r * d + j]));
            self.lo[node as usize * d + j] = a;
            self.hi[node as usize * d + j] = b;
        }
    }

    fn insert(&mut self, x: &[f64]) -> u32 {
        let d = x.len();
        if self.root == NONE {
            let leaf = self.alloc(d);
            self.nodes[leaf as usize] = RcNode { parent: NONE, left: NONE, right: NONE, feature: 0, split: 0.0, mass: 1 };
            self.lo[leaf as usize * d..][..d].copy_from_slice(x);
            self.hi[leaf as usize * d..][..d].copy_from_slice(x);
            self.root = leaf;
            return leaf;
        }
        let nearest = self.query(x);
        if self.is_point(nearest, x) {
            self.add_mass(nearest, 1);
            return nearest;
        }
        let mut rng = self.rng.clone();
        let cut = self.find_cut(x, &mut rng);
        self.rng = rng;
        let (leaf, branch) = (self.alloc(d), self.alloc(d));
        let parent = self.nodes[cut.sibling as usize].parent;
        self.nodes[leaf as usize] = RcNode { parent: branch, left: NONE, right: NONE, feature: 0, split: 0.0, mass: 1 };
        self.lo[leaf as usize * d..][..d].copy_from_slice(x);
        self.hi[leaf as usize * d..][..d].copy_from_slice(x);
        let (left, right) = if cut.leaf_left { (leaf, cut.sibling) } else { (cut.sibling, leaf) };
        self.nodes[branch as usize] =
            RcNode { parent, left, right, feature: cut.feature, split: cut.value, mass: 1 + self.nodes[cut.sibling as usize].mass };
        self.nodes[cut.sibling as usize].parent = branch;
        if parent == NONE {
            self.root = branch;
        } else if self.nodes[parent as usize].left == cut.sibling {
            self.nodes[parent as usize].left = branch;
        } else {
            self.nodes[parent as usize].right = branch;
        }
        self.add_mass(parent, 1);
        // Boxes: the new branch from its children, then the ancestors grow to include the point.
        self.set_box_from_children(branch, d);
        let mut node = parent;
        while node != NONE {
            let mut changed = false;
            for j in 0..d {
                let k = node as usize * d + j;
                if x[j] < self.lo[k] {
                    self.lo[k] = x[j];
                    changed = true;
                }
                if x[j] > self.hi[k] {
                    self.hi[k] = x[j];
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            node = self.nodes[node as usize].parent;
        }
        leaf
    }

    fn forget(&mut self, leaf: u32, d: usize) {
        if self.nodes[leaf as usize].mass > 1 {
            self.add_mass(leaf, -1);
            return;
        }
        self.free.push(leaf);
        if leaf == self.root {
            self.root = NONE;
            return;
        }
        let parent = self.nodes[leaf as usize].parent;
        let p = &self.nodes[parent as usize];
        let sibling = if p.left == leaf { p.right } else { p.left };
        let grandparent = p.parent;
        self.free.push(parent);
        self.nodes[sibling as usize].parent = grandparent;
        if grandparent == NONE {
            self.root = sibling;
            return;
        }
        if self.nodes[grandparent as usize].left == parent {
            self.nodes[grandparent as usize].left = sibling;
        } else {
            self.nodes[grandparent as usize].right = sibling;
        }
        self.add_mass(grandparent, -1);
        // Shrink the boxes of the ancestors that had the point on their border.
        let point: Vec<f64> = self.lo[leaf as usize * d..][..d].to_vec();
        let mut node = grandparent;
        while node != NONE {
            let k = node as usize * d;
            if !(0..d).any(|j| self.lo[k + j] == point[j] || self.hi[k + j] == point[j]) {
                break;
            }
            self.set_box_from_children(node, d);
            node = self.nodes[node as usize].parent;
        }
    }

    fn learn(&mut self, x: &[f64], tree_size: usize) {
        if self.order.len() >= tree_size {
            if let Some(oldest) = self.order.pop_front() {
                self.forget(oldest, x.len());
            }
        }
        let leaf = self.insert(x);
        self.order.push_back(leaf);
        self.salt = self.rng.next_u64();
    }

    /// Collusive displacement of `x` if it were inserted now: the largest
    /// ratio, over the ancestors of its leaf, between the size of the
    /// sibling subtree and the size of the subtree containing `x`.
    fn codisp(&self, x: &[f64]) -> f64 {
        if self.root == NONE {
            return 0.5;
        }
        let nearest = self.query(x);
        // `below`: mass of the subtree that contains x at the current level (x included).
        let (mut node, mut below, mut best) = if self.is_point(nearest, x) {
            (nearest, self.nodes[nearest as usize].mass as f64 + 1.0, 0.0f64)
        } else {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for v in x {
                h = (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
            }
            let cut = self.find_cut(x, &mut Rng::derive(self.salt, h));
            let m = self.nodes[cut.sibling as usize].mass as f64;
            (cut.sibling, m + 1.0, m)
        };
        loop {
            let parent = self.nodes[node as usize].parent;
            if parent == NONE {
                return best;
            }
            let p = &self.nodes[parent as usize];
            let sibling = if p.left == node { p.right } else { p.left };
            best = best.max(self.nodes[sibling as usize].mass as f64 / below);
            below = p.mass as f64 + 1.0;
            node = parent;
        }
    }
}

/// Robust Random Cut Forest (`capymoa.anomaly.RobustRandomCutForest`).
///
/// Each tree holds the last `tree_size` instances, partitioned by random
/// cuts chosen with probability proportional to the side lengths of the
/// bounding boxes; inserting and deleting a point keeps the tree distributed
/// as if it had been built from scratch. The score is the collusive
/// displacement of the instance averaged over the trees: how many points
/// its insertion would push one level down, relative to the size of the
/// group that pushes them. It is `>= 0` and unbounded (up to `tree_size`),
/// higher = more anomalous, and 0.5 before any training.
///
/// Scoring does not modify the model: where CapyMOA inserts the instance in
/// every tree and deletes it again (advancing its random generator), this
/// computes the displacement that the insertion would cause, with random
/// cuts derived from the tree's state and the instance. Scoring the same
/// instance twice gives the same value.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RobustRandomCutForest {
    schema: Arc<Schema>,
    tree_size: usize,
    seed: u64,
    trees: Vec<RcTree>,
    /// Threads of the block route; not saved (see `AnomalyDetector::set_jobs`).
    #[serde(skip)]
    jobs: crate::ensemble::Executor,
}

impl RobustRandomCutForest {
    /// CapyMOA defaults: `tree_size` = 1000, 100 trees.
    pub fn new(schema: Arc<Schema>, tree_size: usize, n_trees: usize, seed: u64) -> Result<Self> {
        if tree_size == 0 || n_trees == 0 {
            return Err(Error::InvalidConfig("tree_size and n_trees must be >= 1".into()));
        }
        if schema.n_features() == 0 {
            return Err(Error::InvalidConfig("at least one feature is required".into()));
        }
        let trees = (0..n_trees).map(|t| RcTree::new(Rng::derive(seed, t as u64))).collect();
        Ok(Self { schema, tree_size, seed, trees, jobs: Default::default() })
    }

    /// Number of trees in the forest.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl AnomalyDetector for RobustRandomCutForest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        let size = self.tree_size;
        self.trees.iter_mut().for_each(|t| t.learn(x, size));
    }

    fn score(&self, x: &[f64]) -> f64 {
        self.trees.iter().map(|t| t.codisp(x)).sum::<f64>() / self.trees.len() as f64
    }

    /// Tree by tree instead of row by row: the trees do not depend on each
    /// other, and one tree fits in the processor's cache where the forest
    /// does not. Each row still adds its trees in the same order.
    fn score_then_learn_rows(&mut self, rows: &[f64], n_features: usize) -> Vec<f64> {
        let (size, trees) = (self.tree_size, self.trees.len() as f64);
        let mut out = Vec::with_capacity(rows.len() / n_features);
        for block in rows.chunks(crate::anomaly::FOREST_ROWS * n_features) {
            let sums = self.jobs.sum_per_row(&mut self.trees, block.len() / n_features, |tree, buf| {
                for (value, x) in buf.iter_mut().zip(block.chunks_exact(n_features)) {
                    *value = tree.codisp(x);
                    tree.learn(x, size);
                }
            });
            out.extend(sums.into_iter().map(|sum| sum / trees));
        }
        out
    }

    fn set_jobs(&mut self, n_jobs: usize) -> Result<()> {
        self.jobs = crate::ensemble::Executor::new(n_jobs)?;
        Ok(())
    }

    fn reset(&mut self) {
        let seed = self.seed;
        self.trees.iter_mut().enumerate().for_each(|(t, tree)| *tree = RcTree::new(Rng::derive(seed, t as u64)));
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .trees
                .iter()
                .map(|t| {
                    t.nodes.capacity() * std::mem::size_of::<RcNode>()
                        + (t.lo.capacity() + t.hi.capacity()) * 8
                        + (t.free.capacity() + t.order.capacity()) * 4
                })
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn rejects_bad_parameters() {
        assert!(RobustRandomCutForest::new(schema(2), 0, 10, 1).is_err());
        assert!(RobustRandomCutForest::new(schema(2), 10, 0, 1).is_err());
    }

    /// Checks masses, parent links and bounding boxes of the whole tree and
    /// returns (mass, lo, hi) of the subtree.
    fn check(t: &RcTree, node: u32, d: usize) -> (u32, Vec<f64>, Vec<f64>) {
        let n = &t.nodes[node as usize];
        if n.left == NONE {
            assert!(n.mass >= 1);
            let p = t.lo[node as usize * d..][..d].to_vec();
            return (n.mass, p.clone(), p);
        }
        assert_eq!((t.nodes[n.left as usize].parent, t.nodes[n.right as usize].parent), (node, node));
        let (lm, llo, lhi) = check(t, n.left, d);
        let (rm, rlo, rhi) = check(t, n.right, d);
        let f = n.feature as usize;
        assert!(lhi[f] <= n.split && rlo[f] >= n.split, "cut separates the children");
        let lo: Vec<f64> = (0..d).map(|j| llo[j].min(rlo[j])).collect();
        let hi: Vec<f64> = (0..d).map(|j| lhi[j].max(rhi[j])).collect();
        assert_eq!(n.mass, lm + rm);
        assert_eq!(t.lo[node as usize * d..][..d], lo[..]);
        assert_eq!(t.hi[node as usize * d..][..d], hi[..]);
        (n.mass, lo, hi)
    }

    /// Missing values (NaN) are not meaningful here, but must not break the tree.
    #[test]
    fn nan_does_not_panic() {
        let mut m = RobustRandomCutForest::new(schema(2), 8, 3, 1).unwrap();
        let mut r = Rng::new(4);
        for i in 0..100 {
            let x = if i % 3 == 0 { [f64::NAN, r.next_f64()] } else { [r.next_f64(), r.next_f64()] };
            let _ = m.score(&x);
            m.learn(&x);
        }
        assert!(m.trees.iter().all(|t| t.order.len() == 8));
    }

    #[test]
    fn tree_stays_consistent() {
        let mut m = RobustRandomCutForest::new(schema(3), 64, 4, 5).unwrap();
        let mut r = Rng::new(2);
        assert_eq!(m.score(&[0.1, 0.2, 0.3]), 0.5);
        for i in 0..2000 {
            // Repeated points exercise leaves that stand for several instances.
            let x = if i % 5 == 0 { [0.25, 0.5, 0.75] } else { [r.next_f64(), r.next_f64(), r.next_f64()] };
            let (a, b) = (m.score(&x), m.score(&x));
            assert_eq!(a, b, "scoring does not change the model");
            m.learn(&x);
            if i % 37 == 0 {
                for t in &m.trees {
                    let (mass, _, _) = check(t, t.root, 3);
                    assert_eq!(mass as usize, (i + 1).min(64));
                    assert_eq!(t.order.len(), (i + 1).min(64));
                    // 2 * leaves - 1 nodes in use.
                    assert_eq!((t.nodes.len() - t.free.len()) % 2, 1);
                }
            }
        }
    }

    /// Tiny trees whose collusive displacement is known whatever the cuts.
    #[test]
    fn codisp_by_hand() {
        let mut m = RobustRandomCutForest::new(schema(1), 10, 50, 1).unwrap();
        m.learn(&[0.0]);
        // One stored point: a different point becomes its sibling (displaces 1); a copy has no sibling.
        assert_eq!(m.score(&[5.0]), 1.0);
        assert_eq!(m.score(&[0.0]), 0.0);
        m.learn(&[1.0]);
        // A copy of a stored point shares its leaf (mass 2) and is displaced by the other point: 1 / 2.
        assert_eq!(m.score(&[1.0]), 0.5);
        assert_eq!(m.score(&[0.0]), 0.5);
        // A point at distance 1e12 is cut off at the root (probability 1 - 1e-12 per tree): it displaces both.
        assert_eq!(m.score(&[1e12]), 2.0);
        assert_eq!(m.score(&[-1e12]), 2.0);
        // Between them, it pairs with 0 or with 1 below the root: max(1 / 1, 1 / 2) = 1.
        assert_eq!(m.score(&[0.5]), 1.0);
    }

    /// Measured AUC over seeds 1-5 (40 trees of 256 points, first 256 instances not counted): 0.993-0.997.
    #[test]
    fn separates_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut m = RobustRandomCutForest::new(schema(3), 256, 40, seed).unwrap();
            let a = auc_on_cluster(&mut m, seed, 256);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.98, "seed {seed}: auc {a}");
        }
    }
}
