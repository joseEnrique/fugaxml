//! ClusTree (Kranen, Assent, Baldauf, Seidl, "The ClusTree: indexing
//! micro-clusters for anytime stream mining", KAIS 2011).
//!
//! Implemented from the paper; MOA's `clustree.ClusTree` (wrapped by
//! CapyMOA) was only used as a black box for comparison.

use serde::{Deserialize, Serialize};

use crate::cluster::{sq_dist, Clusterer, Clustering};
use crate::error::{Error, Result};

/// Entries per node (the paper's fanout).
const FANOUT: usize = 3;
/// Weight a single point keeps after `horizon` points.
const HORIZON_WEIGHT: f64 = 0.05;

/// Configuration of [`ClusTree`]; defaults are CapyMOA's.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusTreeConfig {
    /// Number of points after which the weight of a point has faded to
    /// 0.05: λ = log2(1 / 0.05) / horizon.
    pub horizon: u64,
    /// Maximum number of levels of the tree.
    pub max_height: usize,
}

impl Default for ClusTreeConfig {
    fn default() -> Self {
        Self { horizon: 1000, max_height: 8 }
    }
}

/// Faded cluster feature valid at `t`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Cf {
    n: f64,
    ls: Vec<f64>,
    ss: Vec<f64>,
    t: f64,
}

impl Cf {
    fn point(x: &[f64], t: f64) -> Self {
        Self { n: 1.0, ls: x.to_vec(), ss: x.iter().map(|v| v * v).collect(), t }
    }

    fn fade_to(&mut self, t: f64, lambda: f64) {
        if t > self.t {
            let f = (-lambda * (t - self.t)).exp2();
            self.n *= f;
            self.ls.iter_mut().for_each(|v| *v *= f);
            self.ss.iter_mut().for_each(|v| *v *= f);
            self.t = t;
        }
    }

    /// Adds (`sign` = 1) or subtracts (`sign` = -1) `o`; both valid at the same time.
    fn combine(&mut self, o: &Cf, sign: f64) {
        self.n = (self.n + sign * o.n).max(0.0);
        for (a, b) in self.ls.iter_mut().zip(&o.ls) {
            *a += sign * b;
        }
        for (a, b) in self.ss.iter_mut().zip(&o.ss) {
            *a += sign * b;
        }
    }

    fn center(&self) -> Vec<f64> {
        if self.n > 0.0 {
            self.ls.iter().map(|v| v / self.n).collect()
        } else {
            self.ls.clone()
        }
    }

    fn radius(&self) -> f64 {
        if self.n <= 0.0 {
            return 0.0;
        }
        let v: f64 = self.ls.iter().zip(&self.ss).map(|(l, s)| s / self.n - (l / self.n) * (l / self.n)).sum();
        v.max(0.0).sqrt()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Entry {
    cf: Cf,
    child: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Node {
    entries: Vec<Entry>,
}

/// ClusTree: a balanced tree of faded cluster features (fanout 3). Every
/// point descends from the root to a leaf, always into the entry with the
/// nearest center, adding itself (after fading) to each entry on the path.
/// At the leaf it becomes a new entry: in a free slot, else in the slot of an
/// obsolete entry (weight below that of a single point `horizon` points old,
/// whose summary is then subtracted from its ancestors), else the leaf is
/// split (splits propagate upwards, R-tree style, and a root split adds a
/// level) unless that would exceed `max_height`, in which case the two
/// closest of the leaf's entries are merged. The micro-clusters are the
/// leaf entries that are not obsolete. The anytime part of the paper (hitchhiker buffers for
/// interrupted insertions) is not needed because every insertion runs to
/// the leaf.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusTree {
    cfg: ClusTreeConfig,
    n_features: usize,
    nodes: Vec<Node>,
    height: usize,
    lambda: f64,
    n: u64,
}

impl ClusTree {
    /// Builds a tree with an empty root leaf; fails when `n_features`, `horizon` or
    /// `max_height` is 0.
    pub fn new(n_features: usize, cfg: ClusTreeConfig) -> Result<Self> {
        if n_features == 0 {
            return Err(Error::InvalidConfig("n_features must be positive".into()));
        }
        if cfg.horizon == 0 || cfg.max_height == 0 {
            return Err(Error::InvalidConfig("horizon and max_height must be positive".into()));
        }
        let lambda = (1.0 / HORIZON_WEIGHT).log2() / cfg.horizon as f64;
        Ok(Self { cfg, n_features, nodes: vec![Node { entries: Vec::new() }], height: 1, lambda, n: 0 })
    }

    /// Levels of the tree now (1 while the root is a leaf).
    pub fn height(&self) -> usize {
        self.height
    }

    fn nearest_entry(&self, node: usize, x: &[f64]) -> usize {
        let mut best = (0, f64::INFINITY);
        for (i, e) in self.nodes[node].entries.iter().enumerate() {
            let d = sq_dist(x, &e.cf.center());
            if d < best.1 {
                best = (i, d);
            }
        }
        best.0
    }

    /// Splits the entries of `node` into two groups seeded by the farthest pair.
    fn split_entries(entries: Vec<Entry>) -> (Vec<Entry>, Vec<Entry>) {
        let centers: Vec<Vec<f64>> = entries.iter().map(|e| e.cf.center()).collect();
        let mut seeds = (0, 1, -1.0);
        for i in 0..centers.len() {
            for j in i + 1..centers.len() {
                let d = sq_dist(&centers[i], &centers[j]);
                if d > seeds.2 {
                    seeds = (i, j, d);
                }
            }
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let half = entries.len().div_ceil(2);
        for (i, e) in entries.into_iter().enumerate() {
            let to_a = if i == seeds.0 {
                true
            } else if i == seeds.1 {
                false
            } else if a.len() >= half {
                false
            } else if b.len() >= half {
                true
            } else {
                sq_dist(&centers[i], &centers[seeds.0]) <= sq_dist(&centers[i], &centers[seeds.1])
            };
            if to_a {
                a.push(e)
            } else {
                b.push(e)
            }
        }
        (a, b)
    }

    fn sum(entries: &[Entry], t: f64, d: usize) -> Cf {
        let mut s = Cf { n: 0.0, ls: vec![0.0; d], ss: vec![0.0; d], t };
        for e in entries {
            s.combine(&e.cf, 1.0);
        }
        s
    }
}

impl Clusterer for ClusTree {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn learn(&mut self, x: &[f64]) {
        self.n += 1;
        let t = self.n as f64;
        let lambda = self.lambda;
        let d = self.n_features;
        // Descend, updating the entries on the path.
        let mut path: Vec<(usize, usize)> = Vec::new();
        let mut node = 0;
        while !self.nodes[node].entries.is_empty() && self.nodes[node].entries[0].child.is_some() {
            let i = self.nearest_entry(node, x);
            let e = &mut self.nodes[node].entries[i];
            e.cf.fade_to(t, lambda);
            e.cf.combine(&Cf::point(x, t), 1.0);
            path.push((node, i));
            node = e.child.expect("inner entry");
        }
        let new = Entry { cf: Cf::point(x, t), child: None };
        if self.nodes[node].entries.len() < FANOUT {
            self.nodes[node].entries.push(new);
            return;
        }
        for e in &mut self.nodes[node].entries {
            e.cf.fade_to(t, lambda);
        }
        // Reuse the slot of an obsolete entry.
        let threshold = HORIZON_WEIGHT;
        if let Some(i) = self.nodes[node].entries.iter().position(|e| e.cf.n < threshold) {
            let old = std::mem::replace(&mut self.nodes[node].entries[i], new).cf;
            for &(pn, pi) in &path {
                self.nodes[pn].entries[pi].cf.combine(&old, -1.0);
            }
            return;
        }
        let all_full = path.iter().all(|&(pn, _)| self.nodes[pn].entries.len() >= FANOUT);
        if all_full && self.height >= self.cfg.max_height {
            // Merge the two closest entries among the leaf's and the new one.
            let mut entries = std::mem::take(&mut self.nodes[node].entries);
            entries.push(new);
            let centers: Vec<Vec<f64>> = entries.iter().map(|e| e.cf.center()).collect();
            let mut best = (0, 1, f64::INFINITY);
            for i in 0..centers.len() {
                for j in i + 1..centers.len() {
                    let dd = sq_dist(&centers[i], &centers[j]);
                    if dd < best.2 {
                        best = (i, j, dd);
                    }
                }
            }
            let b = entries.swap_remove(best.1);
            entries[best.0].cf.combine(&b.cf, 1.0);
            self.nodes[node].entries = entries;
            return;
        }
        // Split upwards.
        let mut entries = std::mem::take(&mut self.nodes[node].entries);
        entries.push(new);
        let mut current = node;
        loop {
            for e in &mut entries {
                e.cf.fade_to(t, lambda);
            }
            let (a, b) = Self::split_entries(entries);
            let (sa, sb) = (Self::sum(&a, t, d), Self::sum(&b, t, d));
            self.nodes[current].entries = a;
            let sibling = self.nodes.len();
            self.nodes.push(Node { entries: b });
            match path.pop() {
                Some((pn, pi)) => {
                    self.nodes[pn].entries[pi].cf = sa;
                    self.nodes[pn].entries.push(Entry { cf: sb, child: Some(sibling) });
                    if self.nodes[pn].entries.len() <= FANOUT {
                        return;
                    }
                    entries = std::mem::take(&mut self.nodes[pn].entries);
                    current = pn;
                }
                None => {
                    // `current` is the root (index 0): move it and add a level.
                    let moved = self.nodes.len();
                    let old_root = std::mem::replace(&mut self.nodes[0], Node { entries: Vec::new() });
                    self.nodes.push(old_root);
                    self.nodes[0].entries = vec![Entry { cf: sa, child: Some(moved) }, Entry { cf: sb, child: Some(sibling) }];
                    self.height += 1;
                    return;
                }
            }
        }
    }

    fn micro_clusters(&self) -> Clustering {
        let t = self.n as f64;
        let mut c = Clustering::default();
        let mut stack = vec![0];
        while let Some(node) = stack.pop() {
            for e in &self.nodes[node].entries {
                match e.child {
                    Some(ch) => stack.push(ch),
                    None => {
                        let mut cf = e.cf.clone();
                        cf.fade_to(t, self.lambda);
                        if cf.n < HORIZON_WEIGHT {
                            continue; // obsolete: older than the horizon
                        }
                        c.centers.push(cf.center());
                        c.radii.push(cf.radius());
                        c.weights.push(cf.n);
                    }
                }
            }
        }
        c
    }

    fn macro_clusters(&self) -> Option<Clustering> {
        None
    }

    fn n_seen(&self) -> u64 {
        self.n
    }

    fn reset(&mut self) {
        self.nodes = vec![Node { entries: Vec::new() }];
        self.height = 1;
        self.n = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.nodes.len() * FANOUT * (2 * self.n_features * 8 + 48)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn clustree_respects_max_height_and_tracks_weights() {
        let mut c = ClusTree::new(2, ClusTreeConfig { horizon: 1000, max_height: 3 }).unwrap();
        let mut rng = Rng::new(5);
        for _ in 0..5000 {
            c.learn(&[rng.next_f64(), rng.next_f64()]);
        }
        assert!(c.height() <= 3);
        let m = c.micro_clusters();
        assert!(m.len() <= 27 && m.len() > 9);
        // Total weight ≈ sum of 2^(-λ i), i >= 0 (no point is ever dropped
        // except obsolete entries, which weigh < 0.05 each and are not reported).
        let lambda = (20f64).log2() / 1000.0;
        let expected = 1.0 / (1.0 - (-lambda).exp2());
        let total: f64 = m.weights.iter().sum();
        assert!((total - expected).abs() / expected < 0.05, "{total} vs {expected}");
    }

    #[test]
    fn root_entries_sum_their_leaves() {
        let mut c = ClusTree::new(1, ClusTreeConfig::default()).unwrap();
        for i in 0..200 {
            c.learn(&[(i % 7) as f64]);
        }
        let leaves: f64 = c.micro_clusters().weights.iter().sum();
        let t = c.n as f64;
        let root: f64 = c.nodes[0]
            .entries
            .iter()
            .map(|e| {
                let mut cf = e.cf.clone();
                cf.fade_to(t, c.lambda);
                cf.n
            })
            .sum();
        assert!((leaves - root).abs() < 1e-9 * root.max(1.0), "{leaves} vs {root}");
    }
}
