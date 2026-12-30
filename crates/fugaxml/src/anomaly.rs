//! Anomaly detection: common interface, Half-Space Trees and AUC.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

/// Unsupervised anomaly detector. Scores are in `[0, 1]`-ish ranges where
/// **higher means more anomalous**.
pub trait AnomalyDetector: Send {
    /// Features of the instances the detector scores and learns from.
    fn schema(&self) -> &Schema;
    /// Updates the model with one (unlabelled) instance.
    fn learn(&mut self, x: &[f64]);
    /// Anomaly score of `x`.
    fn score(&self, x: &[f64]) -> f64;
    /// The score of `x`, then learning from it: the same result as `score`
    /// followed by `learn`. Detectors override it to share work between the two.
    fn score_then_learn(&mut self, x: &[f64]) -> f64 {
        let score = self.score(x);
        self.learn(x);
        score
    }
    /// `score_then_learn` for each row of `rows` (`n_features` values per
    /// row), in order: the same scores as calling it row by row.
    fn score_then_learn_rows(&mut self, rows: &[f64], n_features: usize) -> Vec<f64> {
        rows.chunks_exact(n_features).map(|x| self.score_then_learn(x)).collect()
    }
    /// Threads for `score_then_learn_rows` (1 = sequential, 0 = one per
    /// core), in the detectors whose trees can work apart; the scores do
    /// not depend on it. Not saved with the model. The rest ignore it.
    fn set_jobs(&mut self, _n_jobs: usize) -> Result<()> {
        Ok(())
    }
    /// Forgets everything learned; configuration is kept.
    fn reset(&mut self);
    /// Approximate memory held by the model, in bytes.
    fn model_bytes(&self) -> usize;
}

/// Rows a forest gives to one tree before going to the next: long runs keep
/// the tree in the cache, and bound the buffers of the threads.
pub(crate) const FOREST_ROWS: usize = 4096;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HsNode {
    /// Feature and split point; unused at the deepest level.
    feature: u32,
    split: f64,
    /// Mass in the reference window and in the latest window.
    reference: u32,
    latest: u32,
}

/// One complete binary tree stored level by level (node `i` has children
/// `2i + 1` and `2i + 2`). The root has depth 1 and the leaves
/// depth `max_depth`, so there are `max_depth - 1` levels of splits.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HsTree {
    nodes: Vec<HsNode>,
    /// The nodes whose `reference` and whose `latest` are not zero, so that
    /// the end of a window touches those and not the whole tree. Not saved:
    /// a loaded tree is swept whole once (`tracked` false) to rebuild them.
    #[serde(skip)]
    in_reference: Vec<u32>,
    #[serde(skip)]
    in_latest: Vec<u32>,
    #[serde(skip)]
    tracked: bool,
}

impl HsTree {
    fn build(n_features: usize, max_depth: u32, rng: &mut Rng) -> Self {
        // Work space: a random box around a random point of the unit cube,
        // twice as wide as the larger side of that point (Tan et al. 2011).
        let (mut lo, mut hi) = (vec![0.0; n_features], vec![0.0; n_features]);
        for f in 0..n_features {
            let sq = rng.next_f64();
            let range = 2.0 * sq.max(1.0 - sq);
            lo[f] = sq - range;
            hi[f] = sq + range;
        }
        let mut nodes = vec![HsNode { feature: 0, split: 0.0, reference: 0, latest: 0 }; (1usize << max_depth) - 1];
        fn fill(nodes: &mut [HsNode], i: usize, depth: u32, max_depth: u32, lo: &mut [f64], hi: &mut [f64], rng: &mut Rng) {
            if depth == max_depth {
                return;
            }
            let f = rng.below(lo.len() as u32) as usize;
            let mid = (lo[f] + hi[f]) / 2.0;
            nodes[i].feature = f as u32;
            nodes[i].split = mid;
            let old = hi[f];
            hi[f] = mid;
            fill(nodes, 2 * i + 1, depth + 1, max_depth, lo, hi, rng);
            hi[f] = old;
            let old = lo[f];
            lo[f] = mid;
            fill(nodes, 2 * i + 2, depth + 1, max_depth, lo, hi, rng);
            lo[f] = old;
        }
        fill(&mut nodes, 0, 1, max_depth, &mut lo, &mut hi, rng);
        Self { nodes, in_reference: Vec::new(), in_latest: Vec::new(), tracked: true } // all counts are zero
    }

    #[inline]
    fn child(&self, i: usize, x: &[f64]) -> usize {
        let n = &self.nodes[i];
        // Values above the split go right; a missing value goes left.
        let v = x[n.feature as usize];
        if v > n.split {
            2 * i + 2
        } else {
            2 * i + 1
        }
    }

    fn insert(&mut self, x: &[f64], max_depth: u32, into_reference: bool) {
        let mut i = 0;
        for depth in 1..=max_depth {
            let n = &mut self.nodes[i];
            let (count, list) = if into_reference { (&mut n.reference, &mut self.in_reference) } else { (&mut n.latest, &mut self.in_latest) };
            if *count == 0 {
                list.push(i as u32);
            }
            *count += 1;
            if depth < max_depth {
                i = self.child(i, x);
            }
        }
    }

    /// Mass of the node where the walk stops, scaled by `2^depth`.
    fn score(&self, x: &[f64], max_depth: u32, mass_limit: u32) -> f64 {
        let mut i = 0;
        for depth in 1..=max_depth {
            let n = &self.nodes[i];
            if depth == max_depth || n.reference <= mass_limit {
                return n.reference as f64 * (1u64 << depth) as f64;
            }
            i = self.child(i, x);
        }
        unreachable!("the loop returns at max_depth")
    }

    fn roll(&mut self) {
        if !self.tracked {
            for n in &mut self.nodes {
                n.reference = n.latest;
                n.latest = 0;
            }
            self.in_reference = (0..self.nodes.len() as u32).filter(|i| self.nodes[*i as usize].reference != 0).collect();
            self.in_latest.clear();
            self.tracked = true;
            return;
        }
        for i in self.in_reference.drain(..) {
            self.nodes[i as usize].reference = 0;
        }
        for i in &self.in_latest {
            let n = &mut self.nodes[*i as usize];
            n.reference = n.latest;
            n.latest = 0;
        }
        std::mem::swap(&mut self.in_reference, &mut self.in_latest);
    }
}

/// Half-Space Trees (Tan, Ting & Liu 2011).
///
/// An ensemble of random binary trees that halve a random work space along
/// random features. Each node counts the instances of the previous window
/// that fell in its region; an instance that ends in a sparsely populated
/// region is anomalous. Features are expected in `[0, 1]`.
///
/// The score is `0.5 - mass / max_mass + anomaly_threshold`, where `mass` is
/// the average over the trees of the terminal node's mass times `2^depth`
/// and `max_mass = window_size * 2^max_depth`; during the first window it is
/// 0.5. Depths are counted from the root (root = 1, leaves = `max_depth`).
///
/// The trees are built as the paper describes (every subtree inherits the
/// work space of its parent) and never see the label.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HalfSpaceTrees {
    schema: Arc<Schema>,
    trees: Vec<HsTree>,
    window_size: u32,
    max_depth: u32,
    anomaly_threshold: f64,
    size_limit: f64,
    seen_in_window: u32,
    first_window: bool,
    seed: u64,
}

impl HalfSpaceTrees {
    /// CapyMOA's defaults: window 250, 25 trees, depth 15, threshold 0.5, size limit 0.1.
    pub fn new(
        schema: Arc<Schema>,
        window_size: u32,
        n_trees: usize,
        max_depth: u32,
        anomaly_threshold: f64,
        size_limit: f64,
        seed: u64,
    ) -> Result<Self> {
        if window_size == 0 || n_trees == 0 {
            return Err(Error::InvalidConfig("window_size and n_trees must be >= 1".into()));
        }
        if max_depth < 2 || max_depth > 24 {
            return Err(Error::InvalidConfig(format!("max_depth must be in 2..=24, got {max_depth}")));
        }
        // The range MOA gives the option; outside it the score leaves [0, 1.5] and the 0.5 cut of `predict` means nothing.
        if !(0.0..=1.0).contains(&size_limit) || !(0.0..=1.0).contains(&anomaly_threshold) {
            return Err(Error::InvalidConfig("size_limit and anomaly_threshold must be in [0, 1]".into()));
        }
        let mut s = Self {
            schema,
            trees: vec![HsTree { nodes: Vec::new(), in_reference: Vec::new(), in_latest: Vec::new(), tracked: true }; n_trees],
            window_size,
            max_depth,
            anomaly_threshold,
            size_limit,
            seen_in_window: 0,
            first_window: true,
            seed,
        };
        s.rebuild();
        Ok(s)
    }

    fn rebuild(&mut self) {
        let (nf, depth, seed) = (self.schema.n_features(), self.max_depth, self.seed);
        self.trees = (0..self.trees.len().max(1)).map(|t| HsTree::build(nf, depth, &mut Rng::derive(seed, t as u64))).collect();
    }

    /// Number of trees in the ensemble.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl AnomalyDetector for HalfSpaceTrees {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        let (depth, first) = (self.max_depth, self.first_window);
        for t in &mut self.trees {
            t.insert(x, depth, first);
        }
        self.seen_in_window += 1;
        if self.seen_in_window == self.window_size {
            if !self.first_window {
                self.trees.iter_mut().for_each(HsTree::roll);
            }
            self.first_window = false;
            self.seen_in_window = 0;
        }
    }

    fn score(&self, x: &[f64]) -> f64 {
        if self.first_window {
            return 0.5;
        }
        let mass_limit = (self.size_limit * self.window_size as f64).ceil() as u32;
        let max = self.window_size as f64 * (1u64 << self.max_depth) as f64;
        let total: f64 = self.trees.iter().map(|t| t.score(x, self.max_depth, mass_limit)).sum();
        0.5 - total / self.trees.len() as f64 / max + self.anomaly_threshold
    }

    fn reset(&mut self) {
        self.rebuild();
        self.seen_in_window = 0;
        self.first_window = true;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.trees.iter().map(|t| t.nodes.capacity() * std::mem::size_of::<HsNode>()).sum::<usize>()
    }
}

/// Area under the ROC curve of anomaly scores against 0/1 labels (1 =
/// anomaly), with tied scores counted as half. `NaN` when one of the two
/// classes is absent.
pub fn auc(scores: &[f64], labels: &[u32]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*a].total_cmp(&scores[*b]));
    let (mut rank_sum, mut positives) = (0.0, 0.0);
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            j += 1;
        }
        // Average 1-based rank of the tie group i..j.
        let rank = (i + j + 1) as f64 / 2.0;
        for &k in &order[i..j] {
            if labels[k] != 0 {
                rank_sum += rank;
                positives += 1.0;
            }
        }
        i = j;
    }
    let negatives = scores.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return f64::NAN;
    }
    (rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
}

/// Helpers shared by the tests of the detectors.
#[cfg(test)]
pub(crate) mod test_util {
    use super::*;
    use crate::schema::FeatureKind;

    pub(crate) fn schema(nf: usize) -> Arc<Schema> {
        Arc::new(Schema::regression(vec![FeatureKind::Numeric; nf]).unwrap())
    }

    /// AUC of `m` (score, then learn) on 6000 instances: inliers in a tight
    /// cluster at 0.5, 5 % uniform outliers; the first `skip` are not counted.
    pub(crate) fn auc_on_cluster(m: &mut dyn AnomalyDetector, seed: u64, skip: usize) -> f64 {
        let nf = m.schema().n_features();
        let mut r = Rng::new(100 + seed);
        let (mut scores, mut labels) = (Vec::new(), Vec::new());
        for i in 0..6000 {
            let outlier = r.next_f64() < 0.05;
            let x: Vec<f64> = (0..nf).map(|_| if outlier { r.next_f64() } else { (0.5 + r.gaussian() * 0.04).clamp(0.0, 1.0) }).collect();
            let s = m.score(&x);
            assert!(s.is_finite());
            if i >= skip {
                scores.push(s);
                labels.push(outlier as u32);
            }
            m.learn(&x);
        }
        auc(&scores, &labels)
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::schema;
    use super::*;

    #[test]
    fn auc_by_hand() {
        assert_eq!(auc(&[0.1, 0.2, 0.8, 0.9], &[0, 0, 1, 1]), 1.0);
        assert_eq!(auc(&[0.9, 0.8, 0.2, 0.1], &[0, 0, 1, 1]), 0.0);
        // One of the two anomalies ranks below one normal instance: 3 of 4 pairs.
        assert_eq!(auc(&[0.1, 0.5, 0.3, 0.9], &[0, 0, 1, 1]), 0.75);
        // All tied: 0.5.
        assert_eq!(auc(&[0.5; 6], &[0, 1, 0, 1, 0, 0]), 0.5);
        assert!(auc(&[0.1, 0.2], &[0, 0]).is_nan());
    }

    #[test]
    fn rejects_bad_parameters() {
        assert!(HalfSpaceTrees::new(schema(2), 0, 25, 15, 0.5, 0.1, 1).is_err());
        assert!(HalfSpaceTrees::new(schema(2), 250, 0, 15, 0.5, 0.1, 1).is_err());
        assert!(HalfSpaceTrees::new(schema(2), 250, 25, 1, 0.5, 0.1, 1).is_err());
        assert!(HalfSpaceTrees::new(schema(2), 250, 25, 15, 0.5, 1.5, 1).is_err());
        for threshold in [-0.1, 1.1, 7.0, f64::NAN, f64::INFINITY] {
            assert!(HalfSpaceTrees::new(schema(2), 250, 25, 15, threshold, 0.1, 1).is_err(), "{threshold}");
        }
        assert!(HalfSpaceTrees::new(schema(2), 250, 25, 15, 0.0, 0.1, 1).is_ok() && HalfSpaceTrees::new(schema(2), 250, 25, 15, 1.0, 0.1, 1).is_ok());
    }

    /// Inliers in a tight cluster, 5 % uniform outliers. Measured AUC over
    /// seeds 1-5: 0.995-0.998; the test asks for 0.97.
    #[test]
    fn half_space_trees_separate_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut r = Rng::new(100 + seed);
            let mut m = HalfSpaceTrees::new(schema(3), 250, 25, 15, 0.5, 0.1, seed).unwrap();
            let (mut scores, mut labels) = (Vec::new(), Vec::new());
            for i in 0..6000 {
                let outlier = r.next_f64() < 0.05;
                let x: Vec<f64> = (0..3)
                    .map(|_| if outlier { r.next_f64() } else { (0.5 + r.gaussian() * 0.04).clamp(0.0, 1.0) })
                    .collect();
                let s = m.score(&x);
                if i < 250 {
                    assert_eq!(s, 0.5, "constant score during the first window");
                } else {
                    scores.push(s);
                    labels.push(outlier as u32);
                }
                m.learn(&x);
            }
            let a = auc(&scores, &labels);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.97, "seed {seed}: auc {a}");
        }
    }

    #[test]
    fn same_seed_same_scores_and_reset() {
        let mut r = Rng::new(1);
        let xs: Vec<[f64; 2]> = (0..1000).map(|_| [r.next_f64(), r.next_f64()]).collect();
        let run = |seed| {
            let mut m = HalfSpaceTrees::new(schema(2), 100, 10, 8, 0.5, 0.1, seed).unwrap();
            xs.iter()
                .map(|x| {
                    let s = m.score(x);
                    m.learn(x);
                    s.to_bits()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(3), run(3));
        assert_ne!(run(3), run(4));
        let mut m = HalfSpaceTrees::new(schema(2), 100, 10, 8, 0.5, 0.1, 3).unwrap();
        xs.iter().for_each(|x| m.learn(x));
        assert_ne!(m.score(&xs[0]), 0.5);
        m.reset();
        assert_eq!(m.score(&xs[0]), 0.5);
        assert!(m.model_bytes() > 0 && m.n_trees() == 10);
    }
}
