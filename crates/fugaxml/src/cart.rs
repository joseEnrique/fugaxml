//! Batch CART decision tree (Breiman et al. 1984) for small batches, as the
//! shrubs of [`crate::ShrubsRegressor`] need (and a future shrubs classifier).
//!
//! Grown depth first with the "best" splitter of scikit-learn's
//! `DecisionTreeRegressor`/`DecisionTreeClassifier`: at every node every
//! attribute is sorted and every cut between two distinct consecutive values
//! (more than 1e-7 apart) is evaluated; the cut point is the midpoint. A node
//! is a leaf when it has fewer than `min_samples_split` samples, its impurity
//! is 0 (≤ machine epsilon), `max_depth` is reached or no cut leaves
//! `min_samples_leaf` samples on both sides. Impurity: variance of the target
//! (regression) or Gini index (classification). Among equally good cuts the
//! first one found wins (lowest cut of the first attribute): with a seed the
//! attributes are visited in a new random order at every node, as
//! scikit-learn does, otherwise in index order. Ties are frequent in small
//! nodes (two samples are separated equally well by every attribute in
//! which they differ).
//!
//! Values are `f64` (scikit-learn casts the attributes to `f32`). Missing
//! values (NaN) are not supported by the splitter: a NaN goes to the right.

/// Growth limits (scikit-learn's names and defaults).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CartConfig {
    /// `None`: grow until the leaves are pure.
    pub max_depth: Option<usize>,
    /// A node with fewer samples than this becomes a leaf (default 2, never below 2).
    pub min_samples_split: usize,
    /// Samples a cut must leave on each side (default 1, never below 1).
    pub min_samples_leaf: usize,
}

impl Default for CartConfig {
    fn default() -> Self {
        Self { max_depth: None, min_samples_split: 2, min_samples_leaf: 1 }
    }
}

use crate::rng::Rng;

const FEATURE_THRESHOLD: f64 = 1e-7;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CartNode {
    /// `u32::MAX` for a leaf.
    feature: u32,
    threshold: f64,
    left: u32,
    right: u32,
    /// Offset of the node's value(s) in `values`.
    value: u32,
    /// Samples that reached the node during the fit.
    n: u32,
}

/// A fitted CART tree. Regression trees have one value per node (the mean
/// target); classification trees `n_classes` (the class frequencies).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CartTree {
    nodes: Vec<CartNode>,
    values: Vec<f64>,
    n_outputs: usize,
}

/// Target of a fit.
enum Target<'a> {
    Real(&'a [f64]),
    Class(&'a [u32], usize),
}

impl Target<'_> {
    fn n_outputs(&self) -> usize {
        match self {
            Target::Real(_) => 1,
            Target::Class(_, k) => *k,
        }
    }
}

/// Sufficient statistics of a set of samples.
#[derive(Clone)]
struct Stats {
    n: f64,
    /// Regression: [sum, sum of squares] of `y - shift`; classification:
    /// counts per class.
    s: Vec<f64>,
    /// Regression: the node's mean target, subtracted to avoid cancellation
    /// (targets far from 0 would otherwise turn rounding into split choices).
    shift: f64,
}

impl Stats {
    fn new(t: &Target) -> Self {
        Self::shifted(t, 0.0)
    }

    fn shifted(t: &Target, shift: f64) -> Self {
        Self { n: 0.0, s: vec![0.0; if let Target::Real(_) = t { 2 } else { t.n_outputs() }], shift }
    }

    #[inline]
    fn add(&mut self, t: &Target, i: usize, sign: f64) {
        self.n += sign;
        match t {
            Target::Real(y) => {
                let v = y[i] - self.shift;
                self.s[0] += sign * v;
                self.s[1] += sign * v * v;
            }
            Target::Class(y, _) => self.s[y[i] as usize] += sign,
        }
    }

    fn impurity(&self, t: &Target) -> f64 {
        match t {
            Target::Real(_) => {
                let m = self.s[0] / self.n;
                self.s[1] / self.n - m * m
            }
            Target::Class(..) => 1.0 - self.s.iter().map(|c| (c / self.n) * (c / self.n)).sum::<f64>(),
        }
    }

    /// Quantity whose maximum over the cuts minimises the weighted impurity
    /// of the children (scikit-learn's "proxy improvement").
    #[inline]
    fn proxy(&self, t: &Target) -> f64 {
        match t {
            Target::Real(_) => self.s[0] * self.s[0] / self.n,
            Target::Class(..) => self.s.iter().map(|c| c * c).sum::<f64>() / self.n,
        }
    }
}

impl CartTree {
    /// Fits a regression tree on `y.len()` rows of `x` (row-major, `n_features` columns).
    /// `seed`: random order of the attributes at every node (`None`: index order).
    pub fn fit_regression(x: &[f64], n_features: usize, y: &[f64], cfg: &CartConfig, seed: Option<u64>) -> Self {
        Self::fit(x, n_features, &Target::Real(y), cfg, seed)
    }

    /// Fits a classification tree; labels are `0..n_classes`.
    pub fn fit_classification(x: &[f64], n_features: usize, y: &[u32], n_classes: usize, cfg: &CartConfig, seed: Option<u64>) -> Self {
        Self::fit(x, n_features, &Target::Class(y, n_classes), cfg, seed)
    }

    fn fit(x: &[f64], nf: usize, t: &Target, cfg: &CartConfig, seed: Option<u64>) -> Self {
        let n = match t {
            Target::Real(y) => y.len(),
            Target::Class(y, _) => y.len(),
        };
        assert_eq!(x.len(), n * nf, "x must have n_features columns per target");
        let mut tree = CartTree { nodes: Vec::new(), values: Vec::new(), n_outputs: t.n_outputs() };
        let mut idx: Vec<usize> = (0..n).collect();
        let mut g = Grow { rng: seed.map(Rng::new), features: (0..nf).collect(), order: Vec::with_capacity(n) };
        if n > 0 {
            tree.grow(x, nf, t, cfg, &mut idx, 0, &mut g);
        } else {
            tree.leaf(&Stats::new(t), t, 0);
        }
        tree
    }

    fn leaf(&mut self, st: &Stats, t: &Target, n: usize) -> u32 {
        let value = self.values.len() as u32;
        match t {
            Target::Real(_) => self.values.push(if st.n > 0.0 { st.shift + st.s[0] / st.n } else { 0.0 }),
            Target::Class(..) => self.values.extend(st.s.iter().map(|c| if st.n > 0.0 { c / st.n } else { 0.0 })),
        }
        self.nodes.push(CartNode { feature: u32::MAX, threshold: 0.0, left: 0, right: 0, value, n: n as u32 });
        (self.nodes.len() - 1) as u32
    }

    /// Grows the subtree of the samples `idx`; returns its node index.
    #[allow(clippy::too_many_arguments)]
    fn grow(&mut self, x: &[f64], nf: usize, t: &Target, cfg: &CartConfig, idx: &mut [usize], depth: usize, g: &mut Grow) -> u32 {
        let shift = match t {
            Target::Real(y) => idx.iter().map(|&i| y[i]).sum::<f64>() / idx.len() as f64,
            Target::Class(..) => 0.0,
        };
        let mut st = Stats::shifted(t, shift);
        for &i in idx.iter() {
            st.add(t, i, 1.0);
        }
        let n = idx.len();
        let stop = n < cfg.min_samples_split.max(2)
            || n < 2 * cfg.min_samples_leaf.max(1)
            || cfg.max_depth.is_some_and(|d| depth >= d)
            || st.impurity(t) <= f64::EPSILON;
        let best = if stop { None } else { best_split(x, nf, t, cfg, idx, &st, g) };
        let Some((feature, threshold)) = best else { return self.leaf(&st, t, n) };
        // Partition: left = value <= threshold.
        let mut l = 0;
        for k in 0..n {
            if x[idx[k] * nf + feature] <= threshold {
                idx.swap(l, k);
                l += 1;
            }
        }
        let me = self.leaf(&st, t, n);
        let (left_idx, right_idx) = idx.split_at_mut(l);
        let left = self.grow(x, nf, t, cfg, left_idx, depth + 1, g);
        let right = self.grow(x, nf, t, cfg, right_idx, depth + 1, g);
        let node = &mut self.nodes[me as usize];
        node.feature = feature as u32;
        node.threshold = threshold;
        node.left = left;
        node.right = right;
        me
    }

    fn leaf_index(&self, x: &[f64]) -> usize {
        let mut i = 0;
        loop {
            let node = &self.nodes[i];
            if node.feature == u32::MAX {
                return i;
            }
            i = if x[node.feature as usize] <= node.threshold { node.left } else { node.right } as usize;
        }
    }

    fn leaf_of(&self, x: &[f64]) -> &CartNode {
        &self.nodes[self.leaf_index(x)]
    }

    /// Index of the leaf that `x` reaches (stable for the life of the tree).
    pub fn apply(&self, x: &[f64]) -> usize {
        self.leaf_index(x)
    }

    /// Prediction of a regression tree (the first value of a classification tree).
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.values[self.leaf_of(x).value as usize]
    }

    /// Value(s) of the leaf `x` reaches: the mean target, or the class frequencies.
    pub fn predict_values(&self, x: &[f64]) -> &[f64] {
        let v = self.leaf_of(x).value as usize;
        &self.values[v..v + self.n_outputs]
    }

    /// Mutable value(s) of the node `node` (from [`CartTree::apply`]).
    pub fn node_values_mut(&mut self, node: usize) -> &mut [f64] {
        let v = self.nodes[node].value as usize;
        &mut self.values[v..v + self.n_outputs]
    }

    /// Number of nodes (split nodes and leaves).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of split nodes on the longest path from the root to a leaf (0 for a single leaf).
    pub fn depth(&self) -> usize {
        fn d(t: &CartTree, i: usize) -> usize {
            let n = &t.nodes[i];
            if n.feature == u32::MAX {
                0
            } else {
                1 + d(t, n.left as usize).max(d(t, n.right as usize))
            }
        }
        d(self, 0)
    }

    /// Memory held by the tree (nodes and leaf values), in bytes.
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.nodes.capacity() * std::mem::size_of::<CartNode>() + self.values.capacity() * 8
    }
}

/// Scratch space of a fit.
struct Grow {
    rng: Option<Rng>,
    features: Vec<usize>,
    order: Vec<usize>,
}

/// Best (attribute, threshold) for the samples `idx`, or `None`.
fn best_split(x: &[f64], nf: usize, t: &Target, cfg: &CartConfig, idx: &[usize], total: &Stats, g: &mut Grow) -> Option<(usize, f64)> {
    let n = idx.len();
    let min_leaf = cfg.min_samples_leaf.max(1);
    if let Some(rng) = g.rng.as_mut() {
        // Fisher-Yates shuffle of the attribute order.
        for i in (1..nf).rev() {
            let j = rng.below(i as u32 + 1) as usize;
            g.features.swap(i, j);
        }
    }
    let order = &mut g.order;
    order.clear();
    order.extend_from_slice(idx);
    let mut best: Option<(f64, usize, f64)> = None;
    for &f in &g.features {
        let v = |i: usize| x[i * nf + f];
        order.sort_by(|&a, &b| v(a).total_cmp(&v(b)));
        if v(order[n - 1]) <= v(order[0]) + FEATURE_THRESHOLD {
            continue;
        }
        let mut left = Stats::shifted(t, total.shift);
        let mut right = total.clone();
        for p in 1..n {
            left.add(t, order[p - 1], 1.0);
            right.add(t, order[p - 1], -1.0);
            let (a, b) = (v(order[p - 1]), v(order[p]));
            // A cut needs a number on its left: after a NaN (they sort last) the threshold would be
            // NaN, nothing would go left and the node would be grown again without end.
            if a.is_nan() || b <= a + FEATURE_THRESHOLD || p < min_leaf || n - p < min_leaf {
                continue;
            }
            let proxy = left.proxy(t) + right.proxy(t);
            // Equal up to rounding is a tie: the first cut found is kept.
            if best.is_none_or(|(bp, _, _)| proxy > bp + 1e-12 * bp.abs()) {
                let mut thr = a / 2.0 + b / 2.0;
                if thr == b || !thr.is_finite() {
                    thr = a;
                }
                best = Some((proxy, f, thr));
            }
        }
    }
    // A cut that does not reduce the impurity (possible only through
    // rounding) is not taken.
    let (proxy, f, thr) = best?;
    (proxy + 1e-12 * proxy.abs() >= total.proxy(t)).then_some((f, thr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_tree_by_hand() {
        // y depends on x0 (cut at 2.5) and, on the right, on x1 (cut at 0.5).
        let x = [1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 5.0, 0.0, 6.0, 1.0];
        let y = [1.0, 1.0, 10.0, 20.0, 10.0, 20.0];
        let t = CartTree::fit_regression(&x, 2, &y, &CartConfig::default(), None);
        assert_eq!(t.predict(&[0.0, 5.0]), 1.0);
        assert_eq!(t.predict(&[2.6, 0.2]), 10.0);
        assert_eq!(t.predict(&[2.6, 0.7]), 20.0);
        assert_eq!(t.node_count(), 5);
        assert_eq!(t.depth(), 2);
        // Training points are fitted exactly.
        for (r, &yi) in x.chunks(2).zip(&y) {
            assert_eq!(t.predict(r), yi);
        }
    }

    #[test]
    fn missing_values_go_right_and_growth_ends() {
        // Two NaN in a row used to give a NaN threshold and an endless recursion.
        let nan = f64::NAN;
        let x = [1.0, nan, 2.0, nan, nan, 0.0, nan, 1.0, 3.0, nan, nan, nan];
        let y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tree = CartTree::fit_regression(&x, 2, &y, &CartConfig::default(), Some(1));
        assert!(tree.nodes.iter().all(|n| !n.threshold.is_nan()));
        assert!(tree.predict(&[nan, nan]).is_finite());
        let all_missing = CartTree::fit_regression(&[nan; 6], 2, &[1.0, 2.0, 3.0], &CartConfig::default(), None);
        assert_eq!(all_missing.node_count(), 1);
    }

    #[test]
    fn constant_target_or_single_row_is_a_leaf() {
        let t = CartTree::fit_regression(&[1.0, 2.0, 3.0], 1, &[4.0, 4.0, 4.0], &CartConfig::default(), None);
        assert_eq!((t.node_count(), t.predict(&[9.0])), (1, 4.0));
        let t = CartTree::fit_regression(&[1.0], 1, &[7.0], &CartConfig::default(), None);
        assert_eq!((t.node_count(), t.predict(&[0.0])), (1, 7.0));
    }

    #[test]
    fn max_depth_and_classification() {
        let x: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let y: Vec<u32> = vec![0, 0, 1, 1, 2, 2, 0, 0];
        let t = CartTree::fit_classification(&x, 1, &y, 3, &CartConfig { max_depth: Some(1), ..CartConfig::default() }, None);
        assert_eq!(t.depth(), 1);
        let full = CartTree::fit_classification(&x, 1, &y, 3, &CartConfig::default(), None);
        for (i, &c) in y.iter().enumerate() {
            let p = full.predict_values(&[i as f64]);
            assert_eq!(p[c as usize], 1.0);
        }
    }
}
