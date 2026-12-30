//! k-nearest neighbours over a sliding window.

use std::sync::Arc;

use crate::classifier::{normalize, Classifier};
use crate::error::{Error, Result};
use crate::schema::{FeatureKind, Schema};

/// kNN classifier that keeps the last `window_size` instances.
///
/// Distance: Euclidean. Numeric features are scaled by the range (max − min)
/// they have in the current window (as MOA does), so features with large
/// units do not dominate; categorical features contribute 0 when equal and 1
/// when different; a feature missing in either instance contributes the
/// largest difference it could have (1 after scaling), as in Weka/MOA.
/// Each of the `k` nearest neighbours casts one vote (or `1 / distance` with
/// `weighted`); among equally distant instances the oldest wins.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Knn {
    schema: Arc<Schema>,
    k: usize,
    window_size: usize,
    weighted: bool,
    /// Ring buffer, row-major.
    xs: Vec<f64>,
    ys: Vec<u32>,
    /// Position of the oldest row once the buffer is full.
    head: usize,
    /// Lowest and highest value of each feature in the window (missing
    /// values apart), kept up to date by `learn` so that a prediction does
    /// not scan the window for them. Not saved: empty until the next `learn`.
    #[serde(skip)]
    ranges: Vec<(f64, f64)>,
}

/// The range of feature `f` over a row-major window, missing values apart.
pub(crate) fn scan_range(xs: &[f64], nf: usize, f: usize) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in xs.iter().skip(f).step_by(nf) {
        if !v.is_nan() {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
    }
    (lo, hi)
}

/// Brings `ranges` up to date after `x` was written into the window `xs`,
/// in place of the row `old` if one left. A feature is scanned again only
/// when the row that left had its lowest or highest value: otherwise its
/// range can only have grown, by `x`.
pub(crate) fn update_ranges(ranges: &mut Vec<(f64, f64)>, xs: &[f64], nf: usize, old: Option<&[f64]>, x: &[f64]) {
    if ranges.len() != nf || xs.len() == nf {
        *ranges = (0..nf).map(|f| scan_range(xs, nf, f)).collect(); // the first row, or a model that was just loaded
        return;
    }
    for f in 0..nf {
        let (lo, hi) = ranges[f];
        if old.is_some_and(|old| old[f] <= lo || old[f] >= hi) {
            ranges[f] = scan_range(xs, nf, f);
        } else if !x[f].is_nan() {
            ranges[f] = (lo.min(x[f]), hi.max(x[f]));
        }
    }
}

impl Knn {
    /// An empty window of at most `window_size` instances whose `k` nearest vote; fails when
    /// either is 0.
    pub fn new(schema: Arc<Schema>, k: usize, window_size: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::InvalidConfig("k must be >= 1".into()));
        }
        if window_size == 0 {
            return Err(Error::InvalidConfig("window_size must be >= 1".into()));
        }
        Ok(Self { schema, k, window_size, weighted: false, xs: Vec::new(), ys: Vec::new(), head: 0, ranges: Vec::new() })
    }

    /// Votes weighted by `1 / distance` instead of one vote per neighbour.
    pub fn weighted(mut self, weighted: bool) -> Self {
        self.weighted = weighted;
        self
    }

    /// Instances in the window now.
    pub fn len(&self) -> usize {
        self.ys.len()
    }

    /// `true` while the window holds no instance.
    pub fn is_empty(&self) -> bool {
        self.ys.is_empty()
    }
}

impl Classifier for Knn {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let nf = self.schema.n_features();
        if self.ys.len() < self.window_size {
            self.xs.extend_from_slice(x);
            self.ys.push(y as u32);
            update_ranges(&mut self.ranges, &self.xs, nf, None, x);
        } else {
            let row = self.head * nf..(self.head + 1) * nf;
            let old = self.xs[row.clone()].to_vec();
            self.xs[row].copy_from_slice(x);
            self.ys[self.head] = y as u32;
            self.head = (self.head + 1) % self.window_size;
            update_ranges(&mut self.ranges, &self.xs, nf, Some(&old), x);
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        let n = self.ys.len();
        if n == 0 {
            return false;
        }
        let nf = self.schema.n_features();
        // 1 / range per numeric feature (0 when the feature is constant).
        let mut scale = vec![0.0f64; nf];
        let categorical: Vec<bool> = (0..nf).map(|f| matches!(self.schema.kind(f), FeatureKind::Categorical(_))).collect();
        for (f, s) in scale.iter_mut().enumerate() {
            if !categorical[f] {
                let (lo, hi) = if self.ranges.len() == nf { self.ranges[f] } else { scan_range(&self.xs, nf, f) }; // just loaded: not kept yet
                *s = if hi > lo { 1.0 / (hi - lo) } else { 0.0 };
            }
        }
        // Squared distances in arrival order (oldest first).
        let mut dist: Vec<(f64, u32)> = Vec::with_capacity(n);
        for age in 0..n {
            let row = if n < self.window_size { age } else { (self.head + age) % self.window_size };
            let r = &self.xs[row * nf..(row + 1) * nf];
            let mut d = 0.0;
            for f in 0..nf {
                let (a, b) = (x[f], r[f]);
                let diff = if a.is_nan() || b.is_nan() {
                    1.0
                } else if scale[f] > 0.0 {
                    (a - b) * scale[f]
                } else if categorical[f] {
                    (a != b) as u8 as f64
                } else {
                    0.0
                };
                d += diff * diff;
            }
            dist.push((d, self.ys[row]));
        }
        let k = self.k.min(n);
        if k < n {
            // Stable with respect to age: ties keep the older instance.
            let mut idx: Vec<u32> = (0..n as u32).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| {
                dist[a as usize].0.total_cmp(&dist[b as usize].0).then(a.cmp(&b))
            });
            idx.truncate(k);
            dist = idx.into_iter().map(|i| dist[i as usize]).collect();
        }
        out.fill(0.0);
        for (d, y) in dist {
            out[y as usize] += if self.weighted { 1.0 / (d.sqrt() + 1e-12) } else { 1.0 };
        }
        normalize(out)
    }

    fn reset(&mut self) {
        self.xs.clear();
        self.ys.clear();
        self.ranges.clear();
        self.head = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.xs.capacity() * 8 + self.ys.capacity() * 4
    }
}

/// Weighted kNN of Bahri (2022), behaviourally identical to MOA's
/// `moa.classifiers.lazy.WeightedkNN` (`capymoa.classifier.WeightedkNN`).
///
/// It is *not* [`Knn`] with distance-weighted votes. What MOA does (found
/// with hand-made streams and reflection, not from its source):
///
/// * sliding window of the last `limit` instances;
/// * plain Euclidean distance **without any scaling**; a nominal feature
///   contributes 0 when equal and 1 when different or missing; a numeric
///   feature missing in both instances contributes 1, and missing in only
///   one of them it is treated as the value 0 (MOA's convention, kept so that
///   predictions are identical);
/// * the `k` nearest instances vote (ties in distance: the oldest first);
/// * a vote is the **age weight** of the neighbour, not a function of its
///   distance: the oldest instance of a window of `n` weighs 1, the newest 2,
///   linearly in between (`2 - (n-1-i)/(n-1)`; a single instance weighs 2).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WeightedKnn {
    schema: Arc<Schema>,
    k: usize,
    limit: usize,
    xs: Vec<f64>,
    ys: Vec<u32>,
    head: usize,
}

impl WeightedKnn {
    /// An empty window of at most `limit` instances whose `k` nearest vote; fails when
    /// either is 0.
    pub fn new(schema: Arc<Schema>, k: usize, limit: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::InvalidConfig("k must be >= 1".into()));
        }
        if limit == 0 {
            return Err(Error::InvalidConfig("limit must be >= 1".into()));
        }
        Ok(Self { schema, k, limit, xs: Vec::new(), ys: Vec::new(), head: 0 })
    }

    /// Instances in the window now.
    pub fn len(&self) -> usize {
        self.ys.len()
    }

    /// `true` while the window holds no instance.
    pub fn is_empty(&self) -> bool {
        self.ys.is_empty()
    }
}

impl Classifier for WeightedKnn {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let nf = self.schema.n_features();
        if self.ys.len() < self.limit {
            self.xs.extend_from_slice(x);
            self.ys.push(y as u32);
        } else {
            self.xs[self.head * nf..(self.head + 1) * nf].copy_from_slice(x);
            self.ys[self.head] = y as u32;
            self.head = (self.head + 1) % self.limit;
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        let n = self.ys.len();
        if n == 0 {
            return false;
        }
        let nf = self.schema.n_features();
        let nominal: Vec<bool> = (0..nf).map(|f| matches!(self.schema.kind(f), FeatureKind::Categorical(_))).collect();
        let k = self.k.min(n);
        // The k nearest, sorted by (distance, age); `age` 0 is the oldest.
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        for age in 0..n {
            let row = if n < self.limit { age } else { (self.head + age) % self.limit };
            let r = &self.xs[row * nf..(row + 1) * nf];
            let mut d = 0.0;
            for f in 0..nf {
                let (a, b) = (x[f], r[f]);
                let diff = if nominal[f] {
                    if a.is_nan() || b.is_nan() || a != b {
                        1.0
                    } else {
                        0.0
                    }
                } else if a.is_nan() && b.is_nan() {
                    1.0
                } else if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a - b
                };
                d += diff * diff;
            }
            let d = d.sqrt();
            if best.len() < k || d < best[k - 1].0 {
                let pos = best.partition_point(|e| e.0 <= d);
                best.insert(pos, (d, age));
                best.truncate(k);
            }
        }
        out.fill(0.0);
        for &(_, age) in &best {
            let w = if n == 1 { 2.0 } else { 2.0 - (n - 1 - age) as f64 / (n - 1) as f64 };
            out[self.ys[if n < self.limit { age } else { (self.head + age) % self.limit }] as usize] += w;
        }
        // Divide (not multiply by the inverse) so that exact ties between
        // classes resolve as in CapyMOA, which takes argmax(votes / total).
        let total: f64 = out.iter().sum();
        for v in out.iter_mut() {
            *v /= total;
        }
        true
    }

    fn reset(&mut self) {
        self.xs.clear();
        self.ys.clear();
        self.head = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.xs.capacity() * 8 + self.ys.capacity() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn rejects_bad_parameters() {
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        assert!(Knn::new(s.clone(), 0, 10).is_err());
        assert!(Knn::new(s, 3, 0).is_err());
    }

    #[test]
    fn matches_brute_force_and_forgets_old_instances() {
        let schema = Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Numeric, FeatureKind::Categorical(3)], 3).unwrap());
        let mut r = Rng::new(3);
        let mut knn = Knn::new(schema, 5, 50).unwrap();
        let mut rows: Vec<([f64; 3], usize)> = Vec::new();
        let mut p = [0.0; 3];
        for i in 0..400 {
            // Feature 0 has a 1000x larger scale: without range scaling it would dominate.
            let x = [r.next_f64() * 1000.0, r.next_f64(), r.below(3) as f64];
            let y = r.below(3) as usize;
            if i >= 50 && i % 7 == 0 {
                let has = knn.votes_into(&x, &mut p);
                assert!(has);
                let win = &rows[rows.len() - 50..];
                let range = |f: usize| {
                    let vals = win.iter().map(|w| w.0[f]);
                    vals.clone().fold(f64::MIN, f64::max) - vals.fold(f64::MAX, f64::min)
                };
                let (r0, r1) = (range(0), range(1));
                let mut d: Vec<(f64, usize, usize)> = win
                    .iter()
                    .enumerate()
                    .map(|(age, (w, y))| {
                        let a = (x[0] - w[0]) / r0;
                        let b = (x[1] - w[1]) / r1;
                        let c = (x[2] != w[2]) as u8 as f64;
                        (a * a + b * b + c * c, age, *y)
                    })
                    .collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut want = [0.0; 3];
                for (_, _, y) in &d[..5] {
                    want[*y] += 0.2;
                }
                for c in 0..3 {
                    assert!((p[c] - want[c]).abs() < 1e-12, "{p:?} vs {want:?}");
                }
            }
            knn.learn(&x, y, 1.0);
            rows.push((x, y));
            assert_eq!(knn.len(), rows.len().min(50));
        }
    }

    #[test]
    fn learns_a_simple_concept_with_missing_values() {
        let schema = Arc::new(Schema::numeric(2, 2).unwrap());
        let mut r = Rng::new(9);
        let mut knn = Knn::new(schema, 3, 500).unwrap().weighted(true);
        let (mut ok, mut n) = (0, 0);
        for i in 0..3000 {
            let mut x = [r.next_f64(), r.next_f64()];
            let y = (x[0] + x[1] > 1.0) as usize;
            if r.next_f64() < 0.05 {
                x[1] = f64::NAN;
            }
            if i > 500 {
                ok += (knn.predict(&x) == y) as usize;
                n += 1;
            }
            knn.learn(&x, y, 1.0);
        }
        assert!(ok as f64 / n as f64 > 0.93, "{}", ok as f64 / n as f64);
    }
}
