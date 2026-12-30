//! RS-Hash (Sathe & Aggarwal, ICDM 2016), sliding-window variant.
//!
//! Port of CapyMOA's own Python implementation
//! (`capymoa/anomaly/_rs_hash.py`, BSD-3-Clause). The random draws come from
//! this crate's generator and the hash function is a different one (CapyMOA
//! uses Python's `hash` of the grid cell), so results agree with CapyMOA in
//! distribution, not value by value.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::anomaly::AnomalyDetector;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

#[inline]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One base detector: a randomly shifted grid of cell width `f` over a
/// random subspace, with the number of window instances per cell kept in a
/// count-min sketch.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Component {
    f: f64,
    /// Per feature: the shift, or NaN if the feature is not in the subspace.
    shift: Vec<f64>,
    keys: Vec<u64>,
    /// `keys.len()` tables of `p` counters.
    counts: Vec<u32>,
}

impl Component {
    fn new(s: usize, d: usize, w: usize, p: usize, active: &[bool], rng: &mut Rng) -> Self {
        let inv = 1.0 / (s as f64).sqrt();
        let f = inv + (1.0 - 2.0 * inv) * rng.next_f64();
        let mut shift: Vec<f64> = (0..d).map(|_| f * rng.next_f64()).collect();
        // Subspace size: uniform in [1 + log(s)/2, log(s)] (logarithm in base max(2, 1/f)), at most d.
        let log = (s as f64).ln() / (1.0 / f).max(2.0).ln();
        let low = ((1.0 + 0.5 * log).ceil() as i64).max(1);
        let high = (log.floor() as i64).max(low);
        let r = ((low + rng.below((high - low + 1) as u32) as i64) as usize).min(d);
        // r distinct features (partial Fisher-Yates).
        let mut order: Vec<usize> = (0..d).collect();
        for i in 0..r {
            let j = i + rng.below((d - i) as u32) as usize;
            order.swap(i, j);
        }
        let mut chosen = vec![false; d];
        order[..r].iter().for_each(|j| chosen[*j] = true);
        for j in 0..d {
            if !(chosen[j] && active[j]) {
                shift[j] = f64::NAN;
            }
        }
        let keys = (0..w).map(|_| rng.next_u64()).collect();
        Self { f, shift, keys, counts: vec![0; w * p] }
    }

    /// Hash of the grid cell of (normalised) `x`.
    #[inline]
    fn cell(&self, x: &[f64]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for (v, shift) in x.iter().zip(&self.shift) {
            let cell = if shift.is_nan() { -1 } else { ((v + shift) / self.f).floor() as i64 };
            h = mix(h ^ cell as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        }
        h
    }

    #[inline]
    fn slot(&self, table: usize, cell: u64, p: usize) -> usize {
        table * p + (mix(cell ^ self.keys[table]) % p as u64) as usize
    }

    fn add(&mut self, cell: u64, p: usize) {
        for t in 0..self.keys.len() {
            let i = self.slot(t, cell, p);
            self.counts[i] += 1;
        }
    }

    fn remove(&mut self, cell: u64, p: usize) {
        for t in 0..self.keys.len() {
            let i = self.slot(t, cell, p);
            self.counts[i] = self.counts[i].saturating_sub(1);
        }
    }

    fn estimate(&self, cell: u64, p: usize) -> u32 {
        (0..self.keys.len()).map(|t| self.counts[self.slot(t, cell, p)]).min().unwrap_or(0)
    }
}

/// RS-Hash (`capymoa.anomaly.RSHash`).
///
/// An ensemble of `m` randomly shifted grids over random subspaces. The
/// score of an instance is minus the average over the grids of
/// `log2(1 + number of window instances in its cell)`: in
/// `[-log2(s + 1), 0]`, higher (closer to 0) = more anomalous. The window
/// holds the last `s` instances. Scores are 0.0 until `s` instances have
/// been seen; at that moment the grids are created and the minimum and
/// maximum of each feature over those first `s` instances are fixed for
/// good as the normalisation (as in CapyMOA; a feature that is constant in
/// them is ignored).
///
/// Memory: `m * w * p` 4-byte counters, 48 MB with the defaults.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RsHash {
    schema: Arc<Schema>,
    m: usize,
    s: usize,
    w: usize,
    p: usize,
    seed: u64,
    components: Vec<Component>,
    window: VecDeque<f64>,
    min: Vec<f64>,
    /// `max - min`, or 1 for a constant feature.
    range: Vec<f64>,
    /// The cell of each window instance in each component (`m` per
    /// instance, oldest first), so that taking an instance out of the
    /// window does not hash it again. Not saved: rebuilt from the window.
    #[serde(skip)]
    cells: VecDeque<u64>,
}

impl RsHash {
    /// CapyMOA defaults: `m` = 300 components, window `s` = 1000, `w` = 4
    /// hash tables of `p` = 10 000 cells per component.
    pub fn new(schema: Arc<Schema>, m: usize, s: usize, w: usize, p: usize, seed: u64) -> Result<Self> {
        if m == 0 || w == 0 || p == 0 {
            return Err(Error::InvalidConfig("m, w and p must be >= 1".into()));
        }
        if s < 5 {
            // f is drawn from [1/sqrt(s), 1 - 1/sqrt(s)], an empty interval below s = 4.
            return Err(Error::InvalidConfig(format!("s must be >= 5, got {s}")));
        }
        if schema.n_features() == 0 {
            return Err(Error::InvalidConfig("at least one feature is required".into()));
        }
        Ok(Self { schema, m, s, w, p, seed, components: Vec::new(), window: VecDeque::new(), min: Vec::new(), range: Vec::new(), cells: VecDeque::new() })
    }

    /// `true` once the first `s` instances have been seen and the grids exist.
    pub fn is_initialised(&self) -> bool {
        !self.components.is_empty()
    }

    fn normalise(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(&self.min).zip(&self.range).map(|((v, lo), r)| (v - lo) / r).collect()
    }

    fn initialise(&mut self) {
        let d = self.schema.n_features();
        let (mut min, mut max) = (vec![f64::INFINITY; d], vec![f64::NEG_INFINITY; d]);
        for (i, v) in self.window.iter().enumerate() {
            min[i % d] = min[i % d].min(*v);
            max[i % d] = max[i % d].max(*v);
        }
        let active: Vec<bool> = (0..d).map(|j| max[j] > min[j]).collect();
        self.range = (0..d).map(|j| if active[j] { max[j] - min[j] } else { 1.0 }).collect();
        self.min = min;
        self.components =
            (0..self.m).map(|i| Component::new(self.s, d, self.w, self.p, &active, &mut Rng::derive(self.seed, i as u64))).collect();
        self.cells = self.window_cells();
        let p = self.p;
        for row in 0..self.cells.len() / self.m {
            for (k, c) in self.components.iter_mut().enumerate() {
                c.add(self.cells[row * self.m + k], p);
            }
        }
    }

    /// The cells of every instance in the window, as `cells` keeps them.
    fn window_cells(&self) -> VecDeque<u64> {
        let rows: Vec<f64> = self.window.iter().copied().collect();
        let mut cells = VecDeque::with_capacity((self.s + 1) * self.m);
        for row in rows.chunks_exact(self.schema.n_features()) {
            let x = self.normalise(row);
            cells.extend(self.components.iter().map(|c| c.cell(&x)));
        }
        cells
    }

    /// Adds `x`, whose cells are `new`, to the window and takes the oldest instance out when it is full.
    fn slide(&mut self, x: &[f64], new: Vec<u64>) {
        if self.cells.len() != self.window.len() / x.len() * self.m {
            self.cells = self.window_cells(); // a model that has just been loaded
        }
        self.window.extend(x.iter().copied());
        let p = self.p;
        for (c, cell) in self.components.iter_mut().zip(&new) {
            c.add(*cell, p);
        }
        self.cells.extend(new);
        if self.window.len() > self.s * x.len() {
            self.window.drain(..x.len());
            for c in self.components.iter_mut() {
                c.remove(self.cells.pop_front().expect("one cell per component and instance"), p);
            }
        }
    }
}

impl AnomalyDetector for RsHash {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64]) {
        if self.components.is_empty() {
            self.window.extend(x.iter().copied());
            if self.window.len() >= self.s * x.len() {
                self.initialise();
            }
            return;
        }
        let z = self.normalise(x);
        let new = self.components.iter().map(|c| c.cell(&z)).collect();
        self.slide(x, new);
    }

    fn score(&self, x: &[f64]) -> f64 {
        if self.components.is_empty() {
            return 0.0;
        }
        let x = self.normalise(x);
        let total: f64 = self.components.iter().map(|c| (c.estimate(c.cell(&x), self.p) as f64 + 1.0).log2()).sum();
        -total / self.m as f64
    }

    /// Each component hashes the instance once, for the score and for the window.
    fn score_then_learn(&mut self, x: &[f64]) -> f64 {
        if self.components.is_empty() {
            self.learn(x);
            return 0.0;
        }
        let z = self.normalise(x);
        let new: Vec<u64> = self.components.iter().map(|c| c.cell(&z)).collect();
        let total: f64 = self.components.iter().zip(&new).map(|(c, cell)| (c.estimate(*cell, self.p) as f64 + 1.0).log2()).sum();
        self.slide(x, new);
        -total / self.m as f64
    }

    fn reset(&mut self) {
        self.components = Vec::new();
        self.window.clear();
        self.cells.clear();
        self.min.clear();
        self.range.clear();
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.window.capacity() * 8
            + self.components.iter().map(|c| c.counts.capacity() * 4 + c.shift.capacity() * 8 + c.keys.capacity() * 8).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomaly::test_util::{auc_on_cluster, schema};

    #[test]
    fn rejects_bad_parameters() {
        assert!(RsHash::new(schema(2), 0, 100, 4, 100, 1).is_err());
        assert!(RsHash::new(schema(2), 10, 4, 4, 100, 1).is_err());
        assert!(RsHash::new(schema(2), 10, 100, 0, 100, 1).is_err());
        assert!(RsHash::new(schema(2), 10, 100, 4, 0, 1).is_err());
    }

    /// Component parameters stay in the ranges of the paper: f in
    /// [1/sqrt(s), 1 - 1/sqrt(s)], shifts in [0, f), and a subspace of
    /// between 1 + log(s)/2 and log(s) features (base max(2, 1/f)).
    #[test]
    fn component_parameters_in_range() {
        let (s, d) = (1000usize, 30usize);
        let mut sizes = std::collections::BTreeSet::new();
        for seed in 0..300 {
            let c = Component::new(s, d, 2, 50, &vec![true; d], &mut Rng::new(seed));
            let inv = 1.0 / (s as f64).sqrt();
            assert!(c.f >= inv && c.f <= 1.0 - inv);
            let r = c.shift.iter().filter(|v| !v.is_nan()).count();
            let log = (s as f64).ln() / (1.0 / c.f).max(2.0).ln();
            assert!(r as f64 >= 1.0 + 0.5 * log && (r as f64 <= log || r as f64 == (1.0 + 0.5 * log).ceil()), "f {} r {r} log {log}", c.f);
            assert!(c.shift.iter().all(|v| v.is_nan() || (0.0..c.f).contains(v)));
            sizes.insert(r);
        }
        assert!(sizes.len() > 3, "{sizes:?}");
        // Inactive (constant) features never enter the subspace.
        let mut active = vec![true; d];
        active[3] = false;
        assert!((0..100).all(|seed| Component::new(s, d, 2, 50, &active, &mut Rng::new(seed)).shift[3].is_nan()));
    }

    /// The sketch counts exactly when there are no collisions: a point seen
    /// k times in the window scores -log2(k + 1) in every component, and
    /// the count goes back down when the copies leave the window.
    #[test]
    fn counts_by_hand() {
        let mut m = RsHash::new(schema(2), 20, 8, 4, 10_000, 1).unwrap();
        // Window of 8: corners define min 0 / max 1; the far corners are alone in their cells.
        let far = [[0.0, 0.0], [1.0, 1.0]];
        for i in 0..8 {
            assert_eq!(m.score(&[0.5, 0.5]), 0.0);
            assert!(!m.is_initialised());
            m.learn(&far[i % 2]);
        }
        assert!(m.is_initialised());
        // 4 copies of each corner in the window; a point in the same cell as (0, 0) in every grid: itself.
        assert!((m.score(&[0.0, 0.0]) + 5f64.log2()).abs() < 1e-12);
        assert!((m.score(&[1.0, 1.0]) + 5f64.log2()).abs() < 1e-12);
        // Slide the window: 8 new copies of (1, 1) push everything else out.
        for _ in 0..8 {
            m.learn(&[1.0, 1.0]);
        }
        assert!((m.score(&[1.0, 1.0]) + 9f64.log2()).abs() < 1e-12);
        assert_eq!(m.score(&[0.0, 0.0]), 0.0);
        assert_eq!(m.window.len(), 16);
        m.reset();
        assert_eq!(m.score(&[1.0, 1.0]), 0.0);
    }

    /// Measured AUC over seeds 1-5 (100 components, p = 2000, first 1000 instances not counted): 0.995-0.999.
    #[test]
    fn separates_outliers_from_a_cluster() {
        for seed in 1..=5u64 {
            let mut m = RsHash::new(schema(3), 100, 1000, 4, 2000, seed).unwrap();
            let a = auc_on_cluster(&mut m, seed, 1000);
            println!("seed {seed}: auc {a:.4}");
            assert!(a > 0.98, "seed {seed}: auc {a}");
        }
    }
}
