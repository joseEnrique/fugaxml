//! Self-Adjusting Memory kNN (SAM-kNN; Losing, Hammer & Wersing, ICDM 2016).
//!
//! * **STM** (short-term memory): the most recent instances. After each
//!   instance the window sizes `n, n/2, n/4, ... >= min_stm_size` are
//!   compared by their interleaved test-then-train error and the STM shrinks
//!   to the best one.
//! * **LTM** (long-term memory): instances discarded from the STM that do not
//!   contradict it. It is compressed class by class with k-means++ (half the
//!   points) when the total size limit is exceeded.
//! * **Cleaning**: for an STM instance `x` with label `y`, take its `k`
//!   nearest neighbours in the STM, let `t` be the largest distance among
//!   those with label `y`; among the `k` nearest neighbours of `x` in the set
//!   being cleaned, the ones with another label and distance `<= t` are
//!   deleted.
//! * **Prediction**: distance-weighted kNN on the STM, on the LTM and on
//!   both together (CM); the vote of the memory with the most correct
//!   predictions over the lifetime of the current STM is used.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::classifier::Classifier;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::{FeatureKind, Schema};

/// How the error of each candidate STM size is obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StmError {
    /// Incremental histories (one new prediction per instance and window);
    /// whenever a smaller window looks better than the whole STM its history
    /// is recomputed exactly before deciding.
    Incremental,
    /// Every window is evaluated from scratch after every instance
    /// (exact and quadratic in the STM size).
    Recalculate,
}

/// Parameters of [`SamKnn`]. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SamKnnConfig {
    /// Number of nearest neighbours that vote (default 5).
    pub k: usize,
    /// Maximum number of stored instances (STM + LTM).
    pub limit: usize,
    /// Smallest size the short-term memory may shrink to (default 50); must exceed `k`.
    pub min_stm_size: usize,
    /// Share of `limit` reserved for the LTM.
    pub relative_ltm_size: f64,
    /// How the error of each candidate STM size is obtained (default `Incremental`).
    pub stm_error: StmError,
    /// Treat a nominal feature as the number of its category. When `false`
    /// (default) a nominal feature contributes 0/1 to the squared distance
    /// and cluster centres take the most frequent category.
    pub nominal_as_numeric: bool,
    /// Seed of the k-means++ initialisation.
    pub seed: u64,
}

impl Default for SamKnnConfig {
    fn default() -> Self {
        Self {
            k: 5,
            limit: 5000,
            min_stm_size: 50,
            relative_ltm_size: 0.4,
            stm_error: StmError::Incremental,
            nominal_as_numeric: false,
            seed: 1,
        }
    }
}

/// The `k` smallest distances seen, in ascending order; equal distances keep
/// the order in which they were pushed (the lowest index first).
struct Nearest {
    k: usize,
    items: Vec<(f64, usize)>,
}

impl Nearest {
    fn new(k: usize) -> Self {
        Self { k, items: Vec::with_capacity(k + 1) }
    }

    #[inline]
    fn push(&mut self, d: f64, idx: usize) {
        if self.items.len() < self.k || d < self.items[self.k - 1].0 {
            let pos = self.items.partition_point(|e| e.0 <= d);
            self.items.insert(pos, (d, idx));
            self.items.truncate(self.k);
        }
    }
}

/// Vote of one neighbour at distance `d`.
#[inline]
fn vote(d: f64) -> f64 {
    1.0 / d.max(1e-9)
}

/// First maximum; class 0 for all-zero votes.
#[inline]
fn class_of(votes: &[f64]) -> usize {
    let mut best = 0;
    for (i, &v) in votes.iter().enumerate() {
        if v > votes[best] {
            best = i;
        }
    }
    best
}

struct Parts {
    stm: Vec<f64>,
    ltm: Vec<f64>,
    cm: Vec<f64>,
    /// Distances from the query to every STM instance.
    dist_stm: Vec<f64>,
}

/// SAM-kNN classifier. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SamKnn {
    schema: Arc<Schema>,
    cfg: SamKnnConfig,
    max_ltm: usize,
    max_stm: usize,
    /// Number of categories of the features compared by equality (0 = numeric).
    nominal: Vec<u32>,
    all_numeric: bool,
    stm_x: Vec<f64>,
    stm_y: Vec<u32>,
    /// `dist[i][j]`: distance between STM instances `i` and `i - 1 - j`
    /// (stored backwards so that dropping the oldest instances only truncates rows).
    dist: Vec<Vec<f64>>,
    ltm_x: Vec<f64>,
    ltm_y: Vec<u32>,
    /// 1 = the memory predicted the instance correctly; one entry per STM instance.
    hist_stm: Vec<u8>,
    hist_ltm: Vec<u8>,
    hist_cm: Vec<u8>,
    /// Test-then-train prediction history of the STM suffix that starts at the key.
    pred_hist: BTreeMap<usize, VecDeque<u8>>,
    rng: Rng,
}

impl SamKnn {
    /// Builds empty memories; fails when `k` is 0, `min_stm_size` is not above `k`,
    /// `relative_ltm_size` is outside `(0, 1)` or `limit` leaves no room for a memory.
    pub fn new(schema: Arc<Schema>, cfg: SamKnnConfig) -> Result<Self> {
        if cfg.k == 0 {
            return Err(Error::InvalidConfig("k must be >= 1".into()));
        }
        if cfg.min_stm_size <= cfg.k {
            return Err(Error::InvalidConfig("min_stm_size must be greater than k".into()));
        }
        if !(cfg.relative_ltm_size > 0.0 && cfg.relative_ltm_size < 1.0) {
            return Err(Error::InvalidConfig("relative_ltm_size must be in (0, 1)".into()));
        }
        let max_ltm = (cfg.relative_ltm_size * cfg.limit as f64) as usize;
        let max_stm = cfg.limit.saturating_sub(max_ltm);
        if max_ltm == 0 || max_stm == 0 {
            return Err(Error::InvalidConfig("limit is too small: both memories need room for at least one instance".into()));
        }
        let nominal = (0..schema.n_features())
            .map(|f| match schema.kind(f) {
                FeatureKind::Categorical(c) if !cfg.nominal_as_numeric => c as u32,
                _ => 0,
            })
            .collect::<Vec<u32>>();
        let all_numeric = nominal.iter().all(|&c| c == 0);
        let rng = Rng::new(cfg.seed);
        Ok(Self {
            schema,
            cfg,
            max_ltm,
            max_stm,
            nominal,
            all_numeric,
            stm_x: Vec::new(),
            stm_y: Vec::new(),
            dist: Vec::new(),
            ltm_x: Vec::new(),
            ltm_y: Vec::new(),
            hist_stm: Vec::new(),
            hist_ltm: Vec::new(),
            hist_cm: Vec::new(),
            pred_hist: BTreeMap::new(),
            rng,
        })
    }

    /// Instances in the short-term memory.
    pub fn stm_len(&self) -> usize {
        self.stm_y.len()
    }

    /// Instances in the long-term memory.
    pub fn ltm_len(&self) -> usize {
        self.ltm_y.len()
    }

    /// Rows of the short-term memory (oldest first) and their labels.
    pub fn stm(&self) -> (&[f64], &[u32]) {
        (&self.stm_x, &self.stm_y)
    }

    /// Rows of the long-term memory and their labels.
    pub fn ltm(&self) -> (&[f64], &[u32]) {
        (&self.ltm_x, &self.ltm_y)
    }

    /// Correct predictions of (STM, LTM, combined memory) over the current STM.
    pub fn history_sums(&self) -> (usize, usize, usize) {
        let s = |h: &[u8]| h.iter().map(|&v| v as usize).sum();
        (s(&self.hist_stm), s(&self.hist_ltm), s(&self.hist_cm))
    }

    #[inline]
    fn diff(&self, f: usize, a: f64, b: f64) -> f64 {
        if a.is_nan() || b.is_nan() {
            0.0 // a missing value is ignored
        } else if self.nominal[f] > 0 {
            (a != b) as u8 as f64
        } else {
            a - b
        }
    }

    #[inline]
    fn sq_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        let mut s = 0.0;
        if self.all_numeric {
            // Same result as the general branch (a missing value gives a NaN
            // difference, which is skipped), in a form the compiler vectorises.
            for (&u, &v) in a.iter().zip(b) {
                let d = u - v;
                s += if d == d { d * d } else { 0.0 };
            }
            return s;
        }
        for f in 0..a.len() {
            let d = self.diff(f, a[f], b[f]);
            s += d * d;
        }
        s
    }

    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> f64 {
        self.sq_distance(a, b).sqrt()
    }

    /// Distance between STM instances `i` and `j` (`i != j`).
    #[inline]
    fn stm_dist(&self, i: usize, j: usize) -> f64 {
        if j < i {
            self.dist[i][i - 1 - j]
        } else {
            self.dist[j][j - 1 - i]
        }
    }

    fn parts(&self, x: &[f64]) -> Parts {
        let nc = self.schema.n_classes();
        let nf = self.schema.n_features();
        let mut p = Parts { stm: vec![0.0; nc], ltm: vec![0.0; nc], cm: vec![0.0; nc], dist_stm: Vec::with_capacity(self.stm_len() + 1) };
        if self.stm_y.is_empty() {
            return p;
        }
        let k = self.cfg.k;
        let mut near = Nearest::new(k);
        for (j, row) in self.stm_x.chunks_exact(nf).enumerate() {
            let d = self.distance(x, row);
            p.dist_stm.push(d);
            near.push(d, j);
        }
        for &(d, j) in &near.items {
            p.stm[self.stm_y[j] as usize] += vote(d);
        }
        if self.ltm_y.is_empty() {
            p.cm.copy_from_slice(&p.stm);
            return p;
        }
        // The combined memory is the STM followed by the LTM.
        let n = self.stm_len();
        let mut near_ltm = Nearest::new(k);
        for (j, row) in self.ltm_x.chunks_exact(nf).enumerate() {
            let d = self.distance(x, row);
            near_ltm.push(d, j);
            near.push(d, n + j);
        }
        for &(d, j) in &near_ltm.items {
            p.ltm[self.ltm_y[j] as usize] += vote(d);
        }
        for &(d, j) in &near.items {
            let y = if j < n { self.stm_y[j] } else { self.ltm_y[j - n] };
            p.cm[y as usize] += vote(d);
        }
        p
    }

    fn chosen<'a>(&self, p: &'a Parts) -> &'a [f64] {
        let (a, b, c) = self.history_sums();
        if a >= b && a >= c {
            &p.stm
        } else if b >= c {
            &p.ltm
        } else {
            &p.cm
        }
    }

    fn write_votes(&self, p: &Parts, out: &mut [f64]) -> bool {
        out.copy_from_slice(self.chosen(p));
        let total: f64 = out.iter().sum();
        if !(total > 0.0) {
            return false;
        }
        for v in out.iter_mut() {
            *v /= total;
        }
        true
    }

    fn learn_parts(&mut self, x: &[f64], y: usize, p: Parts) {
        // Recorded when the label is given, which under test-then-train is
        // the same as recording them at prediction time.
        self.hist_stm.push((class_of(&p.stm) == y) as u8);
        self.hist_ltm.push((class_of(&p.ltm) == y) as u8);
        self.hist_cm.push((class_of(&p.cm) == y) as u8);

        self.stm_x.extend_from_slice(x);
        self.stm_y.push(y as u32);
        let mut row = p.dist_stm;
        row.reverse();
        self.dist.push(row);

        self.memory_size_check();
        // Clean the LTM with the new instance.
        let (mut bx, mut by) = (std::mem::take(&mut self.ltm_x), std::mem::take(&mut self.ltm_y));
        self.clean(&mut bx, &mut by, true);
        self.ltm_x = bx;
        self.ltm_y = by;

        let n = self.stm_len();
        let new_size = self.new_stm_size();
        if new_size < n {
            let drop = n - new_size;
            let nf = self.schema.n_features();
            let mut dx: Vec<f64> = self.stm_x.drain(..drop * nf).collect();
            let mut dy: Vec<u32> = self.stm_y.drain(..drop).collect();
            self.drop_dist_front(drop);
            self.adapt_histories(drop);
            // Only what does not contradict the new STM goes to the LTM.
            self.clean(&mut dx, &mut dy, false);
            self.ltm_x.append(&mut dx);
            self.ltm_y.append(&mut dy);
            self.memory_size_check();
        }
    }

    fn drop_dist_front(&mut self, d: usize) {
        self.dist.drain(..d);
        for (i, row) in self.dist.iter_mut().enumerate() {
            row.truncate(i);
        }
    }

    fn adapt_histories(&mut self, d: usize) {
        for h in [&mut self.hist_stm, &mut self.hist_ltm, &mut self.hist_cm] {
            let d = d.min(h.len());
            h.drain(..d);
        }
    }

    fn memory_size_check(&mut self) {
        if self.stm_len() + self.ltm_len() <= self.max_stm + self.max_ltm {
            return;
        }
        if self.ltm_len() > self.max_ltm {
            self.cluster_down();
        } else {
            // The STM is full: its oldest instances go straight to the LTM.
            let shift = (self.max_ltm - self.ltm_len() + 1).min(self.stm_len());
            let nf = self.schema.n_features();
            self.ltm_x.extend(self.stm_x.drain(..shift * nf));
            self.ltm_y.extend(self.stm_y.drain(..shift));
            self.drop_dist_front(shift);
            self.cluster_down();
            self.pred_hist.clear();
            self.adapt_histories(shift);
        }
    }

    /// Deletes from `(bx, by)` what contradicts STM instance `i`.
    fn clean_single(&self, i: usize, bx: &mut Vec<f64>, by: &mut Vec<u32>) {
        if by.is_empty() {
            return;
        }
        let nf = self.schema.n_features();
        let k = self.cfg.k;
        let y = self.stm_y[i];
        let mut near = Nearest::new(k);
        for j in 0..self.stm_len() {
            if j != i {
                near.push(self.stm_dist(i, j), j);
            }
        }
        let mut threshold = 0.0;
        for &(d, j) in &near.items {
            if self.stm_y[j] == y && d > threshold {
                threshold = d;
            }
        }
        let x = &self.stm_x[i * nf..(i + 1) * nf];
        let mut near_b = Nearest::new(k);
        for (j, row) in bx.chunks_exact(nf).enumerate() {
            near_b.push(self.distance(x, row), j);
        }
        let mut delete: Vec<usize> = near_b.items.iter().filter(|&&(d, j)| by[j] != y && d <= threshold).map(|&(_, j)| j).collect();
        delete.sort_unstable_by(|a, b| b.cmp(a));
        for j in delete {
            bx.drain(j * nf..(j + 1) * nf);
            by.remove(j);
        }
    }

    fn clean(&self, bx: &mut Vec<f64>, by: &mut Vec<u32>, only_last: bool) {
        let n = self.stm_len();
        if by.is_empty() || n <= self.cfg.k {
            return;
        }
        if only_last {
            self.clean_single(n - 1, bx, by);
        } else {
            for i in 0..n {
                self.clean_single(i, bx, by);
            }
        }
    }

    /// Replaces the LTM instances of each class by half as many k-means centres.
    fn cluster_down(&mut self) {
        let nf = self.schema.n_features();
        let (mut new_x, mut new_y) = (Vec::new(), Vec::new());
        for c in 0..self.schema.n_classes() as u32 {
            // The points of a class are collected from the newest to the oldest.
            let mut pts = Vec::new();
            for j in (0..self.ltm_len()).rev() {
                if self.ltm_y[j] == c {
                    pts.extend_from_slice(&self.ltm_x[j * nf..(j + 1) * nf]);
                }
            }
            let n = pts.len() / nf;
            if n == 0 {
                continue;
            }
            let k = (n / 2).max(1);
            new_x.extend(self.k_means(&pts, n, k));
            new_y.extend(std::iter::repeat(c).take(k));
        }
        self.ltm_x = new_x;
        self.ltm_y = new_y;
    }

    /// k-means++ seeding followed by Lloyd iterations until the assignment
    /// of points to centres repeats.
    fn k_means(&mut self, pts: &[f64], n: usize, k: usize) -> Vec<f64> {
        let nf = self.schema.n_features();
        let row = |j: usize| &pts[j * nf..(j + 1) * nf];
        let first = self.rng.below(n as u32) as usize;
        let mut cen = row(first).to_vec();
        let mut min_d = vec![f64::INFINITY; n];
        for c in 1..k {
            let last = &cen[(c - 1) * nf..c * nf];
            let mut total = 0.0;
            for j in 0..n {
                let d = self.sq_distance(row(j), last);
                if d < min_d[j] {
                    min_d[j] = d;
                }
                total += min_d[j];
            }
            let mut pick = 0;
            if total != 0.0 {
                let r = self.rng.next_f64() * total;
                let mut cum = 0.0;
                pick = n - 1;
                for (j, &d) in min_d.iter().enumerate() {
                    cum += d;
                    if cum >= r {
                        pick = j;
                        break;
                    }
                }
            }
            cen.extend_from_slice(row(pick));
        }

        let mut assign = vec![u32::MAX; n];
        let mut next = vec![0u32; n];
        let mut before_last: Vec<u32> = Vec::new();
        let mut repeats = 0;
        // Lloyd's algorithm stops when an assignment repeats. With duplicated
        // points and tied distances the assignment can alternate for ever
        // between two states; a few alternations are
        // normal on the way to convergence, so the loop gives up after 8.
        for _ in 0..10_000 {
            for j in 0..n {
                let p = row(j);
                let (mut best, mut best_sq, mut best_d) = (0u32, f64::INFINITY, f64::INFINITY);
                for c in 0..k {
                    let sq = self.sq_distance(p, &cen[c * nf..(c + 1) * nf]);
                    if sq < best_sq {
                        // Compared after the square root: two
                        // different squares can give the same distance, and
                        // then the first centre keeps the point.
                        let d = sq.sqrt();
                        if d < best_d {
                            best = c as u32;
                            best_sq = sq;
                            best_d = d;
                        }
                    }
                }
                next[j] = best;
            }
            if next == assign {
                break;
            }
            if next == before_last {
                repeats += 1;
                if repeats > 8 {
                    break;
                }
            }
            before_last.clone_from(&assign);
            std::mem::swap(&mut assign, &mut next);
            let mut sums = vec![0.0f64; k * nf];
            let mut present = vec![0.0f64; k * nf];
            let mut count = vec![0u32; k];
            for j in 0..n {
                let c = assign[j] as usize;
                count[c] += 1;
                for (f, &v) in row(j).iter().enumerate() {
                    if !v.is_nan() {
                        sums[c * nf + f] += v;
                        present[c * nf + f] += 1.0;
                    }
                }
            }
            for c in 0..k {
                if count[c] == 0 {
                    continue; // an empty cluster keeps its centre
                }
                for f in 0..nf {
                    cen[c * nf + f] = if present[c * nf + f] > 0.0 { sums[c * nf + f] / present[c * nf + f] } else { f64::NAN };
                }
            }
            // Nominal features: the most frequent category of the cluster.
            for f in 0..nf {
                let card = self.nominal[f] as usize;
                if card == 0 {
                    continue;
                }
                let mut freq = vec![0u32; k * card];
                for j in 0..n {
                    let v = row(j)[f];
                    if !v.is_nan() && (v as usize) < card {
                        freq[assign[j] as usize * card + v as usize] += 1;
                    }
                }
                for c in 0..k {
                    if count[c] == 0 {
                        continue;
                    }
                    let fr = &freq[c * card..(c + 1) * card];
                    let mut mode = 0;
                    for (v, &q) in fr.iter().enumerate() {
                        if q > fr[mode] {
                            mode = v;
                        }
                    }
                    cen[c * nf + f] = if fr[mode] > 0 { mode as f64 } else { f64::NAN };
                }
            }
        }
        cen
    }

    /// Is STM instance `i` classified correctly by the kNN of the instances
    /// `start..i`?
    fn correct(&self, start: usize, i: usize, votes: &mut [f64]) -> u8 {
        let mut near = Nearest::new(self.cfg.k);
        let row = &self.dist[i];
        for j in start..i {
            near.push(row[i - 1 - j], j);
        }
        votes.fill(0.0);
        for &(d, j) in &near.items {
            votes[self.stm_y[j] as usize] += vote(d);
        }
        (class_of(votes) == self.stm_y[i] as usize) as u8
    }

    /// Appends the predictions that are missing in the history of the STM
    /// suffix starting at `start`.
    fn extend_history(&self, start: usize, h: &mut VecDeque<u8>, votes: &mut [f64]) {
        for i in start + self.cfg.k + h.len()..self.stm_len() {
            h.push_back(self.correct(start, i, votes));
        }
    }

    fn error_rate(h: &VecDeque<u8>) -> f64 {
        if h.is_empty() {
            return f64::INFINITY;
        }
        1.0 - h.iter().map(|&v| v as usize).sum::<usize>() as f64 / h.len() as f64
    }

    fn new_stm_size(&mut self) -> usize {
        let n = self.stm_len();
        if n < 2 * self.cfg.min_stm_size {
            return n;
        }
        let mut sizes = Vec::new();
        let mut m = n;
        while m >= self.cfg.min_stm_size {
            sizes.push(m);
            m /= 2;
        }
        let first_min = |errs: &[f64]| {
            let mut b = 0;
            for (i, &e) in errs.iter().enumerate() {
                if e < errs[b] {
                    b = i;
                }
            }
            b
        };
        let mut votes = vec![0.0; self.schema.n_classes()];
        if self.cfg.stm_error == StmError::Recalculate {
            let errs: Vec<f64> = sizes
                .iter()
                .map(|&m| {
                    let mut h = VecDeque::new();
                    self.extend_history(n - m, &mut h, &mut votes);
                    Self::error_rate(&h)
                })
                .collect();
            return sizes[first_min(&errs)];
        }
        let mut errs = Vec::with_capacity(sizes.len());
        for &m in &sizes {
            let start = n - m;
            let mut h = match self.pred_hist.remove(&start) {
                Some(h) => h,
                None => match start.checked_sub(1).and_then(|prev| self.pred_hist.remove(&prev)) {
                    // The window moved one instance forward: its first prediction leaves.
                    Some(mut h) => {
                        h.pop_front();
                        h
                    }
                    None => VecDeque::new(),
                },
            };
            self.extend_history(start, &mut h, &mut votes);
            errs.push(Self::error_rate(&h));
            self.pred_hist.insert(start, h);
        }
        let mut best = first_min(&errs);
        if best > 0 {
            {
                // The histories of moved windows are approximations: check
                // exactly every window that looks better than the whole STM.
                for i in 1..sizes.len() {
                    if errs[i] < errs[0] {
                        let start = n - sizes[i];
                        let mut h = VecDeque::new();
                        self.extend_history(start, &mut h, &mut votes);
                        errs[i] = Self::error_rate(&h);
                        self.pred_hist.insert(start, h);
                    }
                }
                best = first_min(&errs);
            }
            if best > 0 {
                // The STM will start at the chosen window: forget the larger
                // windows and renumber the others.
                for _ in 0..best {
                    self.pred_hist.pop_first();
                }
                let first = *self.pred_hist.keys().next().expect("the chosen window has a history");
                self.pred_hist = std::mem::take(&mut self.pred_hist).into_iter().map(|(key, h)| (key - first, h)).collect();
            }
        }
        sizes[best]
    }
}

impl Classifier for SamKnn {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if weight > 0.0 {
            let p = self.parts(x);
            self.learn_parts(x, y, p);
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        let p = self.parts(x);
        self.write_votes(&p, out)
    }

    /// Shares the neighbour search between the prediction and the update.
    fn test_then_train(&mut self, x: &[f64], y: usize, weight: f64, out: &mut [f64]) -> bool {
        let p = self.parts(x);
        let has = self.write_votes(&p, out);
        if weight > 0.0 {
            self.learn_parts(x, y, p);
        }
        has
    }

    fn reset(&mut self) {
        self.stm_x.clear();
        self.stm_y.clear();
        self.dist.clear();
        self.ltm_x.clear();
        self.ltm_y.clear();
        self.hist_stm.clear();
        self.hist_ltm.clear();
        self.hist_cm.clear();
        self.pred_hist.clear();
        self.rng = Rng::new(self.cfg.seed);
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.stm_x.capacity() + self.ltm_x.capacity()) * 8
            + (self.stm_y.capacity() + self.ltm_y.capacity()) * 4
            + self.dist.iter().map(|r| r.capacity() * 8 + std::mem::size_of::<Vec<f64>>()).sum::<usize>()
            + self.hist_stm.capacity() * 3
            + self.pred_hist.values().map(|h| h.capacity() + 32).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_parameters() {
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        let bad = |f: fn(&mut SamKnnConfig)| {
            let mut c = SamKnnConfig::default();
            f(&mut c);
            SamKnn::new(s.clone(), c).is_err()
        };
        assert!(bad(|c| c.k = 0));
        assert!(bad(|c| c.min_stm_size = 5));
        assert!(bad(|c| c.relative_ltm_size = 1.0));
        assert!(bad(|c| c.limit = 1));
        assert!(SamKnn::new(s.clone(), SamKnnConfig::default()).is_ok());
    }

    fn concept(r: &mut Rng, flipped: bool) -> ([f64; 2], usize) {
        let x = [r.next_f64(), r.next_f64()];
        let y = (x[0] + x[1] > 1.0) as usize;
        (x, if flipped { 1 - y } else { y })
    }

    #[test]
    fn memories_respect_the_limits_and_the_stm_shrinks_on_drift() {
        let schema = Arc::new(Schema::numeric(2, 2).unwrap());
        let cfg = SamKnnConfig { k: 3, limit: 1000, min_stm_size: 10, ..Default::default() };
        let mut m = SamKnn::new(schema, cfg).unwrap();
        let mut r = Rng::new(5);
        let mut p = [0.0; 2];
        let (mut ok_before, mut ok_after) = (0, 0);
        let mut ltm_before = 0;
        for i in 0..3000 {
            let (x, y) = concept(&mut r, i >= 1500);
            let has = m.test_then_train(&x, y, 1.0, &mut p);
            let pred = if has { crate::argmax(&p) } else { 0 };
            if (1000..1500).contains(&i) {
                ok_before += (pred == y) as usize;
            }
            if (2500..3000).contains(&i) {
                ok_after += (pred == y) as usize;
            }
            assert!(m.stm_len() + m.ltm_len() <= 1000, "{} + {}", m.stm_len(), m.ltm_len());
            assert_eq!(m.hist_stm.len(), m.stm_len());
            assert_eq!(m.dist.len(), m.stm_len());
            if i == 1499 {
                ltm_before = m.ltm_len();
            }
            if i == 1560 {
                // The new concept contradicts the LTM, which is cleaned
                // (measured: 775 instances before the drift, 653 after 60).
                eprintln!("LTM {} -> {}", ltm_before, m.ltm_len());
                assert!(m.ltm_len() + 50 < ltm_before, "{} -> {}", ltm_before, m.ltm_len());
            }
        }
        assert!(ok_before > 450 && ok_after > 450, "{ok_before} {ok_after}");
    }

    #[test]
    fn test_then_train_equals_predict_then_learn_and_reset_restores() {
        let schema = Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Categorical(3)], 2).unwrap());
        let cfg = SamKnnConfig { k: 3, limit: 120, min_stm_size: 8, ..Default::default() };
        let mut a = SamKnn::new(schema.clone(), cfg.clone()).unwrap();
        let mut b = SamKnn::new(schema, cfg).unwrap();
        let mut r = Rng::new(11);
        let run = |a: &mut SamKnn, b: &mut SamKnn, r: &mut Rng| {
            let (mut pa, mut pb) = ([0.0; 2], [0.0; 2]);
            let mut trace = Vec::new();
            for i in 0..1500 {
                let mut x = [r.next_f64(), r.below(3) as f64];
                let y = ((x[0] > 0.5) ^ (x[1] == 2.0) ^ (i > 700)) as usize;
                if r.next_f64() < 0.03 {
                    x[0] = f64::NAN;
                }
                let ha = a.test_then_train(&x, y, 1.0, &mut pa);
                let hb = b.votes_into(&x, &mut pb);
                b.learn(&x, y, 1.0);
                assert_eq!(ha, hb);
                if ha {
                    assert_eq!(pa, pb);
                }
                trace.push((ha, pa));
            }
            trace
        };
        let first = run(&mut a, &mut b, &mut r);
        assert!(a.ltm_len() > 0);
        a.reset();
        b.reset();
        assert_eq!((a.stm_len(), a.ltm_len()), (0, 0));
        let again = run(&mut a, &mut b, &mut Rng::new(11));
        assert_eq!(first, again);
    }

    #[test]
    fn exact_recalculation_agrees_with_brute_force_window_choice() {
        // With `Recalculate` the chosen size is the argmin of the exact
        // interleaved test-then-train error over n, n/2, n/4, ...
        let schema = Arc::new(Schema::numeric(2, 2).unwrap());
        let cfg = SamKnnConfig { k: 1, limit: 400, min_stm_size: 8, stm_error: StmError::Recalculate, ..Default::default() };
        let mut m = SamKnn::new(schema, cfg).unwrap();
        let mut r = Rng::new(2);
        for i in 0..300 {
            let (x, y) = concept(&mut r, i >= 150);
            let (sx, sy) = (m.stm_x.clone(), m.stm_y.clone());
            m.learn(&x, y, 1.0);
            let mut xs = sx;
            xs.extend_from_slice(&x);
            let mut ys = sy;
            ys.push(y as u32);
            let n = ys.len();
            if n < 16 {
                assert_eq!(m.stm_len(), n);
                continue;
            }
            let err = |start: usize| {
                let mut right = 0;
                for i in start + 1..n {
                    let (mut bd, mut by) = (f64::INFINITY, 0);
                    for j in start..i {
                        let d = ((xs[2 * i] - xs[2 * j]).powi(2) + (xs[2 * i + 1] - xs[2 * j + 1]).powi(2)).sqrt();
                        if d < bd {
                            bd = d;
                            by = ys[j];
                        }
                    }
                    right += (by == ys[i]) as usize;
                }
                1.0 - right as f64 / (n - start - 1) as f64
            };
            let (mut best, mut best_e, mut size) = (n, err(0), n / 2);
            while size >= 8 {
                let e = err(n - size);
                if e < best_e {
                    best = size;
                    best_e = e;
                }
                size /= 2;
            }
            assert_eq!(m.stm_len(), best, "instance {i}");
        }
    }
}
