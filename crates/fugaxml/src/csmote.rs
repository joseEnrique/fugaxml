//! C-SMOTE: continuous synthetic minority oversampling for imbalanced
//! streams (Bernardo, Gomes, Montiel, Pfahringer, Bifet & Della Valle, 2020).
//!
//! A meta-strategy around a base classifier for **binary** problems.
//! Implemented from the paper; the points the paper leaves open are settled
//! as follows:
//!
//! * every instance trains the base learner and enters a window whose length
//!   is managed by ADWIN on the class label, so that a change of the class
//!   proportions forgets the old instances;
//! * each class `c` has a total `T_c` = instances of `c` in the window + all
//!   synthetic instances ever generated for `c` (the generated counts are
//!   cumulative: they are not reduced when the window shrinks);
//! * while `min(T_0, T_1) / (T_0 + T_1) < threshold`, and provided the class
//!   with the smaller total has more than `min_size_allowed` instances in
//!   the window, a synthetic instance of that class is generated and given
//!   to the base learner;
//! * a synthetic instance (online SMOTE): a random instance of the class not
//!   yet used during this update; one of its `neighbors` nearest neighbours
//!   of the same class at random (Euclidean distance with every numeric
//!   feature divided by its range in the class, nominal mismatch = 1); each
//!   numeric feature is interpolated with its own uniform gap, a nominal
//!   feature takes the most frequent value among the instance and its
//!   neighbours;
//! * a second ADWIN watches the error of the base learner (measured on the
//!   instance after training on it); when it
//!   signals a change towards a higher error the base learner is reset.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::classifier::Classifier;
use crate::drift::Adwin;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::{FeatureKind, Schema};

/// Parameters of [`Csmote`]. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CsmoteConfig {
    /// Neighbours considered by SMOTE (CapyMOA's wrapper uses 10).
    pub neighbors: usize,
    /// Share of the smaller class that is restored, in `(0, 0.5]`.
    pub threshold: f64,
    /// SMOTE needs more than this many window instances of the class.
    pub min_size_allowed: usize,
    /// Reset the base learner when ADWIN detects that its error grew.
    pub drift_detection: bool,
    /// Seed of the generator that draws the synthetic instances (default 1).
    pub seed: u64,
}

impl Default for CsmoteConfig {
    fn default() -> Self {
        Self { neighbors: 5, threshold: 0.5, min_size_allowed: 100, drift_detection: true, seed: 1 }
    }
}

/// C-SMOTE around the base classifier `C`. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Csmote<C> {
    schema: Arc<Schema>,
    cfg: CsmoteConfig,
    base: C,
    /// Labels of the window, oldest first.
    window: VecDeque<u8>,
    /// Window instances of each class, oldest first.
    sets: [VecDeque<Vec<f64>>; 2],
    /// Synthetic instances generated so far for each class.
    generated: [u64; 2],
    label_adwin: Adwin,
    error_adwin: Adwin,
    rng: Rng,
    n_resets: u64,
}

impl<C: Classifier> Csmote<C> {
    /// Wraps `base`; fails when its schema differs from `schema`, the schema does not have
    /// two classes or a parameter is out of range.
    pub fn new(schema: Arc<Schema>, base: C, cfg: CsmoteConfig) -> Result<Self> {
        if base.schema() != &*schema {
            return Err(Error::InvalidConfig("base learner schema differs from the C-SMOTE schema".into()));
        }
        if schema.n_classes() != 2 {
            return Err(Error::InvalidConfig(format!("C-SMOTE is defined for two classes, the schema has {}", schema.n_classes())));
        }
        if cfg.neighbors == 0 {
            return Err(Error::InvalidConfig("neighbors must be >= 1".into()));
        }
        if !(cfg.threshold > 0.0 && cfg.threshold <= 0.5) {
            return Err(Error::InvalidConfig(format!("threshold must be in (0, 0.5], got {}", cfg.threshold)));
        }
        if cfg.min_size_allowed == 0 {
            return Err(Error::InvalidConfig("min_size_allowed must be >= 1".into()));
        }
        let adwin = Adwin::new(Adwin::DEFAULT_DELTA)?;
        let rng = Rng::new(cfg.seed);
        Ok(Self {
            schema,
            cfg,
            base,
            window: VecDeque::new(),
            sets: [VecDeque::new(), VecDeque::new()],
            generated: [0, 0],
            label_adwin: adwin.clone(),
            error_adwin: adwin,
            rng,
            n_resets: 0,
        })
    }

    /// The base classifier, trained on the real and the synthetic instances.
    pub fn base(&self) -> &C {
        &self.base
    }

    /// Instances in the window.
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Window instances of each class.
    pub fn class_counts(&self) -> [usize; 2] {
        [self.sets[0].len(), self.sets[1].len()]
    }

    /// Synthetic instances generated so far for each class.
    pub fn n_generated(&self) -> [u64; 2] {
        self.generated
    }

    /// Times the base learner was reset by the drift detector.
    pub fn n_resets(&self) -> u64 {
        self.n_resets
    }

    fn totals(&self) -> [f64; 2] {
        [(self.sets[0].len() as u64 + self.generated[0]) as f64, (self.sets[1].len() as u64 + self.generated[1]) as f64]
    }

    /// One synthetic instance of class `side`; `used` holds the seeds
    /// already taken during this update.
    fn generate(&mut self, side: usize, used: &mut Vec<u32>) -> Vec<f64> {
        let set = &self.sets[side];
        let m = set.len();
        let nf = self.schema.n_features();
        let seed = loop {
            let a = self.rng.below(m as u32);
            if !used.contains(&a) {
                break a;
            }
        };
        used.push(seed);
        if used.len() == m {
            used.clear();
        }
        let seed = seed as usize;
        let nominal: Vec<u32> = (0..nf)
            .map(|f| match self.schema.kind(f) {
                FeatureKind::Categorical(c) => c,
                FeatureKind::Numeric => 0,
            })
            .collect();
        // 1 / range of each numeric feature within the class.
        let mut scale = vec![0.0f64; nf];
        for f in 0..nf {
            if nominal[f] == 0 {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for row in set {
                    let v = row[f];
                    if !v.is_nan() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if hi > lo {
                    scale[f] = 1.0 / (hi - lo);
                }
            }
        }
        let x = &set[seed];
        let mut dist: Vec<(f64, u32)> = Vec::with_capacity(m - 1);
        for (j, row) in set.iter().enumerate() {
            if j == seed {
                continue;
            }
            let mut d = 0.0;
            for f in 0..nf {
                let (a, b) = (x[f], row[f]);
                let diff = if a.is_nan() || b.is_nan() {
                    1.0
                } else if nominal[f] > 0 {
                    (a != b) as u8 as f64
                } else {
                    (a - b) * scale[f]
                };
                d += diff * diff;
            }
            dist.push((d, j as u32));
        }
        let k = self.cfg.neighbors.min(m - 1);
        let by_distance = |a: &(f64, u32), b: &(f64, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if k < dist.len() {
            dist.select_nth_unstable_by(k - 1, by_distance);
            dist.truncate(k);
        }
        dist.sort_unstable_by(by_distance);
        let other = &set[dist[self.rng.below(k as u32) as usize].1 as usize];
        let mut out = Vec::with_capacity(nf);
        for f in 0..nf {
            if nominal[f] == 0 {
                let gap = self.rng.next_f64();
                out.push(x[f] + gap * (other[f] - x[f]));
            } else {
                let mut freq = vec![0u32; nominal[f] as usize];
                let mut count = |v: f64| {
                    if !v.is_nan() && (v as usize) < freq.len() {
                        freq[v as usize] += 1;
                    }
                };
                count(x[f]);
                for &(_, j) in &dist {
                    count(set[j as usize][f]);
                }
                let mut mode = 0;
                for (v, &q) in freq.iter().enumerate() {
                    if q > freq[mode] {
                        mode = v;
                    }
                }
                out.push(if freq[mode] > 0 { mode as f64 } else { f64::NAN });
            }
        }
        out
    }
}

impl<C: Classifier> Classifier for Csmote<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.base.learn(x, y, weight);
        self.window.push_back(y as u8);
        self.sets[y].push_back(x.to_vec());
        self.label_adwin.add(y as f64);
        while self.window.len() as u64 > self.label_adwin.width() {
            match self.window.pop_front() {
                Some(c) => {
                    self.sets[c as usize].pop_front();
                }
                None => break,
            }
        }

        let t = self.totals();
        let side = (t[1] < t[0]) as usize;
        if self.sets[side].len() > self.cfg.min_size_allowed {
            let mut used = Vec::new();
            loop {
                let t = self.totals();
                if !(t[side] / (t[0] + t[1]) < self.cfg.threshold) {
                    break;
                }
                let synthetic = self.generate(side, &mut used);
                self.base.learn(&synthetic, side, 1.0);
                self.generated[side] += 1;
            }
        }

        if self.cfg.drift_detection {
            let correct = self.base.predict(x) == y;
            let input = (!correct) as u8 as f64;
            let before = self.error_adwin.mean();
            if self.error_adwin.add(input) && self.error_adwin.mean() > before {
                self.base.reset();
                self.error_adwin = Adwin::new(Adwin::DEFAULT_DELTA).expect("valid delta");
                self.n_resets += 1;
            }
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.base.votes_into(x, out)
    }

    fn reset(&mut self) {
        self.base.reset();
        self.window.clear();
        self.sets = [VecDeque::new(), VecDeque::new()];
        self.generated = [0, 0];
        self.label_adwin = Adwin::new(Adwin::DEFAULT_DELTA).expect("valid delta");
        self.error_adwin = self.label_adwin.clone();
        self.rng = Rng::new(self.cfg.seed);
        self.n_resets = 0;
    }

    fn model_bytes(&self) -> usize {
        let nf = self.schema.n_features();
        std::mem::size_of::<Self>() - std::mem::size_of::<C>()
            + self.base.model_bytes()
            + self.window.capacity()
            + (self.sets[0].len() + self.sets[1].len()) * (nf * 8 + std::mem::size_of::<Vec<f64>>())
            + crate::drift::DriftDetector::bytes(&self.label_adwin)
            + crate::drift::DriftDetector::bytes(&self.error_adwin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naive_bayes::NaiveBayes;
    use crate::tree::{HoeffdingTree, HoeffdingTreeConfig};

    fn instance(r: &mut Rng, p1: f64) -> ([f64; 3], usize) {
        let y = (r.next_f64() < p1) as usize;
        let shift = if y == 1 { 1.5 } else { 0.0 };
        ([r.gaussian() + shift, 100.0 * (r.gaussian() + shift), r.below(3) as f64], y)
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Numeric, FeatureKind::Categorical(3)], 2).unwrap())
    }

    #[test]
    fn rejects_bad_parameters() {
        let s = schema();
        let nb = || NaiveBayes::new(s.clone());
        let bad = |f: fn(&mut CsmoteConfig)| {
            let mut c = CsmoteConfig::default();
            f(&mut c);
            Csmote::new(s.clone(), nb(), c).is_err()
        };
        assert!(bad(|c| c.neighbors = 0));
        assert!(bad(|c| c.threshold = 0.0));
        assert!(bad(|c| c.threshold = 0.6));
        assert!(bad(|c| c.min_size_allowed = 0));
        let three = Arc::new(Schema::numeric(2, 3).unwrap());
        assert!(Csmote::new(three.clone(), NaiveBayes::new(three), CsmoteConfig::default()).is_err());
        assert!(Csmote::new(s.clone(), nb(), CsmoteConfig::default()).is_ok());
    }

    #[test]
    fn totals_are_balanced_to_the_threshold() {
        for &threshold in &[0.5, 0.3] {
            let s = schema();
            let cfg = CsmoteConfig { threshold, min_size_allowed: 10, drift_detection: false, ..Default::default() };
            let mut m = Csmote::new(s.clone(), NaiveBayes::new(s), cfg).unwrap();
            let mut r = Rng::new(3);
            for i in 0..3000 {
                let (x, y) = instance(&mut r, 0.1);
                m.learn(&x, y, 1.0);
                let (n, g) = (m.class_counts(), m.n_generated());
                assert_eq!(n[0] + n[1], m.window_len());
                if n[1] <= 10 {
                    assert_eq!(g, [0, 0], "no SMOTE before the minority has more than 10 instances");
                } else if i > 500 {
                    let t = [(n[0] as u64 + g[0]) as f64, (n[1] as u64 + g[1]) as f64];
                    let ratio = t[0].min(t[1]) / (t[0] + t[1]);
                    // Just restored: at or above the threshold, and one
                    // synthetic instance less would be below it.
                    assert!(ratio >= threshold && ratio < threshold + 0.01, "{ratio} {n:?} {g:?}");
                }
            }
            assert!(m.n_generated()[1] > 500);
        }
    }

    #[test]
    fn synthetic_instances_lie_between_instances_of_the_class() {
        let s = schema();
        let cfg = CsmoteConfig { neighbors: 3, min_size_allowed: 5, drift_detection: false, ..Default::default() };
        let mut m = Csmote::new(s.clone(), NaiveBayes::new(s), cfg).unwrap();
        let mut r = Rng::new(8);
        for _ in 0..400 {
            let (x, y) = instance(&mut r, 0.2);
            m.learn(&x, y, 1.0);
        }
        let set: Vec<Vec<f64>> = m.sets[1].iter().cloned().collect();
        let range = |f: usize| {
            let v = set.iter().map(|r| r[f]);
            (v.clone().fold(f64::INFINITY, f64::min), v.fold(f64::NEG_INFINITY, f64::max))
        };
        let mut used = Vec::new();
        for _ in 0..500 {
            let g = m.generate(1, &mut used);
            for f in 0..2 {
                let (lo, hi) = range(f);
                assert!(g[f] >= lo && g[f] <= hi);
            }
            assert!(g[2] == 0.0 || g[2] == 1.0 || g[2] == 2.0);
            // The seed is one of the instances of the class and the result
            // stays within the box spanned by the seed and one neighbour.
            assert!(set.iter().any(|a| set.iter().any(|b| (0..2).all(|f| g[f] >= a[f].min(b[f]) - 1e-12 && g[f] <= a[f].max(b[f]) + 1e-12))));
        }
    }

    #[test]
    fn improves_minority_recall_and_window_follows_the_class_prior() {
        let s = schema();
        let tree = |s: &Arc<Schema>| HoeffdingTree::new(s.clone(), HoeffdingTreeConfig::default()).unwrap();
        let mut plain = tree(&s);
        let cfg = CsmoteConfig { min_size_allowed: 20, ..Default::default() };
        let mut smote = Csmote::new(s.clone(), tree(&s), cfg).unwrap();
        let mut r = Rng::new(21);
        let (mut hit_plain, mut hit_smote, mut pos) = (0, 0, 0);
        for i in 0..20_000 {
            let (x, y) = instance(&mut r, if i < 15_000 { 0.05 } else { 0.6 });
            if i < 15_000 && y == 1 {
                pos += 1;
                hit_plain += (plain.predict(&x) == 1) as usize;
                hit_smote += (smote.predict(&x) == 1) as usize;
            }
            plain.learn(&x, y, 1.0);
            smote.learn(&x, y, 1.0);
            if i == 14_999 {
                eprintln!("window before the change of prior: {}", smote.window_len());
                assert!(smote.window_len() > 5000, "stable prior: {}", smote.window_len());
            }
        }
        // The class proportions changed at 15 000: ADWIN dropped the old window.
        assert!(smote.window_len() < 5500, "{}", smote.window_len());
        let (rp, rs) = (hit_plain as f64 / pos as f64, hit_smote as f64 / pos as f64);
        eprintln!("window after: {}; minority recall: plain {rp:.3}, C-SMOTE {rs:.3}", smote.window_len());
        assert!(rs > rp + 0.1, "recall plain {rp}, C-SMOTE {rs}");
    }
}
