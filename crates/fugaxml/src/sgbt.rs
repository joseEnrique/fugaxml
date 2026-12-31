//! Streaming Gradient Boosted Trees (Gunasekara, Pfahringer, Gomes & Bifet,
//! "Gradient boosted trees for evolving data streams", Machine Learning 2024)
//! and its regression version SGBR ("Gradient boosted bagging for evolving
//! data stream regression", DMKD 2025).
//!
//! A chain of `boosting_iterations` streaming regressors. For every instance,
//! learner `i` is trained towards the Newton step `-g/h` of the loss at the
//! running score `F_{i-1} = lr · Σ_{j<i} f_j(x)` (`F_0 = 0`), `ceil(h · M)`
//! times; the score of the model is `F = lr · Σ_i f_i(x)`. Each learner sees a
//! fixed random subset of `round(percentage · n_attributes / 100)` attributes
//! (every combination equally often when there are at most as many
//! combinations as learners, distinct combinations otherwise; see `subspaces`),
//! nominal ones one-hot encoded (unless `disable_one_hot`; a single 0/1
//! column for two values). Drift adaptation
//! is left to the base learners (FIMT-DD replaces subtrees after a
//! Page-Hinkley alarm). With `skip_training = S > 1`, each instance is skipped
//! with probability `1/S`.
//!
//! Classification uses the logistic loss with one chain per class
//! (one-vs-rest; a single chain for two classes); the class probabilities are
//! `σ(F_c)` normalised. Regression uses the squared error.
//!
//! Difference with MOA (black-box probing, see `docs/DECISIONS.md`): MOA
//! trains with the learning rate but predicts `Σ_i f_i(x)` without it, so its
//! regression scores are off by the factor `1/lr` when `lr != 1` (its class
//! decisions are unaffected, its probabilities are overconfident).

use std::sync::Arc;

use crate::classifier::Classifier;
use crate::error::{Error, Result};
use crate::fimtdd::{Fimtdd, FimtddConfig};
use crate::regression::Regressor;
use crate::rng::Rng;
use crate::schema::{FeatureKind, Schema};
use crate::sgt::{SgtConfig, SgtRegressor};

/// Base regressor of each boosting iteration.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SgbtBase {
    /// One FIMT-DD tree; the seed in the configuration is replaced by one per learner.
    Fimtdd(FimtddConfig),
    /// Online bagging (Poisson(1) weights) of `n` FIMT-DD trees.
    BaggedFimtdd {
        /// Trees in the bag (at least 1).
        n: usize,
        /// Configuration of every tree; the seed is replaced by one per tree.
        tree: FimtddConfig,
    },
    /// One stochastic gradient tree regressor (`SgtRegressor`).
    Sgt(SgtConfig),
}

/// Parameters of SGBT and SGBR; `classification` and `regression` give the defaults.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SgbtConfig {
    /// Regressor trained at each boosting iteration.
    pub base: SgbtBase,
    /// Learners in each chain (at least 1).
    pub boosting_iterations: usize,
    /// Percentage of the attributes given to each learner.
    pub percentage_of_features: u32,
    /// `lr`: factor applied to the output of every learner in the score; finite and > 0.
    pub learning_rate: f64,
    /// Give nominal attributes to the learners as they are instead of one-hot encoded.
    pub disable_one_hot: bool,
    /// `M`: each learner is trained `ceil(h · M)` times per instance.
    pub multiply_hessian_by: u32,
    /// `S`: skip each instance with probability `1/S` (`S = 1`: never).
    pub skip_training: u32,
    /// Seeds the attribute subsets, the skipping of instances and the base learners.
    pub seed: u64,
}

impl SgbtConfig {
    /// CapyMOA's `StreamingGradientBoostedTrees` defaults.
    pub fn classification() -> Self {
        Self {
            base: SgbtBase::Fimtdd(Self::fimtdd(25, 0.05)),
            boosting_iterations: 100,
            percentage_of_features: 75,
            learning_rate: 0.0125,
            disable_one_hot: false,
            multiply_hessian_by: 1,
            skip_training: 1,
            seed: 0,
        }
    }

    /// CapyMOA's `StreamingGradientBoostedRegression` defaults.
    pub fn regression() -> Self {
        Self {
            base: SgbtBase::BaggedFimtdd { n: 10, tree: Self::fimtdd(50, 0.01) },
            boosting_iterations: 10,
            learning_rate: 1.0,
            ..Self::classification()
        }
    }

    /// FIMT-DD regression tree (`-e`) with constant learning rate (`-p`).
    fn fimtdd(grace_period: u32, split_confidence: f64) -> FimtddConfig {
        FimtddConfig {
            grace_period,
            split_confidence,
            regression_tree: true,
            learning_ratio_const: true,
            ..FimtddConfig::default()
        }
    }

    fn validate(&self) -> Result<()> {
        if self.boosting_iterations == 0 {
            return Err(Error::InvalidConfig("boosting_iterations must be >= 1".into()));
        }
        if self.percentage_of_features == 0 || self.percentage_of_features > 100 {
            return Err(Error::InvalidConfig("percentage_of_features must be in 1..=100".into()));
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return Err(Error::InvalidConfig("learning_rate must be finite and > 0".into()));
        }
        if self.multiply_hessian_by == 0 || self.skip_training == 0 {
            return Err(Error::InvalidConfig("multiply_hessian_by and skip_training must be >= 1".into()));
        }
        if let SgbtBase::BaggedFimtdd { n: 0, .. } = self.base {
            return Err(Error::InvalidConfig("the bagging base learner needs at least one tree".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Fimtdd(Fimtdd),
    Bag { trees: Vec<Fimtdd>, rng: Rng },
    Sgt(SgtRegressor),
}

impl Model {
    fn new(base: &SgbtBase, schema: Arc<Schema>, seed: u64) -> Result<Self> {
        Ok(match base {
            SgbtBase::Fimtdd(c) => Model::Fimtdd(Fimtdd::new(schema, FimtddConfig { seed, ..c.clone() })?),
            SgbtBase::BaggedFimtdd { n, tree } => Model::Bag {
                trees: (0..*n)
                    .map(|i| Fimtdd::new(schema.clone(), FimtddConfig { seed: seed.wrapping_add(i as u64), ..tree.clone() }))
                    .collect::<Result<_>>()?,
                rng: Rng::derive(seed, 0xBA6),
            },
            SgbtBase::Sgt(c) => Model::Sgt(SgtRegressor::new(schema, c.clone())?),
        })
    }

    fn learn(&mut self, x: &[f64], y: f64) {
        match self {
            Model::Fimtdd(m) => m.learn(x, y, 1.0),
            Model::Bag { trees, rng } => {
                for t in trees.iter_mut() {
                    let k = rng.poisson(1.0);
                    if k > 0 {
                        t.learn(x, y, k as f64);
                    }
                }
            }
            Model::Sgt(m) => m.learn(x, y, 1.0),
        }
    }

    fn predict(&self, x: &[f64]) -> f64 {
        match self {
            Model::Fimtdd(m) => m.predict(x),
            Model::Bag { trees, .. } => trees.iter().map(|t| t.predict(x)).sum::<f64>() / trees.len() as f64,
            Model::Sgt(m) => m.predict(x),
        }
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Model::Fimtdd(m) => m.model_bytes(),
                Model::Bag { trees, .. } => trees.iter().map(|t| t.model_bytes()).sum(),
                Model::Sgt(m) => m.model_bytes(),
            }
    }
}

/// One boosting iteration: its attributes and its learner.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Member {
    /// Original attribute indices, ascending.
    features: Vec<usize>,
    model: Model,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Core {
    schema: Arc<Schema>,
    cfg: SgbtConfig,
    /// `chains[c][i]`
    chains: Vec<Vec<Member>>,
    rng: Rng,
}

impl Core {
    fn new(schema: Arc<Schema>, cfg: SgbtConfig, n_chains: usize) -> Result<Self> {
        cfg.validate()?;
        let nf = schema.n_features();
        let k = ((nf as f64 * cfg.percentage_of_features as f64 / 100.0) + 0.5).floor().clamp(1.0, nf as f64) as usize;
        let mut rng = Rng::new(cfg.seed);
        let mut chains = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let mut members = Vec::with_capacity(cfg.boosting_iterations);
            let subspaces = subspaces(nf, k, cfg.boosting_iterations, &mut rng);
            for (i, features) in subspaces.into_iter().enumerate() {
                let mut kinds = Vec::new();
                for &f in &features {
                    match schema.kind(f) {
                        FeatureKind::Categorical(card) if !cfg.disable_one_hot => {
                            kinds.extend(std::iter::repeat_n(FeatureKind::Numeric, one_hot_width(card)))
                        }
                        kind => kinds.push(kind),
                    }
                }
                let sub = Arc::new(Schema::regression(kinds)?);
                let seed = cfg.seed.wrapping_mul(1_000_003).wrapping_add((c * cfg.boosting_iterations + i) as u64 + 1);
                members.push(Member { features, model: Model::new(&cfg.base, sub, seed)? });
            }
            chains.push(members);
        }
        Ok(Self { schema, cfg, chains, rng })
    }

    /// Trains chain `c` towards `y` (logistic loss on {0, 1} when `logistic`,
    /// squared error otherwise).
    fn train_chain(&mut self, c: usize, x: &[f64], y: f64, logistic: bool) {
        let (schema, cfg) = (&*self.schema, &self.cfg);
        train_chain(schema, cfg, &mut self.chains[c], x, y, logistic);
    }

    /// Trains every chain, chain `c` towards `ys(c)`, in parallel when the
    /// `parallel` feature is on (the chains are independent).
    fn train_all(&mut self, x: &[f64], ys: impl Fn(usize) -> f64 + Sync) {
        let (schema, cfg) = (&*self.schema, &self.cfg);
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            self.chains.par_iter_mut().enumerate().for_each(|(c, ch)| train_chain(schema, cfg, ch, x, ys(c), true));
        }
        #[cfg(not(feature = "parallel"))]
        for (c, ch) in self.chains.iter_mut().enumerate() {
            train_chain(schema, cfg, ch, x, ys(c), true);
        }
    }

    fn score(&self, chain: usize, x: &[f64]) -> f64 {
        score(&self.schema, &self.cfg, &self.chains[chain], x)
    }

    fn scores_into(&self, x: &[f64], out: &mut [f64]) {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            out.par_iter_mut().enumerate().for_each(|(c, o)| *o = self.score(c, x));
        }
        #[cfg(not(feature = "parallel"))]
        for (c, o) in out.iter_mut().enumerate() {
            *o = self.score(c, x);
        }
    }

    fn skip(&mut self) -> bool {
        self.cfg.skip_training > 1 && self.rng.below(self.cfg.skip_training) == 0
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .chains
                .iter()
                .flat_map(|c| c.iter())
                .map(|m| m.model.bytes() + m.features.len() * 8 + std::mem::size_of::<Member>())
                .sum::<usize>()
    }

    fn reset(&mut self) {
        let n = self.chains.len();
        *self = Core::new(self.schema.clone(), self.cfg.clone(), n).expect("config validated at construction");
    }
}

/// Attribute subsets of the `b` learners of a chain, `k` of `n` attributes
/// each (sorted). As in Streaming Random Patches (whose policy SGBT uses):
/// when there are at most `b` combinations, every combination is used, equally
/// often (cyclically, in random order); otherwise the `b` subsets are distinct
/// random combinations. Independent draws would often leave the few useful
/// combinations out: with 3 attributes, 2 per learner and 10 learners, MOA
/// gives every combination to 3 or 4 learners (probed), while independent
/// draws gave the only informative pair to a single learner for some seeds
/// (SEA, 30 seeds: 84.03 ± 2.94 % accuracy against MOA's 85.86 ± 0.12 %).
fn subspaces(n: usize, k: usize, b: usize, rng: &mut Rng) -> Vec<Vec<usize>> {
    // number of combinations, saturating
    // C(n, k) = C(n, n - k); with the smaller of the two the partial products
    // increase, so stopping once they exceed `b` is safe
    let mut c: u128 = 1;
    for i in 0..k.min(n - k) as u128 {
        c = c * (n as u128 - i) / (i + 1);
        if c > b as u128 {
            break;
        }
    }
    if c <= b as u128 {
        let mut all = Vec::with_capacity(c as usize);
        let mut cur: Vec<usize> = (0..k).collect();
        loop {
            all.push(cur.clone());
            // next combination in lexicographic order
            let Some(i) = (0..k).rev().find(|&i| cur[i] < n - k + i) else { break };
            cur[i] += 1;
            for j in i + 1..k {
                cur[j] = cur[j - 1] + 1;
            }
        }
        let mut out: Vec<Vec<usize>> = (0..b).map(|i| all[i % all.len()].clone()).collect();
        for i in (1..out.len()).rev() {
            out.swap(i, rng.below(i as u32 + 1) as usize);
        }
        return out;
    }
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(b);
    while out.len() < b {
        // partial Fisher-Yates: k distinct attributes
        let mut idx: Vec<usize> = (0..n).collect();
        for j in 0..k {
            let r = j + rng.below((n - j) as u32) as usize;
            idx.swap(j, r);
        }
        let mut f = idx[..k].to_vec();
        f.sort_unstable();
        if !out.contains(&f) {
            out.push(f);
        }
    }
    out
}

/// Columns of a one-hot encoded nominal attribute: one per value, except a
/// single 0/1 column for two values (as MOA does). Two complementary columns
/// would always tie in a split attempt, which delays FIMT-DD's splits until the
/// tie threshold (measured on covtype, 5000 rows, 10 iterations, all
/// attributes: 68.44 % accuracy with two columns, 72.02 % without the binary
/// attributes at all).
fn one_hot_width(card: u32) -> usize {
    if card == 2 {
        1
    } else {
        card as usize
    }
}

/// Projection of `x` on the attributes of `m` (nominal ones one-hot).
fn project(schema: &Schema, cfg: &SgbtConfig, m: &Member, x: &[f64], buf: &mut Vec<f64>) {
    buf.clear();
    for &f in &m.features {
        match schema.kind(f) {
            FeatureKind::Categorical(card) if !cfg.disable_one_hot => {
                let v = x[f];
                if card == 2 {
                    // one 0/1 column (NaN when missing)
                    buf.push(v);
                } else {
                    for j in 0..card as usize {
                        // missing value: all zeros
                        buf.push((v == j as f64) as u8 as f64);
                    }
                }
            }
            _ => buf.push(x[f]),
        }
    }
}

fn score(schema: &Schema, cfg: &SgbtConfig, chain: &[Member], x: &[f64]) -> f64 {
    let mut buf = Vec::new();
    let mut f = 0.0;
    for m in chain {
        project(schema, cfg, m, x, &mut buf);
        f += m.model.predict(&buf);
    }
    cfg.learning_rate * f
}

fn train_chain(schema: &Schema, cfg: &SgbtConfig, chain: &mut [Member], x: &[f64], y: f64, logistic: bool) {
    let lr = cfg.learning_rate;
    let mult = cfg.multiply_hessian_by as f64;
    let mut buf = Vec::new();
    let mut f = 0.0f64;
    for m in chain.iter_mut() {
        let (g, h) = if logistic {
            let p = sigmoid(f);
            (p - y, p * (1.0 - p))
        } else {
            (f - y, 1.0)
        };
        project(schema, cfg, m, x, &mut buf);
        if h > 0.0 {
            let target = -g / h;
            let reps = (h * mult).ceil() as usize;
            for _ in 0..reps {
                m.model.learn(&buf, target);
            }
        }
        f += lr * m.model.predict(&buf);
    }
}

fn sigmoid(f: f64) -> f64 {
    1.0 / (1.0 + (-f).exp())
}

/// Streaming Gradient Boosted Trees classifier. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamingGradientBoostedTrees {
    core: Core,
    trained: bool,
}

impl StreamingGradientBoostedTrees {
    /// Untrained model; fails when `cfg` is invalid or the schema has fewer than two classes.
    pub fn new(schema: Arc<Schema>, cfg: SgbtConfig) -> Result<Self> {
        let k = schema.n_classes();
        if k < 2 {
            return Err(Error::InvalidConfig("StreamingGradientBoostedTrees needs a classification schema".into()));
        }
        Ok(Self { core: Core::new(schema, cfg, if k == 2 { 1 } else { k })?, trained: false })
    }

    /// The parameters the model was built with.
    pub fn config(&self) -> &SgbtConfig {
        &self.core.cfg
    }
}

impl Classifier for StreamingGradientBoostedTrees {
    fn schema(&self) -> &Schema {
        &self.core.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) || self.core.skip() {
            return;
        }
        self.trained = true;
        if self.core.chains.len() == 1 {
            self.core.train_chain(0, x, (y == 1) as u8 as f64, true);
        } else {
            self.core.train_all(x, |c| (y == c) as u8 as f64);
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        if !self.trained {
            return false;
        }
        if self.core.chains.len() == 1 {
            let p = sigmoid(self.core.score(0, x));
            out[0] = 1.0 - p;
            out[1] = p;
        } else {
            self.core.scores_into(x, out);
            out.iter_mut().for_each(|o| *o = sigmoid(*o));
            let s: f64 = out.iter().sum();
            out.iter_mut().for_each(|o| *o /= s);
        }
        true
    }

    fn reset(&mut self) {
        self.core.reset();
        self.trained = false;
    }

    fn model_bytes(&self) -> usize {
        self.core.bytes()
    }
}

/// Streaming Gradient Boosted Regression. See the module documentation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamingGradientBoostedRegression {
    core: Core,
}

impl StreamingGradientBoostedRegression {
    /// Untrained model; fails when `cfg` is invalid.
    pub fn new(schema: Arc<Schema>, cfg: SgbtConfig) -> Result<Self> {
        Ok(Self { core: Core::new(schema, cfg, 1)? })
    }

    /// The parameters the model was built with.
    pub fn config(&self) -> &SgbtConfig {
        &self.core.cfg
    }
}

impl Regressor for StreamingGradientBoostedRegression {
    fn schema(&self) -> &Schema {
        &self.core.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        if !(weight > 0.0) || self.core.skip() {
            return;
        }
        self.core.train_chain(0, x, y, false);
    }

    fn predict(&self, x: &[f64]) -> f64 {
        self.core.score(0, x)
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn model_bytes(&self) -> usize {
        self.core.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subspace_size_rounds_half_up() {
        // MOA (probed): 7 -> 5, 5 -> 4, 10 -> 8, 3 -> 2 attributes at 75 %
        for (nf, k) in [(7, 5), (5, 4), (10, 8), (3, 2), (2, 2), (1, 1)] {
            let s = Arc::new(Schema::numeric(nf, 2).unwrap());
            let m = StreamingGradientBoostedTrees::new(s, SgbtConfig { boosting_iterations: 3, ..SgbtConfig::classification() }).unwrap();
            assert!(m.core.chains[0].iter().all(|mm| mm.features.len() == k), "{nf}");
        }
    }

    #[test]
    fn first_learner_fits_the_newton_step() {
        // one tree, lr = 1: after one class-1 instance the score is -g/h = 2
        let s = Arc::new(Schema::numeric(2, 2).unwrap());
        let cfg = SgbtConfig { boosting_iterations: 1, learning_rate: 1.0, percentage_of_features: 100, ..SgbtConfig::classification() };
        let mut m = StreamingGradientBoostedTrees::new(s, cfg).unwrap();
        m.learn(&[0.1, 0.2], 1, 1.0);
        let mut p = [0.0; 2];
        assert!(m.votes_into(&[0.1, 0.2], &mut p));
        assert!((p[1] - sigmoid(2.0)).abs() < 1e-12);
    }

    #[test]
    fn learns_classification_and_regression() {
        let mut r = Rng::new(7);
        let s = Arc::new(Schema::new(vec![FeatureKind::Numeric, FeatureKind::Categorical(3)], 3).unwrap());
        let cfg = SgbtConfig { boosting_iterations: 10, learning_rate: 0.3, ..SgbtConfig::classification() };
        let mut m = StreamingGradientBoostedTrees::new(s, cfg).unwrap();
        let mut ok = 0;
        for i in 0..6000 {
            let x = [r.next_f64(), r.below(3) as f64];
            let y = if x[0] < 0.3 { 0 } else { x[1] as usize };
            if i >= 5000 {
                ok += (m.predict(&x) == y) as usize;
            }
            m.learn(&x, y, 1.0);
        }
        assert!(ok > 900, "{ok}");
        let s = Arc::new(Schema::regression(vec![FeatureKind::Numeric; 3]).unwrap());
        let mut m = StreamingGradientBoostedRegression::new(s, SgbtConfig::regression()).unwrap();
        let mut err = 0.0;
        for i in 0..6000 {
            let x = [r.next_f64(), r.next_f64(), r.next_f64()];
            let y = 3.0 * x[0] + if x[1] > 0.5 { 2.0 } else { 0.0 };
            if i >= 5000 {
                err += (m.predict(&x) - y).powi(2);
            }
            m.learn(&x, y, 1.0);
        }
        assert!((err / 1000.0).sqrt() < 0.6, "{}", (err / 1000.0).sqrt());
    }

    #[test]
    fn persist_round_trip() {
        use crate::Persist;
        let s = Arc::new(Schema::regression(vec![FeatureKind::Numeric, FeatureKind::Categorical(2)]).unwrap());
        let mut m = StreamingGradientBoostedRegression::new(s, SgbtConfig { boosting_iterations: 3, ..SgbtConfig::regression() }).unwrap();
        let mut r = Rng::new(2);
        for _ in 0..500 {
            let x = [r.next_f64(), r.below(2) as f64];
            m.learn(&x, x[0] + x[1], 1.0);
        }
        let back = StreamingGradientBoostedRegression::from_bytes(&m.to_bytes().unwrap()).unwrap();
        for _ in 0..20 {
            let x = [r.next_f64(), r.below(2) as f64];
            assert_eq!(m.predict(&x), back.predict(&x));
        }
    }


    #[test]
    fn one_hot_columns() {
        let s = Arc::new(Schema::new(vec![FeatureKind::Categorical(2), FeatureKind::Categorical(3), FeatureKind::Numeric], 2).unwrap());
        let cfg = SgbtConfig { boosting_iterations: 1, percentage_of_features: 100, ..SgbtConfig::classification() };
        let m = StreamingGradientBoostedTrees::new(s, cfg).unwrap();
        let mut buf = Vec::new();
        project(&m.core.schema, &m.core.cfg, &m.core.chains[0][0], &[1.0, 2.0, 0.5], &mut buf);
        assert_eq!(buf, vec![1.0, 0.0, 0.0, 1.0, 0.5]);
        project(&m.core.schema, &m.core.cfg, &m.core.chains[0][0], &[f64::NAN, f64::NAN, 0.5], &mut buf);
        assert!(buf[0].is_nan() && buf[1..4] == [0.0, 0.0, 0.0]);
    }

    #[test]
    fn subspaces_cover_small_spaces_evenly() {
        let mut r = Rng::new(1);
        let s = subspaces(3, 2, 10, &mut r);
        for comb in [vec![0, 1], vec![0, 2], vec![1, 2]] {
            let c = s.iter().filter(|x| **x == comb).count();
            assert!(c == 3 || c == 4, "{c}");
        }
        let s = subspaces(10, 8, 12, &mut r);
        assert_eq!(s.len(), 12);
        for (i, a) in s.iter().enumerate() {
            assert!(a.len() == 8 && a.windows(2).all(|w| w[0] < w[1]));
            assert!(s[i + 1..].iter().all(|b| b != a));
        }
        assert_eq!(subspaces(4, 4, 3, &mut r), vec![vec![0, 1, 2, 3]; 3]);
    }
}
