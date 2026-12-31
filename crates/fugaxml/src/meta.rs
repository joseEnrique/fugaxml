//! Ensembles whose members depend on each other within one instance:
//! bagging with ADWIN (OzaBagAdwin, Leveraging Bagging) and online boosting.
//!
//! Unlike [`crate::OzaBag`] these cannot be processed member by member over a
//! block (a change detected in any member resets the worst one; in boosting
//! each member sets the weight for the next), so they are sequential.

use std::sync::Arc;

use crate::classifier::{normalize, with_scratch, Classifier};
use crate::drift::Adwin;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::Schema;

fn check_ensemble<C: Classifier>(schema: &Schema, base: &C, n_members: usize) -> Result<()> {
    if n_members == 0 {
        return Err(Error::InvalidConfig("ensemble needs at least one member".into()));
    }
    if base.schema() != schema {
        return Err(Error::InvalidConfig("base learner schema differs from ensemble schema".into()));
    }
    Ok(())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct AdwinMember<C> {
    model: C,
    rng: Rng,
    adwin: Adwin,
}

/// Online bagging where each member's error is monitored by ADWIN; when any
/// member's error increases significantly, the member with the highest
/// estimated error is reset.
///
/// * [`AdwinBagging::oza_bag_adwin`]: Poisson(1) weights (Bifet et al. 2009,
///   MOA `OzaBagAdwin`).
/// * [`AdwinBagging::leveraging`]: Poisson(6) weights (Bifet, Holmes &
///   Pfahringer 2010, "Leveraging Bagging", without output codes).
///
/// As in MOA, a member's error is measured on the instance *after* it has
/// been trained on it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AdwinBagging<C> {
    schema: Arc<Schema>,
    members: Vec<AdwinMember<C>>,
    prototype: C,
    lambda: f64,
    delta: f64,
    seed: u64,
    n_changes: u64,
}

impl<C: Classifier + Clone> AdwinBagging<C> {
    /// `n_members` copies of `base`, each trained with weight `Poisson(lambda)` and watched
    /// by an ADWIN with confidence `delta`; fails when `n_members` is 0, the schema of `base`
    /// differs, `lambda` is not positive and finite or `delta` is outside `(0, 1)`.
    pub fn new(schema: Arc<Schema>, base: C, n_members: usize, lambda: f64, delta: f64, seed: u64) -> Result<Self> {
        check_ensemble(&schema, &base, n_members)?;
        if !(lambda > 0.0 && lambda.is_finite()) {
            return Err(Error::InvalidConfig(format!("lambda must be > 0, got {lambda}")));
        }
        let fresh = Adwin::new(delta)?;
        let members = (0..n_members)
            .map(|i| AdwinMember { model: base.clone(), rng: Rng::derive(seed, i as u64), adwin: fresh.clone() })
            .collect();
        Ok(Self { schema, members, prototype: base, lambda, delta, seed, n_changes: 0 })
    }

    /// MOA `OzaBagAdwin` defaults: Poisson(1), ADWIN delta 0.002.
    pub fn oza_bag_adwin(schema: Arc<Schema>, base: C, n_members: usize, seed: u64) -> Result<Self> {
        Self::new(schema, base, n_members, 1.0, 0.002, seed)
    }

    /// MOA `LeveragingBag` defaults: Poisson(6), ADWIN delta 0.002.
    pub fn leveraging(schema: Arc<Schema>, base: C, n_members: usize, seed: u64) -> Result<Self> {
        Self::new(schema, base, n_members, 6.0, 0.002, seed)
    }

    /// Number of members of the ensemble.
    pub fn n_members(&self) -> usize {
        self.members.len()
    }

    /// Number of instances at which a change was detected (and a member reset).
    pub fn n_changes(&self) -> u64 {
        self.n_changes
    }
}

impl<C: Classifier + Clone> Classifier for AdwinBagging<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let mut change = false;
        for m in &mut self.members {
            let k = m.rng.poisson(self.lambda);
            if k > 0 {
                m.model.learn(x, y, weight * k as f64);
            }
            let error = (m.model.predict(x) != y) as u8 as f64;
            let before = m.adwin.mean();
            if m.adwin.add(error) && m.adwin.mean() > before {
                change = true;
            }
        }
        if change {
            self.n_changes += 1;
            let (mut worst, mut max) = (None, 0.0);
            for (i, m) in self.members.iter().enumerate() {
                if m.adwin.mean() > max {
                    max = m.adwin.mean();
                    worst = Some(i);
                }
            }
            if let Some(i) = worst {
                self.members[i].model = self.prototype.clone();
                self.members[i].adwin = Adwin::new(self.delta).expect("delta was validated");
            }
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        with_scratch(out.len(), |tmp| {
            for m in &self.members {
                if m.model.votes_into(x, tmp) {
                    for (o, v) in out.iter_mut().zip(tmp.iter()) {
                        *o += *v;
                    }
                }
            }
        });
        normalize(out)
    }

    fn reset(&mut self) {
        for (i, m) in self.members.iter_mut().enumerate() {
            m.model = self.prototype.clone();
            m.rng = Rng::derive(self.seed, i as u64);
            m.adwin = Adwin::new(self.delta).expect("delta was validated");
        }
        self.n_changes = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .members
                .iter()
                .map(|m| m.model.model_bytes() + crate::drift::DriftDetector::bytes(&m.adwin) + 32)
                .sum::<usize>()
    }
}

/// Online boosting (Oza & Russell 2001; MOA `OzaBoost`).
///
/// Each instance visits the members in order with a weight `lambda` that
/// starts at 1 and grows after every member that misclassifies it (shrinks
/// after one that gets it right); member `m` trains with weight
/// `Poisson(lambda)`. A member votes with weight `ln((1 - e) / e)`, where `e`
/// is its weighted error, and not at all when `e` is 0 or above 0.5.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OzaBoost<C> {
    schema: Arc<Schema>,
    members: Vec<C>,
    prototype: C,
    /// Weight of correctly / wrongly classified instances per member.
    correct: Vec<f64>,
    wrong: Vec<f64>,
    weight_seen: f64,
    /// Train with weight `lambda` itself instead of `Poisson(lambda)`.
    pure_boost: bool,
    rng: Rng,
    seed: u64,
}

impl<C: Classifier + Clone> OzaBoost<C> {
    /// `n_members` copies of `base`; fails when `n_members` is 0 or the schema of `base`
    /// differs from `schema`.
    pub fn new(schema: Arc<Schema>, base: C, n_members: usize, seed: u64) -> Result<Self> {
        check_ensemble(&schema, &base, n_members)?;
        Ok(Self {
            schema,
            members: vec![base.clone(); n_members],
            prototype: base,
            correct: vec![0.0; n_members],
            wrong: vec![0.0; n_members],
            weight_seen: 0.0,
            pure_boost: false,
            rng: Rng::new(seed),
            seed,
        })
    }

    /// When `true`, each member trains with weight `lambda` itself instead of
    /// `Poisson(lambda)` (default `false`).
    pub fn pure_boost(mut self, pure: bool) -> Self {
        self.pure_boost = pure;
        self
    }

    /// Number of members of the ensemble.
    pub fn n_members(&self) -> usize {
        self.members.len()
    }

    /// Voting weight of member `i` (0 when it does not vote).
    pub fn member_weight(&self, i: usize) -> f64 {
        let total = self.correct[i] + self.wrong[i];
        let e = self.wrong[i] / total;
        if !(e > 0.0 && e <= 0.5) {
            return 0.0;
        }
        ((1.0 - e) / e).ln()
    }
}

impl<C: Classifier + Clone> Classifier for OzaBoost<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.weight_seen += weight;
        let mut lambda = 1.0;
        for (i, m) in self.members.iter_mut().enumerate() {
            let k = if self.pure_boost { lambda } else { self.rng.poisson(lambda) as f64 };
            if k > 0.0 {
                m.learn(x, y, weight * k);
            }
            if m.predict(x) == y {
                self.correct[i] += lambda;
                lambda *= self.weight_seen / (2.0 * self.correct[i]);
            } else {
                self.wrong[i] += lambda;
                lambda *= self.weight_seen / (2.0 * self.wrong[i]);
            }
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        with_scratch(out.len(), |tmp| {
            for (i, m) in self.members.iter().enumerate() {
                let w = self.member_weight(i);
                if w > 0.0 {
                    // As in MOA, the first voting member without information ends the vote.
                    if !m.votes_into(x, tmp) {
                        break;
                    }
                    for (o, v) in out.iter_mut().zip(tmp.iter()) {
                        *o += w * *v;
                    }
                }
            }
        });
        normalize(out)
    }

    fn reset(&mut self) {
        for m in &mut self.members {
            *m = self.prototype.clone();
        }
        self.correct.fill(0.0);
        self.wrong.fill(0.0);
        self.weight_seen = 0.0;
        self.rng = Rng::new(self.seed);
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.members.iter().map(|m| m.model_bytes()).sum::<usize>()
            + (self.correct.capacity() + self.wrong.capacity()) * 8
    }
}

/// Dynamic Weighted Majority (Kolter & Maloof 2007; MOA
/// `DynamicWeightedMajority`).
///
/// A growing set of experts, each with a weight. Every `period` instances:
/// experts that misclassify the instance are multiplied by `beta`, weights
/// are rescaled so the largest is 1, experts below `theta` are removed, and
/// if the weighted vote was wrong a new expert is added (dropping the
/// weakest one when `max_experts` is reached). Every expert trains on every
/// instance. Votes are hard: each expert adds its weight to the class it
/// predicts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DynamicWeightedMajority<C> {
    schema: Arc<Schema>,
    experts: Vec<C>,
    weights: Vec<f64>,
    prototype: C,
    period: u64,
    beta: f64,
    theta: f64,
    /// 0 = unlimited.
    max_experts: usize,
    epochs: u64,
}

impl<C: Classifier + Clone> DynamicWeightedMajority<C> {
    /// MOA defaults: period 50, beta 0.5, theta 0.01.
    pub fn new(schema: Arc<Schema>, base: C, period: u64, beta: f64, theta: f64, max_experts: usize) -> Result<Self> {
        check_ensemble(&schema, &base, 1)?;
        if period == 0 {
            return Err(Error::InvalidConfig("period must be >= 1".into()));
        }
        if !(beta > 0.0 && beta < 1.0) {
            return Err(Error::InvalidConfig(format!("beta must be in (0, 1), got {beta}")));
        }
        if !(0.0..1.0).contains(&theta) {
            return Err(Error::InvalidConfig(format!("theta must be in [0, 1), got {theta}")));
        }
        Ok(Self { schema, experts: vec![base.clone()], weights: vec![1.0], prototype: base, period, beta, theta, max_experts, epochs: 0 })
    }

    /// Number of experts alive now.
    pub fn n_experts(&self) -> usize {
        self.experts.len()
    }

    /// Weight of each expert, in the order of the experts.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

impl<C: Classifier + Clone> Classifier for DynamicWeightedMajority<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        self.epochs += 1;
        let update = self.epochs % self.period == 0;
        let k = self.schema.n_classes();
        let (mut max_w, mut weakest, mut weakest_w) = (0.0f64, None, 1.0f64);
        let y_hat = with_scratch(k, |pr| {
            for (i, e) in self.experts.iter().enumerate() {
                let p = e.predict(x);
                if p != y && update {
                    self.weights[i] *= self.beta;
                }
                pr[p] += self.weights[i];
                max_w = max_w.max(self.weights[i]);
                if self.weights[i] < weakest_w {
                    weakest = Some(i);
                    weakest_w = self.weights[i];
                }
            }
            crate::classifier::argmax(pr)
        });
        if update {
            for w in &mut self.weights {
                *w /= max_w;
            }
            for i in (0..self.experts.len()).rev() {
                if self.weights[i] < self.theta {
                    self.experts.remove(i);
                    self.weights.remove(i);
                    // Keep the weakest index pointing at the same expert.
                    weakest = match weakest {
                        Some(w) if w == i => None,
                        Some(w) if w > i => Some(w - 1),
                        w => w,
                    };
                }
            }
            if y_hat != y {
                if self.max_experts > 0 && self.experts.len() >= self.max_experts {
                    if let Some(w) = weakest {
                        self.experts.remove(w);
                        self.weights.remove(w);
                    }
                }
                self.experts.push(self.prototype.clone());
                self.weights.push(1.0);
            }
        }
        for e in &mut self.experts {
            e.learn(x, y, weight);
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        for (e, w) in self.experts.iter().zip(&self.weights) {
            out[e.predict(x)] += *w;
        }
        // Before any training no expert has information.
        self.epochs > 0 && normalize(out)
    }

    fn reset(&mut self) {
        self.experts = vec![self.prototype.clone()];
        self.weights = vec![1.0];
        self.epochs = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.experts.iter().map(|e| e.model_bytes()).sum::<usize>() + self.weights.capacity() * 8
    }
}

/// Online Smooth Boost (Chen, Lin & Lu 2012; MOA `OnlineSmoothBoost`).
///
/// Each instance visits the members in order; member `i` trains with weight
/// `w`, starting at 1 and set after each member to
/// `min(1, (1 - gamma)^(z / 2))`, where `z` accumulates +1 for every member
/// that classifies the instance correctly and −1 otherwise, minus
/// `gamma / (2 + gamma)` each. All members vote with the same weight.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OnlineSmoothBoost<C> {
    schema: Arc<Schema>,
    members: Vec<C>,
    prototype: C,
    gamma: f64,
}

impl<C: Classifier + Clone> OnlineSmoothBoost<C> {
    /// MOA default: gamma 0.1.
    pub fn new(schema: Arc<Schema>, base: C, n_members: usize, gamma: f64) -> Result<Self> {
        check_ensemble(&schema, &base, n_members)?;
        if !(gamma > 0.0 && gamma < 1.0) {
            return Err(Error::InvalidConfig(format!("gamma must be in (0, 1), got {gamma}")));
        }
        Ok(Self { schema, members: vec![base.clone(); n_members], prototype: base, gamma })
    }

    /// Number of members of the ensemble.
    pub fn n_members(&self) -> usize {
        self.members.len()
    }
}

impl<C: Classifier + Clone> Classifier for OnlineSmoothBoost<C> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        if !(weight > 0.0) {
            return;
        }
        let theta = self.gamma / (2.0 + self.gamma);
        let (mut z, mut w) = (0.0f64, 1.0f64);
        for m in &mut self.members {
            m.learn(x, y, weight * w);
            z += if m.predict(x) == y { 1.0 } else { -1.0 } - theta;
            w = if z <= 0.0 { 1.0 } else { (1.0 - self.gamma).powf(z / 2.0) };
        }
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        with_scratch(out.len(), |tmp| {
            for m in &self.members {
                if m.votes_into(x, tmp) {
                    for (o, v) in out.iter_mut().zip(tmp.iter()) {
                        *o += *v;
                    }
                }
            }
        });
        normalize(out)
    }

    fn reset(&mut self) {
        for m in &mut self.members {
            *m = self.prototype.clone();
        }
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.members.iter().map(|m| m.model_bytes()).sum::<usize>()
    }
}
