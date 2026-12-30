//! DenStream (Cao, Ester, Qian, Zhou, "Density-Based Clustering over an
//! Evolving Data Stream with Noise", SDM 2006), with the offline DBSCAN.
//!
//! Implemented from the paper; MOA's `denstream.WithDBSCAN` (wrapped by
//! CapyMOA) was only used as a black box for comparison.

use serde::{Deserialize, Serialize};

use crate::cluster::{dbscan_with_cores, sq_dist, Clusterer, Clustering};
use crate::error::{Error, Result};

/// Configuration of [`DenStream`]; defaults are CapyMOA's.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenStreamConfig {
    /// ε: maximum radius of a micro-cluster.
    pub epsilon: f64,
    /// β: a micro-cluster is potential (core) when its weight exceeds β·μ.
    pub beta: f64,
    /// μ: minimum weight of a core point of the offline DBSCAN.
    pub mu: f64,
    /// Points used to initialise the p-micro-clusters with DBSCAN.
    pub init_points: usize,
    /// The offline DBSCAN connects p-micro-clusters within `offline · ε`.
    pub offline: f64,
    /// λ of the fading function 2^(-λ t), t in time units.
    pub lambda: f64,
    /// Points per time unit.
    pub speed: u64,
}

impl Default for DenStreamConfig {
    fn default() -> Self {
        Self { epsilon: 0.02, beta: 0.2, mu: 1.0, init_points: 1000, offline: 2.0, lambda: 0.25, speed: 100 }
    }
}

/// Faded cluster feature: weighted linear and squared sums, valid at
/// `t_upd`; reading it at a later time applies the fading lazily.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Mc {
    w: f64,
    cf1: Vec<f64>,
    cf2: Vec<f64>,
    t_upd: f64,
    t0: f64,
}

impl Mc {
    fn new(x: &[f64], t: f64) -> Self {
        Self { w: 1.0, cf1: x.to_vec(), cf2: x.iter().map(|v| v * v).collect(), t_upd: t, t0: t }
    }

    fn fade_to(&mut self, t: f64, lambda: f64) {
        if t > self.t_upd {
            let f = (-lambda * (t - self.t_upd)).exp2();
            self.w *= f;
            self.cf1.iter_mut().for_each(|v| *v *= f);
            self.cf2.iter_mut().for_each(|v| *v *= f);
            self.t_upd = t;
        }
    }

    fn weight_at(&self, t: f64, lambda: f64) -> f64 {
        self.w * (-lambda * (t - self.t_upd).max(0.0)).exp2()
    }

    fn center(&self) -> Vec<f64> {
        self.cf1.iter().map(|v| v / self.w).collect()
    }

    fn radius(&self) -> f64 {
        let v: f64 = self.cf1.iter().zip(&self.cf2).map(|(a, b)| b / self.w - (a / self.w) * (a / self.w)).sum();
        v.max(0.0).sqrt()
    }

    /// Radius after absorbing `x` at time `t` (fading applied first).
    fn radius_with(&self, x: &[f64], t: f64, lambda: f64) -> f64 {
        let f = (-lambda * (t - self.t_upd).max(0.0)).exp2();
        let w = self.w * f + 1.0;
        let mut v = 0.0;
        for ((a, b), xi) in self.cf1.iter().zip(&self.cf2).zip(x) {
            let m = (a * f + xi) / w;
            v += (b * f + xi * xi) / w - m * m;
        }
        v.max(0.0).sqrt()
    }

    fn add(&mut self, x: &[f64], t: f64, lambda: f64) {
        self.fade_to(t, lambda);
        self.w += 1.0;
        for ((a, b), xi) in self.cf1.iter_mut().zip(self.cf2.iter_mut()).zip(x) {
            *a += xi;
            *b += xi * xi;
        }
    }
}

/// DenStream: potential (p-) and outlier (o-) micro-clusters with
/// exponential fading, pruned every `T_p` time units; the macro-clusters
/// are found by a weighted DBSCAN over the p-micro-clusters.
///
/// * Each point (time `t = n / speed`) is merged into its nearest
///   p-micro-cluster if the merged radius stays within ε, else into its
///   nearest o-micro-cluster under the same condition (which becomes a
///   p-micro-cluster once its weight exceeds βμ), else it starts a new
///   o-micro-cluster.
/// * Every `T_p = ceil(log2(βμ / (βμ - 1)) / λ)` time units, p-micro-clusters
///   lighter than βμ and o-micro-clusters lighter than
///   ξ = (2^(-λ(t - t0 + T_p)) - 1) / (2^(-λ T_p) - 1) are deleted. When
///   βμ ≤ 1 the formula is undefined (one point already outweighs βμ) and
///   `T_p` is one time unit.
/// * The first `init_points` points are clustered by DBSCAN (radius ε): every
///   unassigned point whose ε-neighbourhood weighs at least βμ forms a
///   p-micro-cluster with its unassigned neighbours; the rest become
///   o-micro-clusters. Their weights are faded by their age.
/// * Offline (the paper's DBSCAN variant): the p-micro-clusters are virtual
///   points at their centers, weighted by their current weights; a
///   p-micro-cluster is core when the total weight within `offline · ε`
///   (2ε in the paper), itself included, is at least μ (DBSCAN's MinPts
///   with weights); clusters are the p-micro-clusters density-connected
///   through cores. p-micro-clusters reachable from no core belong to no
///   macro-cluster. (Requiring the micro-cluster's own weight to reach μ
///   gave more spurious clusters in the comparison, see docs/DECISIONS.md.)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenStream {
    cfg: DenStreamConfig,
    n_features: usize,
    p: Vec<Mc>,
    o: Vec<Mc>,
    buffer: Vec<Vec<f64>>,
    n: u64,
    tp: f64,
    next_prune: f64,
}

impl DenStream {
    /// Builds an empty clusterer; fails when `n_features` or `speed` is 0, or when `epsilon`,
    /// `beta`, `mu`, `offline` or `lambda` is not positive and finite.
    pub fn new(n_features: usize, cfg: DenStreamConfig) -> Result<Self> {
        if n_features == 0 {
            return Err(Error::InvalidConfig("n_features must be positive".into()));
        }
        for (name, v) in [("epsilon", cfg.epsilon), ("beta", cfg.beta), ("mu", cfg.mu), ("offline", cfg.offline), ("lambda", cfg.lambda)] {
            if !(v > 0.0 && v.is_finite()) {
                return Err(Error::InvalidConfig(format!("{name} must be positive, got {v}")));
            }
        }
        if cfg.speed == 0 {
            return Err(Error::InvalidConfig("speed must be positive".into()));
        }
        let bm = cfg.beta * cfg.mu;
        let tp = if bm > 1.0 { ((bm / (bm - 1.0)).log2() / cfg.lambda).ceil().max(1.0) } else { 1.0 };
        Ok(Self { cfg, n_features, p: Vec::new(), o: Vec::new(), buffer: Vec::new(), n: 0, tp, next_prune: tp })
    }

    /// Configuration the clusterer was built with.
    pub fn config(&self) -> &DenStreamConfig {
        &self.cfg
    }

    /// Pruning period T_p in time units.
    pub fn pruning_period(&self) -> f64 {
        self.tp
    }

    /// Numbers of p- and o-micro-clusters.
    pub fn counts(&self) -> (usize, usize) {
        (self.p.len(), self.o.len())
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.cfg.speed as f64
    }

    fn initialise(&mut self) {
        let t_end = self.now();
        let lambda = self.cfg.lambda;
        let speed = self.cfg.speed as f64;
        let pts = std::mem::take(&mut self.buffer);
        let first = self.n - pts.len() as u64 + 1;
        let times: Vec<f64> = (0..pts.len()).map(|i| (first + i as u64) as f64 / speed).collect();
        let wts: Vec<f64> = times.iter().map(|t| (-lambda * (t_end - t)).exp2()).collect();
        let eps2 = self.cfg.epsilon * self.cfg.epsilon;
        let bm = self.cfg.beta * self.cfg.mu;
        let mut used = vec![false; pts.len()];
        for i in 0..pts.len() {
            if used[i] {
                continue;
            }
            let nb: Vec<usize> = (0..pts.len()).filter(|&j| !used[j] && sq_dist(&pts[i], &pts[j]) <= eps2).collect();
            let w: f64 = nb.iter().map(|&j| wts[j]).sum();
            if w >= bm {
                let mut mc = Mc { w: 0.0, cf1: vec![0.0; self.n_features], cf2: vec![0.0; self.n_features], t_upd: t_end, t0: t_end };
                for &j in &nb {
                    used[j] = true;
                    mc.w += wts[j];
                    for ((a, b), v) in mc.cf1.iter_mut().zip(mc.cf2.iter_mut()).zip(&pts[j]) {
                        *a += wts[j] * v;
                        *b += wts[j] * v * v;
                    }
                }
                self.p.push(mc);
            }
        }
        for (j, x) in pts.iter().enumerate() {
            if !used[j] {
                let mut mc = Mc::new(x, times[j]);
                mc.fade_to(t_end, lambda);
                self.o.push(mc);
            }
        }
    }

    fn prune(&mut self, t: f64) {
        let lambda = self.cfg.lambda;
        let bm = self.cfg.beta * self.cfg.mu;
        self.p.retain(|m| m.weight_at(t, lambda) >= bm);
        let denom = (-lambda * self.tp).exp2() - 1.0;
        self.o.retain(|m| {
            let xi = ((-lambda * (t - m.t0 + self.tp)).exp2() - 1.0) / denom;
            m.weight_at(t, lambda) >= xi
        });
    }
}

fn nearest_mc(x: &[f64], mcs: &[Mc]) -> Option<usize> {
    let mut best = (None, f64::INFINITY);
    for (i, m) in mcs.iter().enumerate() {
        let mut d = 0.0;
        for (a, v) in m.cf1.iter().zip(x) {
            let c = a / m.w;
            d += (c - v) * (c - v);
        }
        if d < best.1 {
            best = (Some(i), d);
        }
    }
    best.0
}

impl Clusterer for DenStream {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn learn(&mut self, x: &[f64]) {
        self.n += 1;
        if self.n <= self.cfg.init_points as u64 {
            self.buffer.push(x.to_vec());
            if self.n == self.cfg.init_points as u64 {
                self.initialise();
            }
            return;
        }
        let t = self.now();
        let (eps, lambda, bm) = (self.cfg.epsilon, self.cfg.lambda, self.cfg.beta * self.cfg.mu);
        let mut merged = false;
        if let Some(i) = nearest_mc(x, &self.p) {
            if self.p[i].radius_with(x, t, lambda) <= eps {
                self.p[i].add(x, t, lambda);
                merged = true;
            }
        }
        if !merged {
            if let Some(i) = nearest_mc(x, &self.o) {
                if self.o[i].radius_with(x, t, lambda) <= eps {
                    self.o[i].add(x, t, lambda);
                    merged = true;
                    if self.o[i].w > bm {
                        let m = self.o.swap_remove(i);
                        self.p.push(m);
                    }
                }
            }
        }
        if !merged {
            self.o.push(Mc::new(x, t));
        }
        if t >= self.next_prune {
            self.prune(t);
            while self.next_prune <= t {
                self.next_prune += self.tp;
            }
        }
    }

    fn micro_clusters(&self) -> Clustering {
        let t = self.now();
        let mut c = Clustering::default();
        for m in &self.p {
            let mut m = m.clone();
            m.fade_to(t, self.cfg.lambda);
            c.centers.push(m.center());
            c.radii.push(m.radius());
            c.weights.push(m.w);
        }
        c
    }

    fn macro_clusters(&self) -> Option<Clustering> {
        let micro = self.micro_clusters();
        let mut out = Clustering::default();
        if micro.is_empty() {
            return Some(out);
        }
        let eps_off = self.cfg.offline * self.cfg.epsilon;
        let core: Vec<bool> = micro
            .centers
            .iter()
            .map(|c| {
                let nb = micro.centers.iter().zip(&micro.weights).filter(|(d, _)| sq_dist(c, d) <= eps_off * eps_off);
                nb.map(|(_, w)| w).sum::<f64>() >= self.cfg.mu
            })
            .collect();
        let labels = dbscan_with_cores(&micro.centers, self.cfg.offline * self.cfg.epsilon, &core);
        let k = labels.iter().flatten().max().map_or(0, |m| m + 1);
        let d = self.n_features;
        let mut w = vec![0.0; k];
        let mut s1 = vec![vec![0.0; d]; k];
        let mut s2 = vec![vec![0.0; d]; k];
        let t = self.now();
        for (i, l) in labels.iter().enumerate() {
            if let Some(g) = *l {
                let mut m = self.p[i].clone();
                m.fade_to(t, self.cfg.lambda);
                w[g] += m.w;
                for j in 0..d {
                    s1[g][j] += m.cf1[j];
                    s2[g][j] += m.cf2[j];
                }
            }
        }
        for g in 0..k {
            let c: Vec<f64> = s1[g].iter().map(|v| v / w[g]).collect();
            let r: f64 = s2[g].iter().zip(&c).map(|(b, m)| b / w[g] - m * m).sum::<f64>().max(0.0).sqrt();
            out.centers.push(c);
            out.radii.push(r);
            out.weights.push(w[g]);
        }
        Some(out)
    }

    fn n_seen(&self) -> u64 {
        self.n
    }

    fn reset(&mut self) {
        self.p.clear();
        self.o.clear();
        self.buffer.clear();
        self.n = 0;
        self.next_prune = self.tp;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.p.len() + self.o.len() + self.buffer.len()) * (2 * self.n_features * 8 + 48)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::nearest;
    use crate::rng::Rng;

    #[test]
    fn denstream_finds_two_dense_groups_and_drops_noise() {
        let cfg = DenStreamConfig { epsilon: 0.05, mu: 3.0, beta: 0.5, init_points: 500, ..Default::default() };
        let mut d = DenStream::new(2, cfg).unwrap();
        assert!(d.pruning_period() >= 1.0);
        let mut rng = Rng::new(3);
        for i in 0..6000 {
            let x = if i % 20 == 0 {
                vec![rng.next_f64(), rng.next_f64()]
            } else if rng.next_f64() < 0.5 {
                vec![0.25 + 0.02 * rng.gaussian(), 0.25 + 0.02 * rng.gaussian()]
            } else {
                vec![0.75 + 0.02 * rng.gaussian(), 0.75 + 0.02 * rng.gaussian()]
            };
            d.learn(&x);
        }
        let mac = d.macro_clusters().unwrap();
        assert_eq!(mac.len(), 2, "{:?}", mac.centers);
        for t in [[0.25, 0.25], [0.75, 0.75]] {
            let (_, d2) = nearest(&t, &mac.centers);
            assert!(d2.sqrt() < 0.03);
        }
        assert!(d.micro_clusters().radii.iter().all(|r| *r <= 0.05 + 1e-12));
    }

    #[test]
    fn pruning_period_follows_the_paper() {
        let d = DenStream::new(1, DenStreamConfig { beta: 0.5, mu: 4.0, lambda: 0.25, ..Default::default() }).unwrap();
        // βμ = 2: log2(2 / 1) / 0.25 = 4
        assert_eq!(d.pruning_period(), 4.0);
    }
}
