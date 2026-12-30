//! Stream clustering: common interface, shared helpers (weighted k-means,
//! DBSCAN, normal quantile) and CluStream.
//!
//! A [`Clusterer`] learns one unlabelled instance at a time and exposes its
//! summary as *micro-clusters* and, for the algorithms with an offline step,
//! *macro-clusters*, both as centers, radii and weights ([`Clustering`]),
//! like CapyMOA's `ClusteringResult`.
//!
//! Implemented from the published algorithms (MOA, which CapyMOA wraps, is
//! GPL and was only used as a black box to compare results):
//!
//! * [`CluStream`]: Aggarwal, Han, Wang, Yu, "A Framework for Clustering
//!   Evolving Data Streams", VLDB 2003. Online micro-clusters (cluster
//!   feature vectors with time statistics) and an offline weighted k-means.
//! * [`crate::DenStream`]: Cao, Ester, Qian, Zhou, SDM 2006.
//! * [`crate::ClusTree`]: Kranen, Assent, Baldauf, Seidl, KAIS 2011.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::rng::Rng;

/// A set of spherical clusters: one center, radius and weight per cluster.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Clustering {
    /// Center of each cluster, one coordinate per feature.
    pub centers: Vec<Vec<f64>>,
    /// Radius of each cluster, in the same order as `centers`.
    pub radii: Vec<f64>,
    /// Weight of each cluster (its instances, faded by the algorithms that forget), as `centers`.
    pub weights: Vec<f64>,
}

impl Clustering {
    /// Number of clusters.
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// `true` when there is no cluster.
    pub fn is_empty(&self) -> bool {
        self.centers.is_empty()
    }

    fn push(&mut self, center: Vec<f64>, radius: f64, weight: f64) {
        self.centers.push(center);
        self.radii.push(radius);
        self.weights.push(weight);
    }
}

/// Incremental clusterer of unlabelled instances. `learn` does not validate
/// its input (finite values, `n_features` long): the bindings do.
pub trait Clusterer: Send {
    /// Number of values of each instance.
    fn n_features(&self) -> usize;
    /// Updates the model with one instance.
    fn learn(&mut self, x: &[f64]);
    /// Current micro-clusters (empty until the algorithm is initialised).
    fn micro_clusters(&self) -> Clustering;
    /// Current macro-clusters (offline step run on the current
    /// micro-clusters), `None` when the algorithm has no offline step.
    fn macro_clusters(&self) -> Option<Clustering>;
    /// Number of instances learned since creation or the last reset.
    fn n_seen(&self) -> u64;
    /// Forgets everything learned; configuration is kept.
    fn reset(&mut self);
    /// Approximate memory held by the model, in bytes.
    fn model_bytes(&self) -> usize;
}

#[inline]
pub(crate) fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Inverse of the standard normal CDF (Acklam's rational approximation,
/// relative error below 1.2e-9), for `p` in (0, 1).
pub(crate) fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let p = p.clamp(1e-300, 1.0 - 1e-16);
    let lo = 0.02425;
    if p < lo {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - lo {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -normal_quantile(1.0 - p)
    }
}

/// Weighted k-means (Lloyd) with k-means++ seeding and `n_init` restarts;
/// returns the cluster index of every point of the run with the lowest
/// weighted sum of squared distances. Points with zero weight never seed.
pub(crate) fn weighted_kmeans(points: &[Vec<f64>], weights: &[f64], k: usize, n_init: usize, rng: &mut Rng) -> Vec<usize> {
    let n = points.len();
    if n <= k {
        return (0..n).collect();
    }
    let d = points[0].len();
    let mut best: (f64, Vec<usize>) = (f64::INFINITY, vec![0; n]);
    for _ in 0..n_init.max(1) {
        // k-means++ seeding, probabilities proportional to weight * D^2.
        let mut centers: Vec<Vec<f64>> = Vec::with_capacity(k);
        let total: f64 = weights.iter().sum();
        let first = pick(weights, total, rng);
        centers.push(points[first].clone());
        let mut d2: Vec<f64> = points.iter().map(|p| sq_dist(p, &centers[0])).collect();
        while centers.len() < k {
            let probs: Vec<f64> = d2.iter().zip(weights).map(|(a, w)| a * w).collect();
            let s: f64 = probs.iter().sum();
            if s <= 0.0 {
                break; // every weighted point coincides with a center
            }
            let i = pick(&probs, s, rng);
            centers.push(points[i].clone());
            for (j, p) in points.iter().enumerate() {
                d2[j] = d2[j].min(sq_dist(p, &centers[centers.len() - 1]));
            }
        }
        let kk = centers.len();
        let mut assign = vec![usize::MAX; n];
        for _ in 0..300 {
            let mut changed = false;
            for (j, p) in points.iter().enumerate() {
                let c = nearest(p, &centers).0;
                if assign[j] != c {
                    assign[j] = c;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            let mut sums = vec![vec![0.0; d]; kk];
            let mut ws = vec![0.0; kk];
            for (j, p) in points.iter().enumerate() {
                ws[assign[j]] += weights[j];
                for (s, v) in sums[assign[j]].iter_mut().zip(p) {
                    *s += weights[j] * v;
                }
            }
            for c in 0..kk {
                if ws[c] > 0.0 {
                    centers[c] = sums[c].iter().map(|s| s / ws[c]).collect();
                }
            }
        }
        let cost: f64 = points.iter().enumerate().map(|(j, p)| weights[j] * sq_dist(p, &centers[assign[j]])).sum();
        if cost < best.0 {
            best = (cost, assign);
        }
    }
    best.1
}

fn pick(probs: &[f64], total: f64, rng: &mut Rng) -> usize {
    let mut r = rng.next_f64() * total;
    for (i, p) in probs.iter().enumerate() {
        if *p > 0.0 {
            if r < *p {
                return i;
            }
            r -= p;
        }
    }
    probs.iter().rposition(|p| *p > 0.0).unwrap_or(0)
}

/// Index of and squared distance to the nearest of `centers`.
#[inline]
pub(crate) fn nearest(x: &[f64], centers: &[Vec<f64>]) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for (i, c) in centers.iter().enumerate() {
        let d = sq_dist(x, c);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

/// DBSCAN given the core points: clusters are the sets of points
/// density-connected through core points within `eps`; a non-core point
/// within `eps` of a core point joins the first such cluster found.
/// Returns the cluster id of every point, `None` for noise.
pub(crate) fn dbscan_with_cores(points: &[Vec<f64>], eps: f64, core: &[bool]) -> Vec<Option<usize>> {
    let n = points.len();
    let eps2 = eps * eps;
    let neigh: Vec<Vec<usize>> = (0..n).map(|i| (0..n).filter(|&j| sq_dist(&points[i], &points[j]) <= eps2).collect()).collect();
    let mut label: Vec<Option<usize>> = vec![None; n];
    let mut next = 0;
    for i in 0..n {
        if label[i].is_some() || !core[i] {
            continue;
        }
        label[i] = Some(next);
        let mut stack = vec![i];
        while let Some(p) = stack.pop() {
            for &q in &neigh[p] {
                if label[q].is_none() {
                    label[q] = Some(next);
                    if core[q] {
                        stack.push(q);
                    }
                }
            }
        }
        next += 1;
    }
    label
}

// ---------------------------------------------------------------------------
// CluStream
// ---------------------------------------------------------------------------

/// Cluster feature vector with time statistics (CluStream's micro-cluster):
/// count, linear and squared sums of the values and of the timestamps.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Cft {
    n: f64,
    ls: Vec<f64>,
    ss: Vec<f64>,
    lst: f64,
    sst: f64,
}

impl Cft {
    fn new(x: &[f64], t: f64) -> Self {
        Self { n: 1.0, ls: x.to_vec(), ss: x.iter().map(|v| v * v).collect(), lst: t, sst: t * t }
    }

    fn add(&mut self, x: &[f64], t: f64) {
        self.n += 1.0;
        for ((l, s), v) in self.ls.iter_mut().zip(self.ss.iter_mut()).zip(x) {
            *l += v;
            *s += v * v;
        }
        self.lst += t;
        self.sst += t * t;
    }

    fn merge(&mut self, o: &Cft) {
        self.n += o.n;
        for (a, b) in self.ls.iter_mut().zip(&o.ls) {
            *a += b;
        }
        for (a, b) in self.ss.iter_mut().zip(&o.ss) {
            *a += b;
        }
        self.lst += o.lst;
        self.sst += o.sst;
    }

    fn center(&self) -> Vec<f64> {
        self.ls.iter().map(|v| v / self.n).collect()
    }

    /// RMS deviation from the centroid: root of the mean of the N·d squared
    /// coordinate deviations. (Read as the root mean squared *distance*, it
    /// would be sqrt(d) times larger; that reading absorbs distant points in
    /// high dimension and gave a higher micro-cluster SSQ on 4 of the 5
    /// compared streams, see docs/DECISIONS.md.)
    fn rms(&self) -> f64 {
        let v: f64 = self.ls.iter().zip(&self.ss).map(|(l, s)| s / self.n - (l / self.n) * (l / self.n)).sum();
        (v.max(0.0) / self.ls.len() as f64).sqrt()
    }

    /// Relevance stamp: the estimated mean arrival time of the last `m`
    /// points, i.e. the `m / (2 n)`-th upper percentile of the timestamps
    /// assumed normal (the mean timestamp when `n < 2 m`).
    fn relevance_stamp(&self, m: f64) -> f64 {
        let mu = self.lst / self.n;
        if self.n < 2.0 * m {
            return mu;
        }
        let sigma = (self.sst / self.n - mu * mu).max(0.0).sqrt();
        mu + sigma * normal_quantile(1.0 - m / (2.0 * self.n))
    }
}

/// Configuration of [`CluStream`]; defaults are CapyMOA's.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CluStreamConfig {
    /// Horizon δ: a micro-cluster whose relevance stamp is older than
    /// `now - time_window` may be deleted to make room for a new one.
    pub time_window: u64,
    /// Number of micro-clusters q (also the number of points buffered to
    /// initialise them, and m, the number of recent points the relevance
    /// stamp refers to: the paper gives no default for m).
    pub max_num_kernels: usize,
    /// t: a point is absorbed by its nearest micro-cluster when it lies
    /// within `kernel_radi_factor` times the micro-cluster's RMS deviation.
    pub kernel_radi_factor: f64,
    /// k of the offline weighted k-means; `None` = no offline step.
    pub k: Option<usize>,
    /// Restarts of the offline k-means (best weighted SSQ kept).
    pub n_init: usize,
    /// Seed of the offline k-means (default 1).
    pub seed: u64,
}

impl Default for CluStreamConfig {
    fn default() -> Self {
        Self { time_window: 1000, max_num_kernels: 100, kernel_radi_factor: 2.0, k: None, n_init: 10, seed: 1 }
    }
}

/// CluStream (Aggarwal et al. 2003): online micro-clusters plus, when
/// `k` is set, offline weighted k-means on their centers.
///
/// Online step for each point: find the nearest micro-cluster; its maximum
/// boundary is `t` times its RMS deviation (for a single-point
/// micro-cluster, the distance to the nearest other micro-cluster). If the
/// point lies within it, it is absorbed; otherwise a new micro-cluster is
/// created and room is made by deleting the least relevant micro-cluster if
/// its relevance stamp is older than the horizon, else by merging the two
/// closest micro-clusters. The pyramidal time frame (snapshots to cluster
/// arbitrary past horizons) is not implemented: the offline step always
/// uses the current micro-clusters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CluStream {
    cfg: CluStreamConfig,
    n_features: usize,
    kernels: Vec<Cft>,
    buffer: Vec<Vec<f64>>,
    t: u64,
}

impl CluStream {
    /// Builds an empty clusterer; fails when `n_features` is 0, `max_num_kernels` is below 2,
    /// `kernel_radi_factor` is not positive and finite or `k` is `Some(0)`.
    pub fn new(n_features: usize, cfg: CluStreamConfig) -> Result<Self> {
        if n_features == 0 {
            return Err(Error::InvalidConfig("n_features must be positive".into()));
        }
        if cfg.max_num_kernels < 2 {
            return Err(Error::InvalidConfig("max_num_kernels must be at least 2".into()));
        }
        if !(cfg.kernel_radi_factor > 0.0 && cfg.kernel_radi_factor.is_finite()) {
            return Err(Error::InvalidConfig("kernel_radi_factor must be positive".into()));
        }
        if cfg.k == Some(0) {
            return Err(Error::InvalidConfig("k must be positive".into()));
        }
        Ok(Self { cfg, n_features, kernels: Vec::new(), buffer: Vec::new(), t: 0 })
    }

    /// Configuration the clusterer was built with.
    pub fn config(&self) -> &CluStreamConfig {
        &self.cfg
    }

    fn closest_pair(&self) -> (usize, usize) {
        let centers: Vec<Vec<f64>> = self.kernels.iter().map(Cft::center).collect();
        let mut best = (0, 1, f64::INFINITY);
        for i in 0..centers.len() {
            for j in i + 1..centers.len() {
                let d = sq_dist(&centers[i], &centers[j]);
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        (best.0, best.1)
    }
}

impl Clusterer for CluStream {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn learn(&mut self, x: &[f64]) {
        self.t += 1;
        let t = self.t as f64;
        if self.kernels.is_empty() {
            self.buffer.push(x.to_vec());
            if self.buffer.len() == self.cfg.max_num_kernels {
                // Initialisation: k-means with k = q on q points puts every
                // buffered point in its own micro-cluster.
                let start = t - self.buffer.len() as f64;
                self.kernels = self.buffer.drain(..).enumerate().map(|(i, p)| Cft::new(&p, start + 1.0 + i as f64)).collect();
            }
            return;
        }
        let centers: Vec<Vec<f64>> = self.kernels.iter().map(Cft::center).collect();
        let (i, d2) = nearest(x, &centers);
        let k = &self.kernels[i];
        let boundary = if k.n > 1.0 {
            self.cfg.kernel_radi_factor * k.rms()
        } else {
            let mut m = f64::INFINITY;
            for (j, c) in centers.iter().enumerate() {
                if j != i {
                    m = m.min(sq_dist(&centers[i], c));
                }
            }
            m.sqrt()
        };
        if d2.sqrt() <= boundary {
            self.kernels[i].add(x, t);
            return;
        }
        let m = self.cfg.max_num_kernels as f64;
        let threshold = t - self.cfg.time_window as f64;
        let (oldest, stamp) = self
            .kernels
            .iter()
            .map(|k| k.relevance_stamp(m))
            .enumerate()
            .fold((0, f64::INFINITY), |b, (j, s)| if s < b.1 { (j, s) } else { b });
        if stamp < threshold {
            self.kernels[oldest] = Cft::new(x, t);
            return;
        }
        let (a, b) = self.closest_pair();
        let kb = self.kernels[b].clone();
        self.kernels[a].merge(&kb);
        self.kernels[b] = Cft::new(x, t);
    }

    fn micro_clusters(&self) -> Clustering {
        let mut c = Clustering::default();
        for k in &self.kernels {
            c.push(k.center(), self.cfg.kernel_radi_factor * k.rms(), k.n);
        }
        c
    }

    fn macro_clusters(&self) -> Option<Clustering> {
        let k = self.cfg.k?;
        let mut out = Clustering::default();
        if self.kernels.is_empty() {
            return Some(out);
        }
        let centers: Vec<Vec<f64>> = self.kernels.iter().map(Cft::center).collect();
        let weights: Vec<f64> = self.kernels.iter().map(|k| k.n).collect();
        let mut rng = Rng::derive(self.cfg.seed, self.t);
        let assign = weighted_kmeans(&centers, &weights, k, self.cfg.n_init, &mut rng);
        let n_groups = assign.iter().max().map_or(0, |m| m + 1);
        let mut groups: Vec<Option<Cft>> = vec![None; n_groups];
        for (j, &g) in assign.iter().enumerate() {
            match &mut groups[g] {
                Some(cf) => cf.merge(&self.kernels[j]),
                slot => *slot = Some(self.kernels[j].clone()),
            }
        }
        for cf in groups.into_iter().flatten() {
            out.push(cf.center(), cf.rms(), cf.n);
        }
        Some(out)
    }

    fn n_seen(&self) -> u64 {
        self.t
    }

    fn reset(&mut self) {
        self.kernels.clear();
        self.buffer.clear();
        self.t = 0;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.kernels.len() + self.buffer.len()) * (2 * self.n_features * 8 + 64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blobs(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
        let centers = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]];
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                let c = rng.below(3) as usize;
                (vec![centers[c][0] + 0.03 * rng.gaussian(), centers[c][1] + 0.03 * rng.gaussian()], c)
            })
            .unzip()
    }

    #[test]
    fn normal_quantile_matches_known_values() {
        assert!((normal_quantile(0.975) - 1.959963984540054).abs() < 1e-8);
        assert!((normal_quantile(0.5)).abs() < 1e-12);
        assert!((normal_quantile(0.001) + 3.090232306167813).abs() < 1e-7);
    }

    #[test]
    fn clustream_initialises_after_q_points_and_keeps_q_kernels() {
        let mut c = CluStream::new(2, CluStreamConfig { max_num_kernels: 10, ..Default::default() }).unwrap();
        let (x, _) = blobs(2000, 1);
        for p in &x[..9] {
            c.learn(p);
        }
        assert!(c.micro_clusters().is_empty());
        c.learn(&x[9]);
        assert_eq!(c.micro_clusters().len(), 10);
        for p in &x[10..] {
            c.learn(p);
        }
        let m = c.micro_clusters();
        assert_eq!(m.len(), 10);
        assert!(m.weights.iter().all(|w| *w >= 1.0));
    }

    #[test]
    fn clustream_kmeans_finds_the_three_blobs() {
        let cfg = CluStreamConfig { k: Some(3), ..Default::default() };
        let mut c = CluStream::new(2, cfg).unwrap();
        let (x, _) = blobs(5000, 2);
        for p in &x {
            c.learn(p);
        }
        let mac = c.macro_clusters().unwrap();
        assert_eq!(mac.len(), 3);
        for t in [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]] {
            let (_, d2) = nearest(&t, &mac.centers);
            assert!(d2.sqrt() < 0.05, "no macro center near {t:?}: {:?}", mac.centers);
        }
    }

    #[test]
    fn dbscan_separates_groups_and_noise() {
        let pts = vec![vec![0.0], vec![0.1], vec![0.2], vec![5.0], vec![5.1], vec![9.0], vec![7.0]];
        let core = [false, true, false, true, false, false, false];
        let l = dbscan_with_cores(&pts, 0.15, &core);
        assert_eq!(l[0], l[2]);
        assert_eq!(l[0], l[1]);
        assert_ne!(l[0], l[3]);
        assert_eq!(l[3], l[4]);
        assert_eq!(l[5], None);
        assert_eq!(l[6], None);
    }
}
