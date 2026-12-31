//! From anomaly scores to alerts: calibrators that put the scores of any
//! detector on one scale (a probability, higher for more anomalous),
//! thresholds that turn a score into an alert, and rules that shape a run of
//! alerts (hysteresis, consecutive anomalies, cooldown).
//!
//! Every stage reads one number per instance and gives one back. A stage
//! answers for a score from what it learned before that score and learns it
//! afterwards (`update`), so a score never calibrates itself. A threshold or
//! a rule gives 1.0 for an alert and 0.0 otherwise.
//!
//! Sources: the conformal calibrator is the conformal p-value of Laxhammar
//! and Falkman (2013); the Gaussian tail and the anomaly likelihood are those
//! of Ahmad et al. (2017), as coded in NuPIC; SPOT and DSPOT are Siffer et
//! al. (2017), fitted with the procedure of Grimshaw (1993); the dynamic
//! threshold is Hundman et al. (2018). `docs/DECISIONS.md` lists where each
//! one departs from its source and which stages are our own.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::observers::normal_cdf;

/// The last `size` scores, also kept in order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ranked {
    size: usize,
    recent: VecDeque<f64>,
    sorted: Vec<f64>,
}

impl Ranked {
    pub(crate) fn new(size: usize) -> Self {
        Self { size, recent: VecDeque::new(), sorted: Vec::new() }
    }

    pub(crate) fn push(&mut self, x: f64) {
        if self.recent.len() == self.size {
            let old = self.recent.pop_front().unwrap();
            let at = self.sorted.partition_point(|v| *v < old);
            self.sorted.remove(at);
        }
        self.recent.push_back(x);
        let at = self.sorted.partition_point(|v| *v < x);
        self.sorted.insert(at, x);
    }

    /// The values of the window, in ascending order.
    pub(crate) fn sorted(&self) -> &[f64] {
        &self.sorted
    }

    fn below(&self, x: f64) -> usize {
        self.sorted.partition_point(|v| *v < x)
    }

    fn at_or_below(&self, x: f64) -> usize {
        self.sorted.partition_point(|v| *v <= x)
    }
}

/// Mean and variance of the last `size` scores (`size` 0: of all of them).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Moments {
    size: usize,
    recent: VecDeque<f64>,
    count: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    pub(crate) fn new(size: usize) -> Self {
        Self { size, recent: VecDeque::new(), count: 0, mean: 0.0, m2: 0.0 }
    }

    pub(crate) fn push(&mut self, x: f64) {
        if self.size > 0 {
            if self.recent.len() == self.size {
                let old = self.recent.pop_front().unwrap();
                if self.count == 1 {
                    (self.count, self.mean, self.m2) = (0, 0.0, 0.0);
                } else {
                    let mean = (self.count as f64 * self.mean - old) / (self.count - 1) as f64;
                    self.m2 = (self.m2 - (old - self.mean) * (old - mean)).max(0.0);
                    self.mean = mean;
                    self.count -= 1;
                }
            }
            self.recent.push_back(x);
        }
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (x - self.mean);
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    pub(crate) fn variance(&self) -> f64 {
        if self.count == 0 { 0.0 } else { self.m2 / self.count as f64 }
    }
}

/// The Gaussian tail of Ahmad et al. (2017), one-sided: how far the mean of
/// the last `short` scores is above the mean of the window, as a normal CDF.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianTail {
    moments: Moments,
    short_size: usize,
    short: VecDeque<f64>,
}

impl GaussianTail {
    fn transform(&self, x: f64) -> f64 {
        if self.short.is_empty() {
            return 0.0;
        }
        let keep = self.short_size - 1;
        let previous = self.short.iter().skip(self.short.len().saturating_sub(keep));
        let (sum, n) = previous.fold((x, 1usize), |(s, n), v| (s + v, n + 1));
        let short_mean = sum / n as f64;
        let (mean, variance) = (self.moments.mean, self.moments.variance());
        if variance <= 0.0 {
            return if short_mean > mean { 1.0 } else if short_mean < mean { 0.0 } else { 0.5 };
        }
        normal_cdf((short_mean - mean) / variance.sqrt())
    }

    fn learn(&mut self, x: f64) {
        self.moments.push(x);
        if self.short.len() == self.short_size {
            self.short.pop_front();
        }
        self.short.push_back(x);
    }
}

/// The anomaly likelihood of NuPIC (Ahmad et al., 2017): the two-sided
/// Gaussian tail of a short moving average of the scores, with the Gaussian
/// estimated again every `reestimation` scores over the last `window`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Likelihood {
    learning_period: usize,
    estimation: usize,
    window: usize,
    reestimation: usize,
    short_size: usize,
    scores: VecDeque<f64>,
    short: VecDeque<f64>,
    seen: u64,
    mean: f64,
    std: f64,
}

impl Likelihood {
    fn tail(&self, average: f64) -> f64 {
        0.5 * libm::erfc((average - self.mean).abs() / (self.std * std::f64::consts::SQRT_2))
    }

    fn transform(&self, x: f64) -> f64 {
        if self.seen < (self.learning_period + self.estimation) as u64 {
            return 0.5;
        }
        let total: f64 = self.short.iter().sum();
        let previous = self.tail(total / self.short.len() as f64);
        let average = if self.short.len() == self.short_size {
            (total - self.short[0] + x) / self.short_size as f64
        } else {
            (total + x) / (self.short.len() + 1) as f64
        };
        let mut tail = self.tail(average);
        if tail <= 1e-5 && previous <= 1e-5 {
            tail = 1e-3; // only the first score of a run stays at the top, as in NuPIC
        }
        1.0 - tail
    }

    fn learn(&mut self, x: f64) {
        if self.scores.len() == self.window {
            self.scores.pop_front();
        }
        self.scores.push_back(x);
        if self.short.len() == self.short_size {
            self.short.pop_front();
        }
        self.short.push_back(x);
        self.seen += 1;
        let start = (self.learning_period + self.estimation) as u64;
        if self.seen == start || (self.seen > start && self.seen % self.reestimation as u64 == 0) {
            self.fit();
        }
    }

    fn fit(&mut self) {
        let dropped = self.seen.saturating_sub(self.window as u64) as usize;
        let skip = self.learning_period.saturating_sub(dropped);
        if self.scores.len() <= skip {
            (self.mean, self.std) = (0.5, 1000.0);
            return;
        }
        let (mut sum, mut total, mut squares) = (0.0, 0.0, 0.0);
        for (i, &score) in self.scores.iter().enumerate() {
            sum += score;
            if i >= self.short_size {
                sum -= self.scores[i - self.short_size];
            }
            if i >= skip {
                let average = sum / (i + 1).min(self.short_size) as f64;
                total += average;
                squares += average * average;
            }
        }
        let n = (self.scores.len() - skip) as f64;
        let mean = total / n;
        self.mean = mean.max(0.03);
        self.std = (squares / n - mean * mean).max(0.0003).sqrt();
    }
}

/// SPOT and DSPOT (Siffer et al., 2017): a generalised Pareto tail fitted to
/// the scores above a high quantile of the first `num_init`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Spot {
    q: f64,
    num_init: usize,
    level: f64,
    depth: usize,
    max_peaks: usize,
    window: VecDeque<f64>,
    init: Vec<f64>,
    peaks: VecDeque<f64>,
    num_peaks: u64,
    num_scores: u64,
    t: f64,
    z_q: f64,
    gamma: f64,
    sigma: f64,
}

impl Spot {
    fn baseline(&self) -> f64 {
        if self.window.is_empty() { 0.0 } else { self.window.iter().sum::<f64>() / self.window.len() as f64 }
    }

    /// The alarm threshold on the scale of the scores; infinite before the tail is fitted.
    fn threshold(&self) -> f64 {
        self.z_q + self.baseline()
    }

    fn transform(&self, x: f64) -> f64 {
        let excess = x - self.baseline() - self.t;
        if excess.is_nan() || excess <= 0.0 {
            return 0.0;
        }
        if self.num_peaks == 0 {
            return 1.0;
        }
        let tail = if self.gamma == 0.0 {
            (-excess / self.sigma).exp()
        } else {
            let base = 1.0 + self.gamma * excess / self.sigma;
            if base > 0.0 { base.powf(-1.0 / self.gamma) } else { 0.0 }
        };
        1.0 - self.num_peaks as f64 / self.num_scores as f64 * tail
    }

    fn learn(&mut self, x: f64) {
        if self.window.len() < self.depth {
            self.window.push_back(x);
            return;
        }
        let value = x - self.baseline();
        if self.t == f64::INFINITY {
            self.init.push(value);
            if self.init.len() == self.num_init {
                self.initialize();
            }
        } else if value > self.z_q {
            return; // an anomaly moves neither the tail nor the baseline
        } else {
            self.num_scores += 1;
            if value > self.t {
                if self.peaks.len() == self.max_peaks {
                    self.peaks.pop_front();
                }
                self.peaks.push_back(value - self.t);
                self.num_peaks += 1;
                self.fit();
            }
        }
        if self.depth > 0 {
            self.window.pop_front();
            self.window.push_back(x);
        }
    }

    fn initialize(&mut self) {
        let mut sorted = std::mem::take(&mut self.init);
        sorted.sort_by(f64::total_cmp);
        let at = self.level * (sorted.len() - 1) as f64; // the quantile with linear interpolation
        let (low, part) = (at.floor() as usize, at.fract());
        self.t = sorted[low] + part * (sorted[(low + 1).min(sorted.len() - 1)] - sorted[low]);
        let peaks: Vec<f64> = sorted.iter().filter(|v| **v > self.t).map(|v| v - self.t).collect();
        self.peaks = peaks[peaks.len().saturating_sub(self.max_peaks)..].iter().copied().collect();
        self.num_peaks = peaks.len() as u64;
        self.num_scores = sorted.len() as u64;
        self.fit();
    }

    fn fit(&mut self) {
        if self.peaks.is_empty() {
            return;
        }
        (self.gamma, self.sigma) = grimshaw(self.peaks.make_contiguous());
        let ratio = self.q * self.num_scores as f64 / self.num_peaks as f64;
        self.z_q = if self.gamma == 0.0 {
            self.t - self.sigma * ratio.ln()
        } else {
            self.t + self.sigma / self.gamma * (ratio.powf(-self.gamma) - 1.0)
        };
    }
}

/// Maximum-likelihood shape and scale `(gamma, sigma)` of a generalised
/// Pareto distribution for positive excesses, by the procedure of Grimshaw
/// (1993) as used by SPOT: the roots `x` of
/// `mean(1 / (1 + x y)) * (1 + mean(ln(1 + x y))) = 1` give the candidates
/// `gamma = mean(ln(1 + x y))`, `sigma = gamma / x`; the exponential
/// distribution (`gamma = 0`) is always one, and the likeliest wins.
pub fn grimshaw(peaks: &[f64]) -> (f64, f64) {
    let n = peaks.len() as f64;
    let sum: f64 = peaks.iter().sum();
    let mean = sum / n;
    let low = peaks.iter().copied().fold(f64::INFINITY, f64::min);
    let high = peaks.iter().copied().fold(0.0, f64::max);
    let w = |x: f64| {
        let (inverse, log) = peaks.iter().fold((0.0, 0.0), |(a, b), y| (a + 1.0 / (1.0 + x * y), b + (x * y).ln_1p()));
        inverse / n * (1.0 + log / n) - 1.0
    };
    let likelihood = |gamma: f64, sigma: f64| {
        if gamma == 0.0 {
            -n * sigma.ln() - sum / sigma
        } else {
            -n * sigma.ln() - (1.0 + 1.0 / gamma) * peaks.iter().map(|y| (gamma / sigma * y).ln_1p()).sum::<f64>()
        }
    };
    let steps = |from: f64, to: f64, count: usize| (0..count).map(move |i| from * (to / from).powf(i as f64 / (count - 1) as f64));
    // roots are looked for where they can be: (-1 / max, 0) and (0, 2 (mean - min) / min^2]
    let mut grid: Vec<f64> = steps(1e-6, 0.5, 20).map(|s| -(1.0 - s) / high).collect();
    grid.extend(steps(0.5, 1e-6, 20).skip(1).map(|s| -s / high));
    let upper = (2.0 * (mean - low) / (low * low)).min(1e12 / high);
    let mut grids = vec![grid];
    if upper > 1e-6 / high {
        grids.push(steps(1e-6 / high, upper, 40).collect());
    }
    let mut best = (0.0, mean);
    let mut best_likelihood = likelihood(0.0, mean);
    for grid in grids {
        let values: Vec<f64> = grid.iter().map(|x| w(*x)).collect();
        for i in 0..grid.len() - 1 {
            if !(values[i].is_finite() && values[i + 1].is_finite()) || (values[i] > 0.0) == (values[i + 1] > 0.0) {
                continue;
            }
            let (mut a, mut b, positive) = (grid[i], grid[i + 1], values[i] > 0.0);
            for _ in 0..200 {
                let middle = 0.5 * (a + b);
                if middle == a || middle == b {
                    break;
                }
                if (w(middle) > 0.0) == positive { a = middle } else { b = middle }
            }
            let x = 0.5 * (a + b);
            let gamma = peaks.iter().map(|y| (x * y).ln_1p()).sum::<f64>() / n;
            let sigma = gamma / x;
            let found = likelihood(gamma, sigma);
            if sigma > 0.0 && found > best_likelihood {
                (best, best_likelihood) = ((gamma, sigma), found);
            }
        }
    }
    best
}

/// The nonparametric dynamic threshold of Hundman et al. (2018), one score
/// at a time: the scores are smoothed, and over the last `size` smoothed
/// scores the threshold `mean + z std` is the one whose removal of what is
/// above it lowers the mean and the deviation most, per anomaly it makes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dynamic {
    size: usize,
    span: f64,
    p: f64,
    window: VecDeque<f64>,
    sum: f64,
    weight: f64,
}

const Z_VALUES: [f64; 16] = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0];

impl Dynamic {
    fn step(&mut self, x: f64) -> f64 {
        let decay = 1.0 - 2.0 / (self.span + 1.0);
        self.sum = x.max(0.0) + decay * self.sum;
        self.weight = 1.0 + decay * self.weight;
        let current = self.sum / self.weight;
        if self.window.len() == self.size {
            self.window.pop_front();
        }
        self.window.push_back(current);
        self.alert(current) as u8 as f64
    }

    fn alert(&mut self, current: f64) -> bool {
        let window: &[f64] = self.window.make_contiguous();
        let n = window.len() as f64;
        let mean = window.iter().sum::<f64>() / n;
        let std = (window.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        if current <= mean + Z_VALUES[0] * std {
            return false;
        }
        let highest = window.iter().copied().fold(0.0, f64::max);
        let (mut best, mut best_objective) = (f64::NAN, f64::NEG_INFINITY);
        for z in Z_VALUES {
            let threshold = mean + z * std;
            if threshold >= highest {
                break;
            }
            let (mut anomalies, mut sequences, mut sum, mut squares, mut inside) = (0.0, 0.0, 0.0, 0.0, false);
            for &v in window {
                if v > threshold {
                    anomalies += 1.0;
                    sequences += !inside as u8 as f64;
                    inside = true;
                } else {
                    sum += v - mean;
                    squares += (v - mean) * (v - mean);
                    inside = false;
                }
            }
            let shift = sum / (n - anomalies);
            let std_below = (squares / (n - anomalies) - shift * shift).max(0.0).sqrt();
            let objective = (-shift / mean + (std - std_below) / std) / (anomalies + sequences * sequences);
            if objective >= best_objective {
                (best, best_objective) = (threshold, objective); // ties go to the higher threshold
            }
        }
        if current <= best || best.is_nan() {
            return false;
        }
        // pruning: a sequence stays only if, going down the sorted maxima, a drop of more than `p` comes after it
        let (mut maxima, mut below, mut inside) = (Vec::new(), 0.0f64, false);
        for &v in window {
            if v > best {
                if inside {
                    let last = maxima.last_mut().unwrap();
                    *last = f64::max(*last, v);
                } else {
                    maxima.push(v);
                }
                inside = true;
            } else {
                below = below.max(v);
                inside = false;
            }
        }
        let last = *maxima.last().unwrap();
        maxima.sort_by(|a, b| b.total_cmp(a));
        maxima.push(below);
        let kept = (0..maxima.len() - 1).rev().find(|&i| (maxima[i] - maxima[i + 1]) / maxima[i] > self.p);
        kept.is_some_and(|i| last >= maxima[i])
    }
}

/// One stage between the score of a detector and an alert.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Stage {
    /// One minus the conformal p-value of the score among the last scores.
    Conformal(Ranked),
    /// The share of the last scores below the score, ties counted by half.
    RollingQuantile(Ranked),
    /// How far a short average of the scores is above the mean of the last scores, as a normal CDF.
    GaussianTail(GaussianTail),
    /// The anomaly likelihood of NuPIC: one minus the two-sided Gaussian tail of a short
    /// average of the scores; 0.5 until the Gaussian is first estimated.
    Likelihood(Likelihood),
    /// One minus the probability of a score that high under the tail fitted by SPOT (DSPOT
    /// with a depth above 0); 0 for a score not above the start of the tail.
    Spot(Spot),
    /// An alert when the score is at least `threshold`.
    Static {
        /// Lowest score that gives an alert.
        threshold: f64,
    },
    /// An alert when the score is above the quantile `q` of the last scores.
    Quantile {
        /// Quantile of the last scores a score must be above, between 0 and 1.
        q: f64,
        /// The last scores, from which the quantile is taken.
        window: Ranked,
    },
    /// An alert when the score is above `mean + k std` of the last scores, after `grace` of them.
    Adaptive {
        /// Standard deviations above the mean a score must be to alert (0 or more).
        k: f64,
        /// Scores the window must hold before an alert can come.
        grace: u64,
        /// Mean and variance of the last scores.
        moments: Moments,
    },
    /// An alert when the smoothed score is above the dynamic threshold of Hundman et al. (2018).
    Dynamic(Dynamic),
    /// An alert from a score of at least `high` until one below `low`.
    Hysteresis {
        /// Score that starts an alert.
        high: f64,
        /// Score below which a running alert ends; not above `high`.
        low: f64,
        /// Whether an alert is running.
        on: bool,
    },
    /// An alert once `count` alerts in a row have come in.
    Consecutive {
        /// Alerts in a row needed before this stage alerts.
        count: u64,
        /// Length of the current run of incoming alerts.
        run: u64,
    },
    /// After an alert, none for the next `period` instances.
    Cooldown {
        /// Instances kept silent after an alert.
        period: u64,
        /// Instances of silence still to go.
        left: u64,
    },
}

fn invalid(message: &str) -> Error {
    Error::InvalidConfig(message.into())
}

fn whole(value: f64, least: f64, name: &str) -> Result<usize> {
    if value.fract() == 0.0 && value >= least && value <= 1e9 {
        Ok(value as usize)
    } else {
        Err(Error::InvalidConfig(format!("{name} must be a whole number of at least {least}")))
    }
}

impl Stage {
    /// A stage by the name of its kind and its parameters, in the order of
    /// the Python class of that kind (`fugaxml.alerts`).
    pub fn new(kind: &str, p: &[f64]) -> Result<Self> {
        let expected = match kind {
            "conformal" | "rolling_quantile" | "static" | "consecutive" | "cooldown" => 1,
            "gaussian_tail" | "quantile" | "hysteresis" => 2,
            "adaptive" | "dynamic" => 3,
            "likelihood" | "spot" => 5,
            _ => return Err(Error::InvalidConfig(format!("unknown stage {kind}"))),
        };
        if p.len() != expected || p.iter().any(|v| v.is_nan()) {
            return Err(Error::InvalidConfig(format!("{kind} takes {expected} parameters, none of them NaN")));
        }
        Ok(match kind {
            "conformal" => Stage::Conformal(Ranked::new(whole(p[0], 1.0, "window_size")?)),
            "rolling_quantile" => Stage::RollingQuantile(Ranked::new(whole(p[0], 1.0, "window_size")?)),
            "gaussian_tail" => Stage::GaussianTail(GaussianTail {
                moments: Moments::new(whole(p[0], 0.0, "window_size")?),
                short_size: whole(p[1], 1.0, "short_window_size")?,
                short: VecDeque::new(),
            }),
            "likelihood" => {
                let stage = Likelihood {
                    learning_period: whole(p[0], 0.0, "learning_period")?,
                    estimation: whole(p[1], 1.0, "estimation_samples")?,
                    window: whole(p[2], 1.0, "window_size")?,
                    reestimation: whole(p[3], 1.0, "reestimation_period")?,
                    short_size: whole(p[4], 1.0, "short_window_size")?,
                    scores: VecDeque::new(),
                    short: VecDeque::new(),
                    seen: 0,
                    mean: 0.5,
                    std: 1000.0,
                };
                if stage.window < stage.estimation {
                    return Err(invalid("window_size must be at least estimation_samples"));
                }
                Stage::Likelihood(stage)
            }
            "spot" => {
                if !(p[2] > 0.0 && p[2] < 1.0 && p[0] > 0.0 && p[0] < 1.0 - p[2]) {
                    return Err(invalid("level must be between 0 and 1, and q between 0 and 1 - level"));
                }
                Stage::Spot(Spot {
                    q: p[0],
                    num_init: whole(p[1], 2.0, "num_init")?,
                    level: p[2],
                    depth: whole(p[3], 0.0, "depth")?,
                    max_peaks: whole(p[4], 2.0, "max_peaks")?,
                    window: VecDeque::new(),
                    init: Vec::new(),
                    peaks: VecDeque::new(),
                    num_peaks: 0,
                    num_scores: 0,
                    t: f64::INFINITY,
                    z_q: f64::INFINITY,
                    gamma: 0.0,
                    sigma: 0.0,
                })
            }
            "static" => Stage::Static { threshold: p[0] },
            "quantile" => {
                if !(p[0] > 0.0 && p[0] < 1.0) {
                    return Err(invalid("q must be between 0 and 1"));
                }
                Stage::Quantile { q: p[0], window: Ranked::new(whole(p[1], 1.0, "window_size")?) }
            }
            "adaptive" => {
                if p[0] < 0.0 {
                    return Err(invalid("k must be 0 or more"));
                }
                Stage::Adaptive { k: p[0], moments: Moments::new(whole(p[1], 0.0, "window_size")?), grace: whole(p[2], 2.0, "grace_period")? as u64 }
            }
            "dynamic" => {
                if !(p[1] >= 1.0 && p[2] >= 0.0 && p[2] < 1.0) {
                    return Err(invalid("span must be at least 1 and p between 0 and 1"));
                }
                Stage::Dynamic(Dynamic { size: whole(p[0], 2.0, "window_size")?, span: p[1], p: p[2], window: VecDeque::new(), sum: 0.0, weight: 0.0 })
            }
            "hysteresis" => {
                if !(p[1] <= p[0]) {
                    return Err(invalid("low must not be above high"));
                }
                Stage::Hysteresis { high: p[0], low: p[1], on: false }
            }
            "consecutive" => Stage::Consecutive { count: whole(p[0], 1.0, "count")? as u64, run: 0 },
            _ => Stage::Cooldown { period: whole(p[0], 0.0, "period")? as u64, left: 0 },
        })
    }

    /// The answer for `x` from what was learned before it, then learning it.
    /// A NaN gives 0 and is not learned; an infinite score is answered and
    /// not learned.
    pub fn update(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return 0.0;
        }
        match self {
            Stage::Dynamic(_) if x.is_infinite() => (x > 0.0) as u8 as f64, // answered, not learned
            Stage::Dynamic(stage) => stage.step(x),
            Stage::Hysteresis { high, low, on } => {
                *on = x >= if *on { *low } else { *high };
                *on as u8 as f64
            }
            Stage::Consecutive { count, run } => {
                *run = if x > 0.0 { *run + 1 } else { 0 };
                (*run >= *count) as u8 as f64
            }
            Stage::Cooldown { period, left } => {
                if *left > 0 {
                    *left -= 1;
                    0.0
                } else if x > 0.0 {
                    *left = *period;
                    1.0
                } else {
                    0.0
                }
            }
            _ => {
                let out = self.transform(x);
                self.learn(x);
                out
            }
        }
    }

    /// The answer for `x` from what has been learned; changes nothing.
    pub fn transform(&self, x: f64) -> f64 {
        if x.is_nan() {
            return 0.0;
        }
        match self {
            Stage::Conformal(window) => window.below(x) as f64 / (window.sorted.len() + 1) as f64,
            Stage::RollingQuantile(window) => {
                let n = window.sorted.len();
                if n == 0 { 0.0 } else { 0.5 * (window.below(x) + window.at_or_below(x)) as f64 / n as f64 }
            }
            Stage::GaussianTail(stage) => stage.transform(x),
            Stage::Likelihood(stage) => stage.transform(x),
            Stage::Spot(stage) => stage.transform(x),
            _ => match self.threshold() {
                Some(threshold) if matches!(self, Stage::Static { .. }) => (x >= threshold) as u8 as f64,
                Some(threshold) => (x > threshold) as u8 as f64,
                None => self.clone().update(x), // a rule with memory: the answer it would give next
            },
        }
    }

    /// Learns `x` without answering for it.
    pub fn learn(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        match self {
            Stage::Conformal(window) | Stage::RollingQuantile(window) | Stage::Quantile { window, .. } => window.push(x),
            Stage::GaussianTail(stage) => stage.learn(x),
            Stage::Likelihood(stage) => stage.learn(x),
            Stage::Spot(stage) => stage.learn(x),
            Stage::Adaptive { moments, .. } => moments.push(x),
            Stage::Static { .. } => {}
            _ => {
                self.update(x);
            }
        }
    }

    /// The score above which the stage alerts now, for the stages that have
    /// one: infinite while it cannot alert yet.
    pub fn threshold(&self) -> Option<f64> {
        match self {
            Stage::Static { threshold } => Some(*threshold),
            Stage::Spot(stage) => Some(stage.threshold()),
            Stage::Quantile { q, window } => {
                // the conformal quantile: under exchangeable scores, at most a share 1 - q is above it
                let n = window.sorted.len();
                let rank = (q * (n + 1) as f64).ceil() as usize;
                Some(if rank >= 1 && rank <= n { window.sorted[rank - 1] } else { f64::INFINITY })
            }
            Stage::Adaptive { k, grace, moments } => {
                Some(if moments.count < *grace { f64::INFINITY } else { moments.mean + k * moments.variance().sqrt() })
            }
            _ => None,
        }
    }
}

/// What a run of alerts did against the incidents of a labelled stream.
#[derive(Debug, Clone, PartialEq)]
pub struct IncidentReport {
    /// Maximal runs of positive labels.
    pub incidents: usize,
    /// Incidents with an alert between `early` instances before their start and `late` after their end.
    pub detected: usize,
    /// For each detected incident, the index of its first alert minus that of its start.
    pub delays: Vec<i64>,
    /// Instances with an alert.
    pub alert_instances: usize,
    /// Maximal runs of alerts.
    pub alert_episodes: usize,
    /// Runs of alerts that touch no incident (with its margins).
    pub false_alarm_episodes: usize,
    /// Instances with an alert outside every incident (with its margins).
    pub false_alarm_instances: usize,
    /// Instances in the stream.
    pub instances: usize,
}

/// Alerts against incidents. An incident is a maximal run of positive
/// labels and counts as detected when any alert falls inside it, widened by
/// `early` instances before and `late` after.
pub fn incident_report(alerts: &[bool], labels: &[bool], early: usize, late: usize) -> Result<IncidentReport> {
    if alerts.len() != labels.len() {
        return Err(invalid("alerts and labels must have the same length"));
    }
    let n = labels.len();
    let mut covered = vec![false; n];
    let mut report = IncidentReport {
        incidents: 0,
        detected: 0,
        delays: Vec::new(),
        alert_instances: alerts.iter().filter(|a| **a).count(),
        alert_episodes: 0,
        false_alarm_episodes: 0,
        false_alarm_instances: 0,
        instances: n,
    };
    let mut i = 0;
    while i < n {
        if !labels[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && labels[i] {
            i += 1;
        }
        let (from, to) = (start.saturating_sub(early), (i + late).min(n));
        covered[from..to].fill(true);
        report.incidents += 1;
        if let Some(first) = (from..to).find(|&j| alerts[j]) {
            report.detected += 1;
            report.delays.push(first as i64 - start as i64);
        }
    }
    let mut i = 0;
    while i < n {
        if !alerts[i] {
            i += 1;
            continue;
        }
        let mut inside = false;
        while i < n && alerts[i] {
            inside |= covered[i];
            report.false_alarm_instances += !covered[i] as usize;
            i += 1;
        }
        report.alert_episodes += 1;
        report.false_alarm_episodes += !inside as usize;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform numbers in (0, 1) from a fixed sequence.
    fn uniforms(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            })
            .collect()
    }

    fn stage(kind: &str, p: &[f64]) -> Stage {
        Stage::new(kind, p).unwrap()
    }

    #[test]
    fn conformal_is_the_rank_among_the_last_scores() {
        let mut s = stage("conformal", &[3.0]);
        assert_eq!(s.update(5.0), 0.0); // nothing to compare with
        assert_eq!(s.update(7.0), 0.5); // above 1 of 1: 1 / (1 + 1)
        assert_eq!(s.update(6.0), 1.0 / 3.0);
        assert_eq!(s.update(9.0), 0.75);
        assert_eq!(s.transform(6.5), 0.25, "the window is now 7, 6, 9");
        let mut r = stage("rolling_quantile", &[3.0]);
        for x in [1.0, 1.0, 2.0] {
            r.update(x);
        }
        assert_eq!(r.transform(1.0), 1.0 / 3.0, "two ties count by half");
        assert_eq!(r.transform(3.0), 1.0);
    }

    #[test]
    fn conformal_alerts_at_most_at_the_nominal_rate() {
        let (mut s, mut above) = (stage("conformal", &[200.0]), 0);
        let xs = uniforms(20_200, 7);
        for (i, x) in xs.iter().enumerate() {
            above += (s.update(*x) >= 0.95 && i >= 200) as usize;
        }
        let rate = above as f64 / 20_000.0;
        assert!(rate < 0.055 && rate > 0.045, "{rate}"); // 10 / 201 expected
    }

    #[test]
    fn moments_of_a_window_match_a_direct_computation() {
        let xs = uniforms(500, 3);
        let mut m = Moments::new(50);
        for x in &xs {
            m.push(*x);
        }
        let last = &xs[450..];
        let mean = last.iter().sum::<f64>() / 50.0;
        let variance = last.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 50.0;
        assert!((m.mean - mean).abs() < 1e-12 && (m.variance() - variance).abs() < 1e-12);
    }

    #[test]
    fn gaussian_tail_is_the_normal_cdf_of_the_standardised_score() {
        let mut s = stage("gaussian_tail", &[0.0, 1.0]);
        assert_eq!(s.update(0.1), 0.0);
        assert_eq!(s.update(0.2), 1.0, "no spread yet, and above the mean");
        // mean 0.15, standard deviation 0.05
        assert!((s.transform(0.2) - normal_cdf(1.0)).abs() < 1e-12);
        assert!((s.transform(0.15) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn grimshaw_recovers_the_parameters_of_a_pareto_tail() {
        for (gamma, sigma) in [(0.3, 2.0), (-0.2, 1.0), (0.0, 0.5)] {
            let peaks: Vec<f64> = uniforms(20_000, 11)
                .iter()
                .map(|u| if gamma == 0.0 { -sigma * f64::ln(*u) } else { sigma / gamma * (u.powf(-gamma) - 1.0) })
                .collect();
            let (g, s) = grimshaw(&peaks);
            assert!((g - gamma).abs() < 0.03 && (s / sigma - 1.0).abs() < 0.03, "{gamma} {sigma}: {g} {s}");
        }
    }

    #[test]
    fn spot_probability_agrees_with_its_threshold() {
        let xs: Vec<f64> = uniforms(101_000, 5).iter().map(|u| -u.ln()).collect(); // exponential scores
        let mut s = stage("spot", &[1e-4, 1000.0, 0.98, 0.0, 500.0]);
        assert_eq!(s.threshold(), Some(f64::INFINITY));
        let mut alarms = 0;
        for (i, x) in xs.iter().enumerate() {
            let threshold = s.threshold().unwrap();
            let p = s.update(*x);
            assert!(i >= 1000 || p == 0.0, "nothing is in the tail before it is fitted");
            alarms += (*x > threshold) as usize;
            assert_eq!(*x > threshold, p > 1.0 - 1e-4, "the probability passes 1 - q when the score passes the threshold");
        }
        // on clean scores SPOT alarms more often than its risk (see the report): only the order is checked
        assert!((1..=1000).contains(&alarms), "{alarms} alarms, 10 expected at the nominal risk");
        let Stage::Spot(spot) = &s else { unreachable!() };
        assert!(spot.peaks.len() <= 500 && spot.num_scores + alarms as u64 == 101_000);
    }

    #[test]
    fn likelihood_waits_and_then_marks_a_jump() {
        let mut s = stage("likelihood", &[20.0, 10.0, 100.0, 10.0, 3.0]);
        let xs = uniforms(200, 9);
        for (i, x) in xs.iter().enumerate() {
            let out = s.update(0.1 + 0.05 * x);
            assert!(i >= 30 || out == 0.5, "0.5 during the first 30 scores");
        }
        assert!(s.transform(0.12) < 0.99);
        assert!(s.update(5.0) > 0.99999);
        assert_eq!(s.update(5.0), 0.999, "the second score of a run is held down");
    }

    #[test]
    fn thresholds_and_rules() {
        let mut s = stage("static", &[0.9]);
        assert_eq!((s.update(0.9), s.update(0.89)), (1.0, 0.0));

        let mut q = stage("quantile", &[0.9, 100.0]);
        for i in 0..8 {
            assert_eq!(q.update(i as f64), 0.0, "no alert before the quantile exists");
        }
        q.update(8.0); // 9 scores: rank ceil(0.9 * 10) = 9, the largest
        assert_eq!(q.threshold(), Some(8.0));
        assert_eq!((q.transform(8.0), q.transform(8.5)), (0.0, 1.0));

        let mut a = stage("adaptive", &[3.0, 0.0, 4.0]);
        for x in [1.0, 3.0, 1.0] {
            assert_eq!(a.update(x), 0.0, "inside the grace period");
        }
        a.update(3.0); // mean 2, standard deviation 1
        assert_eq!(a.threshold(), Some(5.0));
        assert_eq!((a.transform(5.0), a.transform(5.1)), (0.0, 1.0));

        let mut h = stage("hysteresis", &[0.9, 0.5]);
        let out: Vec<f64> = [0.6, 0.95, 0.6, 0.5, 0.4, 0.6].iter().map(|x| h.update(*x)).collect();
        assert_eq!(out, [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]);

        let mut c = stage("consecutive", &[3.0]);
        let out: Vec<f64> = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0].iter().map(|x| c.update(*x)).collect();
        assert_eq!(out, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(c.transform(0.0), 0.0);
        assert_eq!(c.transform(1.0), 1.0, "asking changes nothing");

        let mut d = stage("cooldown", &[2.0]);
        let out: Vec<f64> = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0].iter().map(|x| d.update(*x)).collect();
        assert_eq!(out, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn dynamic_threshold_alerts_on_a_burst_and_not_on_noise() {
        let mut s = stage("dynamic", &[300.0, 5.0, 0.13]);
        let xs = uniforms(1000, 13);
        let mut alerts = Vec::new();
        for (i, x) in xs.iter().enumerate() {
            let score = if (700..710).contains(&i) { 5.0 } else { 0.1 + 0.02 * x };
            if s.update(score) > 0.0 {
                alerts.push(i);
            }
        }
        assert!(!alerts.is_empty() && alerts.iter().all(|i| (700..730).contains(i)), "{alerts:?}");
    }

    #[test]
    fn invalid_parameters_are_refused() {
        for (kind, p) in [
            ("conformal", vec![0.0]),
            ("conformal", vec![1.5]),
            ("quantile", vec![1.0, 10.0]),
            ("spot", vec![0.05, 1000.0, 0.98, 0.0, 1000.0]),
            ("hysteresis", vec![0.5, 0.9]),
            ("likelihood", vec![10.0, 100.0, 50.0, 10.0, 10.0]),
            ("static", vec![f64::NAN]),
            ("static", vec![]),
            ("other", vec![1.0]),
        ] {
            assert!(Stage::new(kind, &p).is_err(), "{kind} {p:?}");
        }
    }

    #[test]
    fn a_saved_stage_continues_the_same() {
        let xs = uniforms(3000, 17);
        for (kind, p) in [
            ("conformal", vec![100.0]),
            ("rolling_quantile", vec![100.0]),
            ("gaussian_tail", vec![200.0, 5.0]),
            ("likelihood", vec![50.0, 20.0, 500.0, 10.0, 5.0]),
            ("spot", vec![1e-3, 500.0, 0.95, 10.0, 100.0]),
            ("quantile", vec![0.99, 300.0]),
            ("adaptive", vec![2.0, 100.0, 10.0]),
            ("dynamic", vec![200.0, 10.0, 0.13]),
            ("hysteresis", vec![0.9, 0.5]),
            ("consecutive", vec![2.0]),
            ("cooldown", vec![5.0]),
        ] {
            let mut whole = stage(kind, &p);
            let expected: Vec<f64> = xs.iter().map(|x| whole.update(*x)).collect();
            let mut first = stage(kind, &p);
            let mut got: Vec<f64> = xs[..1501].iter().map(|x| first.update(*x)).collect();
            let bytes = crate::persist::encode("score_stage", &first).unwrap();
            let mut second: Stage = crate::persist::decode("score_stage", &bytes).unwrap();
            got.extend(xs[1501..].iter().map(|x| second.update(*x)));
            assert_eq!(got, expected, "{kind}");
        }
    }

    #[test]
    fn nan_and_infinite_scores_do_not_enter_the_state() {
        let mut s = stage("gaussian_tail", &[0.0, 1.0]);
        for x in [0.1, 0.2, f64::NAN, f64::INFINITY] {
            s.update(x);
        }
        assert!((s.transform(0.2) - normal_cdf(1.0)).abs() < 1e-12);
        assert_eq!(s.update(f64::NAN), 0.0);
        assert_eq!(s.update(f64::INFINITY), 1.0);
    }

    #[test]
    fn incidents_are_counted_once_each() {
        let labels = [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0].map(|v| v == 1);
        let alerts = [1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0].map(|v| v == 1);
        let report = incident_report(&alerts, &labels, 0, 0).unwrap();
        assert_eq!((report.incidents, report.detected, &report.delays[..]), (2, 1, &[1i64][..]));
        assert_eq!((report.alert_instances, report.alert_episodes), (5, 3));
        assert_eq!((report.false_alarm_episodes, report.false_alarm_instances), (2, 3));
        let wide = incident_report(&alerts, &labels, 1, 0).unwrap();
        assert_eq!((wide.detected, &wide.delays[..], wide.false_alarm_episodes), (2, &[1i64, -1][..], 1));
        assert!(incident_report(&alerts[..3], &labels, 0, 0).is_err());
    }
}
