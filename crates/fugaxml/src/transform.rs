//! Incremental transforms of the values of an instance.
//!
//! Every transform has two operations. `update` is called once per event: it
//! takes the values into the state and returns their representation.
//! `transform` returns the representation the values would get, and changes
//! nothing. Memory does not grow with the stream: the per-column transforms
//! keep a few numbers per column, and [`EntityFeatures`] keeps a bounded
//! history for a bounded number of entities.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::alerts::{Moments, Ranked};
use crate::error::{Error, Result};

fn category(v: f64, cardinality: u32) -> Option<usize> {
    (v >= 0.0 && v < cardinality as f64 && v.fract() == 0.0).then_some(v as usize)
}

/// Replaces missing values (NaN): a numeric column by the mean of the values
/// seen so far (0 before the first), a nominal column by its most frequent
/// category so far (the first category before any is seen). In a nominal
/// column a value that is not one of its categories is missing too.
#[derive(Clone, Serialize, Deserialize)]
pub struct Imputer {
    cats: Vec<u32>,
    n: Vec<f64>,
    mean: Vec<f64>,
    counts: Vec<Vec<f64>>,
}

impl Imputer {
    /// `cats[c]` is the number of categories of column `c`, 0 for a numeric one.
    pub fn new(cats: Vec<u32>) -> Self {
        let counts = cats.iter().map(|&c| vec![0.0; c as usize]).collect();
        Self { n: vec![0.0; cats.len()], mean: vec![0.0; cats.len()], counts, cats }
    }

    fn learn(&mut self, x: &[f64]) {
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] == 0 {
                if v.is_finite() {
                    self.n[c] += 1.0;
                    self.mean[c] += (v - self.mean[c]) / self.n[c];
                }
            } else if let Some(i) = category(v, self.cats[c]) {
                self.counts[c][i] += 1.0;
            }
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let fill = |c: usize| {
            if self.cats[c] == 0 {
                return self.mean[c];
            }
            let mut best = 0;
            for (i, &n) in self.counts[c].iter().enumerate() {
                if n > self.counts[c][best] {
                    best = i;
                }
            }
            best as f64
        };
        // A category the schema does not declare is a missing value, as it is for the encoders.
        let missing = |c: usize, v: f64| v.is_nan() || (self.cats[c] != 0 && category(v, self.cats[c]).is_none());
        x.iter().enumerate().map(|(c, &v)| if missing(c, v) { fill(c) } else { v }).collect()
    }
}

/// Standardises numeric columns with the running mean and standard deviation
/// (of the population) of the values seen so far. A column with no spread
/// yet gives 0. Nominal columns and missing values pass unchanged.
#[derive(Clone, Serialize, Deserialize)]
pub struct Scaler {
    cats: Vec<u32>,
    n: Vec<f64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Scaler {
    /// `cats[c]` is the number of categories of column `c`, 0 for a numeric one.
    pub fn new(cats: Vec<u32>) -> Self {
        Self { n: vec![0.0; cats.len()], mean: vec![0.0; cats.len()], m2: vec![0.0; cats.len()], cats }
    }

    fn learn(&mut self, x: &[f64]) {
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] == 0 && v.is_finite() {
                self.n[c] += 1.0;
                let d = v - self.mean[c];
                self.mean[c] += d / self.n[c];
                self.m2[c] += d * (v - self.mean[c]);
            }
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(c, &v)| {
                if self.cats[c] != 0 || v.is_nan() {
                    return v;
                }
                let sd = if self.n[c] > 0.0 { (self.m2[c] / self.n[c]).sqrt() } else { 0.0 };
                if sd > 0.0 { (v - self.mean[c]) / sd } else { 0.0 }
            })
            .collect()
    }
}

/// Expands every nominal column into one 0/1 column per category. A value
/// that is not one of the categories (unknown, or missing) gives all zeros.
#[derive(Clone, Serialize, Deserialize)]
pub struct OneHot {
    cats: Vec<u32>,
}

impl OneHot {
    /// `cats[c]` is the number of categories of column `c`, 0 for a numeric one.
    pub fn new(cats: Vec<u32>) -> Self {
        Self { cats }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.cats.iter().map(|&c| c.max(1) as usize).sum());
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] == 0 {
                out.push(v);
            } else {
                let hot = category(v, self.cats[c]);
                out.extend((0..self.cats[c] as usize).map(|i| if hot == Some(i) { 1.0 } else { 0.0 }));
            }
        }
        out
    }
}

/// What [`EntityFeatures`] computes and how much it remembers.
#[derive(Clone, Serialize, Deserialize)]
pub struct EntityConfig {
    /// Column with the entity (a machine, a user); `None` for a single one.
    pub entity: Option<usize>,
    /// Column with the time of the reading.
    pub time: Option<usize>,
    /// Columns the features are computed from.
    pub values: Vec<usize>,
    /// For each `k`: the value `k` readings before this one.
    pub lags: Vec<usize>,
    /// For each `k`: this value minus the value `k` readings before.
    pub differences: Vec<usize>,
    /// For each `w`: the mean of the last `w` readings, this one included.
    pub windows: Vec<usize>,
    /// For each `alpha`: the exponentially weighted mean, this reading included.
    pub ewma: Vec<f64>,
    /// The time since the previous reading of the entity.
    pub elapsed: bool,
    /// Entities remembered at most; the one seen longest ago is forgotten.
    pub max_entities: usize,
    /// An entity not seen for longer than this starts again from nothing.
    pub max_idle: Option<f64>,
    /// Whether a reading older than the last one of its entity is an error
    /// (otherwise its features are missing and the state is left alone).
    pub late_is_error: bool,
}

#[derive(Clone, Serialize, Deserialize)]
struct EntityState {
    history: VecDeque<f64>, // rows of `values.len()`, the newest last
    ewma: Vec<f64>,         // alphas x values; NaN until the first value
    last_time: f64,
    prev_time: f64,
    stamp: u64,
}

/// Features from the earlier readings of the same entity: lags, differences,
/// moving means, exponentially weighted means and the time since the last
/// reading. The output is the input row followed by, for each column of
/// `values`, its lags, differences, means and weighted means, and then the
/// elapsed time. What is not known yet is NaN.
#[derive(Clone, Serialize, Deserialize)]
pub struct EntityFeatures {
    cfg: EntityConfig,
    dim: usize,
    depth: usize,
    states: HashMap<u64, EntityState>,
    order: BTreeMap<u64, u64>, // stamp -> entity, the one seen longest ago first
    clock: u64,
    now: f64,
    /// Readings older than the last one of their entity.
    pub late: u64,
    /// Entities forgotten because there were more than `max_entities`.
    pub evicted: u64,
    /// Entities that started again after `max_idle` without a reading.
    pub expired: u64,
}

impl EntityFeatures {
    /// `dim` is the number of columns of an instance. Fails when `cfg` names a column outside
    /// it, asks for no feature, or has a value out of range.
    pub fn new(dim: usize, cfg: EntityConfig) -> Result<Self> {
        let bad = |m: &str| Err(Error::InvalidConfig(m.to_string()));
        if cfg.entity.into_iter().chain(cfg.time).chain(cfg.values.iter().copied()).any(|c| c >= dim) {
            return bad("a column of EntityFeatures is outside the instance");
        }
        if cfg.lags.iter().chain(&cfg.differences).chain(&cfg.windows).any(|&k| k == 0) {
            return bad("lags, differences and windows must be at least 1");
        }
        if cfg.ewma.iter().any(|a| !(*a > 0.0 && *a <= 1.0)) {
            return bad("an ewma factor must be above 0 and at most 1");
        }
        if cfg.max_entities == 0 {
            return bad("max_entities must be at least 1");
        }
        if cfg.time.is_none() && (cfg.elapsed || cfg.max_idle.is_some()) {
            return bad("elapsed and max_idle need the time column");
        }
        if cfg.max_idle.is_some_and(|d| !(d > 0.0)) {
            return bad("max_idle must be positive");
        }
        let per_value = cfg.lags.len() + cfg.differences.len() + cfg.windows.len() + cfg.ewma.len();
        if per_value * cfg.values.len() + cfg.elapsed as usize == 0 {
            return bad("EntityFeatures has no feature to compute");
        }
        let back = cfg.lags.iter().chain(&cfg.differences).copied().max().unwrap_or(0);
        let depth = (back + 1).max(cfg.windows.iter().copied().max().unwrap_or(1));
        Ok(Self { cfg, dim, depth, states: HashMap::new(), order: BTreeMap::new(), clock: 0, now: f64::NEG_INFINITY, late: 0, evicted: 0, expired: 0 })
    }

    /// Number of values of the output row.
    pub fn out_dim(&self) -> usize {
        let per_value = self.cfg.lags.len() + self.cfg.differences.len() + self.cfg.windows.len() + self.cfg.ewma.len();
        self.dim + per_value * self.cfg.values.len() + self.cfg.elapsed as usize
    }

    /// Entities remembered now.
    pub fn entities(&self) -> usize {
        self.states.len()
    }

    fn key(&self, x: &[f64]) -> u64 {
        match self.cfg.entity {
            None => 0,
            Some(c) if x[c].is_nan() => f64::NAN.to_bits(),
            Some(c) => (x[c] + 0.0).to_bits(), // -0.0 and 0.0 are the same entity
        }
    }

    fn time(&self, x: &[f64]) -> Result<f64> {
        match self.cfg.time {
            None => Ok(f64::NAN),
            Some(c) if x[c].is_nan() => Err(Error::InvalidConfig("a reading has no time".to_string())),
            Some(c) => Ok(x[c]),
        }
    }

    fn fresh(&self) -> EntityState {
        EntityState {
            history: VecDeque::with_capacity(self.depth * self.cfg.values.len()),
            ewma: vec![f64::NAN; self.cfg.ewma.len() * self.cfg.values.len()],
            last_time: f64::NAN,
            prev_time: f64::NAN,
            stamp: 0,
        }
    }

    fn idle(&self, state: &EntityState, t: f64) -> bool {
        self.cfg.max_idle.is_some_and(|d| t - state.last_time > d)
    }

    fn push(&self, state: &mut EntityState, x: &[f64], t: f64) {
        let m = self.cfg.values.len();
        if state.history.len() == self.depth * m {
            state.history.drain(..m);
        }
        for (j, &c) in self.cfg.values.iter().enumerate() {
            let v = x[c];
            state.history.push_back(v);
            if v.is_finite() {
                for (a, &alpha) in self.cfg.ewma.iter().enumerate() {
                    let e = &mut state.ewma[a * m + j];
                    *e = if e.is_nan() { v } else { alpha * v + (1.0 - alpha) * *e };
                }
            }
        }
        state.prev_time = state.last_time;
        state.last_time = t;
    }

    /// The output row for `x`, whose reading is the newest of `state`.
    fn features(&self, state: Option<&EntityState>, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.out_dim());
        out.extend_from_slice(x);
        let Some(state) = state else {
            out.resize(self.out_dim(), f64::NAN); // a late reading: nothing is known about its past
            return out;
        };
        let m = self.cfg.values.len();
        let rows = state.history.len() / m;
        let at = |back: usize, j: usize| if rows > back { state.history[(rows - 1 - back) * m + j] } else { f64::NAN };
        for j in 0..m {
            out.extend(self.cfg.lags.iter().map(|&k| at(k, j)));
            out.extend(self.cfg.differences.iter().map(|&k| at(0, j) - at(k, j)));
            for &w in &self.cfg.windows {
                let (mut sum, mut n) = (0.0, 0.0);
                for back in 0..w.min(rows) {
                    let v = at(back, j);
                    if v.is_finite() {
                        sum += v;
                        n += 1.0;
                    }
                }
                out.push(if n > 0.0 { sum / n } else { f64::NAN });
            }
            out.extend((0..self.cfg.ewma.len()).map(|a| state.ewma[a * m + j]));
        }
        if self.cfg.elapsed {
            out.push(state.last_time - state.prev_time);
        }
        out
    }

    fn check(&self, x: &[f64]) -> Result<()> {
        if x.len() != self.dim {
            return Err(Error::Shape { what: "instance", expected: self.dim, got: x.len() });
        }
        Ok(())
    }

    /// Takes the reading into the history of its entity and returns its row.
    pub fn update(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        let (key, t) = (self.key(x), self.time(x)?);
        if t > self.now {
            self.now = t;
        }
        if let Some(limit) = self.cfg.max_idle {
            // entities are ordered by when they were last seen: stop at the first that is recent
            while let Some((&stamp, &old)) = self.order.first_key_value() {
                if old == key || !(self.now - self.states[&old].last_time > limit) {
                    break;
                }
                self.order.remove(&stamp);
                self.states.remove(&old);
                self.expired += 1;
            }
        }
        let mut state = match self.states.remove(&key) {
            Some(state) if t < state.last_time => {
                self.states.insert(key, state);
                self.late += 1;
                if self.cfg.late_is_error {
                    return Err(Error::InvalidConfig(format!("a reading at time {t} is older than the last one of its entity")));
                }
                return Ok(self.features(None, x));
            }
            Some(state) if self.idle(&state, t) => {
                self.order.remove(&state.stamp);
                self.expired += 1;
                self.fresh()
            }
            Some(state) => {
                self.order.remove(&state.stamp);
                state
            }
            None => self.fresh(),
        };
        self.push(&mut state, x, t);
        let out = self.features(Some(&state), x);
        self.clock += 1;
        state.stamp = self.clock;
        self.order.insert(self.clock, key);
        self.states.insert(key, state);
        while self.states.len() > self.cfg.max_entities {
            let (_, old) = self.order.pop_first().expect("every entity has a stamp");
            self.states.remove(&old);
            self.evicted += 1;
        }
        Ok(out)
    }

    /// The row `update` would return for this reading, without taking it in.
    pub fn transform(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        let (key, t) = (self.key(x), self.time(x)?);
        let mut state = match self.states.get(&key) {
            Some(state) if t < state.last_time => return Ok(self.features(None, x)),
            Some(state) if !self.idle(state, t) => state.clone(),
            _ => self.fresh(),
        };
        self.push(&mut state, x, t);
        Ok(self.features(Some(&state), x))
    }
}

/// The quantile `q` of ascending values, with linear interpolation between
/// the two nearest (NumPy's default); NaN for no values.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let h = q * (sorted.len() - 1) as f64;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Centres numeric columns on the median of their last `size` values and
/// divides by the distance between two quantiles of them (the quartiles by
/// default), so a few extreme values do not set the scale. A column whose
/// two quantiles are equal is only centred; before its first value a column
/// passes unchanged, as nominal columns and missing values do.
#[derive(Clone, Serialize, Deserialize)]
pub struct Robust {
    cats: Vec<u32>,
    lo: f64,
    hi: f64,
    windows: Vec<Ranked>,
}

impl Robust {
    /// `cats[c]` is the number of categories of column `c` (0 for a numeric one), `size` the
    /// length of the window (at least 1), `lo < hi` the two quantiles in [0, 1].
    pub fn new(cats: Vec<u32>, size: usize, lo: f64, hi: f64) -> Result<Self> {
        if size == 0 || !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo >= hi {
            return Err(Error::InvalidConfig("window_size must be at least 1 and the quantiles ordered inside [0, 1]".into()));
        }
        Ok(Self { windows: cats.iter().map(|_| Ranked::new(size)).collect(), cats, lo, hi })
    }

    fn learn(&mut self, x: &[f64]) {
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] == 0 && v.is_finite() {
                self.windows[c].push(v);
            }
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(c, &v)| {
                let sorted = self.windows[c].sorted();
                if self.cats[c] != 0 || v.is_nan() || sorted.is_empty() {
                    return v;
                }
                let scale = quantile(sorted, self.hi) - quantile(sorted, self.lo);
                (v - quantile(sorted, 0.5)) / if scale > 0.0 { scale } else { 1.0 }
            })
            .collect()
    }
}

/// Puts numeric columns between 0 and 1 with the smallest and the largest
/// value seen so far, or of the last `size` values when a window is given.
/// A column with one distinct value gives 0; a value outside the range seen
/// (possible in `transform`) falls outside [0, 1].
#[derive(Clone, Serialize, Deserialize)]
pub struct MinMax {
    cats: Vec<u32>,
    min: Vec<f64>,
    max: Vec<f64>,
    windows: Vec<Ranked>, // empty: the range of all the values seen
}

impl MinMax {
    /// `cats[c]` is the number of categories of column `c` (0 for a numeric one); `size` the
    /// length of the window (at least 1), `None` for the range of all the values seen.
    pub fn new(cats: Vec<u32>, size: Option<usize>) -> Result<Self> {
        if size == Some(0) {
            return Err(Error::InvalidConfig("window_size must be at least 1".into()));
        }
        let windows = size.map(|s| cats.iter().map(|_| Ranked::new(s)).collect()).unwrap_or_default();
        Ok(Self { min: vec![f64::INFINITY; cats.len()], max: vec![f64::NEG_INFINITY; cats.len()], windows, cats })
    }

    fn learn(&mut self, x: &[f64]) {
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] != 0 || !v.is_finite() {
                continue;
            }
            if let Some(window) = self.windows.get_mut(c) {
                window.push(v);
                let sorted = window.sorted();
                (self.min[c], self.max[c]) = (sorted[0], sorted[sorted.len() - 1]);
            } else {
                (self.min[c], self.max[c]) = (self.min[c].min(v), self.max[c].max(v));
            }
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(c, &v)| {
                if self.cats[c] != 0 || v.is_nan() {
                    return v;
                }
                let range = self.max[c] - self.min[c];
                if range > 0.0 { (v - self.min[c]) / range } else { 0.0 }
            })
            .collect()
    }
}

/// Adds, after the original columns, the variance (of the population) and
/// quantiles of the last `size` values of the chosen columns: for each
/// column the variance first if asked for, then the quantiles in the order
/// given. NaN until a column has a value; missing values are not counted.
#[derive(Clone, Serialize, Deserialize)]
pub struct Rolling {
    dim: usize,
    values: Vec<usize>,
    variance: bool,
    quantiles: Vec<f64>,
    ranked: Vec<Ranked>,
    moments: Vec<Moments>,
}

impl Rolling {
    /// `dim` is the number of columns of an instance, `values` the columns to summarise,
    /// `size` the length of the window (at least 1), `quantiles` are in [0, 1]. At least the
    /// variance or one quantile must be asked for.
    pub fn new(dim: usize, values: Vec<usize>, size: usize, variance: bool, quantiles: Vec<f64>) -> Result<Self> {
        if size == 0 || values.iter().any(|&v| v >= dim) || quantiles.iter().any(|q| !(0.0..=1.0).contains(q)) {
            return Err(Error::InvalidConfig("window_size must be at least 1, columns inside the instance and quantiles in [0, 1]".into()));
        }
        if !variance && quantiles.is_empty() {
            return Err(Error::InvalidConfig("ask for the variance, for quantiles or for both".into()));
        }
        let ranked = values.iter().map(|_| Ranked::new(if quantiles.is_empty() { 1 } else { size })).collect();
        Ok(Self { dim, ranked, moments: values.iter().map(|_| Moments::new(size)).collect(), values, variance, quantiles })
    }

    fn learn(&mut self, x: &[f64]) {
        for (j, &c) in self.values.iter().enumerate() {
            if x[c].is_finite() {
                self.moments[j].push(x[c]);
                if !self.quantiles.is_empty() {
                    self.ranked[j].push(x[c]);
                }
            }
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = x.to_vec();
        for j in 0..self.values.len() {
            if self.variance {
                out.push(if self.moments[j].count() == 0 { f64::NAN } else { self.moments[j].variance() });
            }
            out.extend(self.quantiles.iter().map(|&q| quantile(self.ranked[j].sorted(), q)));
        }
        out
    }
}

/// MurmurHash3, 32 bits (Appleby), the hash of scikit-learn's `FeatureHasher`.
pub fn murmur3_32(data: &[u8], seed: u32) -> u32 {
    let mix = |k: u32| k.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);
    let mut h = seed;
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        h = (h ^ mix(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))).rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);
    }
    let tail = chunks.remainder();
    if !tail.is_empty() {
        let k = tail.iter().enumerate().fold(0u32, |k, (i, &b)| k | (b as u32) << (8 * i));
        h ^= mix(k);
    }
    h ^= data.len() as u32;
    h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
    h ^ (h >> 16)
}

/// The column of a token among `n` and the sign it adds with, as in
/// scikit-learn's `FeatureHasher`: the hash as a signed number, its absolute
/// value modulo `n`, negative hashes subtract when `alternate_sign`.
pub fn hash_slot(token: &str, n: usize, alternate_sign: bool) -> (usize, f64) {
    let h = murmur3_32(token.as_bytes(), 0) as i32;
    let sign = if alternate_sign && h < 0 { -1.0 } else { 1.0 };
    (h.unsigned_abs() as usize % n, sign)
}

/// The hashing trick: every column goes to one of `n` output columns chosen
/// by the hash of its token. A numeric column adds its value at the place of
/// its name; a nominal column adds 1 at the place of `name=category`.
/// Missing values and undeclared categories add nothing.
#[derive(Clone, Serialize, Deserialize)]
pub struct Hasher {
    n: usize,
    slots: Vec<Vec<(usize, f64)>>, // per column: one for a numeric column, one per category otherwise
    nominal: Vec<bool>,
}

impl Hasher {
    /// `tokens[c]` is `[name]` for a numeric column and `[name=category, ...]` for a nominal one.
    pub fn new(tokens: &[Vec<String>], nominal: Vec<bool>, n: usize, alternate_sign: bool) -> Result<Self> {
        if n == 0 || tokens.len() != nominal.len() || tokens.iter().any(Vec::is_empty) {
            return Err(Error::InvalidConfig("n_features must be at least 1 and every column needs a token".into()));
        }
        let slots = tokens.iter().map(|column| column.iter().map(|t| hash_slot(t, n, alternate_sign)).collect()).collect();
        Ok(Self { n, slots, nominal })
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        for (c, &v) in x.iter().enumerate() {
            if self.nominal[c] {
                if let Some((at, sign)) = category(v, self.slots[c].len() as u32).map(|i| self.slots[c][i]) {
                    out[at] += sign;
                }
            } else if !v.is_nan() {
                let (at, sign) = self.slots[c][0];
                out[at] += sign * v;
            }
        }
        out
    }
}

/// How a [`Selector`] scores a numeric column.
#[derive(Clone, Serialize, Deserialize)]
pub enum Selection {
    /// Keeps the columns whose variance (of the population) is above the threshold.
    Variance(f64),
    /// Keeps the `k` columns with the highest score against the target: the
    /// ANOVA F statistic over `classes` classes, or the squared Pearson
    /// correlation with a numeric target when `classes` is 0.
    KBest {
        /// Columns kept (at least 1).
        k: usize,
        /// Classes of the target (at least 2), or 0 for a numeric target.
        classes: usize,
    },
}

/// Incremental feature selection. The width of an instance does not change:
/// a numeric column that is not selected is returned as a missing value
/// (NaN), so the columns a learner sees keep their meaning while the
/// selection moves. Missing rather than 0: a learner that keeps statistics
/// per column would take a run of zeros for data. Nominal
/// columns pass unchanged and are not scored. Every column passes until
/// there is something to score with (two values; for `KBest`, a target).
#[derive(Clone, Serialize, Deserialize)]
pub struct Selector {
    cats: Vec<u32>,
    selection: Selection,
    // Per group (one, or one per class) and column: count, mean, sum of squared deviations.
    groups: Vec<Vec<[f64; 3]>>,
    // Regression, per column: count, mean of x, mean of y, sums of squared deviations of x and of y, of products.
    pairs: Vec<[f64; 6]>,
    keep: Vec<bool>,
}

impl Selector {
    /// `cats[c]` is the number of categories of column `c`, 0 for a numeric one. Fails for a
    /// negative threshold, `k = 0` or `classes = 1`.
    pub fn new(cats: Vec<u32>, selection: Selection) -> Result<Self> {
        let groups = match selection {
            Selection::Variance(t) if t >= 0.0 => 1,
            Selection::KBest { k, classes } if k >= 1 && classes != 1 => classes,
            _ => return Err(Error::InvalidConfig("the threshold must be at least 0, k at least 1 and classes 0 or at least 2".into())),
        };
        let d = cats.len();
        Ok(Self { groups: vec![vec![[0.0; 3]; d]; groups], pairs: vec![[0.0; 6]; d], keep: vec![true; d], cats, selection })
    }

    fn add(stats: &mut [f64; 3], v: f64) {
        stats[0] += 1.0;
        let delta = v - stats[1];
        stats[1] += delta / stats[0];
        stats[2] += delta * (v - stats[1]);
    }

    /// The score of each column (NaN for a nominal one, or with nothing to score yet).
    pub fn scores(&self) -> Vec<f64> {
        (0..self.cats.len())
            .map(|c| {
                if self.cats[c] != 0 {
                    return f64::NAN;
                }
                match self.selection {
                    Selection::Variance(_) => {
                        let [n, _, m2] = self.groups[0][c];
                        if n < 2.0 { f64::NAN } else { m2 / n }
                    }
                    Selection::KBest { classes: 0, .. } => {
                        let [n, _, _, sxx, syy, sxy] = self.pairs[c];
                        if n < 2.0 {
                            f64::NAN
                        } else if sxx * syy > 0.0 {
                            sxy * sxy / (sxx * syy)
                        } else {
                            0.0
                        }
                    }
                    Selection::KBest { .. } => {
                        let seen: Vec<&[f64; 3]> = self.groups.iter().map(|g| &g[c]).filter(|s| s[0] > 0.0).collect();
                        let n: f64 = seen.iter().map(|s| s[0]).sum();
                        let k = seen.len() as f64;
                        if k < 2.0 || n <= k {
                            return f64::NAN;
                        }
                        let mean = seen.iter().map(|s| s[0] * s[1]).sum::<f64>() / n;
                        let between = seen.iter().map(|s| s[0] * (s[1] - mean).powi(2)).sum::<f64>() / (k - 1.0);
                        let within = seen.iter().map(|s| s[2]).sum::<f64>() / (n - k);
                        if within > 0.0 {
                            between / within
                        } else if between > 0.0 {
                            f64::INFINITY
                        } else {
                            0.0
                        }
                    }
                }
            })
            .collect()
    }

    /// Which columns pass.
    pub fn selected(&self) -> &[bool] {
        &self.keep
    }

    fn choose(&mut self) {
        let scores = self.scores();
        match self.selection {
            Selection::Variance(threshold) => {
                for (c, s) in scores.iter().enumerate() {
                    self.keep[c] = s.is_nan() || *s > threshold;
                }
            }
            Selection::KBest { k, .. } => {
                let mut scored: Vec<usize> = (0..scores.len()).filter(|&c| !scores[c].is_nan()).collect();
                if scored.is_empty() {
                    return;
                }
                scored.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                self.keep = self.cats.iter().map(|&c| c != 0).collect();
                for &c in scored.iter().take(k) {
                    self.keep[c] = true;
                }
            }
        }
    }

    fn learn(&mut self, x: &[f64]) {
        if let Selection::Variance(_) = self.selection {
            for (c, &v) in x.iter().enumerate() {
                if self.cats[c] == 0 && v.is_finite() {
                    Self::add(&mut self.groups[0][c], v);
                }
            }
            self.choose();
        }
    }

    /// The target of an instance whose values are `x`: a class index, or a number.
    pub fn learn_target(&mut self, x: &[f64], y: f64) -> Result<()> {
        let Selection::KBest { classes, .. } = self.selection else { return Ok(()) };
        if x.len() != self.cats.len() {
            return Err(Error::Shape { what: "instance", expected: self.cats.len(), got: x.len() });
        }
        if !y.is_finite() {
            return Ok(());
        }
        if classes > 0 && category(y, classes as u32).is_none() {
            return Err(Error::InvalidConfig(format!("{y} is not a class index below {classes}")));
        }
        for (c, &v) in x.iter().enumerate() {
            if self.cats[c] != 0 || !v.is_finite() {
                continue;
            }
            if classes > 0 {
                Self::add(&mut self.groups[y as usize][c], v);
            } else {
                let p = &mut self.pairs[c];
                p[0] += 1.0;
                let (dx, dy) = (v - p[1], y - p[2]);
                p[1] += dx / p[0];
                p[2] += dy / p[0];
                p[3] += dx * (v - p[1]);
                p[4] += dy * (y - p[2]);
                p[5] += dx * (y - p[2]);
            }
        }
        self.choose();
        Ok(())
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        x.iter().enumerate().map(|(c, &v)| if self.keep[c] { v } else { f64::NAN }).collect()
    }
}

/// Any of the transforms, behind the two operations they share.
#[derive(Clone, Serialize, Deserialize)]
pub enum Transform {
    /// Replaces missing values.
    Imputer(Imputer),
    /// Standardises numeric columns with the running mean and standard deviation.
    Scaler(Scaler),
    /// Expands nominal columns into one 0/1 column per category.
    OneHot(OneHot),
    /// Adds features from the earlier readings of the same entity.
    Entity(EntityFeatures),
    /// Scales numeric columns with the median and two quantiles of a window.
    Robust(Robust),
    /// Puts numeric columns between 0 and 1.
    MinMax(MinMax),
    /// Adds the variance and quantiles of a window of the chosen columns.
    Rolling(Rolling),
    /// The hashing trick: a fixed number of output columns.
    Hasher(Hasher),
    /// Incremental feature selection.
    Selector(Selector),
}

impl Transform {
    fn check(&self, x: &[f64]) -> Result<()> {
        let dim = match self {
            Transform::Imputer(t) => t.cats.len(),
            Transform::Scaler(t) => t.cats.len(),
            Transform::OneHot(t) => t.cats.len(),
            Transform::Entity(t) => t.dim,
            Transform::Robust(t) => t.cats.len(),
            Transform::MinMax(t) => t.cats.len(),
            Transform::Rolling(t) => t.dim,
            Transform::Hasher(t) => t.nominal.len(),
            Transform::Selector(t) => t.cats.len(),
        };
        if x.len() != dim {
            return Err(Error::Shape { what: "instance", expected: dim, got: x.len() });
        }
        Ok(())
    }

    /// Once per event: takes `x` into the state and returns its representation.
    pub fn update(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        Ok(match self {
            Transform::Imputer(t) => {
                t.learn(x);
                t.apply(x)
            }
            Transform::Scaler(t) => {
                t.learn(x);
                t.apply(x)
            }
            Transform::OneHot(t) => t.apply(x),
            Transform::Entity(t) => return t.update(x),
            Transform::Robust(t) => {
                t.learn(x);
                t.apply(x)
            }
            Transform::MinMax(t) => {
                t.learn(x);
                t.apply(x)
            }
            Transform::Rolling(t) => {
                t.learn(x);
                t.apply(x)
            }
            Transform::Hasher(t) => t.apply(x),
            Transform::Selector(t) => {
                t.learn(x);
                t.apply(x)
            }
        })
    }

    /// The representation of `x` with the state as it is; changes nothing.
    pub fn transform(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        Ok(match self {
            Transform::Imputer(t) => t.apply(x),
            Transform::Scaler(t) => t.apply(x),
            Transform::OneHot(t) => t.apply(x),
            Transform::Entity(t) => return t.transform(x),
            Transform::Robust(t) => t.apply(x),
            Transform::MinMax(t) => t.apply(x),
            Transform::Rolling(t) => t.apply(x),
            Transform::Hasher(t) => t.apply(x),
            Transform::Selector(t) => t.apply(x),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x.is_nan() && y.is_nan()) || x == y)
    }

    #[test]
    fn murmur3_matches_its_published_vectors() {
        assert_eq!(murmur3_32(b"", 0), 0);
        assert_eq!(murmur3_32(b"", 1), 0x514E_28B7);
        assert_eq!(murmur3_32(b"abc", 0), 0xB3DD_93FA);
        assert_eq!(murmur3_32(b"Hello, world!", 1234), 0xFAF6_CDB3);
        let (at, sign) = hash_slot("colour=red", 16, true);
        assert!(at < 16 && sign.abs() == 1.0);
        assert_eq!(hash_slot("colour=red", 16, false).1, 1.0);
    }

    #[test]
    fn windows_forget_and_quantiles_interpolate() {
        assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
        assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 1.0), 4.0);
        assert!(quantile(&[], 0.5).is_nan());
        let mut t = Transform::MinMax(MinMax::new(vec![0], Some(2)).unwrap());
        assert_eq!(t.update(&[100.0]).unwrap(), [0.0]);
        t.update(&[1.0]).unwrap();
        assert_eq!(t.update(&[3.0]).unwrap(), [1.0], "100 has left the window");
        let mut t = Transform::Rolling(Rolling::new(1, vec![0], 3, true, vec![0.5]).unwrap());
        for v in [10.0, 1.0, 2.0] {
            t.update(&[v]).unwrap();
        }
        let out = t.update(&[3.0]).unwrap();
        assert!(out[0] == 3.0 && (out[1] - 2.0 / 3.0).abs() < 1e-12 && out[2] == 2.0, "the variance and median of 1, 2, 3");
        let mut t = Transform::Robust(Robust::new(vec![0], 5, 0.25, 0.75).unwrap());
        for v in [1.0, 2.0, 3.0, 4.0] {
            t.update(&[v]).unwrap();
        }
        assert_eq!(t.update(&[5.0]).unwrap(), [1.0], "(5 - 3) / (4 - 2)");
        assert!(Robust::new(vec![0], 0, 0.25, 0.75).is_err() && Rolling::new(1, vec![1], 3, true, vec![]).is_err());
    }

    #[test]
    fn a_selector_keeps_the_width_and_the_best_columns() {
        let mut t = Selector::new(vec![0, 0, 2], Selection::KBest { k: 1, classes: 2 }).unwrap();
        assert_eq!(t.apply(&[5.0, 6.0, 1.0]), [5.0, 6.0, 1.0], "everything passes before the first label");
        for i in 0..40 {
            let y = (i % 2) as f64;
            t.learn_target(&[y * 3.0 + (i % 5) as f64 * 0.1, (i % 7) as f64, y], y).unwrap();
        }
        assert_eq!(t.selected(), [true, false, true]);
        assert!(same(&t.apply(&[5.0, 6.0, 1.0]), &[5.0, f64::NAN, 1.0]));
        assert!(t.scores()[0] > t.scores()[1] && t.scores()[2].is_nan());
        assert!(t.learn_target(&[0.0, 0.0, 0.0], 2.0).is_err(), "not a class");
        let mut t = Transform::Selector(Selector::new(vec![0, 0], Selection::Variance(0.5)).unwrap());
        for v in [0.0, 1.0, 2.0, 3.0] {
            t.update(&[v, 7.0]).unwrap();
        }
        assert!(same(&t.transform(&[9.0, 9.0]).unwrap(), &[9.0, f64::NAN]));
    }

    #[test]
    fn the_imputer_takes_an_undeclared_category_as_missing() {
        let mut t = Transform::Imputer(Imputer::new(vec![0, 3]));
        t.update(&[1.0, 2.0]).unwrap();
        assert_eq!(t.transform(&[f64::NAN, 9.0]).unwrap(), [1.0, 2.0]);
    }

    fn config() -> EntityConfig {
        EntityConfig {
            entity: Some(0),
            time: Some(1),
            values: vec![2],
            lags: vec![1, 2],
            differences: vec![1],
            windows: vec![3],
            ewma: vec![0.5],
            elapsed: true,
            max_entities: 10,
            max_idle: None,
            late_is_error: false,
        }
    }

    #[test]
    fn imputer_scaler_and_one_hot() {
        let mut imputer = Transform::Imputer(Imputer::new(vec![0, 3]));
        assert_eq!(imputer.update(&[f64::NAN, f64::NAN]).unwrap(), vec![0.0, 0.0]);
        imputer.update(&[2.0, 1.0]).unwrap();
        imputer.update(&[4.0, 1.0]).unwrap();
        assert_eq!(imputer.transform(&[f64::NAN, f64::NAN]).unwrap(), vec![3.0, 1.0]);
        assert_eq!(imputer.transform(&[7.0, 2.0]).unwrap(), vec![7.0, 2.0]);

        let mut scaler = Transform::Scaler(Scaler::new(vec![0, 3]));
        assert_eq!(scaler.update(&[1.0, 2.0]).unwrap(), vec![0.0, 2.0]);
        assert_eq!(scaler.update(&[3.0, 2.0]).unwrap(), vec![1.0, 2.0]); // mean 2, deviation 1
        assert!(same(&scaler.transform(&[f64::NAN, 0.0]).unwrap(), &[f64::NAN, 0.0]));
        assert_eq!(scaler.transform(&[0.0, 0.0]).unwrap(), vec![-2.0, 0.0]);

        let hot = Transform::OneHot(OneHot::new(vec![0, 3]));
        assert_eq!(hot.transform(&[5.0, 2.0]).unwrap(), vec![5.0, 0.0, 0.0, 1.0]);
        assert_eq!(hot.transform(&[5.0, 7.0]).unwrap(), vec![5.0, 0.0, 0.0, 0.0]);
        assert_eq!(hot.transform(&[5.0, f64::NAN]).unwrap(), vec![5.0, 0.0, 0.0, 0.0]);
        assert!(hot.transform(&[5.0]).is_err());
    }

    #[test]
    fn entity_features_by_hand() {
        let mut f = EntityFeatures::new(3, config()).unwrap();
        let nan = f64::NAN;
        // entity, time, value | lag1 lag2 diff1 mean3 ewma elapsed
        assert!(same(&f.update(&[1.0, 10.0, 4.0]).unwrap(), &[1.0, 10.0, 4.0, nan, nan, nan, 4.0, 4.0, nan]));
        assert!(same(&f.update(&[1.0, 12.0, 6.0]).unwrap(), &[1.0, 12.0, 6.0, 4.0, nan, 2.0, 5.0, 5.0, 2.0]));
        let preview = f.transform(&[1.0, 15.0, 8.0]).unwrap();
        assert!(same(&f.transform(&[1.0, 15.0, 8.0]).unwrap(), &preview), "transform changes nothing");
        assert!(same(&f.update(&[1.0, 15.0, 8.0]).unwrap(), &[1.0, 15.0, 8.0, 6.0, 4.0, 2.0, 6.0, 6.5, 3.0]));
        assert!(same(&preview, &[1.0, 15.0, 8.0, 6.0, 4.0, 2.0, 6.0, 6.5, 3.0]));
        assert!(same(&f.update(&[1.0, 16.0, 2.0]).unwrap(), &[1.0, 16.0, 2.0, 8.0, 6.0, -6.0, 16.0 / 3.0, 4.25, 1.0]));
        // a late reading: its features are missing and the state is as it was
        assert!(same(&f.update(&[1.0, 11.0, 100.0]).unwrap(), &[1.0, 11.0, 100.0, nan, nan, nan, nan, nan, nan]));
        assert_eq!(f.late, 1);
        assert!(same(&f.update(&[1.0, 17.0, 3.0]).unwrap()[3..], &[2.0, 8.0, 1.0, 13.0 / 3.0, 3.625, 1.0]));
    }

    #[test]
    fn interleaved_entities_match_their_separate_runs() {
        let mut rng = crate::rng::Rng::new(7);
        let rows: Vec<[f64; 3]> = (0..400).map(|i| [(rng.next_u64() % 3) as f64, i as f64, rng.next_f64()]).collect();
        let mut together = EntityFeatures::new(3, config()).unwrap();
        let mixed: Vec<Vec<f64>> = rows.iter().map(|r| together.update(r).unwrap()).collect();
        for entity in 0..3 {
            let mut alone = EntityFeatures::new(3, config()).unwrap();
            for (row, out) in rows.iter().zip(&mixed).filter(|(r, _)| r[0] == entity as f64) {
                assert!(same(&alone.update(row).unwrap(), out));
            }
        }
        assert_eq!(together.entities(), 3);
    }

    #[test]
    fn limits_of_entities_and_idle_time() {
        let mut cfg = config();
        cfg.max_entities = 2;
        let mut f = EntityFeatures::new(3, cfg).unwrap();
        for (entity, t) in [(1.0, 1.0), (2.0, 2.0), (1.0, 3.0), (3.0, 4.0)] {
            f.update(&[entity, t, 1.0]).unwrap();
        }
        assert_eq!((f.entities(), f.evicted), (2, 1)); // entity 2 was seen longest ago
        assert!(f.update(&[2.0, 5.0, 1.0]).unwrap()[3].is_nan(), "it starts again from nothing");
        assert!(!f.update(&[3.0, 6.0, 1.0]).unwrap()[3].is_nan());

        let mut cfg = config();
        cfg.max_idle = Some(10.0);
        let mut f = EntityFeatures::new(3, cfg).unwrap();
        f.update(&[1.0, 0.0, 1.0]).unwrap();
        f.update(&[2.0, 5.0, 1.0]).unwrap();
        assert!(!f.update(&[1.0, 10.0, 1.0]).unwrap()[3].is_nan());
        assert!(f.update(&[1.0, 21.0, 1.0]).unwrap()[3].is_nan(), "11 without a reading: the history is dropped");
        assert_eq!((f.expired, f.entities()), (2, 1), "entity 2, silent since 5, was dropped too");

        let mut cfg = config();
        cfg.late_is_error = true;
        let mut f = EntityFeatures::new(3, cfg).unwrap();
        f.update(&[1.0, 5.0, 1.0]).unwrap();
        assert!(f.update(&[1.0, 4.0, 1.0]).is_err());
        assert!(EntityFeatures::new(3, EntityConfig { lags: vec![0], ..config() }).is_err());
        assert!(EntityFeatures::new(3, EntityConfig { time: None, ..config() }).is_err());
    }

    #[test]
    fn state_survives_serialisation() {
        let mut f = Transform::Entity(EntityFeatures::new(3, config()).unwrap());
        f.update(&[1.0, 1.0, 2.0]).unwrap();
        let bytes = crate::persist::encode("transform", &f).unwrap();
        let mut g: Transform = crate::persist::decode("transform", &bytes).unwrap();
        assert!(same(&f.update(&[1.0, 2.0, 5.0]).unwrap(), &g.update(&[1.0, 2.0, 5.0]).unwrap()));
    }
}
