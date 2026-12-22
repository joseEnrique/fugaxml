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

use crate::error::{Error, Result};

fn category(v: f64, cardinality: u32) -> Option<usize> {
    (v >= 0.0 && v < cardinality as f64 && v.fract() == 0.0).then_some(v as usize)
}

/// Replaces missing values (NaN): a numeric column by the mean of the values
/// seen so far (0 before the first), a nominal column by its most frequent
/// category so far (the first category before any is seen).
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
        x.iter().enumerate().map(|(c, &v)| if v.is_nan() { fill(c) } else { v }).collect()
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

/// Any of the transforms, behind the two operations they share.
#[derive(Clone, Serialize, Deserialize)]
pub enum Transform {
    Imputer(Imputer),
    Scaler(Scaler),
    OneHot(OneHot),
    Entity(EntityFeatures),
}

impl Transform {
    fn check(&self, x: &[f64]) -> Result<()> {
        let dim = match self {
            Transform::Imputer(t) => t.cats.len(),
            Transform::Scaler(t) => t.cats.len(),
            Transform::OneHot(t) => t.cats.len(),
            Transform::Entity(t) => t.dim,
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
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x.is_nan() && y.is_nan()) || x == y)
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
