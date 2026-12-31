//! Synthetic stream generators: the classic benchmark streams of the
//! data-stream literature (the generators MOA and CapyMOA offer).
//!
//! Each generator is a struct built from a seed that produces instances one
//! at a time ([`Generator::next_into`]) and fills `n` rows at once
//! ([`Generator::take`]). Every generator is implemented from its published
//! definition:
//!
//! | Generator | Reference |
//! |---|---|
//! | [`Sea`] | Street & Kim (2001), *A streaming ensemble algorithm (SEA)* |
//! | [`Agrawal`] | Agrawal, Imielinski & Swami (1993), *Database mining: a performance perspective* |
//! | [`Hyperplane`] | Hulten, Spencer & Domingos (2001), *Mining time-changing data streams* |
//! | [`Led`] | Breiman, Friedman, Olshen & Stone (1984), *Classification and Regression Trees* |
//! | [`Waveform`] | Breiman et al. (1984) |
//! | [`RandomRbf`] | Bifet et al. (2009), *New ensemble methods for evolving data streams* |
//! | [`RandomTree`] | Domingos & Hulten (2000), *Mining high-speed data streams* |
//! | [`Stagger`] | Schlimmer & Granger (1986), *Incremental learning from noisy data* |
//! | [`Sine`], [`Mixed`] | Gama, Medas, Castillo & Rodrigues (2004), *Learning with drift detection* |
//!
//! Conventions that the papers leave open (attribute names and order, class
//! label order, which class a rule maps to) follow MOA's generators, observed
//! as a black box through CapyMOA, so that schemas are interchangeable. MOA's
//! source code was not used. Where MOA deviates from the published definition
//! the published one is implemented; the differences are listed in the
//! documentation of each generator and measured in `docs/DECISIONS.md`.

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::rng::Rng;

/// Names and types of a generator's attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    /// Name of the stream (MOA's relation name).
    pub relation: String,
    /// Name of each feature, in column order.
    pub feature_names: Vec<String>,
    /// Values of each nominal feature (empty for numeric ones).
    pub categories: Vec<Vec<String>>,
    /// Class labels; `None` for a regression stream.
    pub class_names: Option<Vec<String>>,
    /// Name of the target column.
    pub target_name: String,
}

impl Header {
    fn new(relation: &str, numeric: Vec<String>, class_names: Option<Vec<String>>) -> Self {
        let categories = vec![Vec::new(); numeric.len()];
        let target_name = if class_names.is_some() { "class" } else { "target" }.to_string();
        Self { relation: relation.into(), feature_names: numeric, categories, class_names, target_name }
    }
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (1..=n).map(|i| format!("{prefix}{i}")).collect()
}

fn labels(v: &[&str]) -> Option<Vec<String>> {
    Some(v.iter().map(|s| s.to_string()).collect())
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidConfig(msg.into())
}

fn check_percentage(name: &str, p: f64) -> Result<f64> {
    if !(0.0..=100.0).contains(&p) {
        return Err(invalid(format!("{name} must be in [0, 100], got {p}")));
    }
    Ok(p / 100.0)
}

/// A synthetic stream.
pub trait Generator: Send + Sync {
    /// Names and types of the features and of the target.
    fn header(&self) -> Header;

    /// Number of features of an instance.
    fn n_features(&self) -> usize;

    /// Writes the next instance into `x` (`n_features` values; nominal values
    /// as category indices) and returns its target: the class index as `f64`
    /// for classification streams, the target value for regression streams.
    fn next_into(&mut self, x: &mut [f64]) -> f64;

    /// Back to the first instance (the same sequence is produced again).
    fn restart(&mut self);

    /// The next `n` instances: row-major features and targets.
    fn take(&mut self, n: usize) -> (Vec<f64>, Vec<f64>) {
        let nf = self.n_features();
        let mut x = vec![0.0; n * nf];
        let mut y = Vec::with_capacity(n);
        if nf == 0 {
            return (x, y);
        }
        for row in x.chunks_exact_mut(nf) {
            y.push(self.next_into(row));
        }
        (x, y)
    }
}

/// Class balancing shared by several generators: when on, the classes of a
/// binary problem alternate (instances are redrawn until the wanted class
/// comes up). Noise, when the generator has it, is applied afterwards.
#[derive(Debug, Clone)]
struct Balance {
    on: bool,
    next_class: u32,
}

impl Balance {
    fn new(on: bool) -> Self {
        Self { on, next_class: 0 }
    }

    /// True when `class` may be emitted now.
    fn accept(&mut self, class: u32) -> bool {
        if !self.on {
            return true;
        }
        if class == self.next_class {
            self.next_class = 1 - self.next_class;
            return true;
        }
        false
    }
}

// ---------------------------------------------------------------------------
// SEA
// ---------------------------------------------------------------------------

/// SEA concepts (Street & Kim, 2001): three attributes uniform in `[0, 10]`;
/// the class is `groupB` (index 1) when `x1 + x2 > θ` and `groupA` otherwise,
/// with `θ = 8, 9, 7, 9.5` for functions 1–4. `noise` is the probability that
/// the label is flipped.
#[derive(Debug, Clone)]
pub struct Sea {
    seed: u64,
    threshold: f64,
    noise: f64,
    balance: Balance,
    rng: Rng,
}

impl Sea {
    /// `function` is 1..4 (the threshold); `balance` makes the two classes alternate;
    /// `noise_percentage` in [0, 100] is the chance that a label is flipped.
    pub fn new(seed: u64, function: u32, balance: bool, noise_percentage: f64) -> Result<Self> {
        let threshold = match function {
            1 => 8.0,
            2 => 9.0,
            3 => 7.0,
            4 => 9.5,
            _ => return Err(invalid(format!("SEA function must be 1..4, got {function}"))),
        };
        let noise = check_percentage("noise_percentage", noise_percentage)?;
        Ok(Self { seed, threshold, noise, balance: Balance::new(balance), rng: Rng::new(seed) })
    }
}

impl Generator for Sea {
    fn header(&self) -> Header {
        Header::new("generators.SEAGenerator", names("attrib", 3), labels(&["groupA", "groupB"]))
    }

    fn n_features(&self) -> usize {
        3
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        loop {
            for v in x.iter_mut() {
                *v = 10.0 * self.rng.next_f64();
            }
            let class = (x[0] + x[1] > self.threshold) as u32;
            if self.balance.accept(class) {
                let flip = self.noise > 0.0 && self.rng.next_f64() < self.noise;
                return (class ^ flip as u32) as f64;
            }
        }
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.balance = Balance::new(self.balance.on);
    }
}

// ---------------------------------------------------------------------------
// Agrawal
// ---------------------------------------------------------------------------

/// The ten loan-classification functions of Agrawal, Imielinski & Swami
/// (1993) over nine attributes of a person: salary, commission, age,
/// education level, car make, zip code, house value, years the house is
/// owned and loan amount. The class is `groupA` (index 0) when the function
/// holds and `groupB` otherwise.
///
/// `perturbation` is the paper's perturbation factor `p`: after the class is
/// computed, each numeric value `v` of an attribute with range `a` becomes
/// `v + r·a·p`, clipped to the attribute's range (integer attributes are
/// rounded; a zero commission stays zero). `r` is uniform in `[-1, 1]`: the
/// size of the displacement was set from MOA's measured behaviour (with
/// `p = 0.05`, function 1 labels agree with the perturbed ages in 95.1% of
/// MOA's rows; `r` in `[-0.5, 0.5]` would give 97.8%).
///
/// Differences from MOA (measured in `docs/DECISIONS.md`): the disposable
/// income functions 7–10 use the paper's `0.67` (MOA uses `2/3`), and the
/// house value is perturbed within its own range `[50 000, 1 350 000]`
/// (MOA clips perturbed house values to 135 000).
#[derive(Debug, Clone)]
pub struct Agrawal {
    seed: u64,
    function: u32,
    perturbation: f64,
    balance: Balance,
    rng: Rng,
}

impl Agrawal {
    /// `function` is 1..10; `perturbation` in [0, 1] is the perturbation factor; `balance`
    /// makes the two classes alternate.
    pub fn new(seed: u64, function: u32, perturbation: f64, balance: bool) -> Result<Self> {
        if !(1..=10).contains(&function) {
            return Err(invalid(format!("Agrawal classification_function must be 1..10, got {function}")));
        }
        if !(0.0..=1.0).contains(&perturbation) {
            return Err(invalid(format!("perturbation must be in [0, 1], got {perturbation}")));
        }
        Ok(Self { seed, function, perturbation, balance: Balance::new(balance), rng: Rng::new(seed) })
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.rng.next_f64()
    }

    fn int_between(&mut self, lo: u32, hi: u32) -> f64 {
        (lo + self.rng.below(hi - lo + 1)) as f64
    }

    fn perturb(&mut self, v: f64, lo: f64, hi: f64, integer: bool) -> f64 {
        let r = 2.0 * self.rng.next_f64() - 1.0;
        let p = (v + r * (hi - lo) * self.perturbation).clamp(lo, hi);
        if integer {
            p.round()
        } else {
            p
        }
    }
}

/// Group A membership of the ten functions. `x` holds the attribute values
/// in schema order (elevel as 0..4).
pub fn agrawal_function(function: u32, x: &[f64]) -> bool {
    let (salary, commission, age, elevel) = (x[0], x[1], x[2], x[3]);
    let (hvalue, hyears, loan) = (x[6], x[7], x[8]);
    let within = |v: f64, lo: f64, hi: f64| v >= lo && v <= hi;
    let band = |young: bool, middle: bool, old: bool| {
        if age < 40.0 {
            young
        } else if age < 60.0 {
            middle
        } else {
            old
        }
    };
    let total = salary + commission;
    match function {
        1 => !(40.0..60.0).contains(&age),
        2 => band(
            within(salary, 50e3, 100e3),
            within(salary, 75e3, 125e3),
            within(salary, 25e3, 75e3),
        ),
        3 => band(elevel <= 1.0, (1.0..=3.0).contains(&elevel), elevel >= 2.0),
        4 => band(
            if elevel <= 1.0 { within(salary, 25e3, 75e3) } else { within(salary, 50e3, 100e3) },
            if (1.0..=3.0).contains(&elevel) { within(salary, 50e3, 100e3) } else { within(salary, 75e3, 125e3) },
            if elevel >= 2.0 { within(salary, 50e3, 100e3) } else { within(salary, 25e3, 75e3) },
        ),
        5 => band(
            if within(salary, 50e3, 100e3) { within(loan, 100e3, 300e3) } else { within(loan, 200e3, 400e3) },
            if within(salary, 75e3, 125e3) { within(loan, 200e3, 400e3) } else { within(loan, 300e3, 500e3) },
            if within(salary, 25e3, 75e3) { within(loan, 300e3, 500e3) } else { within(loan, 100e3, 300e3) },
        ),
        6 => band(within(total, 50e3, 100e3), within(total, 75e3, 125e3), within(total, 25e3, 75e3)),
        7 => 0.67 * total - 0.2 * loan - 20e3 > 0.0,
        8 => 0.67 * total - 5e3 * elevel - 20e3 > 0.0,
        9 => 0.67 * total - 5e3 * elevel - 0.2 * loan - 10e3 > 0.0,
        _ => {
            let equity = if hyears >= 20.0 { 0.1 * hvalue * (hyears - 20.0) } else { 0.0 };
            0.67 * total - 5e3 * elevel + 0.2 * equity - 10e3 > 0.0
        }
    }
}

impl Generator for Agrawal {
    fn header(&self) -> Header {
        let feature_names: Vec<String> =
            ["salary", "commission", "age", "elevel", "car", "zipcode", "hvalue", "hyears", "loan"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        let mut categories = vec![Vec::new(); 9];
        categories[3] = (0..5).map(|i| format!("level{i}")).collect();
        categories[4] = names("car", 20);
        categories[5] = names("zipcode", 9);
        Header {
            relation: "generators.AgrawalGenerator".into(),
            feature_names,
            categories,
            class_names: labels(&["groupA", "groupB"]),
            target_name: "class".into(),
        }
    }

    fn n_features(&self) -> usize {
        9
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        loop {
            let salary = self.uniform(20e3, 150e3);
            let commission = if salary >= 75e3 { 0.0 } else { self.uniform(10e3, 75e3) };
            let age = self.int_between(20, 80);
            let elevel = self.rng.below(5) as f64;
            let car = self.rng.below(20) as f64;
            let zipcode = self.rng.below(9) as f64;
            // House values depend on the zip code: uniform in
            // [0.5·k·100 000, 1.5·k·100 000] with k = 9 - zipcode.
            let k = 9.0 - zipcode;
            let hvalue = k * 100e3 * self.uniform(0.5, 1.5);
            let hyears = self.int_between(1, 30);
            let loan = self.uniform(0.0, 500e3);
            let values = [salary, commission, age, elevel, car, zipcode, hvalue, hyears, loan];
            let class = !agrawal_function(self.function, &values) as u32;
            if !self.balance.accept(class) {
                continue;
            }
            x.copy_from_slice(&values);
            if self.perturbation > 0.0 {
                x[0] = self.perturb(salary, 20e3, 150e3, false);
                if commission > 0.0 {
                    x[1] = self.perturb(commission, 10e3, 75e3, false);
                }
                x[2] = self.perturb(age, 20.0, 80.0, true);
                x[6] = self.perturb(hvalue, 50e3, 1350e3, false);
                x[7] = self.perturb(hyears, 1.0, 30.0, true);
                x[8] = self.perturb(loan, 0.0, 500e3, false);
            }
            return class as f64;
        }
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.balance = Balance::new(self.balance.on);
    }
}

// ---------------------------------------------------------------------------
// Rotating hyperplane
// ---------------------------------------------------------------------------

/// Rotating hyperplane (Hulten, Spencer & Domingos, 2001): `x` uniform in
/// `[0, 1]^d`, weights `w_i` uniform in `[0, 1]`. Classification: class 1
/// when `Σ w_i x_i ≥ ½ Σ w_i`, flipped with probability `noise`.
/// Regression: the target is `100 · Σ w_i x_i`; with probability `noise` it
/// is multiplied by `1 + u`, `u` uniform in `[0, 0.4)`.
///
/// Drift: after every instance the weight of each of the first `k`
/// attributes moves by `t` in its direction `s_i ∈ {-1, 1}`, and each
/// direction is reversed with probability `sigma`.
#[derive(Debug, Clone)]
pub struct Hyperplane {
    seed: u64,
    regression: bool,
    n_attributes: usize,
    n_drifting: usize,
    magnitude: f64,
    noise: f64,
    sigma: f64,
    rng: Rng,
    weights: Vec<f64>,
    directions: Vec<f64>,
}

impl Hyperplane {
    /// `regression` chooses the numeric target instead of the class. The weights of the first
    /// `n_drifting` attributes move by `magnitude` per instance. `noise_percentage` and
    /// `sigma_percentage` are in [0, 100].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seed: u64,
        regression: bool,
        n_attributes: usize,
        n_drifting: usize,
        magnitude: f64,
        noise_percentage: f64,
        sigma_percentage: f64,
    ) -> Result<Self> {
        if n_attributes == 0 {
            return Err(invalid("number_of_attributes must be positive"));
        }
        if n_drifting > n_attributes {
            return Err(invalid(format!(
                "number_of_drifting_attributes ({n_drifting}) exceeds number_of_attributes ({n_attributes})"
            )));
        }
        if !magnitude.is_finite() || magnitude < 0.0 {
            return Err(invalid(format!("magnitude_of_change must be finite and >= 0, got {magnitude}")));
        }
        let noise = check_percentage("noise_percentage", noise_percentage)?;
        let sigma = check_percentage("sigma_percentage", sigma_percentage)?;
        let mut g = Self {
            seed,
            regression,
            n_attributes,
            n_drifting,
            magnitude,
            noise,
            sigma,
            rng: Rng::new(seed),
            weights: Vec::new(),
            directions: Vec::new(),
        };
        g.restart();
        Ok(g)
    }

    /// Current weights of the hyperplane.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

impl Generator for Hyperplane {
    fn header(&self) -> Header {
        if self.regression {
            Header::new("generators.HyperplaneGeneratorForRegression", names("att", self.n_attributes), None)
        } else {
            Header::new("generators.HyperplaneGenerator", names("att", self.n_attributes), labels(&["class1", "class2"]))
        }
    }

    fn n_features(&self) -> usize {
        self.n_attributes
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        let mut sum = 0.0;
        let mut total = 0.0;
        for (v, w) in x.iter_mut().zip(&self.weights) {
            *v = self.rng.next_f64();
            sum += w * *v;
            total += w;
        }
        let target = if self.regression {
            let mut t = 100.0 * sum;
            if self.noise > 0.0 && self.rng.next_f64() < self.noise {
                t *= 1.0 + 0.4 * self.rng.next_f64();
            }
            t
        } else {
            let class = (sum >= 0.5 * total) as u32;
            let flip = self.noise > 0.0 && self.rng.next_f64() < self.noise;
            (class ^ flip as u32) as f64
        };
        if self.magnitude > 0.0 {
            for i in 0..self.n_drifting {
                self.weights[i] += self.directions[i] * self.magnitude;
                if self.sigma > 0.0 && self.rng.next_f64() < self.sigma {
                    self.directions[i] = -self.directions[i];
                }
            }
        }
        target
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.weights = (0..self.n_attributes).map(|_| self.rng.next_f64()).collect();
        self.directions = (0..self.n_attributes).map(|_| if self.rng.next_f64() < 0.5 { -1.0 } else { 1.0 }).collect();
    }
}

// ---------------------------------------------------------------------------
// LED
// ---------------------------------------------------------------------------

/// Segments lit for each digit, in the order top, top-left, top-right,
/// middle, bottom-left, bottom-right, bottom.
const LED_SEGMENTS: [[u8; 7]; 10] = [
    [1, 1, 1, 0, 1, 1, 1],
    [0, 0, 1, 0, 0, 1, 0],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 1, 0, 1, 1],
    [0, 1, 1, 1, 0, 1, 0],
    [1, 1, 0, 1, 0, 1, 1],
    [1, 1, 0, 1, 1, 1, 1],
    [1, 0, 1, 0, 0, 1, 0],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 0, 1, 1],
];

/// LED display (Breiman et al., 1984): the digit shown by a seven-segment
/// display, each segment inverted with probability `noise`, plus 17
/// irrelevant binary attributes (none with `reduce_data`). With drift
/// (`n_drift > 0`), segment `i < n_drift` is swapped with irrelevant
/// attribute `i + 7`, so the relevant attributes move.
#[derive(Debug, Clone)]
pub struct Led {
    seed: u64,
    noise: f64,
    n_attributes: usize,
    position: [usize; 24],
    drift: bool,
    rng: Rng,
}

impl Led {
    /// `noise_percentage` in [0, 100] is the chance that a segment is inverted; `reduce_data`
    /// leaves out the 17 irrelevant attributes; `n_drift` (at most 7, `None` for the
    /// generator without drift) is the number of segments swapped with irrelevant attributes.
    pub fn new(seed: u64, noise_percentage: f64, reduce_data: bool, n_drift: Option<usize>) -> Result<Self> {
        let noise = check_percentage("noise_percentage", noise_percentage)?;
        let n_attributes = if reduce_data { 7 } else { 24 };
        let mut position: [usize; 24] = std::array::from_fn(|i| i);
        let drift = n_drift.is_some();
        if let Some(d) = n_drift {
            if d > 7 {
                return Err(invalid(format!("number_of_attributes_with_drift must be 0..7, got {d}")));
            }
            if reduce_data && d > 0 {
                return Err(invalid("drift moves relevant attributes onto irrelevant ones: it needs reduce_data=False"));
            }
            for i in 0..d {
                position.swap(i, i + 7);
            }
        }
        Ok(Self { seed, noise, n_attributes, position, drift, rng: Rng::new(seed) })
    }
}

impl Generator for Led {
    fn header(&self) -> Header {
        let relation = if self.drift { "generators.LEDGeneratorDrift" } else { "generators.LEDGenerator" };
        let mut h = Header::new(relation, names("att", self.n_attributes), labels(&["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]));
        h.categories = vec![vec!["0".into(), "1".into()]; self.n_attributes];
        h
    }

    fn n_features(&self) -> usize {
        self.n_attributes
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        let digit = self.rng.below(10) as usize;
        for (i, &lit) in LED_SEGMENTS[digit].iter().enumerate() {
            let flip = self.noise > 0.0 && self.rng.next_f64() < self.noise;
            x[self.position[i]] = (lit ^ flip as u8) as f64;
        }
        for i in 7..self.n_attributes {
            x[self.position[i]] = self.rng.below(2) as f64;
        }
        digit as f64
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
    }
}

// ---------------------------------------------------------------------------
// Waveform
// ---------------------------------------------------------------------------

/// Waveform (Breiman et al., 1984): each instance is a random convex
/// combination `u·h_a + (1-u)·h_b` of two of three triangular waves over 21
/// points plus N(0, 1) noise; the pair of waves is the class. `noise` adds
/// 19 irrelevant N(0, 1) attributes. With drift, `n_drift` random
/// transpositions of attribute positions (drawn from the seed) are applied.
///
/// The waves peak at positions 7, 11 and 15 (1-based, height 6); classes
/// 1, 2, 3 combine the pairs (7, 15), (7, 11) and (11, 15), the labelling
/// MOA uses.
#[derive(Debug, Clone)]
pub struct Waveform {
    seed: u64,
    n_attributes: usize,
    n_drift: Option<usize>,
    position: Vec<usize>,
    rng: Rng,
}

const WAVE_PEAKS: [f64; 3] = [6.0, 10.0, 14.0];
const WAVE_CLASSES: [(usize, usize); 3] = [(0, 2), (0, 1), (1, 2)];

impl Waveform {
    /// `noise` adds the 19 irrelevant attributes (40 in total instead of 21); `n_drift` is
    /// the number of attribute transpositions (`None` for the generator without drift).
    pub fn new(seed: u64, noise: bool, n_drift: Option<usize>) -> Result<Self> {
        let n_attributes = if noise { 40 } else { 21 };
        if let Some(d) = n_drift {
            if d > n_attributes {
                return Err(invalid(format!("number_of_attributes_with_drift must be 0..{n_attributes}, got {d}")));
            }
        }
        let mut g = Self { seed, n_attributes, n_drift, position: Vec::new(), rng: Rng::new(seed) };
        g.restart();
        Ok(g)
    }
}

impl Generator for Waveform {
    fn header(&self) -> Header {
        let relation = if self.n_drift.is_some() { "generators.WaveformGeneratorDrift" } else { "generators.WaveformGenerator" };
        Header::new(relation, names("att", self.n_attributes), labels(&["class1", "class2", "class3"]))
    }

    fn n_features(&self) -> usize {
        self.n_attributes
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        let class = self.rng.below(3) as usize;
        let (a, b) = WAVE_CLASSES[class];
        let u = self.rng.next_f64();
        for i in 0..21 {
            let ha = (6.0 - (i as f64 - WAVE_PEAKS[a]).abs()).max(0.0);
            let hb = (6.0 - (i as f64 - WAVE_PEAKS[b]).abs()).max(0.0);
            x[self.position[i]] = u * ha + (1.0 - u) * hb + self.rng.gaussian();
        }
        for i in 21..self.n_attributes {
            x[self.position[i]] = self.rng.gaussian();
        }
        class as f64
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.position = (0..self.n_attributes).collect();
        if let Some(d) = self.n_drift {
            let mut r = Rng::derive(self.seed, 1);
            let n = self.n_attributes as u32;
            for _ in 0..d {
                let i = r.below(n) as usize;
                let j = (i + 1 + r.below(n - 1) as usize) % self.n_attributes;
                self.position.swap(i, j);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Random RBF
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Centroid {
    centre: Vec<f64>,
    class: u32,
    std_dev: f64,
}

/// Random radial basis functions (Bifet et al., 2009). A model seed draws
/// `n_centroids` centroids, each with a centre uniform in `[0, 1]^d`, a class
/// uniform among the classes, a standard deviation uniform in `[0, 1]` and a
/// weight uniform in `[0, 1]`. An instance picks a centroid with probability
/// proportional to its weight and is displaced from its centre in a uniformly
/// random direction by a N(0, std_dev) length; its class is the centroid's.
///
/// Drift: the first `n_drifting` centroids move by `speed` per instance in a
/// random direction, bouncing off the faces of the unit cube.
#[derive(Debug, Clone)]
pub struct RandomRbf {
    model_seed: u64,
    instance_seed: u64,
    n_classes: usize,
    n_attributes: usize,
    n_centroids: usize,
    n_drifting: usize,
    speed: f64,
    drift: bool,
    centroids: Vec<Centroid>,
    cumulative_weight: Vec<f64>,
    directions: Vec<Vec<f64>>,
    rng: Rng,
}

impl RandomRbf {
    /// `model_seed` draws the centroids and `instance_seed` the instances; `drift` is
    /// `(number of drifting centroids, speed per instance)`, `None` for no drift.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_seed: u64,
        instance_seed: u64,
        n_classes: usize,
        n_attributes: usize,
        n_centroids: usize,
        drift: Option<(usize, f64)>,
    ) -> Result<Self> {
        if n_classes < 2 {
            return Err(invalid("number_of_classes must be at least 2"));
        }
        if n_attributes == 0 || n_centroids == 0 {
            return Err(invalid("number_of_attributes and number_of_centroids must be positive"));
        }
        let (n_drifting, speed) = drift.unwrap_or((0, 0.0));
        if n_drifting > n_centroids {
            return Err(invalid(format!(
                "number_of_drifting_centroids ({n_drifting}) exceeds number_of_centroids ({n_centroids})"
            )));
        }
        if !speed.is_finite() || speed < 0.0 {
            return Err(invalid(format!("magnitude_of_change must be finite and >= 0, got {speed}")));
        }
        let mut g = Self {
            model_seed,
            instance_seed,
            n_classes,
            n_attributes,
            n_centroids,
            n_drifting,
            speed,
            drift: drift.is_some(),
            centroids: Vec::new(),
            cumulative_weight: Vec::new(),
            directions: Vec::new(),
            rng: Rng::new(instance_seed),
        };
        g.restart();
        Ok(g)
    }

    fn random_direction(r: &mut Rng, d: usize) -> Vec<f64> {
        loop {
            let v: Vec<f64> = (0..d).map(|_| r.gaussian()).collect();
            let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            if norm > 0.0 {
                return v.into_iter().map(|a| a / norm).collect();
            }
        }
    }
}

impl Generator for RandomRbf {
    fn header(&self) -> Header {
        let relation = if self.drift { "generators.RandomRBFGeneratorDrift" } else { "generators.RandomRBFGenerator" };
        let classes: Vec<String> = names("class", self.n_classes);
        Header::new(relation, names("att", self.n_attributes), Some(classes))
    }

    fn n_features(&self) -> usize {
        self.n_attributes
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        let total = *self.cumulative_weight.last().expect("at least one centroid");
        let target = self.rng.next_f64() * total;
        let c = self.cumulative_weight.partition_point(|&w| w <= target).min(self.n_centroids - 1);
        let mut norm = 0.0;
        for v in x.iter_mut() {
            *v = self.rng.gaussian();
            norm += *v * *v;
        }
        let norm = norm.sqrt();
        let centroid = &self.centroids[c];
        let length = self.rng.gaussian() * centroid.std_dev;
        let scale = if norm > 0.0 { length / norm } else { 0.0 };
        for (v, m) in x.iter_mut().zip(&centroid.centre) {
            *v = m + *v * scale;
        }
        let class = centroid.class;
        if self.speed > 0.0 {
            for k in 0..self.n_drifting {
                let (centre, dir) = (&mut self.centroids[k].centre, &mut self.directions[k]);
                for (m, d) in centre.iter_mut().zip(dir.iter_mut()) {
                    *m += *d * self.speed;
                    if *m > 1.0 {
                        *m = 2.0 - *m;
                        *d = -*d;
                    } else if *m < 0.0 {
                        *m = -*m;
                        *d = -*d;
                    }
                }
            }
        }
        class as f64
    }

    fn restart(&mut self) {
        let mut r = Rng::derive(self.model_seed, 0x5242_4600); // independent of the instance stream
        let d = self.n_attributes;
        self.centroids.clear();
        self.cumulative_weight.clear();
        let mut acc = 0.0;
        for _ in 0..self.n_centroids {
            let centre = (0..d).map(|_| r.next_f64()).collect();
            let class = r.below(self.n_classes as u32);
            let std_dev = r.next_f64();
            acc += r.next_f64();
            self.centroids.push(Centroid { centre, class, std_dev });
            self.cumulative_weight.push(acc);
        }
        self.directions = (0..self.n_drifting).map(|_| Self::random_direction(&mut r, d)).collect();
        self.rng = Rng::new(self.instance_seed);
    }
}

// ---------------------------------------------------------------------------
// Random tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum TreeNode {
    Leaf(u32),
    Nominal { attr: usize, children: Vec<TreeNode> },
    Numeric { attr: usize, threshold: f64, left: Box<TreeNode>, right: Box<TreeNode> },
}

/// Random tree concept (Domingos & Hulten, 2000). A tree seed builds a tree:
/// each node splits on an attribute chosen uniformly among the numeric
/// attributes and the nominal ones not yet used on its path (nominal: one
/// branch per value; numeric: a threshold uniform within the interval the
/// path leaves for that attribute). From depth `first_leaf_level` a node
/// becomes a leaf with probability `leaf_fraction`; at `max_depth` every
/// node is a leaf. Leaves get a uniformly random class. Instances have
/// uniform nominal values and numeric values uniform in `[0, 1]`, labelled
/// by the tree. Nominal attributes come first in the schema.
#[derive(Debug, Clone)]
pub struct RandomTree {
    instance_seed: u64,
    tree_seed: u64,
    n_classes: usize,
    n_nominal: usize,
    n_numeric: usize,
    n_values: usize,
    max_depth: usize,
    first_leaf_level: usize,
    leaf_fraction: f64,
    root: TreeNode,
    rng: Rng,
}

impl RandomTree {
    /// `tree_seed` builds the tree and `instance_seed` draws the instances; `n_values` is the
    /// number of values of each nominal attribute; `leaf_fraction` is in [0, 1].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        instance_seed: u64,
        tree_seed: u64,
        n_classes: usize,
        n_nominal: usize,
        n_numeric: usize,
        n_values: usize,
        max_depth: usize,
        first_leaf_level: usize,
        leaf_fraction: f64,
    ) -> Result<Self> {
        if n_classes < 2 {
            return Err(invalid("num_classes must be at least 2"));
        }
        if n_nominal + n_numeric == 0 {
            return Err(invalid("the tree needs at least one attribute"));
        }
        if n_nominal > 0 && n_values < 2 {
            return Err(invalid("num_vals_per_nominal must be at least 2"));
        }
        if !(0.0..=1.0).contains(&leaf_fraction) {
            return Err(invalid(format!("leaf_fraction must be in [0, 1], got {leaf_fraction}")));
        }
        let mut g = Self {
            instance_seed,
            tree_seed,
            n_classes,
            n_nominal,
            n_numeric,
            n_values,
            max_depth,
            first_leaf_level,
            leaf_fraction,
            root: TreeNode::Leaf(0),
            rng: Rng::new(instance_seed),
        };
        g.restart();
        Ok(g)
    }

    fn build(&self, r: &mut Rng, depth: usize, used: &mut Vec<bool>, lo: &mut Vec<f64>, hi: &mut Vec<f64>) -> TreeNode {
        let leaf = depth >= self.max_depth || (depth >= self.first_leaf_level && r.next_f64() < self.leaf_fraction);
        let free_nominal = used.iter().filter(|u| !**u).count();
        let candidates = free_nominal + self.n_numeric;
        if leaf || candidates == 0 {
            return TreeNode::Leaf(r.below(self.n_classes as u32));
        }
        let pick = r.below(candidates as u32) as usize;
        if pick < free_nominal {
            let attr = (0..self.n_nominal).filter(|&a| !used[a]).nth(pick).expect("pick < free count");
            used[attr] = true;
            let children = (0..self.n_values).map(|_| self.build(r, depth + 1, used, lo, hi)).collect();
            used[attr] = false;
            TreeNode::Nominal { attr, children }
        } else {
            let k = pick - free_nominal;
            let threshold = lo[k] + (hi[k] - lo[k]) * r.next_f64();
            let old_hi = std::mem::replace(&mut hi[k], threshold);
            let left = Box::new(self.build(r, depth + 1, used, lo, hi));
            hi[k] = old_hi;
            let old_lo = std::mem::replace(&mut lo[k], threshold);
            let right = Box::new(self.build(r, depth + 1, used, lo, hi));
            lo[k] = old_lo;
            TreeNode::Numeric { attr: self.n_nominal + k, threshold, left, right }
        }
    }

    /// Number of leaves of the concept tree.
    pub fn n_leaves(&self) -> usize {
        fn count(n: &TreeNode) -> usize {
            match n {
                TreeNode::Leaf(_) => 1,
                TreeNode::Nominal { children, .. } => children.iter().map(count).sum(),
                TreeNode::Numeric { left, right, .. } => count(left) + count(right),
            }
        }
        count(&self.root)
    }
}

impl Generator for RandomTree {
    fn header(&self) -> Header {
        let mut feature_names = names("nominal", self.n_nominal);
        feature_names.extend(names("numeric", self.n_numeric));
        let mut categories = vec![names("value", self.n_values); self.n_nominal];
        categories.extend(vec![Vec::new(); self.n_numeric]);
        Header {
            relation: "generators.RandomTreeGenerator".into(),
            feature_names,
            categories,
            class_names: Some(names("class", self.n_classes)),
            target_name: "class".into(),
        }
    }

    fn n_features(&self) -> usize {
        self.n_nominal + self.n_numeric
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        for v in &mut x[..self.n_nominal] {
            *v = self.rng.below(self.n_values as u32) as f64;
        }
        for v in &mut x[self.n_nominal..] {
            *v = self.rng.next_f64();
        }
        let mut node = &self.root;
        loop {
            match node {
                TreeNode::Leaf(c) => return *c as f64,
                TreeNode::Nominal { attr, children } => node = &children[x[*attr] as usize],
                TreeNode::Numeric { attr, threshold, left, right } => {
                    node = if x[*attr] < *threshold { left } else { right }
                }
            }
        }
    }

    fn restart(&mut self) {
        let mut r = Rng::derive(self.tree_seed, 0x5254_4700); // independent of the instance stream
        let mut used = vec![false; self.n_nominal];
        let mut lo = vec![0.0; self.n_numeric];
        let mut hi = vec![1.0; self.n_numeric];
        self.root = self.build(&mut r, 0, &mut used, &mut lo, &mut hi);
        self.rng = Rng::new(self.instance_seed);
    }
}

// ---------------------------------------------------------------------------
// STAGGER, Sine, Mixed
// ---------------------------------------------------------------------------

/// STAGGER concepts (Schlimmer & Granger, 1986): size, colour and shape,
/// three values each. Class `true` (index 1) for: function 1 `size = small
/// ∧ colour = red`; function 2 `colour = green ∨ shape = circle`; function 3
/// `size ∈ {medium, large}`.
#[derive(Debug, Clone)]
pub struct Stagger {
    seed: u64,
    function: u32,
    balance: Balance,
    rng: Rng,
}

impl Stagger {
    /// `function` is 1..3; `balance` makes the two classes alternate.
    pub fn new(seed: u64, function: u32, balance: bool) -> Result<Self> {
        if !(1..=3).contains(&function) {
            return Err(invalid(format!("STAGGER classification_function must be 1..3, got {function}")));
        }
        Ok(Self { seed, function, balance: Balance::new(balance), rng: Rng::new(seed) })
    }
}

impl Generator for Stagger {
    fn header(&self) -> Header {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        Header {
            relation: "generators.STAGGERGenerator".into(),
            feature_names: s(&["size", "color", "shape"]),
            categories: vec![s(&["small", "medium", "large"]), s(&["red", "blue", "green"]), s(&["circle", "square", "triangle"])],
            class_names: labels(&["false", "true"]),
            target_name: "class".into(),
        }
    }

    fn n_features(&self) -> usize {
        3
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        loop {
            let (size, color, shape) = (self.rng.below(3), self.rng.below(3), self.rng.below(3));
            let class = match self.function {
                1 => size == 0 && color == 0,
                2 => color == 2 || shape == 0,
                _ => size >= 1,
            } as u32;
            if self.balance.accept(class) {
                x[0] = size as f64;
                x[1] = color as f64;
                x[2] = shape as f64;
                return class as f64;
            }
        }
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.balance = Balance::new(self.balance.on);
    }
}

/// Sine concepts (Gama et al., 2004): two relevant attributes `x, y` uniform
/// in `[0, 1]` (plus two irrelevant ones unless suppressed). Class
/// `positive` (index 0) for: function 1 `y < sin(x)`; function 3
/// `y < 0.5 + 0.3·sin(3πx)`; functions 2 and 4 reverse 1 and 3.
#[derive(Debug, Clone)]
pub struct Sine {
    seed: u64,
    function: u32,
    n_attributes: usize,
    balance: Balance,
    rng: Rng,
}

impl Sine {
    /// `function` is 1..4; `suppress_irrelevant` leaves out the two irrelevant attributes;
    /// `balance` makes the two classes alternate.
    pub fn new(seed: u64, function: u32, suppress_irrelevant: bool, balance: bool) -> Result<Self> {
        if !(1..=4).contains(&function) {
            return Err(invalid(format!("Sine classification_function must be 1..4, got {function}")));
        }
        let n_attributes = if suppress_irrelevant { 2 } else { 4 };
        Ok(Self { seed, function, n_attributes, balance: Balance::new(balance), rng: Rng::new(seed) })
    }
}

impl Generator for Sine {
    fn header(&self) -> Header {
        Header::new("generators.SineGenerator", names("att", self.n_attributes), labels(&["positive", "negative"]))
    }

    fn n_features(&self) -> usize {
        self.n_attributes
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        loop {
            for v in x.iter_mut() {
                *v = self.rng.next_f64();
            }
            let below = match self.function {
                1 | 2 => x[1] < x[0].sin(),
                _ => x[1] < 0.5 + 0.3 * (3.0 * PI * x[0]).sin(),
            };
            let positive = below == (self.function % 2 == 1);
            let class = (!positive) as u32;
            if self.balance.accept(class) {
                return class as f64;
            }
        }
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.balance = Balance::new(self.balance.on);
    }
}

/// Mixed concept (Gama et al., 2004): two boolean attributes `v, w` and two
/// numeric `x, y` uniform in `[0, 1]`. Function 1: class `positive`
/// (index 0) when at least two of `v`, `w`, `y < 0.5 + 0.3·sin(3πx)` hold;
/// function 2 reverses it.
#[derive(Debug, Clone)]
pub struct Mixed {
    seed: u64,
    function: u32,
    balance: Balance,
    rng: Rng,
}

impl Mixed {
    /// `function` is 1 or 2; `balance` makes the two classes alternate.
    pub fn new(seed: u64, function: u32, balance: bool) -> Result<Self> {
        if !(1..=2).contains(&function) {
            return Err(invalid(format!("Mixed function must be 1 or 2, got {function}")));
        }
        Ok(Self { seed, function, balance: Balance::new(balance), rng: Rng::new(seed) })
    }
}

impl Generator for Mixed {
    fn header(&self) -> Header {
        let b = vec!["0".to_string(), "1".to_string()];
        Header {
            relation: "generators.MixedGenerator".into(),
            feature_names: vec!["v".into(), "w".into(), "x".into(), "y".into()],
            categories: vec![b.clone(), b, Vec::new(), Vec::new()],
            class_names: labels(&["positive", "negative"]),
            target_name: "class".into(),
        }
    }

    fn n_features(&self) -> usize {
        4
    }

    fn next_into(&mut self, x: &mut [f64]) -> f64 {
        loop {
            let v = self.rng.below(2);
            let w = self.rng.below(2);
            let a = self.rng.next_f64();
            let b = self.rng.next_f64();
            let z = b < 0.5 + 0.3 * (3.0 * PI * a).sin();
            let positive = (v + w + z as u32 >= 2) == (self.function == 1);
            let class = (!positive) as u32;
            if self.balance.accept(class) {
                x[0] = v as f64;
                x[1] = w as f64;
                x[2] = a;
                x[3] = b;
                return class as f64;
            }
        }
    }

    fn restart(&mut self) {
        self.rng = Rng::new(self.seed);
        self.balance = Balance::new(self.balance.on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Box<dyn Generator>> {
        vec![
            Box::new(Sea::new(1, 1, false, 10.0).unwrap()),
            Box::new(Agrawal::new(1, 1, 0.05, false).unwrap()),
            Box::new(Hyperplane::new(1, false, 10, 2, 0.001, 5.0, 10.0).unwrap()),
            Box::new(Hyperplane::new(1, true, 10, 2, 0.0, 5.0, 10.0).unwrap()),
            Box::new(Led::new(1, 10.0, false, None).unwrap()),
            Box::new(Led::new(1, 10.0, false, Some(7)).unwrap()),
            Box::new(Waveform::new(1, true, Some(10)).unwrap()),
            Box::new(RandomRbf::new(1, 1, 2, 10, 50, Some((2, 0.01))).unwrap()),
            Box::new(RandomTree::new(1, 1, 2, 5, 5, 5, 5, 3, 0.15).unwrap()),
            Box::new(Stagger::new(1, 1, true).unwrap()),
            Box::new(Sine::new(1, 1, false, true).unwrap()),
            Box::new(Mixed::new(1, 1, true).unwrap()),
        ]
    }

    #[test]
    fn restart_reproduces_and_take_matches_next_into() {
        for mut g in all() {
            let nf = g.n_features();
            let h = g.header();
            assert_eq!(h.feature_names.len(), nf);
            assert_eq!(h.categories.len(), nf);
            let (x, y) = g.take(500);
            g.restart();
            let mut row = vec![0.0; nf];
            for i in 0..500 {
                let t = g.next_into(&mut row);
                assert_eq!(t.to_bits(), y[i].to_bits(), "{}", h.relation);
                assert_eq!(&row[..], &x[i * nf..(i + 1) * nf]);
            }
            // Values are valid for the schema.
            for (f, cats) in h.categories.iter().enumerate() {
                for r in 0..500 {
                    let v = x[r * nf + f];
                    assert!(v.is_finite());
                    if !cats.is_empty() {
                        assert!(v >= 0.0 && (v as usize) < cats.len() && v.fract() == 0.0);
                    }
                }
            }
            if let Some(c) = &h.class_names {
                assert!(y.iter().all(|&t| t >= 0.0 && (t as usize) < c.len()));
            }
        }
    }

    #[test]
    fn sea_rule_and_noise_rate() {
        let mut g = Sea::new(3, 1, false, 10.0).unwrap();
        let (x, y) = g.take(100_000);
        let wrong = (0..100_000).filter(|&i| ((x[3 * i] + x[3 * i + 1] > 8.0) as u32 as f64) != y[i]).count();
        // 10% noise: sd of the rate over 1e5 draws is 0.00095.
        assert!((wrong as f64 / 1e5 - 0.10).abs() < 0.005, "{wrong}");
        let mut g = Sea::new(3, 1, true, 0.0).unwrap();
        let (_, y) = g.take(10);
        assert_eq!(y, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn agrawal_without_perturbation_follows_its_function() {
        for f in 1..=10 {
            let mut g = Agrawal::new(f as u64, f, 0.0, false).unwrap();
            let (x, y) = g.take(2000);
            for i in 0..2000 {
                let row = &x[9 * i..9 * i + 9];
                assert_eq!(y[i] == 0.0, agrawal_function(f, row));
                assert!(row[0] >= 20e3 && row[0] <= 150e3);
                assert!(row[2] >= 20.0 && row[2] <= 80.0 && row[2].fract() == 0.0);
                let k = 9.0 - row[5];
                assert!(row[6] >= 0.5 * k * 1e5 && row[6] <= 1.5 * k * 1e5);
            }
        }
    }

    #[test]
    fn hyperplane_drift_moves_weights() {
        let mut g = Hyperplane::new(1, false, 5, 2, 0.01, 0.0, 0.0).unwrap();
        let w0 = g.weights().to_vec();
        g.take(100);
        let w1 = g.weights();
        assert!(((w1[0] - w0[0]).abs() - 1.0).abs() < 1e-9);
        assert_eq!(w1[2], w0[2]);
    }

    #[test]
    fn led_without_noise_shows_the_digit() {
        let mut g = Led::new(2, 0.0, true, None).unwrap();
        let (x, y) = g.take(100);
        for i in 0..100 {
            let seg: Vec<u8> = x[7 * i..7 * i + 7].iter().map(|v| *v as u8).collect();
            assert_eq!(seg, LED_SEGMENTS[y[i] as usize]);
        }
        let mut d = Led::new(2, 0.0, false, Some(7)).unwrap();
        let (x, y) = d.take(100);
        for i in 0..100 {
            let seg: Vec<u8> = x[24 * i + 7..24 * i + 14].iter().map(|v| *v as u8).collect();
            assert_eq!(seg, LED_SEGMENTS[y[i] as usize]);
        }
        assert!(Led::new(1, 0.0, true, Some(1)).is_err());
    }

    #[test]
    fn random_tree_has_leaves_within_bounds() {
        let g = RandomTree::new(1, 7, 3, 2, 3, 4, 5, 3, 0.15).unwrap();
        assert!(g.n_leaves() > 8);
        assert!(RandomTree::new(1, 7, 1, 2, 3, 4, 5, 3, 0.15).is_err());
    }

    #[test]
    fn rbf_drift_keeps_centres_in_the_cube() {
        let mut g = RandomRbf::new(1, 1, 3, 4, 5, Some((5, 0.3))).unwrap();
        g.take(1000);
        assert!(g.centroids.iter().all(|c| c.centre.iter().all(|m| (0.0..=1.0).contains(m))));
    }
}
