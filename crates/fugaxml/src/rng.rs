//! Small, dependency-free, reproducible PRNG (xoshiro256++ seeded with SplitMix64).
//!
//! Every stochastic component owns its own `Rng`, so results depend only on
//! the configuration and never on thread scheduling.

/// Pseudo-random generator (xoshiro256++). The same seed gives the same sequence.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Rng {
    s: [u64; 4],
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// A generator whose state is expanded from `seed` with SplitMix64.
    pub fn new(seed: u64) -> Self {
        let mut st = seed;
        let s = [splitmix64(&mut st), splitmix64(&mut st), splitmix64(&mut st), splitmix64(&mut st)];
        Self { s }
    }

    /// Derives an independent generator for component `stream` of a parent seed.
    pub fn derive(seed: u64, stream: u64) -> Self {
        let mut st = seed ^ stream.wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(23);
        let mixed = splitmix64(&mut st) ^ stream;
        Self::new(mixed)
    }

    /// Next 64 uniformly random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in `0..n` (`n > 0`), unbiased (Lemire's method).
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        let mut x = self.next_u64() as u32;
        let mut m = (x as u64) * (n as u64);
        let mut l = m as u32;
        if l < n {
            let t = n.wrapping_neg() % n;
            while l < t {
                x = self.next_u64() as u32;
                m = (x as u64) * (n as u64);
                l = m as u32;
            }
        }
        (m >> 32) as u32
    }

    /// Standard normal deviate (Box–Muller; one value per call).
    pub fn gaussian(&mut self) -> f64 {
        let u1 = 1.0 - self.next_f64(); // (0, 1]
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Poisson deviate. Same algorithm as MOA's `MiscUtils.poisson`:
    /// CDF inversion with a single uniform for `lambda < 100`, normal
    /// approximation otherwise.
    #[inline]
    pub fn poisson(&mut self, lambda: f64) -> u32 {
        if lambda < 100.0 {
            let mut product = 1.0;
            let mut sum = 1.0;
            let threshold = self.next_f64() * lambda.exp();
            let mut i = 1u32;
            let max = 100u32.max(10 * lambda.ceil() as u32);
            while i < max && sum <= threshold {
                product *= lambda / i as f64;
                sum += product;
                i += 1;
            }
            return i - 1;
        }
        let x = lambda + lambda.sqrt() * self.gaussian();
        if x < 0.0 {
            0
        } else {
            x.floor() as u32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproducible_and_distinct_streams() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let mut c = Rng::derive(7, 1);
        let va: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let vb: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let vc: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(va, vb);
        assert_ne!(va, vc);
    }

    #[test]
    fn uniform_and_below_ranges() {
        let mut r = Rng::new(1);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            let u = r.next_f64();
            assert!((0.0..1.0).contains(&u));
            counts[r.below(7) as usize] += 1;
        }
        // Each bucket expects 10_000 with sd ~ 93; 6 sd tolerance.
        for c in counts {
            assert!((c as i64 - 10_000).abs() < 560, "{counts:?}");
        }
    }

    #[test]
    fn poisson_moments() {
        // Mean and variance of Poisson(lambda) are both lambda. With n = 200k
        // the standard error of the mean is sqrt(lambda / n) < 0.006 for
        // lambda <= 6; we allow ~6 standard errors, and 5% on the variance.
        for (seed, lambda) in [(1u64, 1.0f64), (2, 6.0), (3, 0.5), (4, 150.0)] {
            let mut r = Rng::new(seed);
            let n = 200_000;
            let (mut s, mut s2) = (0.0, 0.0);
            for _ in 0..n {
                let k = r.poisson(lambda) as f64;
                s += k;
                s2 += k * k;
            }
            let mean = s / n as f64;
            let var = s2 / n as f64 - mean * mean;
            let tol = 6.0 * (lambda / n as f64).sqrt() + if lambda >= 100.0 { 0.6 } else { 0.0 };
            assert!((mean - lambda).abs() < tol, "lambda={lambda} mean={mean}");
            assert!((var - lambda).abs() < 0.05 * lambda + 0.01, "lambda={lambda} var={var}");
        }
    }
}
