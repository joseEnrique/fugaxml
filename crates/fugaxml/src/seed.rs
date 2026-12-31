//! SEED drift detector (Huang, Koh, Dobbie & Pears 2014, "Detecting
//! volatility shift in data streams").
//!
//! Written from the published algorithm; the details the paper leaves open
//! were fixed by observing `moa.classifiers.core.driftdetection.
//! SEEDChangeDetector` as a black box (state read through reflection on
//! hand-made streams), not from its source. Those details are:
//!
//! * the window is a list of blocks of `block_size` values; a boundary
//!   between blocks is tested as a cut every time the stream position is a
//!   multiple of `block_size`, scanning from the newest block to the oldest
//!   and stopping at the first cut whose mean difference exceeds the
//!   ADWIN-style bound; everything older than that cut is dropped;
//! * the "variance" is an incremental sum in which the mean already
//!   includes the new value, and a block's share of it is simply the sum of
//!   the increments added while the block was the newest one (merging and
//!   dropping blocks add and subtract those shares);
//! * compression runs when a new block is about to be opened, more than
//!   `compress_term` blocks have been opened since the last compression and
//!   the window has at least two blocks. It walks from the newest block to
//!   the oldest and merges a block into its newer neighbour when their means
//!   differ by less than `epsilon_prime * alpha * k`, `k = 1, 2, ...` being
//!   the position of the pair counted from the newest end ("linear decay").

use crate::drift::{DetectorSnapshot, DriftDetector};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Block {
    count: u64,
    total: f64,
    variance: f64,
}

impl Block {
    #[inline]
    fn mean(&self) -> f64 {
        self.total / self.count as f64
    }
}

/// SEED: ADWIN-like test on block boundaries with compression of
/// homogeneous blocks. It has no warning level.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Seed {
    /// Confidence of the ADWIN-style bound of the cut test, in `(0, 1)`.
    pub delta: f64,
    /// Values per block; cuts are tested every `block_size` values.
    pub block_size: u32,
    /// With `alpha`, sets how close the means of two neighbouring blocks must be to merge them.
    pub epsilon_prime: f64,
    /// Factor of `epsilon_prime` in the merge threshold `epsilon_prime * alpha * k`.
    pub alpha: f64,
    /// Blocks that must be opened after a compression before the next one runs.
    pub compress_term: u32,
    /// Oldest block first.
    blocks: Vec<Block>,
    width: u64,
    total: f64,
    variance: f64,
    /// Blocks opened since the last compression.
    opened: u32,
    elements: u64,
    change: bool,
}

impl Seed {
    /// MOA defaults: 0.05, 32, 0.01, 0.8, 75. MOA only accepts
    /// `block_size` in 32..=256, `epsilon_prime` in 0.0025..=0.01, `alpha`
    /// in 0.2..=0.8 and `compress_term` in 50..=100; wider values are
    /// accepted here but could not be compared with it.
    pub fn new(delta: f64, block_size: u32, epsilon_prime: f64, alpha: f64, compress_term: u32) -> Result<Self> {
        if !(delta > 0.0 && delta < 1.0) {
            return Err(Error::InvalidConfig(format!("delta must be in (0, 1), got {delta}")));
        }
        if block_size == 0 || compress_term == 0 {
            return Err(Error::InvalidConfig("block_size and compress_term must be >= 1".into()));
        }
        for (name, v) in [("epsilon_prime", epsilon_prime), ("alpha", alpha)] {
            if !(v > 0.0 && v.is_finite()) {
                return Err(Error::InvalidConfig(format!("{name} must be > 0, got {v}")));
            }
        }
        Ok(Self {
            delta,
            block_size,
            epsilon_prime,
            alpha,
            compress_term,
            blocks: Vec::new(),
            width: 0,
            total: 0.0,
            variance: 0.0,
            opened: 0,
            elements: 0,
            change: false,
        })
    }

    /// Number of values in the current window.
    pub fn width(&self) -> u64 {
        self.width
    }

    /// Number of blocks in the current window.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Merges homogeneous neighbours, newest pair first, with a tolerance
    /// that grows linearly towards the old end.
    fn compress(&mut self) {
        let step = self.epsilon_prime * self.alpha;
        let mut out: Vec<Block> = Vec::with_capacity(self.blocks.len());
        let mut newer = match self.blocks.pop() {
            Some(b) => b,
            None => return,
        };
        let mut k = 1.0;
        while let Some(older) = self.blocks.pop() {
            if (older.mean() - newer.mean()).abs() < step * k {
                newer = Block {
                    count: older.count + newer.count,
                    total: older.total + newer.total,
                    variance: older.variance + newer.variance,
                };
            } else {
                out.push(newer);
                newer = older;
            }
            k += 1.0;
        }
        out.push(newer);
        out.reverse();
        self.blocks = out;
    }

    fn bound(&self, n0: f64, n1: f64) -> f64 {
        let dd = (2.0 * (n0 + n1).ln() / self.delta).ln();
        let v = self.variance / self.width as f64;
        let m = 1.0 / n0 + 1.0 / n1;
        (2.0 * m * v * dd).sqrt() + 2.0 / 3.0 * dd * m
    }

    /// Tests every block boundary, newest first; drops the blocks older
    /// than the first significant cut.
    fn check(&mut self) -> bool {
        let (mut n1, mut t1) = (0u64, 0.0);
        for i in (1..self.blocks.len()).rev() {
            n1 += self.blocks[i].count;
            t1 += self.blocks[i].total;
            let n0 = self.width - n1;
            let t0 = self.total - t1;
            let diff = t1 / n1 as f64 - t0 / n0 as f64;
            if diff.abs() > self.bound(n0 as f64, n1 as f64) {
                for b in self.blocks.drain(..i) {
                    self.width -= b.count;
                    self.total -= b.total;
                    self.variance -= b.variance;
                }
                return true;
            }
        }
        false
    }
}

impl Default for Seed {
    fn default() -> Self {
        Self::new(0.05, 32, 0.01, 0.8, 75).expect("valid defaults")
    }
}

impl DriftDetector for Seed {
    fn update(&mut self, value: f64) -> bool {
        self.change = false;
        let open = match self.blocks.last() {
            None => true,
            Some(tail) => tail.count >= self.block_size as u64,
        };
        if open {
            if !self.blocks.is_empty() {
                if self.opened > self.compress_term && self.blocks.len() >= 2 {
                    self.compress();
                    self.opened = 0;
                }
                self.opened += 1;
            }
            self.blocks.push(Block { count: 0, total: 0.0, variance: 0.0 });
        }
        self.width += 1;
        self.total += value;
        let tail = self.blocks.last_mut().expect("a block was just ensured");
        tail.count += 1;
        tail.total += value;
        if self.width > 1 {
            let before = (self.width - 1) as f64;
            let d = value - self.total / before;
            let inc = before * d * d / self.width as f64;
            self.variance += inc;
            tail.variance += inc;
        }
        self.elements += 1;
        if self.elements % self.block_size as u64 == 0 {
            self.change = self.check();
        }
        self.change
    }

    fn drift_detected(&self) -> bool {
        self.change
    }

    /// Mean of the current window (MOA's detector leaves its estimation at 0).
    fn estimation(&self) -> f64 {
        if self.width == 0 {
            0.0
        } else {
            self.total / self.width as f64
        }
    }

    fn reset(&mut self) {
        self.blocks.clear();
        self.width = 0;
        self.total = 0.0;
        self.variance = 0.0;
        self.opened = 0;
        self.elements = 0;
        self.change = false;
    }

    fn fresh(&self) -> Box<dyn DriftDetector> {
        let mut d = self.clone();
        DriftDetector::reset(&mut d);
        Box::new(d)
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.blocks.capacity() * std::mem::size_of::<Block>()
    }

    fn snapshot(&self) -> Option<DetectorSnapshot> {
        Some(DetectorSnapshot::Seed(self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn stream(seed: u64, segments: &[(usize, f64)]) -> Vec<f64> {
        let mut r = Rng::new(seed);
        segments.iter().flat_map(|&(n, p)| (0..n).map(move |_| p)).map(|p| (r.next_f64() < p) as u8 as f64).collect()
    }

    #[test]
    fn detects_changes_at_block_boundaries_and_shrinks() {
        let s = stream(1, &[(3000, 0.1), (3000, 0.6), (3000, 0.1)]);
        let mut d = Seed::default();
        let hits: Vec<usize> = s.iter().enumerate().filter_map(|(i, v)| d.update(*v).then_some(i + 1)).collect();
        assert!(hits.iter().any(|&i| (3000..3300).contains(&i)), "{hits:?}");
        assert!(hits.iter().any(|&i| (6000..6300).contains(&i)), "{hits:?}");
        assert!(hits.iter().all(|i| i % 32 == 0));
        assert!(d.width() < 3200 && (d.estimation() - 0.1).abs() < 0.05);
    }

    #[test]
    fn compression_bounds_the_number_of_blocks() {
        // A constant stream: every block has the same mean, so each
        // compression merges everything older than the newest block.
        let mut d = Seed::default();
        for _ in 0..100_000 {
            assert!(!d.update(1.0));
        }
        assert_eq!(d.width(), 100_000);
        assert!(d.n_blocks() <= 78, "{}", d.n_blocks());
    }

    #[test]
    fn reset_and_invalid_parameters() {
        let s = stream(2, &[(2000, 0.2), (2000, 0.7)]);
        let mut d = Seed::new(0.01, 64, 0.005, 0.5, 60).unwrap();
        let a: Vec<bool> = s.iter().map(|v| d.update(*v)).collect();
        d.reset();
        let b: Vec<bool> = s.iter().map(|v| d.update(*v)).collect();
        assert_eq!(a, b);
        assert!(a.iter().any(|x| *x));
        assert!(Seed::new(0.0, 32, 0.01, 0.8, 75).is_err());
        assert!(Seed::new(0.05, 0, 0.01, 0.8, 75).is_err());
        assert!(Seed::new(0.05, 32, -1.0, 0.8, 75).is_err());
    }
}
