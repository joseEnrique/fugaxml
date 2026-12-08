//! Pretrained foundation models for FugaxML.
//!
//! A model is loaded once ([`from_pretrained`]) and then used through
//! capability traits: [`Embedder`] turns an input into a fixed-length vector,
//! [`Forecaster`] samples future values of a series. A model implements only
//! the capabilities it really has; [`FoundationModel::as_embedder`] and
//! [`FoundationModel::as_forecaster`] discover them at run time.
//!
//! No tensor type appears in this API: inputs and outputs are `f64` slices,
//! as in the rest of FugaxML. The tensor backend (Candle) is an
//! implementation detail of each model module.
//!
//! Concurrency: models are `Send + Sync`. Calls on one model are serialised
//! by an internal lock, so sharing a model between threads is safe but not
//! parallel; load one model per thread for parallel inference.

pub mod chronos;
pub mod registry;
pub mod transfer;

pub use registry::{from_pretrained, LoadOptions, ModelFiles};
pub use transfer::{TransferClassifier, TransferRegressor};

#[derive(Debug)]
pub enum Error {
    /// The model source could not be read or downloaded.
    Io(String),
    /// `config.json` is missing a field or names an unsupported architecture.
    Config(String),
    /// The weights do not match the expected SHA-256.
    Integrity { expected: String, got: String },
    /// The input cannot be used (empty, non-finite, wrong length).
    Input(String),
    /// Failure inside the tensor backend.
    Backend(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(m) => write!(f, "model source: {m}"),
            Error::Config(m) => write!(f, "model configuration: {m}"),
            Error::Integrity { expected, got } => {
                write!(f, "weights SHA-256 mismatch: expected {expected}, got {got}")
            }
            Error::Input(m) => write!(f, "invalid input: {m}"),
            Error::Backend(m) => write!(f, "tensor backend: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<candle_core::Error> for Error {
    fn from(e: candle_core::Error) -> Self {
        Error::Backend(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// What is known about a loaded model.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelInfo {
    /// Hub id (`owner/name`) or the local directory it was loaded from.
    pub id: String,
    /// Hub revision (commit hash or branch); `None` for a local directory.
    pub revision: Option<String>,
    pub architecture: &'static str,
    /// SPDX licence of the weights when it is known, otherwise `None`:
    /// check the model card before redistributing.
    pub license: Option<String>,
    /// SHA-256 of `model.safetensors` as loaded.
    pub sha256: String,
    pub n_parameters: usize,
    pub embedding_dim: usize,
    /// Longest input the model reads; longer inputs keep their last values.
    pub context_length: usize,
    /// Longest forecast in one call; 0 if the model does not forecast.
    pub prediction_length: usize,
    pub backend: &'static str,
    pub device: &'static str,
}

pub trait FoundationModel: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn as_embedder(&self) -> Option<&dyn Embedder> {
        None
    }
    fn as_forecaster(&self) -> Option<&dyn Forecaster> {
        None
    }
}

/// Maps an input to a fixed-length vector. Deterministic: the same input
/// always gives the same vector.
pub trait Embedder: FoundationModel {
    fn embedding_dim(&self) -> usize;
    /// Writes the embedding of `x` into `out` (`out.len() == embedding_dim()`).
    fn embed_into(&self, x: &[f64], out: &mut [f64]) -> Result<()>;

    fn embed(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.embedding_dim()];
        self.embed_into(x, &mut out)?;
        Ok(out)
    }
}

/// Sample paths of the future of a series, row-major `n_samples x horizon`.
#[derive(Debug, Clone)]
pub struct Forecast {
    pub horizon: usize,
    pub samples: Vec<f64>,
}

impl Forecast {
    pub fn n_samples(&self) -> usize {
        self.samples.len() / self.horizon.max(1)
    }

    /// Per-step quantile across the sample paths (`q` in `0..=1`, linear
    /// interpolation); `quantile(0.5)` is the usual point forecast.
    pub fn quantile(&self, q: f64) -> Vec<f64> {
        let n = self.n_samples();
        let mut col = vec![0.0; n];
        (0..self.horizon)
            .map(|t| {
                for (s, c) in col.iter_mut().enumerate() {
                    *c = self.samples[s * self.horizon + t];
                }
                col.sort_by(f64::total_cmp);
                let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
                let (lo, frac) = (pos.floor() as usize, pos.fract());
                col[lo] + frac * (col[(lo + 1).min(n - 1)] - col[lo])
            })
            .collect()
    }
}

pub trait Forecaster: FoundationModel {
    /// Samples `n_samples` futures of length `horizon` given only `context`
    /// (past values, oldest first). The model never sees anything else, so no
    /// future value can leak. Deterministic for a given `seed`.
    fn forecast(&self, context: &[f64], horizon: usize, n_samples: usize, seed: u64) -> Result<Forecast>;
}
