//! Chronos-T5 (Ansari et al., 2024): a T5 encoder-decoder over a vocabulary
//! of quantised values. A series is divided by its mean absolute value, each
//! value becomes the token of its bin, and the decoder samples future tokens.
//! The tokeniser follows `MeanScaleUniformBins` of the reference package
//! `chronos-forecasting`; the network is Candle's T5.

use crate::registry::ModelFiles;
use crate::{Embedder, Error, Forecast, Forecaster, FoundationModel, ModelInfo, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::t5;
use fugaxml::rng::Rng;
use std::sync::Mutex;

pub const ARCHITECTURE: &str = "chronos-t5";

pub fn matches(config: &serde_json::Value) -> bool {
    let c = &config["chronos_config"];
    config["model_type"] == "t5" && c["tokenizer_class"] == "MeanScaleUniformBins" && c["model_type"] == "seq2seq"
}

#[derive(serde::Deserialize)]
struct Limits {
    low_limit: f32,
    high_limit: f32,
}

#[derive(serde::Deserialize)]
struct Config {
    tokenizer_kwargs: Limits,
    n_tokens: usize,
    n_special_tokens: usize,
    eos_token_id: u32,
    use_eos_token: bool,
    context_length: usize,
    prediction_length: usize,
    temperature: f32,
    top_k: usize,
    top_p: f64,
}

pub struct Chronos {
    info: ModelInfo,
    cfg: Config,
    start_token: u32,
    logit_scale: f32,
    /// Value of each bin, in units of the series scale.
    centers: Vec<f32>,
    boundaries: Vec<f32>,
    // The decoder keeps a key-value cache between steps, so calls are serialised.
    model: Mutex<t5::T5ForConditionalGeneration>,
}

impl Chronos {
    pub fn load(files: ModelFiles) -> Result<Self> {
        let bad = |e: serde_json::Error| Error::Config(format!("{}: {e}", files.id));
        let cfg: Config = serde_json::from_value(files.config["chronos_config"].clone()).map_err(bad)?;
        let t5_cfg: t5::Config = serde_json::from_value(files.config.clone()).map_err(bad)?;
        if cfg.top_p != 1.0 || cfg.n_tokens != t5_cfg.vocab_size || cfg.n_tokens < cfg.n_special_tokens + 3 {
            return Err(Error::Config(format!("{}: unsupported chronos_config (top_p must be 1, n_tokens must equal vocab_size)", files.id)));
        }
        let device = Device::Cpu;
        let tensors = candle_core::safetensors::load_buffer(&files.weights, &device)?;
        let n_parameters = tensors.values().map(|t| t.elem_count()).sum();
        let model = t5::T5ForConditionalGeneration::load(VarBuilder::from_tensors(tensors, DType::F32, &device), &t5_cfg)?;

        // Same arithmetic as torch.linspace, so the bins match the reference bit for bit.
        let n = cfg.n_tokens - cfg.n_special_tokens - 1;
        let Limits { low_limit: lo, high_limit: hi } = cfg.tokenizer_kwargs;
        let step = (hi - lo) / (n - 1) as f32;
        let centers: Vec<f32> =
            (0..n).map(|i| if i < n / 2 { lo + i as f32 * step } else { hi - (n - 1 - i) as f32 * step }).collect();
        let mut boundaries = vec![-1e20f32];
        boundaries.extend(centers.windows(2).map(|w| (w[0] + w[1]) / 2.0));
        boundaries.push(1e20);

        Ok(Self {
            info: ModelInfo {
                id: files.id,
                revision: files.revision,
                architecture: ARCHITECTURE,
                license: files.license,
                sha256: files.sha256,
                n_parameters,
                embedding_dim: t5_cfg.d_model,
                context_length: cfg.context_length,
                prediction_length: cfg.prediction_length,
                backend: "candle",
                device: "cpu",
            },
            // Candle 0.11 multiplies tied-embedding logits by sqrt(d_model) where T5
            // divides by it. Harmless for an argmax, wrong for sampling; undone here
            // (the tests against the reference fail if Candle changes this).
            logit_scale: if t5_cfg.tie_word_embeddings { 1.0 / t5_cfg.d_model as f32 } else { 1.0 },
            start_token: t5_cfg.decoder_start_token_id.unwrap_or(t5_cfg.pad_token_id) as u32,
            cfg,
            centers,
            boundaries,
            model: Mutex::new(model),
        })
    }

    /// Token ids of the last `context_length` values (plus the end marker)
    /// and the scale they were divided by.
    pub fn tokenize(&self, context: &[f64]) -> Result<(Vec<u32>, f64)> {
        let context = &context[context.len().saturating_sub(self.cfg.context_length)..];
        if context.is_empty() {
            return Err(Error::Input("empty series".into()));
        }
        // Candle's T5 takes no attention mask, so missing values cannot be masked out.
        if context.iter().any(|v| !v.is_finite()) {
            return Err(Error::Input("series has NaN or infinite values; impute them first".into()));
        }
        let mean_abs = context.iter().map(|v| v.abs()).sum::<f64>() / context.len() as f64;
        let scale = if mean_abs > 0.0 { mean_abs } else { 1.0 };
        let last = (self.cfg.n_tokens - 1) as u32;
        let mut ids: Vec<u32> = context
            .iter()
            .map(|&v| {
                let scaled = (v / scale) as f32;
                let bin = self.boundaries.partition_point(|&b| b <= scaled) + self.cfg.n_special_tokens;
                (bin as u32).min(last)
            })
            .collect();
        if self.cfg.use_eos_token {
            ids.push(self.cfg.eos_token_id);
        }
        Ok((ids, scale))
    }

    fn value(&self, token: u32, scale: f64) -> f64 {
        let i = (token as usize).saturating_sub(self.cfg.n_special_tokens + 1).min(self.centers.len() - 1);
        self.centers[i] as f64 * scale
    }

    fn encode(model: &mut t5::T5ForConditionalGeneration, ids: &[u32]) -> Result<Tensor> {
        Ok(model.encode(&Tensor::new(ids, &Device::Cpu)?.unsqueeze(0)?)?)
    }

    /// Encoder output for every token, row-major `tokens x embedding_dim`
    /// (what `ChronosPipeline.embed` returns in the reference package).
    pub fn token_embeddings(&self, context: &[f64]) -> Result<Vec<f64>> {
        let (ids, _) = self.tokenize(context)?;
        let states = Self::encode(&mut self.model.lock().unwrap(), &ids)?;
        Ok(states.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f64::from).collect())
    }

    /// One decoder step for a batch: feeds `tokens` (one per row) and returns
    /// the logits of the next token of each row.
    fn step(&self, model: &mut t5::T5ForConditionalGeneration, tokens: &[u32], states: &Tensor) -> Result<Vec<Vec<f32>>> {
        let input = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(1)?;
        Ok((model.decode(&input, states)? * self.logit_scale as f64)?.to_vec2::<f32>()?)
    }

    /// Logits of the token that follows `prefix` in the forecast. For tests
    /// against the reference implementation.
    #[doc(hidden)]
    pub fn next_token_logits(&self, context: &[f64], prefix: &[u32]) -> Result<Vec<f32>> {
        let (ids, _) = self.tokenize(context)?;
        let mut model = self.model.lock().unwrap();
        model.clear_kv_cache();
        let states = Self::encode(&mut model, &ids)?;
        let mut logits = self.step(&mut model, &[self.start_token], &states)?;
        for &t in prefix {
            logits = self.step(&mut model, &[t], &states)?;
        }
        model.clear_kv_cache();
        Ok(logits.swap_remove(0))
    }
}

/// Samples one token from the `top_k` largest logits (softmax at `temperature`).
fn sample(logits: &[f32], top_k: usize, temperature: f32, rng: &mut Rng, order: &mut Vec<u32>) -> u32 {
    order.clear();
    order.extend(0..logits.len() as u32);
    let desc = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    if top_k > 0 && top_k < order.len() {
        order.select_nth_unstable_by(top_k - 1, desc);
        order.truncate(top_k);
    }
    // Sorted so the draw does not depend on the partition order above.
    order.sort_unstable_by(|a, b| desc(a, b).then(a.cmp(b)));
    let max = logits[order[0] as usize];
    let weight = |t: u32| (((logits[t as usize] - max) / temperature) as f64).exp();
    let mut u = rng.next_f64() * order.iter().map(|&t| weight(t)).sum::<f64>();
    for &t in order.iter() {
        u -= weight(t);
        if u <= 0.0 {
            return t;
        }
    }
    order[0]
}

impl FoundationModel for Chronos {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn as_embedder(&self) -> Option<&dyn Embedder> {
        Some(self)
    }
    fn as_forecaster(&self) -> Option<&dyn Forecaster> {
        Some(self)
    }
}

impl Embedder for Chronos {
    fn embedding_dim(&self) -> usize {
        self.info.embedding_dim
    }

    /// Mean of the encoder output over the tokens. The series is scaled by
    /// its mean absolute value first, so the vector describes the shape of
    /// the window, not its level.
    fn embed_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != self.info.embedding_dim {
            return Err(Error::Input(format!("output has {} values, embedding has {}", out.len(), self.info.embedding_dim)));
        }
        let (ids, _) = self.tokenize(x)?;
        let states = Self::encode(&mut self.model.lock().unwrap(), &ids)?;
        let pooled = states.mean(1)?.flatten_all()?.to_vec1::<f32>()?;
        for (o, v) in out.iter_mut().zip(pooled) {
            *o = v as f64;
        }
        Ok(())
    }
}

impl Forecaster for Chronos {
    fn forecast(&self, context: &[f64], horizon: usize, n_samples: usize, seed: u64) -> Result<Forecast> {
        // shortcut: one decoding pass only; longer horizons need the reference's
        // re-feeding of the median forecast as context.
        if horizon == 0 || horizon > self.cfg.prediction_length || n_samples == 0 {
            return Err(Error::Input(format!("horizon must be 1..={} and n_samples at least 1", self.cfg.prediction_length)));
        }
        let (ids, scale) = self.tokenize(context)?;
        let mut model = self.model.lock().unwrap();
        model.clear_kv_cache();
        let states = Self::encode(&mut model, &ids)?.repeat((n_samples, 1, 1))?;
        let mut rng = Rng::new(seed);
        let mut order = Vec::new();
        let mut tokens = vec![self.start_token; n_samples];
        let mut samples = vec![0.0; n_samples * horizon];
        for t in 0..horizon {
            let logits = self.step(&mut model, &tokens, &states);
            let mut logits = match logits {
                Ok(l) => l,
                Err(e) => {
                    model.clear_kv_cache();
                    return Err(e);
                }
            };
            for (s, row) in logits.iter_mut().enumerate() {
                // The reference forbids ending before the horizon.
                row[self.cfg.eos_token_id as usize] = f32::NEG_INFINITY;
                tokens[s] = sample(row, self.cfg.top_k, self.cfg.temperature, &mut rng, &mut order);
                samples[s * horizon + t] = self.value(tokens[s], scale);
            }
        }
        model.clear_kv_cache();
        Ok(Forecast { horizon, samples })
    }
}
