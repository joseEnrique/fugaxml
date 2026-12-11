//! Chronos-T5 token embeddings on a GPU, from Rust, behind a C interface
//! that `bench_gpu_rust.py` loads with ctypes. Feature `candle`: Candle with
//! CUDA (all Rust above the CUDA libraries). Feature `tch`: libtorch through
//! tch, running the encoder exported as TorchScript. Both tokenize in Rust.
use std::ffi::{c_char, CStr};

type Failure = Box<dyn std::error::Error>;

pub struct Model {
    boundaries: Vec<f32>,
    special: i64,
    last: i64,
    eos: i64,
    inner: backend::Inner,
}

impl Model {
    /// The Chronos tokenizer: values over their mean absolute value, binned; then the end marker.
    fn tokenize(&self, x: &[f64], width: usize) -> Vec<i64> {
        let mut ids = Vec::with_capacity(x.len() + x.len() / width);
        for row in x.chunks(width) {
            let mean_abs = row.iter().map(|v| v.abs()).sum::<f64>() / width as f64;
            let scale = if mean_abs > 0.0 { mean_abs } else { 1.0 };
            ids.extend(row.iter().map(|&v| {
                let scaled = (v / scale) as f32;
                (self.boundaries.partition_point(|&b| b <= scaled) as i64 + self.special).min(self.last)
            }));
            ids.push(self.eos);
        }
        ids
    }
}

#[cfg(feature = "candle")]
mod backend {
    use super::Failure;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarBuilder;
    use candle_transformers::models::t5;

    pub struct Inner(t5::T5ForConditionalGeneration, Device);

    /// `config`: config.json of the model; `weights`: model.safetensors.
    pub fn load(config: &str, weights: &str, cuda: bool) -> Result<Inner, Failure> {
        let device = if cuda { Device::new_cuda(0)? } else { Device::Cpu };
        let cfg: t5::Config = serde_json::from_str(&std::fs::read_to_string(config)?)?;
        let tensors = candle_core::safetensors::load(weights, &device)?;
        Ok(Inner(t5::T5ForConditionalGeneration::load(VarBuilder::from_tensors(tensors, DType::F32, &device), &cfg)?, device))
    }

    pub fn embed(inner: &mut Inner, ids: Vec<i64>, rows: usize, out: &mut [f32]) -> Result<usize, Failure> {
        let ids: Vec<u32> = ids.into_iter().map(|v| v as u32).collect();
        let columns = ids.len() / rows;
        let states = inner.0.encode(&Tensor::from_vec(ids, (rows, columns), &inner.1)?)?;
        let values = states.flatten_all()?.to_vec1::<f32>()?; // copies to the host, so the GPU work is finished
        if values.len() > out.len() {
            return Err(format!("{} values do not fit in {}", values.len(), out.len()).into());
        }
        out[..values.len()].copy_from_slice(&values);
        Ok(values.len())
    }
}

#[cfg(feature = "tch")]
mod backend {
    use super::Failure;
    use tch::{CModule, Device, Kind, Tensor};

    pub struct Inner(CModule, Device);

    /// `weights`: the encoder exported with torch.jit.trace; `config` is not used.
    pub fn load(_config: &str, weights: &str, cuda: bool) -> Result<Inner, Failure> {
        let device = if cuda { Device::Cuda(0) } else { Device::Cpu };
        let mut module = CModule::load_on_device(weights, device)?;
        module.set_eval();
        Ok(Inner(module, device))
    }

    pub fn embed(inner: &mut Inner, ids: Vec<i64>, rows: usize, out: &mut [f32]) -> Result<usize, Failure> {
        let ids = Tensor::from_slice(&ids).view([rows as i64, -1]).to_device(inner.1);
        let states = tch::no_grad(|| inner.0.forward_ts(&[ids]))?.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1);
        let n = states.numel();
        if n > out.len() {
            return Err(format!("{n} values do not fit in {}", out.len()).into());
        }
        states.copy_data(&mut out[..n], n); // on the host, so the GPU work is finished
        Ok(n)
    }
}

/// Loads the model. `boundaries`, `special`, `n_tokens` and `eos` are the tokenizer's. Null on failure.
///
/// # Safety
/// The pointers must be valid C strings and an array of `n_boundaries` floats.
#[no_mangle]
pub unsafe extern "C" fn load(config: *const c_char, weights: *const c_char, cuda: i32, boundaries: *const f32, n_boundaries: usize, special: i64, n_tokens: i64, eos: i64) -> *mut Model {
    let text = |p| CStr::from_ptr(p).to_string_lossy().into_owned();
    match backend::load(&text(config), &text(weights), cuda != 0) {
        Ok(inner) => Box::into_raw(Box::new(Model { boundaries: std::slice::from_raw_parts(boundaries, n_boundaries).to_vec(), special, last: n_tokens - 1, eos, inner })),
        Err(e) => {
            eprintln!("load: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Embeds `rows` windows of `width` values; writes `rows * (width + 1) * d` floats to `out`. Returns how many, or -1.
///
/// # Safety
/// `model` comes from `load`; `x` holds `rows * width` values and `out` has room for `capacity` floats.
#[no_mangle]
pub unsafe extern "C" fn embed(model: *mut Model, x: *const f64, rows: usize, width: usize, out: *mut f32, capacity: usize) -> i64 {
    let model = &mut *model;
    let ids = model.tokenize(std::slice::from_raw_parts(x, rows * width), width);
    match backend::embed(&mut model.inner, ids, rows, std::slice::from_raw_parts_mut(out, capacity)) {
        Ok(n) => n as i64,
        Err(e) => {
            eprintln!("embed: {e}");
            -1
        }
    }
}
