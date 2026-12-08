//! Python bindings of `fugaxml-foundation` (Cargo feature `foundation`).
//! Arrays are borrowed without copying and the GIL is released while the
//! model runs, as in the rest of the bindings.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use fugaxml_foundation as fnd;

fn to_py_err(e: fnd::Error) -> PyErr {
    match e {
        fnd::Error::Io(_) => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// `(url, destination)` of the files of a Hub model that are not cached yet.
#[pyfunction]
#[pyo3(signature = (source, revision=None, cache_dir=None))]
pub fn foundation_missing_files(
    source: &str,
    revision: Option<String>,
    cache_dir: Option<std::path::PathBuf>,
) -> PyResult<Vec<(String, std::path::PathBuf)>> {
    let options = fnd::LoadOptions { revision, cache_dir, ..Default::default() };
    fnd::registry::missing_files(source, &options).map_err(to_py_err)
}

#[pyclass(name = "FoundationModel", module = "fugaxml._core", frozen)]
pub struct PyFoundationModel {
    model: Box<dyn fnd::FoundationModel>,
}

#[pymethods]
impl PyFoundationModel {
    #[staticmethod]
    #[pyo3(signature = (source, revision=None, sha256=None, cache_dir=None, offline=false))]
    fn from_pretrained(
        py: Python<'_>,
        source: &str,
        revision: Option<String>,
        sha256: Option<String>,
        cache_dir: Option<std::path::PathBuf>,
        offline: bool,
    ) -> PyResult<Self> {
        let options = fnd::LoadOptions { revision, sha256, cache_dir, offline };
        let model = py.detach(|| fnd::from_pretrained(source, &options)).map_err(to_py_err)?;
        Ok(Self { model })
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let i = self.model.info();
        let d = PyDict::new(py);
        d.set_item("id", &i.id)?;
        d.set_item("revision", &i.revision)?;
        d.set_item("architecture", i.architecture)?;
        d.set_item("license", &i.license)?;
        d.set_item("sha256", &i.sha256)?;
        d.set_item("n_parameters", i.n_parameters)?;
        d.set_item("embedding_dim", i.embedding_dim)?;
        d.set_item("context_length", i.context_length)?;
        d.set_item("prediction_length", i.prediction_length)?;
        d.set_item("backend", i.backend)?;
        d.set_item("device", i.device)?;
        let mut capabilities = Vec::new();
        if self.model.as_embedder().is_some() {
            capabilities.push("embedding");
        }
        if self.model.as_forecaster().is_some() {
            capabilities.push("forecasting");
        }
        d.set_item("capabilities", capabilities)?;
        Ok(d)
    }

    /// One embedding per row of `x` (float64, 2-D, C-contiguous).
    fn embed<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let embedder = self.model.as_embedder().ok_or_else(|| PyValueError::new_err("this model does not produce embeddings"))?;
        let (rows, width, dim) = (x.shape()[0], x.shape()[1], embedder.embedding_dim());
        let xs = x.as_slice()?;
        let mut out = vec![0.0; rows * dim];
        py.detach(|| {
            for (r, o) in out.chunks_exact_mut(dim).enumerate() {
                embedder.embed_into(&xs[r * width..(r + 1) * width], o).map_err(|e| (r, e))?;
            }
            Ok(())
        })
        .map_err(|(r, e): (usize, fnd::Error)| PyValueError::new_err(format!("row {r}: {e}")))?;
        Ok(Array2::from_shape_vec((rows, dim), out).expect("shape matches").into_pyarray(py))
    }

    /// Sample paths `(n_samples, horizon)` of the future of `context`.
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        context: PyReadonlyArray1<'py, f64>,
        horizon: usize,
        n_samples: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let forecaster = self.model.as_forecaster().ok_or_else(|| PyValueError::new_err("this model does not forecast"))?;
        let context = context.as_slice()?;
        let f = py.detach(|| forecaster.forecast(context, horizon, n_samples, seed)).map_err(to_py_err)?;
        Ok(Array2::from_shape_vec((n_samples, horizon), f.samples).expect("shape matches").into_pyarray(py))
    }
}
