//! Python bindings (PyO3 + rust-numpy).
//!
//! Array arguments are borrowed from NumPy without copying. For that to be
//! sound and fast the bindings require, and check, on every call:
//! * `X`: `numpy.ndarray`, dtype `float64`, 2-D, C-contiguous;
//! * `y`: 1-D integer array (`uint32` is used as is; other integer dtypes
//!   are range-checked and converted once per call);
//! * shapes consistent with the model's schema, labels in range,
//!   categorical values valid.
//!
//! Buffers are held through rust-numpy's read-only borrow guards for the
//! whole call, so NumPy cannot resize or free them (and other bindings using
//! the same borrow checker cannot write to them) while the GIL is released.
//! All loops over rows run in Rust with the GIL released; no Python object is
//! created per sample.

use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

#[cfg(feature = "foundation")]
mod foundation;

use fugaxml as rs;
use fugaxml::DriftDetector as _;
use fugaxml::Persist as _;

/// Import path of the native module (used by pickle support).
const NATIVE_MODULE: &str = "fugaxml._core";

fn to_py_err(e: rs::Error) -> PyErr {
    match e {
        rs::Error::Io(_) => pyo3::exceptions::PyOSError::new_err(e.to_string()),
        rs::Error::Format(_) => pyo3::exceptions::PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// Builds a schema from `n_features`, `n_classes` and an optional list with
/// one entry per feature: 0 for numeric, cardinality for categorical.
fn make_schema(n_features: usize, n_classes: usize, categorical: Option<Vec<u32>>) -> PyResult<Arc<rs::Schema>> {
    let kinds = match categorical {
        None => vec![rs::FeatureKind::Numeric; n_features],
        Some(c) => {
            if c.len() != n_features {
                return Err(PyValueError::new_err(format!(
                    "categorical must have one entry per feature ({n_features}), got {}",
                    c.len()
                )));
            }
            c.into_iter().map(|v| if v == 0 { rs::FeatureKind::Numeric } else { rs::FeatureKind::Categorical(v) }).collect()
        }
    };
    rs::Schema::new(kinds, n_classes).map(Arc::new).map_err(to_py_err)
}

/// Borrows `X` as a C-contiguous float64 matrix with `n_features` columns.
fn borrow_x<'py>(x: &Bound<'py, PyAny>, n_features: usize) -> PyResult<PyReadonlyArray2<'py, f64>> {
    let arr = x.cast::<PyArray2<f64>>().map_err(|_| {
        PyTypeError::new_err(
            "X must be a 2-D numpy.ndarray with dtype float64 (use np.ascontiguousarray(X, dtype=np.float64))",
        )
    })?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "X must be C-contiguous (use np.ascontiguousarray(X)); slices with steps and Fortran-ordered arrays are not accepted",
        ));
    }
    if arr.shape()[1] != n_features {
        return Err(PyValueError::new_err(format!("X has {} columns, the model expects {n_features}", arr.shape()[1])));
    }
    arr.try_readonly().map_err(|e| PyValueError::new_err(format!("X is mutably borrowed elsewhere: {e}")))
}

/// Borrows one sample as a contiguous float64 vector of length `n_features`.
fn borrow_row<'py>(x: &Bound<'py, PyAny>, n_features: usize) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let arr = x
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyTypeError::new_err("x must be a 1-D numpy.ndarray with dtype float64"))?;
    if !arr.is_contiguous() {
        return Err(PyValueError::new_err("x must be contiguous (use np.ascontiguousarray(x))"));
    }
    if arr.len() != n_features {
        return Err(PyValueError::new_err(format!("x has {} values, the model expects {n_features}", arr.len())));
    }
    arr.try_readonly().map_err(|e| PyValueError::new_err(format!("x is mutably borrowed elsewhere: {e}")))
}

/// Labels as `u32`: borrowed when `y` is already a contiguous uint32 array,
/// otherwise converted (with range checks) from any integer dtype.
enum Labels<'py> {
    Borrowed(PyReadonlyArray1<'py, u32>),
    Owned(Vec<u32>),
}

impl Labels<'_> {
    fn as_slice(&self) -> &[u32] {
        match self {
            Labels::Borrowed(a) => a.as_slice().expect("contiguity was checked"),
            Labels::Owned(v) => v,
        }
    }
}

fn borrow_y<'py>(y: &Bound<'py, PyAny>, n_rows: usize) -> PyResult<Labels<'py>> {
    let labels = if let Ok(a) = y.cast::<PyArray1<u32>>() {
        if a.is_contiguous() {
            Labels::Borrowed(a.try_readonly().map_err(|e| PyValueError::new_err(format!("y is mutably borrowed elsewhere: {e}")))?)
        } else {
            Labels::Owned(a.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?.as_array().iter().copied().collect())
        }
    } else {
        macro_rules! convert {
            ($($t:ty),*) => {{
                let mut out: Option<Vec<u32>> = None;
                $(
                    if out.is_none() {
                        if let Ok(a) = y.cast::<PyArray1<$t>>() {
                            let ro = a.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?;
                            let mut v = Vec::with_capacity(ro.len());
                            for (i, &val) in ro.as_array().iter().enumerate() {
                                v.push(u32::try_from(val).map_err(|_| {
                                    PyValueError::new_err(format!("label {val} at index {i} is not a valid class index"))
                                })?);
                            }
                            out = Some(v);
                        }
                    }
                )*
                out
            }};
        }
        match convert!(i64, i32, u64, u8, i8, u16, i16) {
            Some(v) => Labels::Owned(v),
            None => return Err(PyTypeError::new_err("y must be a 1-D numpy.ndarray with an integer dtype")),
        }
    };
    if labels.as_slice().len() != n_rows {
        return Err(PyValueError::new_err(format!("X has {n_rows} rows but y has {} labels", labels.as_slice().len())));
    }
    Ok(labels)
}

fn borrow_weights<'py>(w: Option<&Bound<'py, PyAny>>, n_rows: usize) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    let Some(w) = w else { return Ok(None) };
    let arr = w
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyTypeError::new_err("sample_weight must be a 1-D numpy.ndarray with dtype float64"))?;
    if !arr.is_contiguous() {
        return Err(PyValueError::new_err("sample_weight must be contiguous"));
    }
    if arr.len() != n_rows {
        return Err(PyValueError::new_err(format!("X has {n_rows} rows but sample_weight has {} values", arr.len())));
    }
    Ok(Some(arr.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?))
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/// Base learners accepted by `OzaBag`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Base {
    Nb(rs::NaiveBayes),
    Ht(rs::HoeffdingTree),
}

impl rs::Classifier for Base {
    fn schema(&self) -> &rs::Schema {
        match self {
            Base::Nb(m) => m.schema(),
            Base::Ht(m) => m.schema(),
        }
    }
    fn learn(&mut self, x: &[f64], y: usize, w: f64) {
        match self {
            Base::Nb(m) => m.learn(x, y, w),
            Base::Ht(m) => m.learn(x, y, w),
        }
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        match self {
            Base::Nb(m) => m.votes_into(x, out),
            Base::Ht(m) => m.votes_into(x, out),
        }
    }
    fn test_then_train(&mut self, x: &[f64], y: usize, w: f64, out: &mut [f64]) -> bool {
        match self {
            Base::Nb(m) => m.test_then_train(x, y, w, out),
            Base::Ht(m) => m.test_then_train(x, y, w, out),
        }
    }
    fn reset(&mut self) {
        match self {
            Base::Nb(m) => m.reset(),
            Base::Ht(m) => m.reset(),
        }
    }
    fn model_bytes(&self) -> usize {
        match self {
            Base::Nb(m) => m.model_bytes(),
            Base::Ht(m) => m.model_bytes(),
        }
    }
}

impl rs::Persist for Base {
    fn kind() -> String {
        "py_base".into()
    }
}

enum Inner {
    Nb(rs::NaiveBayes),
    Ht(rs::HoeffdingTree),
    Bag(rs::OzaBag<Base>),
    Arf(rs::AdaptiveRandomForest),
    Mc(rs::MajorityClass),
    Nc(rs::NoChange),
    Knn(rs::Knn),
    WKnn(rs::WeightedKnn),
    Sam(rs::SamKnn),
    Csmote(rs::Csmote<Base>),
    AdwinBag(rs::AdwinBagging<Base>),
    Boost(rs::OzaBoost<Base>),
    Dwm(rs::DynamicWeightedMajority<Base>),
    Smooth(rs::OnlineSmoothBoost<Base>),
    Linear(rs::LinearClassifier),
    Efdt(rs::Efdt),
    Hat(rs::HoeffdingAdaptiveTree),
    Sgt(rs::StochasticGradientTree),
    Sgbt(rs::StreamingGradientBoostedTrees),
    Sh(rs::SuccessiveHalving<Inner>),
    Bandit(rs::BanditClassifier<Inner>),
    AutoClass(rs::AutoClass<Inner, PyFactory>),
    Ams(rs::AdaptiveModelSelection<Inner>),
}

macro_rules! each_inner {
    ($self:expr, $m:ident => $e:expr) => {
        match $self {
            Inner::Nb($m) => $e,
            Inner::Ht($m) => $e,
            Inner::Bag($m) => $e,
            Inner::Arf($m) => $e,
            Inner::Mc($m) => $e,
            Inner::Nc($m) => $e,
            Inner::Knn($m) => $e,
            Inner::WKnn($m) => $e,
            Inner::Sam($m) => $e,
            Inner::Csmote($m) => $e,
            Inner::AdwinBag($m) => $e,
            Inner::Boost($m) => $e,
            Inner::Dwm($m) => $e,
            Inner::Smooth($m) => $e,
            Inner::Linear($m) => $e,
            Inner::Efdt($m) => $e,
            Inner::Hat($m) => $e,
            Inner::Sgt($m) => $e,
            Inner::Sgbt($m) => $e,
            Inner::Sh($m) => $e,
            Inner::Bandit($m) => $e,
            Inner::AutoClass($m) => $e,
            Inner::Ams($m) => $e,
        }
    };
}

impl Inner {
    fn get(&self) -> &(dyn rs::Classifier + Sync) {
        each_inner!(self, m => m)
    }
    fn get_mut(&mut self) -> &mut dyn rs::Classifier {
        each_inner!(self, m => m)
    }
}

impl Inner {
    fn to_bytes(&self) -> rs::Result<Vec<u8>> {
        each_inner!(self, m => m.to_bytes())
    }

    fn from_bytes(bytes: &[u8]) -> rs::Result<Self> {
        let kind = rs::persist::peek_kind(bytes)?;
        if kind == rs::NaiveBayes::kind() {
            rs::NaiveBayes::from_bytes(bytes).map(Inner::Nb)
        } else if kind == rs::HoeffdingTree::kind() {
            rs::HoeffdingTree::from_bytes(bytes).map(Inner::Ht)
        } else if kind == rs::OzaBag::<Base>::kind() {
            rs::OzaBag::<Base>::from_bytes(bytes).map(Inner::Bag)
        } else if kind == rs::AdaptiveRandomForest::kind() {
            rs::AdaptiveRandomForest::from_bytes(bytes).map(Inner::Arf)
        } else if kind == rs::MajorityClass::kind() {
            rs::MajorityClass::from_bytes(bytes).map(Inner::Mc)
        } else if kind == rs::NoChange::kind() {
            rs::NoChange::from_bytes(bytes).map(Inner::Nc)
        } else if kind == rs::Knn::kind() {
            rs::Knn::from_bytes(bytes).map(Inner::Knn)
        } else if kind == rs::WeightedKnn::kind() {
            rs::WeightedKnn::from_bytes(bytes).map(Inner::WKnn)
        } else if kind == rs::SamKnn::kind() {
            rs::SamKnn::from_bytes(bytes).map(Inner::Sam)
        } else if kind == rs::Csmote::<Base>::kind() {
            rs::Csmote::<Base>::from_bytes(bytes).map(Inner::Csmote)
        } else if kind == rs::AdwinBagging::<Base>::kind() {
            rs::AdwinBagging::<Base>::from_bytes(bytes).map(Inner::AdwinBag)
        } else if kind == rs::OzaBoost::<Base>::kind() {
            rs::OzaBoost::<Base>::from_bytes(bytes).map(Inner::Boost)
        } else if kind == rs::DynamicWeightedMajority::<Base>::kind() {
            rs::DynamicWeightedMajority::<Base>::from_bytes(bytes).map(Inner::Dwm)
        } else if kind == rs::OnlineSmoothBoost::<Base>::kind() {
            rs::OnlineSmoothBoost::<Base>::from_bytes(bytes).map(Inner::Smooth)
        } else if kind == rs::LinearClassifier::kind() {
            rs::LinearClassifier::from_bytes(bytes).map(Inner::Linear)
        } else if kind == rs::Efdt::kind() {
            rs::Efdt::from_bytes(bytes).map(Inner::Efdt)
        } else if kind == rs::HoeffdingAdaptiveTree::kind() {
            rs::HoeffdingAdaptiveTree::from_bytes(bytes).map(Inner::Hat)
        } else if kind == rs::StochasticGradientTree::kind() {
            rs::StochasticGradientTree::from_bytes(bytes).map(Inner::Sgt)
        } else if kind == rs::StreamingGradientBoostedTrees::kind() {
            rs::StreamingGradientBoostedTrees::from_bytes(bytes).map(Inner::Sgbt)
        } else if kind == rs::SuccessiveHalving::<Inner>::kind() {
            rs::SuccessiveHalving::<Inner>::from_bytes(bytes).map(Inner::Sh)
        } else if kind == rs::BanditClassifier::<Inner>::kind() {
            rs::BanditClassifier::<Inner>::from_bytes(bytes).map(Inner::Bandit)
        } else if kind == rs::AutoClass::<Inner, PyFactory>::kind() {
            rs::AutoClass::<Inner, PyFactory>::from_bytes(bytes).map(Inner::AutoClass)
        } else if kind == rs::AdaptiveModelSelection::<Inner>::kind() {
            rs::AdaptiveModelSelection::<Inner>::from_bytes(bytes).map(Inner::Ams)
        } else {
            Err(rs::Error::Format(format!("`{kind}` models cannot be loaded from Python")))
        }
    }

    /// Wraps the model in the Python class that matches its type.
    fn into_py(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = |inner| PyClassInitializer::from(PyClassifier { inner });
        Ok(match self {
            Inner::Nb(_) => Py::new(py, base(self).add_subclass(PyNaiveBayes))?.into_any(),
            Inner::Ht(_) => Py::new(py, base(self).add_subclass(PyHoeffdingTree))?.into_any(),
            Inner::Bag(_) => Py::new(py, base(self).add_subclass(PyOzaBag))?.into_any(),
            Inner::Arf(_) => Py::new(py, base(self).add_subclass(PyArf))?.into_any(),
            Inner::Mc(_) => Py::new(py, base(self).add_subclass(PyMajorityClass))?.into_any(),
            Inner::Nc(_) => Py::new(py, base(self).add_subclass(PyNoChange))?.into_any(),
            Inner::Knn(_) => Py::new(py, base(self).add_subclass(PyKnn))?.into_any(),
            Inner::WKnn(_) => Py::new(py, base(self).add_subclass(PyWeightedKnn))?.into_any(),
            Inner::Sam(_) => Py::new(py, base(self).add_subclass(PySamKnn))?.into_any(),
            Inner::Csmote(_) => Py::new(py, base(self).add_subclass(PyCsmote))?.into_any(),
            Inner::AdwinBag(_) => Py::new(py, base(self).add_subclass(PyAdwinBagging))?.into_any(),
            Inner::Boost(_) => Py::new(py, base(self).add_subclass(PyOzaBoost))?.into_any(),
            Inner::Dwm(_) => Py::new(py, base(self).add_subclass(PyDwm))?.into_any(),
            Inner::Smooth(_) => Py::new(py, base(self).add_subclass(PySmoothBoost))?.into_any(),
            Inner::Linear(_) => Py::new(py, base(self).add_subclass(PyLinear))?.into_any(),
            Inner::Efdt(_) => Py::new(py, base(self).add_subclass(PyEfdt))?.into_any(),
            Inner::Hat(_) => Py::new(py, base(self).add_subclass(PyHat))?.into_any(),
            Inner::Sgt(_) => Py::new(py, base(self).add_subclass(PySgt))?.into_any(),
            Inner::Sgbt(_) => Py::new(py, base(self).add_subclass(PySgbt))?.into_any(),
            Inner::Sh(_) => Py::new(py, base(self).add_subclass(PySuccessiveHalving))?.into_any(),
            Inner::Bandit(_) => Py::new(py, base(self).add_subclass(PyBandit))?.into_any(),
            Inner::AutoClass(_) => Py::new(py, base(self).add_subclass(PyAutoClass))?.into_any(),
            Inner::Ams(_) => Py::new(py, base(self).add_subclass(PyAdaptiveSelection))?.into_any(),
        })
    }
}

/// Common interface of all classifiers. Not constructible directly.
#[pyclass(subclass, name = "Classifier", module = "fugaxml")]
struct PyClassifier {
    inner: Inner,
}

impl PyClassifier {
    fn dims(&self) -> (usize, usize) {
        let s = self.inner.get().schema();
        (s.n_features(), s.n_classes())
    }
}

#[pymethods]
impl PyClassifier {
    #[getter]
    fn n_features(&self) -> usize {
        self.dims().0
    }

    #[getter]
    fn n_classes(&self) -> usize {
        self.dims().1
    }

    /// Approximate bytes used by the model.
    #[getter]
    fn model_bytes(&self) -> usize {
        self.inner.get().model_bytes()
    }

    /// Forget everything learned (configuration and seed are kept).
    fn reset(&mut self) {
        self.inner.get_mut().reset();
    }

    /// Update the model with one sample. `x`: float64 vector; `y`: class index.
    #[pyo3(signature = (x, y, weight=1.0))]
    fn learn_one(&mut self, x: &Bound<'_, PyAny>, y: usize, weight: f64) -> PyResult<()> {
        let (nf, _) = self.dims();
        let x = borrow_row(x, nf)?;
        let xs = x.as_slice()?;
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(PyValueError::new_err(format!("weight must be finite and >= 0, got {weight}")));
        }
        self.inner.get().schema().validate_instance(xs, y).map_err(to_py_err)?;
        self.inner.get_mut().learn(xs, y, weight);
        Ok(())
    }

    /// Most probable class for one sample (0 before any training).
    fn predict_one(&self, x: &Bound<'_, PyAny>) -> PyResult<usize> {
        let (nf, _) = self.dims();
        let x = borrow_row(x, nf)?;
        let xs = x.as_slice()?;
        self.inner.get().schema().validate_features(xs).map_err(to_py_err)?;
        Ok(self.inner.get().predict(xs))
    }

    /// Class probabilities for one sample (uniform before any training).
    fn predict_proba_one<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (nf, k) = self.dims();
        let x = borrow_row(x, nf)?;
        let xs = x.as_slice()?;
        self.inner.get().schema().validate_features(xs).map_err(to_py_err)?;
        let mut out = vec![0.0; k];
        self.inner.get().predict_proba_into(xs, &mut out);
        Ok(out.into_pyarray(py))
    }

    /// Class probabilities for one sample, or `None` when the model has no
    /// information for it (untrained model, or a leaf that casts no vote).
    fn vote_one<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let (nf, k) = self.dims();
        let x = borrow_row(x, nf)?;
        let xs = x.as_slice()?;
        self.inner.get().schema().validate_features(xs).map_err(to_py_err)?;
        let mut out = vec![0.0; k];
        Ok(self.inner.get().votes_into(xs, &mut out).then(|| out.into_pyarray(py)))
    }

    /// The whole model (configuration and learned state) as bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.to_bytes().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Save the model to a file; load it back with `fugaxml.load(path)`.
    fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
        let bytes = self.inner.to_bytes().map_err(to_py_err)?;
        fugaxml::persist::write_atomic(&path, &bytes).map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))
    }

    /// Pickle support (also enables `copy.deepcopy`).
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let f = py.import(NATIVE_MODULE)?.getattr("from_bytes")?;
        Ok((f, (self.to_bytes(py)?,)))
    }

    /// Train on every row of `X` in order (no predictions).
    #[pyo3(signature = (X, y, sample_weight=None))]
    #[allow(non_snake_case)]
    fn learn(&mut self, py: Python<'_>, X: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, sample_weight: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let (nf, _) = self.dims();
        let x = borrow_x(X, nf)?;
        let xs = x.as_slice()?;
        let labels = borrow_y(y, xs.len() / nf)?;
        let ys = labels.as_slice();
        let w = borrow_weights(sample_weight, ys.len())?;
        let ws = match &w {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let model = self.inner.get_mut();
        model.schema().validate_block(xs, ys, ws).map_err(to_py_err)?;
        py.detach(|| {
            for (i, (row, &c)) in xs.chunks_exact(nf).zip(ys).enumerate() {
                model.learn(row, c as usize, ws.map_or(1.0, |w| w[i]));
            }
        });
        Ok(())
    }

    /// Predicted class of every row of `X` (uint32 array).
    #[allow(non_snake_case)]
    fn predict<'py>(&self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let (nf, _) = self.dims();
        let x = borrow_x(X, nf)?;
        let xs = x.as_slice()?;
        let model = self.inner.get();
        model.schema().validate_features(xs).map_err(to_py_err)?;
        let out: Vec<u32> = py.detach(|| xs.chunks_exact(nf).map(|row| model.predict(row) as u32).collect());
        Ok(out.into_pyarray(py))
    }

    /// Class probabilities of every row of `X` (float64, shape `(n, n_classes)`).
    #[allow(non_snake_case)]
    fn predict_proba<'py>(&self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (nf, k) = self.dims();
        let x = borrow_x(X, nf)?;
        let xs = x.as_slice()?;
        let model = self.inner.get();
        model.schema().validate_features(xs).map_err(to_py_err)?;
        let n = xs.len() / nf;
        let out = py.detach(|| {
            let mut out = vec![0.0; n * k];
            for (row, p) in xs.chunks_exact(nf).zip(out.chunks_exact_mut(k)) {
                model.predict_proba_into(row, p);
            }
            out
        });
        let arr = Array2::from_shape_vec((n, k), out).expect("shape matches buffer");
        Ok(arr.into_pyarray(py))
    }

    /// Prequential (test-then-train) evaluation of one block, entirely in
    /// Rust. Returns a dict with cumulative metrics for this call. Use
    /// `PrequentialEvaluator` to accumulate metrics across several blocks.
    #[pyo3(signature = (X, y, sample_weight=None, window_size=0, store_predictions=false))]
    #[allow(non_snake_case)]
    fn prequential<'py>(
        &mut self,
        py: Python<'py>,
        X: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        sample_weight: Option<&Bound<'py, PyAny>>,
        window_size: u64,
        store_predictions: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let k = self.dims().1;
        let mut ev = PyPrequentialEvaluator { inner: rs::PrequentialEvaluator::new(k, window_size).store_predictions(store_predictions) };
        ev.run(py, self, X, y, sample_weight)?;
        ev.results(py)
    }
}

fn leaf_prediction(name: &str) -> PyResult<rs::LeafPrediction> {
    match name {
        "mc" => Ok(rs::LeafPrediction::MajorityClass),
        "nb" => Ok(rs::LeafPrediction::NaiveBayes),
        "nba" => Ok(rs::LeafPrediction::NaiveBayesAdaptive),
        o => Err(PyValueError::new_err(format!("leaf_prediction must be 'mc', 'nb' or 'nba', got '{o}'"))),
    }
}

fn split_criterion(name: &str) -> PyResult<rs::SplitCriterion> {
    match name {
        "info_gain" => Ok(rs::SplitCriterion::InfoGain),
        "gini" => Ok(rs::SplitCriterion::Gini),
        o => Err(PyValueError::new_err(format!("split_criterion must be 'info_gain' or 'gini', got '{o}'"))),
    }
}

/// Incremental Naive Bayes (Gaussian numeric features, smoothed categorical).
#[pyclass(extends = PyClassifier, name = "NaiveBayes", module = "fugaxml")]
struct PyNaiveBayes;

#[pymethods]
impl PyNaiveBayes {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, smoothing=1.0))]
    fn new(n_features: usize, n_classes: usize, categorical: Option<Vec<u32>>, smoothing: f64) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let m = rs::NaiveBayes::with_smoothing(schema, smoothing).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Nb(m) }).add_subclass(Self))
    }
}

#[allow(clippy::too_many_arguments)]
fn tree_config(
    grace_period: f64,
    split_confidence: f64,
    tie_threshold: f64,
    split_crit: &str,
    leaf_pred: &str,
    nb_threshold: f64,
    binary_splits: bool,
    no_pre_prune: bool,
    numeric_bins: u32,
    max_bytes: Option<usize>,
    memory_estimate_period: u64,
    stop_mem_management: bool,
    max_depth: Option<u32>,
    seed: u64,
    nb_zero_fallback: bool,
    missing_split: &str,
) -> PyResult<rs::HoeffdingTreeConfig> {
    Ok(rs::HoeffdingTreeConfig {
        grace_period,
        split_confidence,
        tie_threshold,
        split_criterion: split_criterion(split_crit)?,
        leaf_prediction: leaf_prediction(leaf_pred)?,
        nb_threshold,
        binary_splits,
        no_pre_prune,
        numeric_bins,
        max_bytes,
        memory_estimate_period,
        stop_mem_management,
        max_depth,
        seed,
        nb_zero_fallback,
        missing_split: match missing_split {
            "weighted" => rs::MissingSplit::Weighted,
            "most_common" => rs::MissingSplit::MostCommon,
            "stop" => rs::MissingSplit::Stop,
            o => {
                return Err(PyValueError::new_err(format!(
                    "missing_split must be 'weighted', 'most_common' or 'stop', got '{o}'"
                )))
            }
        },
        ..rs::HoeffdingTreeConfig::default()
    })
}

/// Hoeffding Tree (VFDT). Defaults equal MOA's `HoeffdingTree`, except for
/// the two fugaxml-specific switches: `nb_zero_fallback` and
/// `missing_split` ("weighted" default, "most_common", or "stop" = MOA),
/// which says what happens when the feature tested by a split is missing.
#[pyclass(extends = PyClassifier, name = "HoeffdingTree", module = "fugaxml")]
struct PyHoeffdingTree;

#[pymethods]
impl PyHoeffdingTree {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, grace_period=200.0, split_confidence=1e-7,
        tie_threshold=0.05, split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0.0,
        binary_splits=false, no_pre_prune=false, numeric_bins=10, max_bytes=Some(33_554_432),
        memory_estimate_period=1_000_000, stop_mem_management=false, max_depth=None, seed=1, nb_zero_fallback=true, missing_split="weighted"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        grace_period: f64,
        split_confidence: f64,
        tie_threshold: f64,
        split_criterion: &str,
        leaf_prediction: &str,
        nb_threshold: f64,
        binary_splits: bool,
        no_pre_prune: bool,
        numeric_bins: u32,
        max_bytes: Option<usize>,
        memory_estimate_period: u64,
        stop_mem_management: bool,
        max_depth: Option<u32>,
        seed: u64,
        nb_zero_fallback: bool,
        missing_split: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let cfg = tree_config(
            grace_period, split_confidence, tie_threshold, split_criterion, leaf_prediction, nb_threshold,
            binary_splits, no_pre_prune, numeric_bins, max_bytes, memory_estimate_period, stop_mem_management,
            max_depth, seed, nb_zero_fallback, missing_split,
        )?;
        let m = rs::HoeffdingTree::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Ht(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_nodes(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Ht(t) => t.n_nodes(),
            _ => 0,
        }
    }

    #[getter]
    fn n_leaves(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Ht(t) => t.n_leaves(),
            _ => 0,
        }
    }

    #[getter]
    fn depth(slf: PyRef<'_, Self>) -> u32 {
        match &slf.as_super().inner {
            Inner::Ht(t) => t.depth(),
            _ => 0,
        }
    }
}

/// Online Bagging of `base` learners ("hoeffding_tree" or "naive_bayes").
/// Tree keyword arguments are the ones of `HoeffdingTree`.
#[pyclass(extends = PyClassifier, name = "OzaBag", module = "fugaxml")]
struct PyOzaBag;

#[pymethods]
impl PyOzaBag {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, n_models=10, base="hoeffding_tree", lambda_=1.0,
        n_jobs=1, seed=1, grace_period=200.0, split_confidence=1e-7, tie_threshold=0.05,
        split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0.0, binary_splits=false,
        no_pre_prune=false, numeric_bins=10, max_bytes=Some(33_554_432), memory_estimate_period=1_000_000,
        stop_mem_management=false, max_depth=None, smoothing=1.0, nb_zero_fallback=true, missing_split="weighted"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        n_models: usize,
        base: &str,
        lambda_: f64,
        n_jobs: usize,
        seed: u64,
        grace_period: f64,
        split_confidence: f64,
        tie_threshold: f64,
        split_criterion: &str,
        leaf_prediction: &str,
        nb_threshold: f64,
        binary_splits: bool,
        no_pre_prune: bool,
        numeric_bins: u32,
        max_bytes: Option<usize>,
        memory_estimate_period: u64,
        stop_mem_management: bool,
        max_depth: Option<u32>,
        smoothing: f64,
        nb_zero_fallback: bool,
        missing_split: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let base = match base {
            "naive_bayes" => Base::Nb(rs::NaiveBayes::with_smoothing(schema.clone(), smoothing).map_err(to_py_err)?),
            "hoeffding_tree" => {
                let cfg = tree_config(
                    grace_period, split_confidence, tie_threshold, split_criterion, leaf_prediction, nb_threshold,
                    binary_splits, no_pre_prune, numeric_bins, max_bytes, memory_estimate_period,
                    stop_mem_management, max_depth, seed, nb_zero_fallback, missing_split,
                )?;
                Base::Ht(rs::HoeffdingTree::new(schema.clone(), cfg).map_err(to_py_err)?)
            }
            o => return Err(PyValueError::new_err(format!("base must be 'hoeffding_tree' or 'naive_bayes', got '{o}'"))),
        };
        let m = rs::OzaBag::with_jobs(schema, base, n_models, lambda_, seed, n_jobs).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Bag(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_models(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Bag(b) => b.n_members(),
            _ => 0,
        }
    }
}

/// Adaptive Random Forest. Defaults equal MOA's `AdaptiveRandomForest`
/// (100 trees, 60% of the features per leaf, lambda 6, ADWIN 1e-3 / 1e-2,
/// trees with grace period 50 and split confidence 0.01).
///
/// `max_features`: float in (0, 1] = fraction, int = count, "sqrt" =
/// round(sqrt(M)) + 1, "all". `n_jobs`: 1 sequential, 0 all cores.
#[pyclass(extends = PyClassifier, name = "AdaptiveRandomForest", module = "fugaxml")]
struct PyArf;

#[pymethods]
impl PyArf {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, n_models=100, max_features=None, lambda_=6.0,
        drift_delta=1e-3, warning_delta=1e-2, weighted_vote=true, drift_detection=true, background_learner=true,
        n_jobs=1, seed=1, grace_period=50.0, split_confidence=0.01, tie_threshold=0.05,
        split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0.0, binary_splits=false,
        no_pre_prune=false, numeric_bins=10, max_bytes=Some(33_554_432), memory_estimate_period=2_000_000,
        stop_mem_management=false, max_depth=None, nb_zero_fallback=false, missing_split="weighted",
        subspace_per_tree=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        n_models: usize,
        max_features: Option<&Bound<'_, PyAny>>,
        lambda_: f64,
        drift_delta: f64,
        warning_delta: f64,
        weighted_vote: bool,
        drift_detection: bool,
        background_learner: bool,
        n_jobs: usize,
        seed: u64,
        grace_period: f64,
        split_confidence: f64,
        tie_threshold: f64,
        split_criterion: &str,
        leaf_prediction: &str,
        nb_threshold: f64,
        binary_splits: bool,
        no_pre_prune: bool,
        numeric_bins: u32,
        max_bytes: Option<usize>,
        memory_estimate_period: u64,
        stop_mem_management: bool,
        max_depth: Option<u32>,
        nb_zero_fallback: bool,
        missing_split: &str,
        subspace_per_tree: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let max_features = match max_features {
            None => rs::MaxFeatures::Fraction(0.6),
            Some(v) => {
                if let Ok(s) = v.extract::<String>() {
                    match s.as_str() {
                        "sqrt" => rs::MaxFeatures::Sqrt,
                        "all" => rs::MaxFeatures::All,
                        o => return Err(PyValueError::new_err(format!("unknown max_features '{o}'"))),
                    }
                } else if let Ok(n) = v.extract::<usize>() {
                    rs::MaxFeatures::Fixed(n)
                } else if let Ok(f) = v.extract::<f64>() {
                    rs::MaxFeatures::Fraction(f)
                } else {
                    return Err(PyTypeError::new_err("max_features must be a float, an int, 'sqrt' or 'all'"));
                }
            }
        };
        let tree = tree_config(
            grace_period, split_confidence, tie_threshold, split_criterion, leaf_prediction, nb_threshold,
            binary_splits, no_pre_prune, numeric_bins, max_bytes, memory_estimate_period, stop_mem_management,
            max_depth, seed, nb_zero_fallback, missing_split,
        )?;
        let cfg = rs::ArfConfig {
            n_trees: n_models,
            max_features,
            lambda: lambda_,
            drift_delta,
            warning_delta,
            weighted_vote,
            drift_detection,
            background_learner,
            tree,
            n_jobs,
            seed,
            subspace_per_tree,
        };
        let m = rs::AdaptiveRandomForest::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Arf(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_models(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Arf(a) => a.n_trees(),
            _ => 0,
        }
    }

    /// Total tree replacements caused by detected drifts.
    #[getter]
    fn n_drifts(slf: PyRef<'_, Self>) -> u64 {
        match &slf.as_super().inner {
            Inner::Arf(a) => a.n_drifts(),
            _ => 0,
        }
    }

    /// Total warnings (background trees started).
    #[getter]
    fn n_warnings(slf: PyRef<'_, Self>) -> u64 {
        match &slf.as_super().inner {
            Inner::Arf(a) => a.n_warnings(),
            _ => 0,
        }
    }

    /// Features observed by each leaf.
    #[getter]
    fn subspace_size(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Arf(a) => a.subspace_size(),
            _ => 0,
        }
    }

    /// Threads used by block operations.
    #[getter]
    fn n_jobs(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Arf(a) => a.n_jobs(),
            _ => 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Prequential evaluator that accumulates metrics across blocks.
///
/// For each row, in order: predict, update metrics, train. The whole loop
/// runs in Rust with the GIL released.
#[pyclass(name = "PrequentialEvaluator", module = "fugaxml")]
struct PyPrequentialEvaluator {
    inner: rs::PrequentialEvaluator,
}

impl PyPrequentialEvaluator {
    #[allow(non_snake_case)]
    fn run(
        &mut self,
        py: Python<'_>,
        model: &mut PyClassifier,
        X: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weight: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (nf, _) = model.dims();
        let x = borrow_x(X, nf)?;
        let xs = x.as_slice()?;
        let labels = borrow_y(y, xs.len() / nf)?;
        let ys = labels.as_slice();
        let w = borrow_weights(sample_weight, ys.len())?;
        let ws = match &w {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let m = model.inner.get_mut();
        let ev = &mut self.inner;
        py.detach(|| ev.process(m, xs, ys, ws)).map_err(to_py_err)
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let c = self.inner.cumulative();
        d.set_item("instances", c.n())?;
        d.set_item("accuracy", c.accuracy())?;
        d.set_item("macro_f1", c.macro_f1())?;
        d.set_item("log_loss", c.log_loss())?;
        d.set_item("confusion_matrix", self.confusion_matrix(py))?;
        d.set_item("windows", self.windows(py)?)?;
        d.set_item("seconds", self.inner.elapsed().as_secs_f64())?;
        d.set_item("instances_per_second", self.inner.instances_per_second())?;
        if let Some(p) = self.inner.predictions() {
            d.set_item("predictions", p.to_vec().into_pyarray(py))?;
        }
        Ok(d)
    }
}

#[pymethods]
impl PyPrequentialEvaluator {
    #[new]
    #[pyo3(signature = (n_classes, window_size=0, store_predictions=false, snapshot_every=0, block=0))]
    fn new(n_classes: usize, window_size: u64, store_predictions: bool, snapshot_every: u64, block: usize) -> PyResult<Self> {
        if n_classes < 2 {
            return Err(PyValueError::new_err("n_classes must be >= 2"));
        }
        Ok(Self {
            inner: rs::PrequentialEvaluator::new(n_classes, window_size)
                .store_predictions(store_predictions)
                .with_snapshots(snapshot_every)
                .with_block(block),
        })
    }

    /// Copy of the cumulative metrics (a `Metrics` object).
    #[getter]
    fn cumulative_metrics(&self) -> PyMetrics {
        PyMetrics { inner: self.inner.cumulative().clone() }
    }

    /// Cumulative metrics recorded every `snapshot_every` instances.
    #[getter]
    fn cumulative_snapshots(&self) -> Vec<PyMetrics> {
        self.inner.cumulative_snapshots().iter().map(|m| PyMetrics { inner: m.clone() }).collect()
    }

    /// Metrics of the last `snapshot_every` instances, recorded every `snapshot_every` instances.
    #[getter]
    fn sliding_snapshots(&self) -> Vec<PyMetrics> {
        self.inner.sliding_snapshots().iter().map(|m| PyMetrics { inner: m.clone() }).collect()
    }

    /// Metrics of the current sliding window, or None when snapshots are off.
    #[getter]
    fn sliding_now(&self) -> Option<PyMetrics> {
        self.inner.sliding_now().map(|inner| PyMetrics { inner })
    }

    /// Test-then-train `model` on the block `(X, y)` and accumulate metrics.
    #[pyo3(signature = (model, X, y, sample_weight=None))]
    #[allow(non_snake_case)]
    fn process(
        &mut self,
        py: Python<'_>,
        mut model: PyRefMut<'_, PyClassifier>,
        X: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weight: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.run(py, &mut model, X, y, sample_weight)
    }

    #[getter]
    fn instances(&self) -> u64 {
        self.inner.cumulative().n()
    }

    #[getter]
    fn accuracy(&self) -> f64 {
        self.inner.cumulative().accuracy()
    }

    #[getter]
    fn macro_f1(&self) -> f64 {
        self.inner.cumulative().macro_f1()
    }

    #[getter]
    fn log_loss(&self) -> f64 {
        self.inner.cumulative().log_loss()
    }

    /// `confusion_matrix[truth, predicted]` (uint64).
    #[getter]
    fn confusion_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u64>> {
        let c = self.inner.cumulative();
        let k = c.n_classes();
        Array2::from_shape_vec((k, k), c.confusion_matrix().to_vec()).expect("square matrix").into_pyarray(py)
    }

    /// Completed tumbling windows: list of dicts (end, n, accuracy, macro_f1, log_loss).
    #[getter]
    fn windows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for w in self.inner.windows() {
            let d = PyDict::new(py);
            d.set_item("end", w.end)?;
            d.set_item("n", w.n)?;
            d.set_item("accuracy", w.accuracy)?;
            d.set_item("macro_f1", w.macro_f1)?;
            d.set_item("log_loss", w.log_loss)?;
            l.append(d)?;
        }
        Ok(l)
    }

    /// Stored predictions (uint32) or None.
    #[getter]
    fn predictions<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u32>>> {
        self.inner.predictions().map(|p| p.to_vec().into_pyarray(py))
    }

    /// Seconds spent inside `process` (validation included).
    #[getter]
    fn seconds(&self) -> f64 {
        self.inner.elapsed().as_secs_f64()
    }

    #[getter]
    fn instances_per_second(&self) -> f64 {
        self.inner.instances_per_second()
    }

    /// Everything above as one dict.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.results(py)
    }
}

/// Classification metrics with MOA-compatible definitions (fractions in
/// [0, 1]; multiply by 100 for MOA/CapyMOA percentages).
#[pyclass(name = "Metrics", module = "fugaxml", from_py_object)]
#[derive(Clone)]
struct PyMetrics {
    inner: rs::Metrics,
}

impl PyMetrics {
    fn check(&self, class: usize) -> PyResult<()> {
        if class >= self.inner.n_classes() {
            return Err(PyValueError::new_err(format!("class {class} is outside 0..{}", self.inner.n_classes())));
        }
        Ok(())
    }
}

#[pymethods]
impl PyMetrics {
    /// The counts as bytes; `Metrics.from_bytes` rebuilds the object.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("metrics", &self.inner).map_err(to_py_err)?))
    }

    /// Rebuild the metrics from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = rs::persist::decode("metrics", data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Pickle support: the counts are part of a saved evaluation.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }

    #[new]
    fn new(n_classes: usize) -> PyResult<Self> {
        if n_classes < 2 {
            return Err(PyValueError::new_err("n_classes must be >= 2"));
        }
        Ok(Self { inner: rs::Metrics::new(n_classes) })
    }

    /// Score one prediction. `proba` is the probability given to the true
    /// class (only used by the log loss).
    #[pyo3(signature = (y_true, y_pred, proba=1.0))]
    fn update(&mut self, y_true: usize, y_pred: usize, proba: f64) -> PyResult<()> {
        self.check(y_true)?;
        self.check(y_pred)?;
        self.inner.update(y_true, y_pred, proba);
        Ok(())
    }

    #[getter]
    fn instances(&self) -> u64 {
        self.inner.n()
    }

    #[getter]
    fn n_classes(&self) -> usize {
        self.inner.n_classes()
    }

    /// Fraction of instances predicted correctly; 0 when nothing has been scored.
    fn accuracy(&self) -> f64 {
        self.inner.accuracy()
    }

    /// Cohen's kappa: accuracy corrected for the agreement expected by chance. NaN when that chance
    /// agreement is 1.
    fn kappa(&self) -> f64 {
        self.inner.kappa()
    }

    /// Temporal kappa: accuracy compared with that of a classifier that always predicts the previous label.
    fn kappa_t(&self) -> f64 {
        self.inner.kappa_temporal()
    }

    /// Kappa M: accuracy compared with that of a classifier that always predicts the majority class.
    fn kappa_m(&self) -> f64 {
        self.inner.kappa_m()
    }

    /// Mean F1 over the classes present in labels or predictions.
    fn macro_f1(&self) -> f64 {
        self.inner.macro_f1()
    }

    /// Mean F1 over all classes (MOA "F1 Score macro").
    fn macro_f1_all_classes(&self) -> f64 {
        self.inner.macro_f1_all_classes()
    }

    /// Mean of the precision of every class.
    fn macro_precision(&self) -> f64 {
        self.inner.macro_precision()
    }

    /// Mean of the recall of every class.
    fn macro_recall(&self) -> f64 {
        self.inner.macro_recall()
    }

    /// Of the instances predicted as `class`, the fraction that were of it; 0 when the class was never
    /// predicted. Raises ValueError if `class` is not a class index.
    fn precision(&self, class: usize) -> PyResult<f64> {
        self.check(class)?;
        Ok(self.inner.precision(class))
    }

    /// Of the instances of `class`, the fraction predicted as it; 0 when the class never occurred.
    /// Raises ValueError if `class` is not a class index.
    fn recall(&self, class: usize) -> PyResult<f64> {
        self.check(class)?;
        Ok(self.inner.recall(class))
    }

    /// Harmonic mean of the precision and the recall of `class`; 0 when both are 0. Raises ValueError
    /// if `class` is not a class index.
    fn f1(&self, class: usize) -> PyResult<f64> {
        self.check(class)?;
        Ok(self.inner.f1(class))
    }

    /// ROC AUC of the hard predictions of a binary problem (positive class = 1): the mean of the true
    /// positive rate and the true negative rate. NaN unless there are exactly two classes and both occur.
    fn roc_auc_hard(&self) -> f64 {
        self.inner.roc_auc_hard()
    }

    /// Mean negative log of the probability given to the true class (natural logarithm); 0 when nothing
    /// has been scored.
    fn log_loss(&self) -> f64 {
        self.inner.log_loss()
    }

    /// `confusion_matrix[truth, predicted]` (uint64).
    #[getter]
    fn confusion_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u64>> {
        let k = self.inner.n_classes();
        Array2::from_shape_vec((k, k), self.inner.confusion_matrix().to_vec()).expect("square matrix").into_pyarray(py)
    }
}

/// Metrics over the last `window` instances (MOA's windowed evaluator).
#[pyclass(name = "SlidingMetrics", module = "fugaxml")]
struct PySlidingMetrics {
    inner: rs::SlidingMetrics,
    k: usize,
}

#[pymethods]
impl PySlidingMetrics {
    /// The window and its counts as bytes; `SlidingMetrics.from_bytes` rebuilds the object.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("sliding_metrics", &(self.k, &self.inner)).map_err(to_py_err)?))
    }

    /// Rebuild the sliding metrics from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let (k, inner) = rs::persist::decode("sliding_metrics", data).map_err(to_py_err)?;
        Ok(Self { inner, k })
    }

    /// Pickle support: the counts are part of a saved evaluation.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }

    #[new]
    fn new(n_classes: usize, window: usize) -> PyResult<Self> {
        if n_classes < 2 || window == 0 {
            return Err(PyValueError::new_err("n_classes must be >= 2 and window >= 1"));
        }
        Ok(Self { inner: rs::SlidingMetrics::new(n_classes, window), k: n_classes })
    }

    /// Score one prediction; once the window is full the oldest one leaves it. Raises ValueError if a
    /// class index is outside `0..n_classes`.
    fn update(&mut self, y_true: usize, y_pred: usize) -> PyResult<()> {
        if y_true >= self.k || y_pred >= self.k {
            return Err(PyValueError::new_err(format!("class index outside 0..{}", self.k)));
        }
        self.inner.update(y_true, y_pred);
        Ok(())
    }

    /// Total instances fed.
    #[getter]
    fn instances(&self) -> u64 {
        self.inner.seen()
    }

    /// Metrics of the instances currently in the window.
    fn snapshot(&self) -> PyMetrics {
        PyMetrics { inner: self.inner.snapshot() }
    }
}

// ---------------------------------------------------------------------------
// Baselines, kNN, bagging with ADWIN, boosting
// ---------------------------------------------------------------------------

/// An untrained copy of a Naive Bayes or Hoeffding Tree model, to be used as
/// the base learner of an ensemble.
fn base_from(model: &PyClassifier) -> PyResult<Base> {
    let mut base = match &model.inner {
        Inner::Nb(m) => Base::Nb(m.clone()),
        Inner::Ht(m) => Base::Ht(m.clone()),
        _ => return Err(PyTypeError::new_err("base must be a NaiveBayes or a HoeffdingTree")),
    };
    rs::Classifier::reset(&mut base);
    Ok(base)
}

fn schema_of(base: &Base) -> Arc<rs::Schema> {
    Arc::new(rs::Classifier::schema(base).clone())
}

/// Predicts the most frequent class seen so far.
#[pyclass(extends = PyClassifier, name = "MajorityClass", module = "fugaxml")]
struct PyMajorityClass;

#[pymethods]
impl PyMajorityClass {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None))]
    fn new(n_features: usize, n_classes: usize, categorical: Option<Vec<u32>>) -> PyResult<PyClassInitializer<Self>> {
        let m = rs::MajorityClass::new(make_schema(n_features, n_classes, categorical)?);
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Mc(m) }).add_subclass(Self))
    }
}

/// Predicts the label of the previous instance.
#[pyclass(extends = PyClassifier, name = "NoChange", module = "fugaxml")]
struct PyNoChange;

#[pymethods]
impl PyNoChange {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None))]
    fn new(n_features: usize, n_classes: usize, categorical: Option<Vec<u32>>) -> PyResult<PyClassInitializer<Self>> {
        let m = rs::NoChange::new(make_schema(n_features, n_classes, categorical)?);
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Nc(m) }).add_subclass(Self))
    }
}

/// k-nearest neighbours over a sliding window (range-scaled Euclidean
/// distance; `weighted=True` weights votes by 1 / distance).
#[pyclass(extends = PyClassifier, name = "KNN", module = "fugaxml")]
struct PyKnn;

#[pymethods]
impl PyKnn {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, k=3, window_size=1000, weighted=false))]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        k: usize,
        window_size: usize,
        weighted: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let m = rs::Knn::new(schema, k, window_size).map_err(to_py_err)?.weighted(weighted);
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Knn(m) }).add_subclass(Self))
    }
}

/// MOA's WeightedkNN: Euclidean distance without scaling over a sliding
/// window of `limit` instances; each of the `k` nearest neighbours votes with
/// its age weight (1 for the oldest instance of the window, 2 for the newest).
#[pyclass(extends = PyClassifier, name = "WeightedKNN", module = "fugaxml")]
struct PyWeightedKnn;

#[pymethods]
impl PyWeightedKnn {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, k=10, limit=1000))]
    fn new(n_features: usize, n_classes: usize, categorical: Option<Vec<u32>>, k: usize, limit: usize) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let m = rs::WeightedKnn::new(schema, k, limit).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::WKnn(m) }).add_subclass(Self))
    }
}

/// Self-adjusting memory kNN (SAM-kNN). `stm_error` is "incremental"
/// (default) or "recalculate" (exact); `nominal_as_numeric=True` compares nominal
/// features by the number of their category, as MOA does.
#[pyclass(extends = PyClassifier, name = "SAMkNN", module = "fugaxml")]
struct PySamKnn;

#[pymethods]
impl PySamKnn {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, k=5, limit=5000, min_stm_size=50, relative_ltm_size=0.4, stm_error="incremental", nominal_as_numeric=false, seed=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        k: usize,
        limit: usize,
        min_stm_size: usize,
        relative_ltm_size: f64,
        stm_error: &str,
        nominal_as_numeric: bool,
        seed: u64,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let stm_error = match stm_error {
            "incremental" => rs::StmError::Incremental,
            "recalculate" => rs::StmError::Recalculate,
            other => return Err(PyValueError::new_err(format!("unknown stm_error: {other}"))),
        };
        let cfg = rs::SamKnnConfig { k, limit, min_stm_size, relative_ltm_size, stm_error, nominal_as_numeric, seed };
        let m = rs::SamKnn::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Sam(m) }).add_subclass(Self))
    }

    /// Instances in the short-term memory.
    #[getter]
    fn stm_size(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Sam(m) => m.stm_len(),
            _ => 0,
        }
    }

    /// Instances in the long-term memory.
    #[getter]
    fn ltm_size(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Sam(m) => m.ltm_len(),
            _ => 0,
        }
    }

    /// Short-term memory as (rows, labels), oldest first.
    fn stm<'py>(slf: PyRef<'py, Self>) -> (Vec<Vec<f64>>, Vec<u32>) {
        match &slf.as_super().inner {
            Inner::Sam(m) => {
                let (x, y) = m.stm();
                let nf = rs::Classifier::schema(m).n_features();
                (x.chunks_exact(nf).map(|r| r.to_vec()).collect(), y.to_vec())
            }
            _ => (Vec::new(), Vec::new()),
        }
    }

    /// Long-term memory as (rows, labels).
    fn ltm<'py>(slf: PyRef<'py, Self>) -> (Vec<Vec<f64>>, Vec<u32>) {
        match &slf.as_super().inner {
            Inner::Sam(m) => {
                let (x, y) = m.ltm();
                let nf = rs::Classifier::schema(m).n_features();
                (x.chunks_exact(nf).map(|r| r.to_vec()).collect(), y.to_vec())
            }
            _ => (Vec::new(), Vec::new()),
        }
    }

    /// Correct predictions of (STM, LTM, combined memory) over the current STM.
    #[getter]
    fn history_sums(slf: PyRef<'_, Self>) -> (usize, usize, usize) {
        match &slf.as_super().inner {
            Inner::Sam(m) => m.history_sums(),
            _ => (0, 0, 0),
        }
    }
}

/// C-SMOTE for imbalanced binary streams: the base learner (an untrained
/// NaiveBayes or HoeffdingTree) also receives synthetic instances of the
/// class that is behind until both classes are balanced to `threshold`.
#[pyclass(extends = PyClassifier, name = "CSMOTE", module = "fugaxml")]
struct PyCsmote;

#[pymethods]
impl PyCsmote {
    #[new]
    #[pyo3(signature = (base, *, neighbors=5, threshold=0.5, min_size_allowed=100, drift_detection=true, seed=1))]
    fn new(
        base: PyRef<'_, PyClassifier>,
        neighbors: usize,
        threshold: f64,
        min_size_allowed: usize,
        drift_detection: bool,
        seed: u64,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = base_from(&base)?;
        let cfg = rs::CsmoteConfig { neighbors, threshold, min_size_allowed, drift_detection, seed };
        let m = rs::Csmote::new(schema_of(&base), base, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Csmote(m) }).add_subclass(Self))
    }

    /// Instances in the ADWIN window.
    #[getter]
    fn window_size(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Csmote(m) => m.window_len(),
            _ => 0,
        }
    }

    /// Window instances of class 0 and class 1.
    #[getter]
    fn class_counts(slf: PyRef<'_, Self>) -> (usize, usize) {
        match &slf.as_super().inner {
            Inner::Csmote(m) => (m.class_counts()[0], m.class_counts()[1]),
            _ => (0, 0),
        }
    }

    /// Synthetic instances generated so far for class 0 and class 1.
    #[getter]
    fn n_generated(slf: PyRef<'_, Self>) -> (u64, u64) {
        match &slf.as_super().inner {
            Inner::Csmote(m) => (m.n_generated()[0], m.n_generated()[1]),
            _ => (0, 0),
        }
    }

    /// Times the drift detector reset the base learner.
    #[getter]
    fn n_resets(slf: PyRef<'_, Self>) -> u64 {
        match &slf.as_super().inner {
            Inner::Csmote(m) => m.n_resets(),
            _ => 0,
        }
    }
}

/// Online bagging with one ADWIN per member; when a member's error grows,
/// the worst member is reset. `lambda_=1` is OzaBagAdwin, `lambda_=6` is
/// Leveraging Bagging. `base` is an untrained NaiveBayes or HoeffdingTree.
#[pyclass(extends = PyClassifier, name = "AdwinBagging", module = "fugaxml")]
struct PyAdwinBagging;

#[pymethods]
impl PyAdwinBagging {
    #[new]
    #[pyo3(signature = (base, *, n_models=10, lambda_=1.0, delta=0.002, seed=1))]
    fn new(base: PyRef<'_, PyClassifier>, n_models: usize, lambda_: f64, delta: f64, seed: u64) -> PyResult<PyClassInitializer<Self>> {
        let base = base_from(&base)?;
        let m = rs::AdwinBagging::new(schema_of(&base), base, n_models, lambda_, delta, seed).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::AdwinBag(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_models(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::AdwinBag(b) => b.n_members(),
            _ => 0,
        }
    }

    /// Number of instances at which a change was detected and a member reset.
    #[getter]
    fn n_changes(slf: PyRef<'_, Self>) -> u64 {
        match &slf.as_super().inner {
            Inner::AdwinBag(b) => b.n_changes(),
            _ => 0,
        }
    }
}

/// Online boosting (Oza & Russell). `base` is an untrained NaiveBayes or
/// HoeffdingTree.
#[pyclass(extends = PyClassifier, name = "OzaBoost", module = "fugaxml")]
struct PyOzaBoost;

#[pymethods]
impl PyOzaBoost {
    #[new]
    #[pyo3(signature = (base, *, n_models=10, pure_boost=false, seed=1))]
    fn new(base: PyRef<'_, PyClassifier>, n_models: usize, pure_boost: bool, seed: u64) -> PyResult<PyClassInitializer<Self>> {
        let base = base_from(&base)?;
        let m = rs::OzaBoost::new(schema_of(&base), base, n_models, seed).map_err(to_py_err)?.pure_boost(pure_boost);
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Boost(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_models(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Boost(b) => b.n_members(),
            _ => 0,
        }
    }

    /// Voting weight of each member (0 = does not vote).
    #[getter]
    fn member_weights(slf: PyRef<'_, Self>) -> Vec<f64> {
        match &slf.as_super().inner {
            Inner::Boost(b) => (0..b.n_members()).map(|i| b.member_weight(i)).collect(),
            _ => Vec::new(),
        }
    }
}

/// Linear classifier trained by SGD, one-vs-rest (scikit-learn's
/// `SGDClassifier.partial_fit` update). `loss`: "hinge", "log_loss",
/// "modified_huber", "squared_hinge", "perceptron". `penalty`: "l2" or None.
/// `learning_rate`: "optimal", "constant", "invscaling", "pa1", "pa2" (the
/// Passive-Aggressive rules, with `eta0` as the maximum step).
#[pyclass(extends = PyClassifier, name = "LinearClassifier", module = "fugaxml")]
struct PyLinear;

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, loss="hinge", penalty=Some("l2"), alpha=1e-4,
        learning_rate="optimal", eta0=0.01, power_t=0.5, fit_intercept=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        loss: &str,
        penalty: Option<&str>,
        alpha: f64,
        learning_rate: &str,
        eta0: f64,
        power_t: f64,
        fit_intercept: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let cfg = rs::LinearConfig {
            loss: match loss {
                "hinge" => rs::Loss::Hinge,
                "log_loss" => rs::Loss::LogLoss,
                "modified_huber" => rs::Loss::ModifiedHuber,
                "squared_hinge" => rs::Loss::SquaredHinge,
                "perceptron" => rs::Loss::Perceptron,
                o => return Err(PyValueError::new_err(format!("unsupported loss '{o}'"))),
            },
            alpha,
            l2: match penalty {
                Some("l2") => true,
                None => false,
                Some(o) => return Err(PyValueError::new_err(format!("unsupported penalty '{o}' (use 'l2' or None)"))),
            },
            learning_rate: match learning_rate {
                "optimal" => rs::LearningRate::Optimal,
                "constant" => rs::LearningRate::Constant,
                "invscaling" => rs::LearningRate::InvScaling { power_t },
                "pa1" => rs::LearningRate::PassiveAggressive1,
                "pa2" => rs::LearningRate::PassiveAggressive2,
                o => return Err(PyValueError::new_err(format!("unsupported learning_rate '{o}'"))),
            },
            eta0,
            fit_intercept,
        };
        let m = rs::LinearClassifier::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Linear(m) }).add_subclass(Self))
    }

    /// Weights, one row per hyperplane (a single row for two classes).
    #[getter]
    fn coef(slf: PyRef<'_, Self>) -> Vec<Vec<f64>> {
        match &slf.as_super().inner {
            Inner::Linear(m) => (0..m.n_planes()).map(|i| m.coef(i)).collect(),
            _ => Vec::new(),
        }
    }

    #[getter]
    fn intercept(slf: PyRef<'_, Self>) -> Vec<f64> {
        match &slf.as_super().inner {
            Inner::Linear(m) => (0..m.n_planes()).map(|i| m.intercept(i)).collect(),
            _ => Vec::new(),
        }
    }
}

/// Stochastic Gradient Tree classifier (Gouk et al., ACML 2019): a tree grown
/// from the gradients of the logistic (two classes) or softmax loss.
#[pyclass(extends = PyClassifier, name = "StochasticGradientTree", module = "fugaxml")]
struct PySgt;

#[pymethods]
impl PySgt {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, grace_period=200, lambda_=0.1, warm_start=1000,
        confidence=1e-6, disable_resplits=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        grace_period: u32,
        lambda_: f64,
        warm_start: u32,
        confidence: f64,
        disable_resplits: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let cfg = rs::SgtConfig { grace_period, lambda: lambda_, warm_start, confidence, disable_resplits };
        let m = rs::StochasticGradientTree::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Sgt(m) }).add_subclass(Self))
    }

    /// (nodes, leaves, depth)
    #[getter]
    fn node_counts(slf: PyRef<'_, Self>) -> (usize, usize, usize) {
        match &slf.as_super().inner {
            Inner::Sgt(t) => t.node_counts(),
            _ => (0, 0, 0),
        }
    }
}

/// Streaming Gradient Boosted Trees (Gunasekara et al., 2024): boosting of
/// streaming regressors with the logistic loss, one chain per class.
/// Parameters as the "sgbr" kind of `Regressor` (`base`: "fimtdd",
/// "bagged_fimtdd" or "sgt", `base_params`: dict, `bag_size`,
/// `boosting_iterations`, `percentage_of_features`, `learning_rate`,
/// `disable_one_hot`, `multiply_hessian_by`, `skip_training`, `seed`).
#[pyclass(extends = PyClassifier, name = "StreamingGradientBoostedTrees", module = "fugaxml")]
struct PySgbt;

#[pymethods]
impl PySgbt {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, **params))]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let mut seen = 0usize;
        let mut get = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let v = params.map(|p| p.get_item(name)).transpose()?.flatten();
            seen += v.is_some() as usize;
            Ok(v)
        };
        let cfg = sgbt_config(&mut get, rs::SgbtConfig::classification())?;
        if params.is_some_and(|p| p.len() != seen) {
            return Err(PyTypeError::new_err("unexpected parameter for StreamingGradientBoostedTrees"));
        }
        let m = rs::StreamingGradientBoostedTrees::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Sgbt(m) }).add_subclass(Self))
    }
}

/// Extremely Fast Decision Tree (Hoeffding Anytime Tree): splits as soon as
/// the best attribute beats not splitting, and re-evaluates its split nodes
/// every `min_samples_reevaluate` instances.
#[pyclass(extends = PyClassifier, name = "EFDT", module = "fugaxml")]
struct PyEfdt;

#[pymethods]
impl PyEfdt {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, grace_period=200.0, min_samples_reevaluate=200,
        split_confidence=1e-3, tie_threshold=0.05, split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0.0,
        binary_splits=false, numeric_bins=10, nb_zero_fallback=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        grace_period: f64,
        min_samples_reevaluate: u64,
        split_confidence: f64,
        tie_threshold: f64,
        split_criterion: &str,
        leaf_prediction: &str,
        nb_threshold: f64,
        binary_splits: bool,
        numeric_bins: u32,
        nb_zero_fallback: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let cfg = tree_config(
            grace_period, split_confidence, tie_threshold, split_criterion, leaf_prediction, nb_threshold, binary_splits,
            true, numeric_bins, None, 0, false, None, 1, nb_zero_fallback, "stop",
        )?;
        let m = rs::Efdt::new(schema, cfg, min_samples_reevaluate).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Efdt(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_nodes(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Efdt(t) => t.shape().0,
            _ => 0,
        }
    }

    #[getter]
    fn n_leaves(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Efdt(t) => t.shape().1,
            _ => 0,
        }
    }

    #[getter]
    fn depth(slf: PyRef<'_, Self>) -> u32 {
        match &slf.as_super().inner {
            Inner::Efdt(t) => t.shape().2,
            _ => 0,
        }
    }

    /// Subtrees replaced by a split on a different attribute.
    #[getter]
    fn n_replacements(slf: PyRef<'_, Self>) -> u64 {
        match &slf.as_super().inner {
            Inner::Efdt(t) => t.n_replacements(),
            _ => 0,
        }
    }
}

/// Hoeffding Adaptive Tree: a Hoeffding Tree whose nodes monitor their error
/// with ADWIN and grow alternate subtrees that replace them after a drift.
#[pyclass(extends = PyClassifier, name = "HoeffdingAdaptiveTree", module = "fugaxml")]
struct PyHat;

#[pymethods]
impl PyHat {
    #[new]
    #[pyo3(signature = (n_features, n_classes, categorical=None, *, grace_period=200.0, split_confidence=1e-3,
        tie_threshold=0.05, split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0.0, binary_splits=false,
        no_pre_prune=true, numeric_bins=10, seed=1, nb_zero_fallback=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        n_classes: usize,
        categorical: Option<Vec<u32>>,
        grace_period: f64,
        split_confidence: f64,
        tie_threshold: f64,
        split_criterion: &str,
        leaf_prediction: &str,
        nb_threshold: f64,
        binary_splits: bool,
        no_pre_prune: bool,
        numeric_bins: u32,
        seed: u64,
        nb_zero_fallback: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let schema = make_schema(n_features, n_classes, categorical)?;
        let cfg = tree_config(
            grace_period, split_confidence, tie_threshold, split_criterion, leaf_prediction, nb_threshold, binary_splits,
            no_pre_prune, numeric_bins, None, 0, false, None, seed, nb_zero_fallback, "stop",
        )?;
        let m = rs::HoeffdingAdaptiveTree::new(schema, cfg).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Hat(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_nodes(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Hat(t) => t.shape().0,
            _ => 0,
        }
    }

    #[getter]
    fn depth(slf: PyRef<'_, Self>) -> u32 {
        match &slf.as_super().inner {
            Inner::Hat(t) => t.shape().2,
            _ => 0,
        }
    }

    /// (alternate subtrees started, switched in, pruned).
    #[getter]
    fn alternates(slf: PyRef<'_, Self>) -> (u64, u64, u64) {
        match &slf.as_super().inner {
            Inner::Hat(t) => {
                let c = t.counters();
                (c.alternates, c.switched, c.pruned)
            }
            _ => (0, 0, 0),
        }
    }
}

/// Dynamic Weighted Majority. `base` is an untrained NaiveBayes or HoeffdingTree.
#[pyclass(extends = PyClassifier, name = "DynamicWeightedMajority", module = "fugaxml")]
struct PyDwm;

#[pymethods]
impl PyDwm {
    #[new]
    #[pyo3(signature = (base, *, period=50, beta=0.5, theta=0.01, max_experts=10000))]
    fn new(base: PyRef<'_, PyClassifier>, period: u64, beta: f64, theta: f64, max_experts: usize) -> PyResult<PyClassInitializer<Self>> {
        let base = base_from(&base)?;
        let m = rs::DynamicWeightedMajority::new(schema_of(&base), base, period, beta, theta, max_experts).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Dwm(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_experts(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Dwm(d) => d.n_experts(),
            _ => 0,
        }
    }

    #[getter]
    fn weights(slf: PyRef<'_, Self>) -> Vec<f64> {
        match &slf.as_super().inner {
            Inner::Dwm(d) => d.weights().to_vec(),
            _ => Vec::new(),
        }
    }
}

/// Online Smooth Boost. `base` is an untrained NaiveBayes or HoeffdingTree.
#[pyclass(extends = PyClassifier, name = "OnlineSmoothBoost", module = "fugaxml")]
struct PySmoothBoost;

#[pymethods]
impl PySmoothBoost {
    #[new]
    #[pyo3(signature = (base, *, n_models=100, gamma=0.1))]
    fn new(base: PyRef<'_, PyClassifier>, n_models: usize, gamma: f64) -> PyResult<PyClassInitializer<Self>> {
        let base = base_from(&base)?;
        let m = rs::OnlineSmoothBoost::new(schema_of(&base), base, n_models, gamma).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Smooth(m) }).add_subclass(Self))
    }

    #[getter]
    fn n_models(slf: PyRef<'_, Self>) -> usize {
        match &slf.as_super().inner {
            Inner::Smooth(b) => b.n_members(),
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Regression
// ---------------------------------------------------------------------------

#[derive(serde::Serialize, serde::Deserialize)]
enum RInner {
    Mean(rs::TargetMean),
    NoChange(rs::NoChangeRegressor),
    Knn(rs::KnnRegressor),
    Linear(rs::LinearRegressor),
    Fimtdd(rs::Fimtdd),
    Orto(rs::Orto),
    ArfFimtdd(rs::ArfFimtdd),
    Arf(Box<rs::AdaptiveRandomForestRegressor>),
    Soknl(Box<rs::Soknl>),
    Shrubs(Box<rs::ShrubsRegressor>),
    Sgt(rs::SgtRegressor),
    Sgbr(Box<rs::StreamingGradientBoostedRegression>),
    ShR(Box<rs::SuccessiveHalvingRegressor<RInner>>),
    BanditR(Box<rs::BanditRegressor<RInner>>),
    AmsR(Box<rs::AdaptiveModelSelectionRegressor<RInner>>),
}

impl RInner {
    fn get(&self) -> &dyn rs::Regressor {
        match self {
            RInner::Mean(m) => m,
            RInner::NoChange(m) => m,
            RInner::Knn(m) => m,
            RInner::Linear(m) => m,
            RInner::Fimtdd(m) => m,
            RInner::Orto(m) => m,
            RInner::ArfFimtdd(m) => m,
            RInner::Arf(m) => &**m,
            RInner::Soknl(m) => &**m,
            RInner::Shrubs(m) => &**m,
            RInner::Sgt(m) => m,
            RInner::Sgbr(m) => &**m,
            RInner::ShR(m) => &**m,
            RInner::BanditR(m) => &**m,
            RInner::AmsR(m) => &**m,
        }
    }
    fn get_mut(&mut self) -> &mut dyn rs::Regressor {
        match self {
            RInner::Mean(m) => m,
            RInner::NoChange(m) => m,
            RInner::Knn(m) => m,
            RInner::Linear(m) => m,
            RInner::Fimtdd(m) => m,
            RInner::Orto(m) => m,
            RInner::ArfFimtdd(m) => m,
            RInner::Arf(m) => &mut **m,
            RInner::Soknl(m) => &mut **m,
            RInner::Shrubs(m) => &mut **m,
            RInner::Sgt(m) => m,
            RInner::Sgbr(m) => &mut **m,
            RInner::ShR(m) => &mut **m,
            RInner::BanditR(m) => &mut **m,
            RInner::AmsR(m) => &mut **m,
        }
    }
}

impl rs::Regressor for RInner {
    fn schema(&self) -> &rs::Schema {
        self.get().schema()
    }
    fn learn(&mut self, x: &[f64], y: f64, w: f64) {
        self.get_mut().learn(x, y, w)
    }
    fn predict(&self, x: &[f64]) -> f64 {
        self.get().predict(x)
    }
    fn reset(&mut self) {
        self.get_mut().reset()
    }
    fn model_bytes(&self) -> usize {
        self.get().model_bytes()
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[f64], w: Option<&[f64]>, out: &mut [f64]) {
        self.get_mut().prequential_block(xs, ys, w, out)
    }
}

impl RInner {
    fn duplicate(&self) -> PyResult<RInner> {
        let bytes = rs::persist::encode("py_regressor", self).map_err(to_py_err)?;
        rs::persist::decode("py_regressor", &bytes).map_err(to_py_err)
    }
}

/// Copies of the native regressors in `models` (a sequence of `_core.Regressor`).
fn rpool_from(models: &Bound<'_, PyAny>) -> PyResult<Vec<RInner>> {
    let mut out = Vec::new();
    for m in models.try_iter()? {
        let m = m?;
        let r = m.cast::<PyRegressor>().map_err(|_| PyTypeError::new_err("models must be fugaxml native regressors"))?;
        out.push(r.borrow().inner.duplicate()?);
    }
    Ok(out)
}

fn regression_metric(name: &str) -> PyResult<rs::RegressionSelectionMetric> {
    rs::RegressionSelectionMetric::parse(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown metric '{name}': use 'rmse', 'mae' or 'r2'")))
}

type ParamGetter<'a, 'py> = &'a mut dyn FnMut(&str) -> PyResult<Option<Bound<'py, PyAny>>>;

/// Reads the parameters of the ARF regressor (also the forest of SOKNL).
fn arf_reg_config(get: ParamGetter<'_, '_>) -> PyResult<rs::ArfRegConfig> {
    let mut cfg = rs::ArfRegConfig::default();
    if let Some(v) = get("n_models")? {
        cfg.n_trees = v.extract::<usize>()?;
    }
    if let Some(v) = get("max_features")? {
        cfg.max_features = if let Ok(s) = v.extract::<String>() {
            match s.as_str() {
                "sqrt" => rs::MaxFeatures::Sqrt,
                "all" => rs::MaxFeatures::All,
                o => return Err(PyValueError::new_err(format!("unknown max_features '{o}'"))),
            }
        } else if let Ok(n) = v.extract::<usize>() {
            rs::MaxFeatures::Fixed(n)
        } else {
            rs::MaxFeatures::Fraction(v.extract::<f64>()?)
        };
    }
    for (name, field) in [("lambda_param", &mut cfg.lambda), ("drift_delta", &mut cfg.drift_delta), ("warning_delta", &mut cfg.warning_delta)] {
        if let Some(v) = get(name)? {
            *field = v.extract::<f64>()?;
        }
    }
    for (name, field) in [("drift_detection", &mut cfg.drift_detection), ("background_learner", &mut cfg.background_learner)] {
        if let Some(v) = get(name)? {
            *field = v.extract::<bool>()?;
        }
    }
    cfg.tree = rs::FimtddConfig { grace_period: 50, split_confidence: 0.01, ..rs::FimtddConfig::default() };
    fimtdd_config_into(&mut cfg.tree, get)?;
    cfg.seed = cfg.tree.seed;
    Ok(cfg)
}

/// Reads the FIMT-DD parameters present in the keyword arguments.
fn fimtdd_config_into(cfg: &mut rs::FimtddConfig, get: ParamGetter<'_, '_>) -> PyResult<()> {
    for (name, field) in [
        ("grace_period", &mut cfg.grace_period),
        ("alternate_tree_t_min", &mut cfg.alternate_tree_t_min),
        ("alternate_tree_time", &mut cfg.alternate_tree_time),
    ] {
        if let Some(v) = get(name)? {
            *field = v.extract::<u32>()?;
        }
    }
    for (name, field) in [
        ("split_confidence", &mut cfg.split_confidence),
        ("tie_threshold", &mut cfg.tie_threshold),
        ("page_hinckley_alpha", &mut cfg.page_hinckley_alpha),
        ("page_hinckley_threshold", &mut cfg.page_hinckley_threshold),
        ("alternate_tree_fading_factor", &mut cfg.alternate_tree_fading_factor),
        ("learning_ratio", &mut cfg.learning_ratio),
        ("learning_ratio_decay_factor", &mut cfg.learning_ratio_decay_factor),
    ] {
        if let Some(v) = get(name)? {
            *field = v.extract::<f64>()?;
        }
    }
    for (name, field) in [
        ("regression_tree", &mut cfg.regression_tree),
        ("learning_ratio_const", &mut cfg.learning_ratio_const),
    ] {
        if let Some(v) = get(name)? {
            *field = v.extract::<bool>()?;
        }
    }
    if let Some(v) = get("seed")? {
        cfg.seed = v.extract::<u64>()?;
    }
    Ok(())
}

/// Reads the Stochastic Gradient Tree parameters present in the keyword arguments.
fn sgt_config(get: ParamGetter<'_, '_>) -> PyResult<rs::SgtConfig> {
    let mut cfg = rs::SgtConfig::default();
    for (name, field) in [("grace_period", &mut cfg.grace_period), ("warm_start", &mut cfg.warm_start)] {
        if let Some(v) = get(name)? {
            *field = v.extract::<u32>()?;
        }
    }
    for (name, field) in [("lambda_", &mut cfg.lambda), ("confidence", &mut cfg.confidence)] {
        if let Some(v) = get(name)? {
            *field = v.extract::<f64>()?;
        }
    }
    if let Some(v) = get("disable_resplits")? {
        cfg.disable_resplits = v.extract::<bool>()?;
    }
    Ok(cfg)
}

/// Reads the SGBT/SGBR parameters present in the keyword arguments.
fn sgbt_config(get: ParamGetter<'_, '_>, mut cfg: rs::SgbtConfig) -> PyResult<rs::SgbtConfig> {
    let base = get("base")?.map(|v| v.extract::<String>()).transpose()?;
    let bp = get("base_params")?;
    let bp = bp.as_ref().map(|v| v.cast::<PyDict>()).transpose().map_err(|_| PyTypeError::new_err("base_params must be a dict"))?;
    let bag = get("bag_size")?.map(|v| v.extract::<usize>()).transpose()?;
    let mut bseen = 0usize;
    let mut bget = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        let v = bp.map(|p| p.get_item(name)).transpose()?.flatten();
        bseen += v.is_some() as usize;
        Ok(v)
    };
    if let Some(b) = base.as_deref() {
        cfg.base = match b {
            "fimtdd" => rs::SgbtBase::Fimtdd(fimtdd_config(&mut bget)?),
            "bagged_fimtdd" => rs::SgbtBase::BaggedFimtdd { n: bag.unwrap_or(10), tree: fimtdd_config(&mut bget)? },
            "sgt" => rs::SgbtBase::Sgt(sgt_config(&mut bget)?),
            o => return Err(PyValueError::new_err(format!("unknown base learner '{o}'"))),
        };
    }
    if bp.is_some_and(|p| p.len() != bseen) {
        return Err(PyTypeError::new_err("unexpected parameter in base_params"));
    }
    for (name, field) in [("boosting_iterations", &mut cfg.boosting_iterations)] {
        if let Some(v) = get(name)? {
            *field = v.extract::<usize>()?;
        }
    }
    for (name, field) in [
        ("percentage_of_features", &mut cfg.percentage_of_features),
        ("multiply_hessian_by", &mut cfg.multiply_hessian_by),
        ("skip_training", &mut cfg.skip_training),
    ] {
        if let Some(v) = get(name)? {
            *field = v.extract::<u32>()?;
        }
    }
    if let Some(v) = get("learning_rate")? {
        cfg.learning_rate = v.extract::<f64>()?;
    }
    if let Some(v) = get("disable_one_hot")? {
        cfg.disable_one_hot = v.extract::<bool>()?;
    }
    if let Some(v) = get("seed")? {
        cfg.seed = v.extract::<u64>()?;
    }
    Ok(cfg)
}

fn fimtdd_config(get: ParamGetter<'_, '_>) -> PyResult<rs::FimtddConfig> {
    let mut cfg = rs::FimtddConfig::default();
    fimtdd_config_into(&mut cfg, get)?;
    Ok(cfg)
}

fn regression_metrics<'py>(py: Python<'py>, m: &rs::RegressionMetrics, n_features: usize) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("instances", m.instances())?;
    d.set_item("mae", m.mae())?;
    d.set_item("rmse", m.rmse())?;
    d.set_item("rmae", m.rmae())?;
    d.set_item("rrmse", m.rrmse())?;
    d.set_item("r2", m.r2())?;
    d.set_item("adjusted_r2", m.adjusted_r2(n_features))?;
    Ok(d)
}

fn borrow_targets<'py>(y: &Bound<'py, PyAny>, n_rows: usize) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let arr = y
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyTypeError::new_err("y must be a 1-D numpy.ndarray with dtype float64"))?;
    if !arr.is_contiguous() {
        return Err(PyValueError::new_err("y must be contiguous"));
    }
    if arr.len() != n_rows {
        return Err(PyValueError::new_err(format!("X has {n_rows} rows but y has {} values", arr.len())));
    }
    arr.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Regressor: `Regressor(kind, n_features, categorical=None, **params)`.
///
/// Kinds and parameters: "target_mean" (`fading`, default 1.0 = plain mean),
/// "no_change", "knn" (`k`=3, `window_size`=1000, `median`=False), "linear"
/// (`loss`: "squared_error", "huber", "epsilon_insensitive",
/// "squared_epsilon_insensitive"; `penalty`: "l2"/None; `alpha`, `epsilon`,
/// `learning_rate`: "invscaling", "constant", "optimal", "pa1", "pa2";
/// `eta0`, `power_t`, `fit_intercept`; defaults are scikit-learn's
/// `SGDRegressor`).
#[pyclass(name = "Regressor", module = "fugaxml")]
struct PyRegressor {
    inner: RInner,
}

#[pymethods]
impl PyRegressor {
    #[new]
    #[pyo3(signature = (kind, n_features, categorical=None, **params))]
    fn new(kind: &str, n_features: usize, categorical: Option<Vec<u32>>, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kinds = make_schema(n_features, 2, categorical)?.kinds().to_vec();
        let schema = Arc::new(rs::Schema::regression(kinds).map_err(to_py_err)?);
        let mut seen = 0usize;
        let mut get = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let v = params.map(|p| p.get_item(name)).transpose()?.flatten();
            seen += v.is_some() as usize;
            Ok(v)
        };
        let inner = match kind {
            "target_mean" => {
                let fading = get("fading")?.map(|v| v.extract::<f64>()).transpose()?.unwrap_or(1.0);
                RInner::Mean(rs::TargetMean::fading(schema, fading).map_err(to_py_err)?)
            }
            "no_change" => RInner::NoChange(rs::NoChangeRegressor::new(schema)),
            "knn" => {
                let k = get("k")?.map(|v| v.extract::<usize>()).transpose()?.unwrap_or(3);
                let w = get("window_size")?.map(|v| v.extract::<usize>()).transpose()?.unwrap_or(1000);
                let median = get("median")?.map(|v| v.extract::<bool>()).transpose()?.unwrap_or(false);
                RInner::Knn(rs::KnnRegressor::new(schema, k, w, median).map_err(to_py_err)?)
            }
            "linear" => {
                let mut cfg = rs::LinearRegressorConfig::sgd();
                if let Some(v) = get("loss")? {
                    cfg.loss = match v.extract::<String>()?.as_str() {
                        "squared_error" => rs::RegressionLoss::SquaredError,
                        "huber" => rs::RegressionLoss::Huber,
                        "epsilon_insensitive" => rs::RegressionLoss::EpsilonInsensitive,
                        "squared_epsilon_insensitive" => rs::RegressionLoss::SquaredEpsilonInsensitive,
                        o => return Err(PyValueError::new_err(format!("unsupported loss '{o}'"))),
                    };
                }
                if let Some(v) = get("penalty")? {
                    cfg.l2 = match v.extract::<Option<String>>()?.as_deref() {
                        Some("l2") => true,
                        None => false,
                        Some(o) => return Err(PyValueError::new_err(format!("unsupported penalty '{o}' (use 'l2' or None)"))),
                    };
                }
                let power_t = get("power_t")?.map(|v| v.extract::<f64>()).transpose()?.unwrap_or(0.25);
                if let Some(v) = get("learning_rate")? {
                    cfg.learning_rate = match v.extract::<String>()?.as_str() {
                        "invscaling" => rs::LearningRate::InvScaling { power_t },
                        "constant" => rs::LearningRate::Constant,
                        "optimal" => rs::LearningRate::Optimal,
                        "pa1" => rs::LearningRate::PassiveAggressive1,
                        "pa2" => rs::LearningRate::PassiveAggressive2,
                        o => return Err(PyValueError::new_err(format!("unsupported learning_rate '{o}'"))),
                    };
                } else {
                    cfg.learning_rate = rs::LearningRate::InvScaling { power_t };
                }
                for (name, field) in [("alpha", &mut cfg.alpha), ("epsilon", &mut cfg.epsilon), ("eta0", &mut cfg.eta0)] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<f64>()?;
                    }
                }
                if let Some(v) = get("fit_intercept")? {
                    cfg.fit_intercept = v.extract::<bool>()?;
                }
                RInner::Linear(rs::LinearRegressor::new(schema, cfg).map_err(to_py_err)?)
            }
            "fimtdd" => RInner::Fimtdd(rs::Fimtdd::new(schema, fimtdd_config(&mut get)?).map_err(to_py_err)?),
            "orto" => {
                let mut orto = rs::OrtoConfig::default();
                for (name, field) in [("max_trees", &mut orto.max_trees), ("max_option_level", &mut orto.max_option_level)] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<u32>()?;
                    }
                }
                for (name, field) in [("option_decay_factor", &mut orto.option_decay_factor), ("option_fading_factor", &mut orto.option_fading_factor)] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<f64>()?;
                    }
                }
                if let Some(v) = get("option_aggregation")? {
                    orto.aggregation = match v.extract::<String>()?.as_str() {
                        "average" => rs::OptionAggregation::Average,
                        "best_tree" => rs::OptionAggregation::BestTree,
                        o => return Err(PyValueError::new_err(format!("unknown option_aggregation '{o}' (use 'average' or 'best_tree')"))),
                    };
                }
                RInner::Orto(rs::Orto::new(schema, fimtdd_config(&mut get)?, orto).map_err(to_py_err)?)
            }
            "arf_fimtdd" => {
                let k = get("subspace_size")?.map(|v| v.extract::<usize>()).transpose()?.unwrap_or(2);
                RInner::ArfFimtdd(rs::ArfFimtdd::new(schema, fimtdd_config(&mut get)?, k).map_err(to_py_err)?)
            }
            "arf" => RInner::Arf(Box::new(rs::AdaptiveRandomForestRegressor::new(schema, arf_reg_config(&mut get)?).map_err(to_py_err)?)),
            "soknl" => {
                let mut cfg = rs::SoknlConfig { forest: arf_reg_config(&mut get)?, ..rs::SoknlConfig::default() };
                if let Some(v) = get("self_optimising")? {
                    cfg.self_optimising = v.extract::<bool>()?;
                }
                if let Some(v) = get("k")? {
                    cfg.k = v.extract::<usize>()?;
                }
                RInner::Soknl(Box::new(rs::Soknl::new(schema, cfg).map_err(to_py_err)?))
            }
            "shrubs" => {
                let mut cfg = rs::ShrubsConfig::default();
                if let Some(v) = get("step_size")? {
                    cfg.step_size = v.extract::<Option<f64>>()?;
                }
                if let Some(v) = get("ensemble_regularizer")? {
                    cfg.ensemble_regularizer = match v.extract::<String>()?.as_str() {
                        "hard-L0" => rs::EnsembleRegularizer::HardL0,
                        "L0" => rs::EnsembleRegularizer::L0,
                        "L1" => rs::EnsembleRegularizer::L1,
                        "none" => rs::EnsembleRegularizer::None,
                        o => return Err(PyValueError::new_err(format!("unknown ensemble_regularizer '{o}'"))),
                    };
                }
                for (name, field) in [("l_ensemble_reg", &mut cfg.l_ensemble_reg), ("l_l2_reg", &mut cfg.l_l2_reg), ("l_tree_reg", &mut cfg.l_tree_reg)] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<f64>()?;
                    }
                }
                for (name, field) in [("normalize_weights", &mut cfg.normalize_weights), ("update_leaves", &mut cfg.update_leaves)] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<bool>()?;
                    }
                }
                for (name, field) in [
                    ("burnin_steps", &mut cfg.burnin_steps),
                    ("batch_size", &mut cfg.batch_size),
                    ("min_samples_split", &mut cfg.tree.min_samples_split),
                    ("min_samples_leaf", &mut cfg.tree.min_samples_leaf),
                ] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<usize>()?;
                    }
                }
                if let Some(v) = get("max_depth")? {
                    cfg.tree.max_depth = v.extract::<Option<usize>>()?;
                }
                if let Some(v) = get("seed")? {
                    cfg.seed = v.extract::<u64>()?;
                }
                RInner::Shrubs(Box::new(rs::ShrubsRegressor::new(schema, cfg).map_err(to_py_err)?))
            }
            "sgt" => RInner::Sgt(rs::SgtRegressor::new(schema, sgt_config(&mut get)?).map_err(to_py_err)?),
            "sgbr" => {
                let cfg = sgbt_config(&mut get, rs::SgbtConfig::regression())?;
                RInner::Sgbr(Box::new(rs::StreamingGradientBoostedRegression::new(schema, cfg).map_err(to_py_err)?))
            }
            o => return Err(PyValueError::new_err(format!("unknown regressor kind '{o}'"))),
        };
        if params.is_some_and(|p| p.len() != seen) {
            return Err(PyTypeError::new_err(format!("unexpected parameter for regressor '{kind}'")));
        }
        Ok(Self { inner })
    }

    /// Successive halving over copies of the native regressors `models`.
    #[staticmethod]
    #[pyo3(signature = (models, *, max_instances=None, budget=None, eta=2.0, min_models=1, n_jobs=1, metric="rmse"))]
    #[allow(clippy::too_many_arguments)]
    fn successive_halving(
        models: &Bound<'_, PyAny>,
        max_instances: Option<u64>,
        budget: Option<u64>,
        eta: f64,
        min_models: usize,
        n_jobs: usize,
        metric: &str,
    ) -> PyResult<Self> {
        let m = rs::SuccessiveHalvingRegressor::new(rpool_from(models)?, max_instances, budget, eta, min_models, n_jobs, regression_metric(metric)?)
            .map_err(to_py_err)?;
        Ok(Self { inner: RInner::ShR(Box::new(m)) })
    }

    /// Epsilon-greedy bandit over copies of the native regressors `models`.
    #[staticmethod]
    #[pyo3(signature = (models, *, epsilon=0.1, burn_in=100, seed=1, metric="rmse"))]
    fn bandit(models: &Bound<'_, PyAny>, epsilon: f64, burn_in: u64, seed: u64, metric: &str) -> PyResult<Self> {
        let m = rs::BanditRegressor::new(rpool_from(models)?, epsilon, burn_in, seed, regression_metric(metric)?).map_err(to_py_err)?;
        Ok(Self { inner: RInner::BanditR(Box::new(m)) })
    }

    /// Adaptive model selection over copies of the native regressors `models`.
    #[staticmethod]
    #[pyo3(signature = (models, *, window_size=vec![250, 500, 1000, 2000], top_m=vec![1, 3, 5], metric="rmse", drift_delta=Some(0.002), min_window=50, reset_worst=0, n_jobs=1))]
    #[allow(clippy::too_many_arguments)]
    fn adaptive_selection(
        models: &Bound<'_, PyAny>,
        window_size: Vec<usize>,
        top_m: Vec<usize>,
        metric: &str,
        drift_delta: Option<f64>,
        min_window: usize,
        reset_worst: usize,
        n_jobs: usize,
    ) -> PyResult<Self> {
        let cfg = rs::AdaptiveRegressionConfig { window_sizes: window_size, top_ms: top_m, metric: regression_metric(metric)?, drift_delta, min_window, reset_worst };
        let m = rs::AdaptiveModelSelectionRegressor::new(rpool_from(models)?, cfg, n_jobs).map_err(to_py_err)?;
        Ok(Self { inner: RInner::AmsR(Box::new(m)) })
    }

    /// Copy of candidate `i` of an AutoML regressor.
    fn selector_model(&self, i: usize) -> PyResult<Self> {
        let models: &[RInner] = match &self.inner {
            RInner::ShR(m) => m.models(),
            RInner::BanditR(m) => m.models(),
            RInner::AmsR(m) => m.models(),
            _ => return Err(PyTypeError::new_err("not an AutoML regressor")),
        };
        let m = models.get(i).ok_or_else(|| PyValueError::new_err("model index out of range"))?;
        Ok(Self { inner: m.duplicate()? })
    }

    /// State of an AutoML regressor (None for the other kinds).
    fn selector_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let d = PyDict::new(py);
        match &self.inner {
            RInner::ShR(m) => {
                d.set_item("n_models", m.models().len())?;
                d.set_item("active_models", m.n_active())?;
                d.set_item("current_rung", m.n_rungs())?;
                d.set_item("budget", m.budget())?;
                d.set_item("budget_used", m.budget_used())?;
                d.set_item("iterations", m.iterations())?;
                d.set_item("instances_per_rung", m.instances_per_rung())?;
                d.set_item("rankings", m.rankings().to_vec())?;
                d.set_item("scores", m.scores())?;
                d.set_item("rmses", m.rmses())?;
                d.set_item("best_index", m.best_index())?;
            }
            RInner::BanditR(m) => {
                d.set_item("n_models", m.models().len())?;
                d.set_item("rewards", m.rewards().to_vec())?;
                d.set_item("counts", m.counts().to_vec())?;
                d.set_item("total_pulls", m.total_pulls())?;
                d.set_item("rounds", m.rounds())?;
                d.set_item("best_arm", m.best_arm())?;
                d.set_item("best_index", m.best_model_index())?;
                d.set_item("scores", m.scores())?;
                d.set_item("rmses", m.rmses())?;
            }
            RInner::AmsR(m) => {
                d.set_item("n_models", m.models().len())?;
                d.set_item("scores", m.scores())?;
                d.set_item("rmses", m.rmses())?;
                d.set_item("ranking", m.ranking())?;
                d.set_item("best_index", m.best_index())?;
                d.set_item("horizon", m.horizon())?;
                d.set_item("n_drifts", m.n_drifts())?;
                d.set_item("n_resets", m.n_resets())?;
                d.set_item("drift_points", m.drift_points().to_vec())?;
                d.set_item("seen", m.seen())?;
                d.set_item("policies", m.policies())?;
                d.set_item("policy_scores", m.policy_scores())?;
                d.set_item("chosen_policy", m.chosen_policy())?;
            }
            _ => return Ok(None),
        }
        Ok(Some(d))
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.get().schema().n_features()
    }

    #[getter]
    fn model_bytes(&self) -> usize {
        self.inner.get().model_bytes()
    }

    /// Update the model with one sample. `x`: float64 vector of `n_features` values; `y`: the target,
    /// which must be finite; `weight`: finite and >= 0.
    #[pyo3(signature = (x, y, weight=1.0))]
    fn learn_one(&mut self, x: PyReadonlyArray1<'_, f64>, y: f64, weight: f64) -> PyResult<()> {
        let x = x.as_slice()?;
        let schema = self.inner.get().schema();
        if x.len() != schema.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", schema.n_features(), x.len())));
        }
        schema.validate_features(x).map_err(to_py_err)?;
        if !y.is_finite() || !(weight >= 0.0 && weight.is_finite()) {
            return Err(PyValueError::new_err("y must be finite and weight finite and >= 0"));
        }
        self.inner.get_mut().learn(x, y, weight);
        Ok(())
    }

    /// Predicted target of one sample (float64 vector of `n_features` values).
    fn predict_one(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let x = x.as_slice()?;
        let schema = self.inner.get().schema();
        if x.len() != schema.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", schema.n_features(), x.len())));
        }
        schema.validate_features(x).map_err(to_py_err)?;
        Ok(self.inner.get().predict(x))
    }

    /// Update the model with a block: `X` has one row per sample and `y` one finite target per row.
    /// Every sample has weight 1.
    #[allow(non_snake_case)]
    fn learn<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>, y: &Bound<'py, PyAny>) -> PyResult<()> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        let yr = borrow_targets(y, xs.len() / nf)?;
        let ys = yr.as_slice()?;
        if let Some(bad) = ys.iter().position(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(format!("y[{bad}] is not finite")));
        }
        let m = self.inner.get_mut();
        m.schema().validate_features(xs).map_err(to_py_err)?;
        py.detach(|| {
            for (x, y) in xs.chunks_exact(nf).zip(ys) {
                m.learn(x, *y, 1.0);
            }
        });
        Ok(())
    }

    /// Predicted targets of a block `X`, one per row (float64 array).
    #[allow(non_snake_case)]
    fn predict<'py>(&self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        let m = self.inner.get();
        m.schema().validate_features(xs).map_err(to_py_err)?;
        let out: Vec<f64> = xs.chunks_exact(nf).map(|x| m.predict(x)).collect();
        Ok(out.into_pyarray(py))
    }

    /// Prequential (predict, score, train) evaluation of one block in Rust.
    /// Returns a dict: the cumulative metrics plus "windows" (list of dicts)
    /// and, if requested, "predictions".
    #[pyo3(signature = (X, y, window_size=0, store_predictions=false, block=0))]
    #[allow(non_snake_case)]
    fn prequential<'py>(
        &mut self,
        py: Python<'py>,
        X: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        window_size: usize,
        store_predictions: bool,
        block: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        let yr = borrow_targets(y, xs.len() / nf)?;
        let ys = yr.as_slice()?;
        let mut ev = rs::RegressionEvaluator::new(window_size).store_predictions(store_predictions).with_block(block);
        let m = self.inner.get_mut();
        let start = std::time::Instant::now();
        py.detach(|| ev.process(m, xs, ys, None)).map_err(to_py_err)?;
        let seconds = start.elapsed().as_secs_f64();
        let d = regression_metrics(py, ev.cumulative(), nf)?;
        let windows = PyList::empty(py);
        for w in ev.windows() {
            windows.append(regression_metrics(py, w, nf)?)?;
        }
        d.set_item("windows", windows)?;
        d.set_item("seconds", seconds)?;
        if let Some(p) = ev.predictions() {
            d.set_item("predictions", p.to_vec().into_pyarray(py))?;
        }
        Ok(d)
    }

    /// Forget everything learned (the configuration is kept).
    fn reset(&mut self) {
        self.inner.get_mut().reset()
    }

    /// Weights of a linear regressor (None for the other kinds).
    #[getter]
    fn coef(&self) -> Option<Vec<f64>> {
        match &self.inner {
            RInner::Linear(m) => Some(m.coef()),
            _ => None,
        }
    }

    #[getter]
    fn intercept(&self) -> Option<f64> {
        match &self.inner {
            RInner::Linear(m) => Some(m.intercept()),
            _ => None,
        }
    }

    /// Extra information of the tree regressors (None for the other kinds):
    /// node counts, trees of an option tree, drifts and warnings of a forest.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let d = PyDict::new(py);
        let counts = match &self.inner {
            RInner::Fimtdd(m) => m.node_counts(),
            RInner::Orto(m) => {
                d.set_item("trees", m.n_trees())?;
                m.node_counts()
            }
            RInner::ArfFimtdd(m) => m.node_counts(),
            RInner::Arf(m) => {
                let (drifts, warnings) = m.n_drifts_and_warnings();
                d.set_item("drifts", drifts)?;
                d.set_item("warnings", warnings)?;
                d.set_item("subspace_size", m.subspace_size())?;
                return Ok(Some(d));
            }
            RInner::Soknl(m) => {
                let (drifts, warnings) = m.forest().n_drifts_and_warnings();
                d.set_item("drifts", drifts)?;
                d.set_item("warnings", warnings)?;
                d.set_item("subspace_size", m.forest().subspace_size())?;
                d.set_item("k", m.k())?;
                return Ok(Some(d));
            }
            _ => return Ok(None),
        };
        d.set_item("leaves", counts.leaves)?;
        d.set_item("splits", counts.splits)?;
        d.set_item("alternates", counts.alternates)?;
        d.set_item("options", counts.options)?;
        Ok(Some(d))
    }

    /// Internal state of a tree regressor, one line per node (None for the
    /// other kinds). For tests and debugging; the format may change.
    fn describe(&self) -> Option<String> {
        match &self.inner {
            RInner::Fimtdd(m) => Some(m.describe()),
            RInner::Orto(m) => Some(m.describe()),
            RInner::ArfFimtdd(m) => Some(m.describe()),
            _ => None,
        }
    }

    /// The whole model (configuration and learned state) as bytes; `Regressor.from_bytes` rebuilds it.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("py_regressor", &self.inner).map_err(to_py_err)?))
    }

    /// Rebuild a regressor from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("py_regressor", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

// ---------------------------------------------------------------------------
// Stream clustering
// ---------------------------------------------------------------------------

#[derive(serde::Serialize, serde::Deserialize)]
enum CInner {
    CluStream(rs::CluStream),
    DenStream(rs::DenStream),
    ClusTree(rs::ClusTree),
}

impl CInner {
    fn get(&self) -> &dyn rs::Clusterer {
        match self {
            CInner::CluStream(m) => m,
            CInner::DenStream(m) => m,
            CInner::ClusTree(m) => m,
        }
    }
    fn get_mut(&mut self) -> &mut dyn rs::Clusterer {
        match self {
            CInner::CluStream(m) => m,
            CInner::DenStream(m) => m,
            CInner::ClusTree(m) => m,
        }
    }
}

fn clustering_dict<'py>(py: Python<'py>, c: &rs::Clustering, d: usize) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let flat: Vec<f64> = c.centers.iter().flatten().copied().collect();
    out.set_item("centers", Array2::from_shape_vec((c.len(), d), flat).expect("shape matches buffer").into_pyarray(py))?;
    out.set_item("radii", c.radii.clone().into_pyarray(py))?;
    out.set_item("weights", c.weights.clone().into_pyarray(py))?;
    Ok(out)
}

/// Stream clusterer: `Clusterer(kind, n_features, **params)`.
///
/// Kinds and parameters (defaults are CapyMOA's): "clustream"
/// (`time_window`=1000, `max_num_kernels`=100, `kernel_radi_factor`=2.0,
/// `k`=None: offline weighted k-means with k clusters, `n_init`=10 k-means
/// restarts, `seed`=1), "denstream" (`epsilon`=0.02, `beta`=0.2, `mu`=1.0,
/// `init_points`=1000, `offline`=2.0, `lambda_`=0.25, `speed`=100),
/// "clustree" (`horizon`=1000, `max_height`=8). Clusters are dicts with
/// "centers" (2-D array), "radii" and "weights".
#[pyclass(name = "Clusterer", module = "fugaxml")]
struct PyClusterer {
    inner: CInner,
}

#[pymethods]
impl PyClusterer {
    #[new]
    #[pyo3(signature = (kind, n_features, **params))]
    fn new(kind: &str, n_features: usize, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut seen = 0usize;
        let mut get = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let v = params.map(|p| p.get_item(name)).transpose()?.flatten();
            seen += v.is_some() as usize;
            Ok(v)
        };
        let inner = match kind {
            "clustream" => {
                let mut cfg = rs::CluStreamConfig::default();
                if let Some(v) = get("time_window")? {
                    cfg.time_window = v.extract::<u64>()?;
                }
                if let Some(v) = get("max_num_kernels")? {
                    cfg.max_num_kernels = v.extract::<usize>()?;
                }
                if let Some(v) = get("kernel_radi_factor")? {
                    cfg.kernel_radi_factor = v.extract::<f64>()?;
                }
                if let Some(v) = get("k")? {
                    cfg.k = v.extract::<Option<usize>>()?;
                }
                if let Some(v) = get("n_init")? {
                    cfg.n_init = v.extract::<usize>()?;
                }
                if let Some(v) = get("seed")? {
                    cfg.seed = v.extract::<u64>()?;
                }
                CInner::CluStream(rs::CluStream::new(n_features, cfg).map_err(to_py_err)?)
            }
            "denstream" => {
                let mut cfg = rs::DenStreamConfig::default();
                for (name, field) in [
                    ("epsilon", &mut cfg.epsilon),
                    ("beta", &mut cfg.beta),
                    ("mu", &mut cfg.mu),
                    ("offline", &mut cfg.offline),
                    ("lambda_", &mut cfg.lambda),
                ] {
                    if let Some(v) = get(name)? {
                        *field = v.extract::<f64>()?;
                    }
                }
                if let Some(v) = get("init_points")? {
                    cfg.init_points = v.extract::<usize>()?;
                }
                if let Some(v) = get("speed")? {
                    cfg.speed = v.extract::<u64>()?;
                }
                CInner::DenStream(rs::DenStream::new(n_features, cfg).map_err(to_py_err)?)
            }
            "clustree" => {
                let mut cfg = rs::ClusTreeConfig::default();
                if let Some(v) = get("horizon")? {
                    cfg.horizon = v.extract::<u64>()?;
                }
                if let Some(v) = get("max_height")? {
                    cfg.max_height = v.extract::<usize>()?;
                }
                CInner::ClusTree(rs::ClusTree::new(n_features, cfg).map_err(to_py_err)?)
            }
            o => return Err(PyValueError::new_err(format!("unknown clusterer kind '{o}'"))),
        };
        if params.is_some_and(|p| p.len() != seen) {
            return Err(PyTypeError::new_err(format!("unexpected parameter for clusterer '{kind}'")));
        }
        Ok(Self { inner })
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.get().n_features()
    }

    #[getter]
    fn n_seen(&self) -> u64 {
        self.inner.get().n_seen()
    }

    #[getter]
    fn model_bytes(&self) -> usize {
        self.inner.get().model_bytes()
    }

    /// True when the clusterer has an offline (macro-clustering) step.
    #[getter]
    fn has_macro(&self) -> bool {
        match &self.inner {
            CInner::CluStream(m) => m.config().k.is_some(),
            CInner::DenStream(_) => true,
            CInner::ClusTree(_) => false,
        }
    }

    /// Update the clustering with one point (float64 vector of `n_features` finite values; missing values
    /// are not accepted).
    fn learn_one(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let x = x.as_slice()?;
        let nf = self.n_features();
        if x.len() != nf {
            return Err(PyValueError::new_err(format!("x must have {nf} values, got {}", x.len())));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("x must be finite (clusterers do not accept missing values)"));
        }
        self.inner.get_mut().learn(x);
        Ok(())
    }

    /// Learns every row of `X` in Rust.
    #[allow(non_snake_case)]
    fn learn<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<()> {
        self.learn_snapshots(py, X, 0).map(|_| ())
    }

    /// Learns every row of `X` in Rust and returns a snapshot (dict with
    /// "instances", "micro" and "macro", None without offline step) every
    /// `every` instances, counted from the clusterer's creation as in
    /// CapyMOA's `ClusteringEvaluator`; `every=0` returns no snapshot.
    #[allow(non_snake_case)]
    fn learn_snapshots<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>, every: u64) -> PyResult<Bound<'py, PyList>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        if let Some(bad) = xs.iter().position(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(format!("X[{}, {}] is not finite (clusterers do not accept missing values)", bad / nf, bad % nf)));
        }
        let m = self.inner.get_mut();
        let snaps: Vec<(u64, rs::Clustering, Option<rs::Clustering>)> = py.detach(|| {
            let mut out = Vec::new();
            for x in xs.chunks_exact(nf) {
                m.learn(x);
                if every > 0 && m.n_seen() % every == 0 {
                    out.push((m.n_seen(), m.micro_clusters(), m.macro_clusters()));
                }
            }
            out
        });
        let list = PyList::empty(py);
        for (n, micro, mac) in snaps {
            let d = PyDict::new(py);
            d.set_item("instances", n)?;
            d.set_item("micro", clustering_dict(py, &micro, nf)?)?;
            match mac {
                Some(c) => d.set_item("macro", clustering_dict(py, &c, nf)?)?,
                None => d.set_item("macro", py.None())?,
            }
            list.append(d)?;
        }
        Ok(list)
    }

    /// The current micro-clusters as a dict of arrays: "centers" (one row per cluster), "radii" and
    /// "weights".
    fn micro_clusters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        clustering_dict(py, &self.inner.get().micro_clusters(), self.n_features())
    }

    /// Macro-clusters, or None when the clusterer has no offline step.
    fn macro_clusters<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner.get().macro_clusters().map(|c| clustering_dict(py, &c, self.n_features())).transpose()
    }

    /// Forget everything learned (the configuration is kept).
    fn reset(&mut self) {
        self.inner.get_mut().reset()
    }

    /// The whole clusterer (configuration and learned state) as bytes; `Clusterer.from_bytes` rebuilds it.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("py_clusterer", &self.inner).map_err(to_py_err)?))
    }

    /// Rebuild a clusterer from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("py_clusterer", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

// ---------------------------------------------------------------------------
// Anomaly detection
// ---------------------------------------------------------------------------

/// Half-Space Trees anomaly detector (features expected in [0, 1]; higher
/// score = more anomalous; 0.5 during the first window).
#[pyclass(name = "HalfSpaceTrees", module = "fugaxml")]
struct PyHalfSpaceTrees {
    inner: rs::HalfSpaceTrees,
}

#[pymethods]
impl PyHalfSpaceTrees {
    #[new]
    #[pyo3(signature = (n_features, *, window_size=250, n_trees=25, max_depth=15, anomaly_threshold=0.5, size_limit=0.1, seed=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_features: usize,
        window_size: u32,
        n_trees: usize,
        max_depth: u32,
        anomaly_threshold: f64,
        size_limit: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let schema = Arc::new(rs::Schema::regression(vec![rs::FeatureKind::Numeric; n_features]).map_err(to_py_err)?);
        let inner = rs::HalfSpaceTrees::new(schema, window_size, n_trees, max_depth, anomaly_threshold, size_limit, seed)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_features(&self) -> usize {
        rs::AnomalyDetector::schema(&self.inner).n_features()
    }

    #[getter]
    fn model_bytes(&self) -> usize {
        rs::AnomalyDetector::model_bytes(&self.inner)
    }

    /// Update the detector with one row (float64 vector of `n_features` values).
    fn learn_one(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        rs::AnomalyDetector::learn(&mut self.inner, x);
        Ok(())
    }

    /// Anomaly score of one row, without learning from it (higher = more anomalous).
    fn score_one(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        Ok(rs::AnomalyDetector::score(&self.inner, x))
    }

    /// The score of one row, then learning from it.
    fn score_then_learn_one(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        Ok(rs::AnomalyDetector::score_then_learn(&mut self.inner, x))
    }

    /// Scores every row and then learns from it (prequential order);
    /// returns the scores.
    #[allow(non_snake_case)]
    fn score_then_learn<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        let m = &mut self.inner;
        let out: Vec<f64> = py.detach(|| {
            xs.chunks_exact(nf)
                .map(|x| rs::AnomalyDetector::score_then_learn(m, x))
                .collect()
        });
        Ok(out.into_pyarray(py))
    }

    /// Forget everything learned (the configuration is kept).
    fn reset(&mut self) {
        rs::AnomalyDetector::reset(&mut self.inner)
    }

    /// The whole detector (configuration and learned state) as bytes; `HalfSpaceTrees.from_bytes`
    /// rebuilds it.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.inner.to_bytes().map_err(to_py_err)?))
    }

    /// Rebuild a detector from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::HalfSpaceTrees::from_bytes(data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// The detectors of `PyAnomalyDetector` have no rule for missing values.
fn finite_features(xs: &[f64]) -> PyResult<()> {
    match xs.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(PyValueError::new_err(format!("feature value {i} is not finite (missing values are not supported by this detector)"))),
        None => Ok(()),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum AInner {
    Oif(rs::OnlineIsolationForest),
    Sif(rs::StreamingIsolationForest),
    Asd(rs::IForestAsd),
    Aif(rs::AdaptiveIsolationForest),
    RsHash(rs::RsHash),
    Loda(rs::Loda),
    Rrcf(rs::RobustRandomCutForest),
    Rhf(rs::StreamRhf),
}

impl AInner {
    fn get(&self) -> &dyn rs::AnomalyDetector {
        match self {
            AInner::Oif(m) => m,
            AInner::Sif(m) => m,
            AInner::Asd(m) => m,
            AInner::Aif(m) => m,
            AInner::RsHash(m) => m,
            AInner::Loda(m) => m,
            AInner::Rrcf(m) => m,
            AInner::Rhf(m) => m,
        }
    }
    fn get_mut(&mut self) -> &mut dyn rs::AnomalyDetector {
        match self {
            AInner::Oif(m) => m,
            AInner::Sif(m) => m,
            AInner::Asd(m) => m,
            AInner::Aif(m) => m,
            AInner::RsHash(m) => m,
            AInner::Loda(m) => m,
            AInner::Rrcf(m) => m,
            AInner::Rhf(m) => m,
        }
    }
    fn kind(&self) -> &'static str {
        match self {
            AInner::Oif(_) => "online_isolation_forest",
            AInner::Sif(_) => "streaming_isolation_forest",
            AInner::Asd(_) => "iforest_asd",
            AInner::Aif(_) => "adaptive_isolation_forest",
            AInner::RsHash(_) => "rs_hash",
            AInner::Loda(_) => "loda",
            AInner::Rrcf(_) => "robust_random_cut_forest",
            AInner::Rhf(_) => "stream_rhf",
        }
    }
}

/// Anomaly detector: `AnomalyDetector(kind, n_features, **params)`. Higher
/// score = more anomalous; detectors never see a label.
///
/// Kinds and parameters (defaults are CapyMOA's; all take `seed`=1):
/// "online_isolation_forest" (`num_trees`=32, `max_leaf_samples`=32,
/// `growth_criterion`="adaptive"/"fixed", `subsample`=1.0,
/// `window_size`=2048 (0 = no forgetting), `branching_factor`=2),
/// "streaming_isolation_forest" (`window_size`=256, `n_trees`=100,
/// `height`=None), "iforest_asd" (`window_size`=2048, `n_trees`=100,
/// `sample_size`=256, `height`=None), "adaptive_isolation_forest"
/// (`window_size`=256, `n_trees`=100, `height`=None, `m_trees`=10,
/// `weights`=0.5), "rs_hash" (`m`=300, `s`=1000, `w`=4, `p`=10000), "loda"
/// (`n_projections`=100, `window_size`=256, `max_bins`=None),
/// "robust_random_cut_forest" (`tree_size`=1000, `n_trees`=100),
/// "stream_rhf" (`max_height`=5, `num_trees`=100, `window_size`=20).
#[pyclass(name = "AnomalyDetector", module = "fugaxml")]
struct PyAnomalyDetector {
    inner: AInner,
}

#[pymethods]
impl PyAnomalyDetector {
    #[new]
    #[pyo3(signature = (kind, n_features, **params))]
    fn new(kind: &str, n_features: usize, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let schema = Arc::new(rs::Schema::regression(vec![rs::FeatureKind::Numeric; n_features]).map_err(to_py_err)?);
        let mut seen = 0usize;
        let mut get = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let v = params.map(|p| p.get_item(name)).transpose()?.flatten();
            seen += v.is_some() as usize;
            Ok(v)
        };
        macro_rules! param {
            ($name:literal, $ty:ty, $default:expr) => {
                get($name)?.map(|v| v.extract::<$ty>()).transpose()?.unwrap_or($default)
            };
        }
        let seed = param!("seed", u64, 1);
        let inner = match kind {
            "online_isolation_forest" => {
                let adaptive = match param!("growth_criterion", String, "adaptive".into()).as_str() {
                    "adaptive" => true,
                    "fixed" => false,
                    o => return Err(PyValueError::new_err(format!("unsupported growth_criterion '{o}' (use 'adaptive' or 'fixed')"))),
                };
                AInner::Oif(
                    rs::OnlineIsolationForest::new(
                        schema,
                        param!("num_trees", usize, 32),
                        param!("max_leaf_samples", u32, 32),
                        adaptive,
                        param!("subsample", f64, 1.0),
                        param!("window_size", usize, 2048),
                        param!("branching_factor", u32, 2),
                        seed,
                    )
                    .map_err(to_py_err)?,
                )
            }
            "streaming_isolation_forest" => AInner::Sif(
                rs::StreamingIsolationForest::new(
                    schema,
                    param!("window_size", usize, 256),
                    param!("n_trees", usize, 100),
                    param!("height", Option<u32>, None),
                    seed,
                )
                .map_err(to_py_err)?,
            ),
            "iforest_asd" => AInner::Asd(
                rs::IForestAsd::new(
                    schema,
                    param!("window_size", usize, 2048),
                    param!("n_trees", usize, 100),
                    param!("sample_size", usize, 256),
                    param!("height", Option<u32>, None),
                    seed,
                )
                .map_err(to_py_err)?,
            ),
            "adaptive_isolation_forest" => AInner::Aif(
                rs::AdaptiveIsolationForest::new(
                    schema,
                    param!("window_size", usize, 256),
                    param!("n_trees", usize, 100),
                    param!("height", Option<u32>, None),
                    param!("m_trees", usize, 10),
                    param!("weights", f64, 0.5),
                    seed,
                )
                .map_err(to_py_err)?,
            ),
            "rs_hash" => AInner::RsHash(
                rs::RsHash::new(schema, param!("m", usize, 300), param!("s", usize, 1000), param!("w", usize, 4), param!("p", usize, 10_000), seed)
                    .map_err(to_py_err)?,
            ),
            "loda" => AInner::Loda(
                rs::Loda::new(
                    schema,
                    param!("n_projections", usize, 100),
                    param!("window_size", usize, 256),
                    param!("max_bins", Option<usize>, None),
                    seed,
                )
                .map_err(to_py_err)?,
            ),
            "robust_random_cut_forest" => AInner::Rrcf(
                rs::RobustRandomCutForest::new(schema, param!("tree_size", usize, 1000), param!("n_trees", usize, 100), seed).map_err(to_py_err)?,
            ),
            "stream_rhf" => AInner::Rhf(
                rs::StreamRhf::new(schema, param!("max_height", u32, 5), param!("num_trees", usize, 100), param!("window_size", usize, 20), seed)
                    .map_err(to_py_err)?,
            ),
            o => return Err(PyValueError::new_err(format!("unknown anomaly detector kind '{o}'"))),
        };
        if params.is_some_and(|p| p.len() != seen) {
            return Err(PyTypeError::new_err(format!("unexpected parameter for anomaly detector '{kind}'")));
        }
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.get().schema().n_features()
    }

    #[getter]
    fn model_bytes(&self) -> usize {
        self.inner.get().model_bytes()
    }

    /// Update the detector with one row (float64 vector of `n_features` finite values).
    fn learn_one(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        finite_features(x)?;
        self.inner.get_mut().learn(x);
        Ok(())
    }

    /// Anomaly score of one row, without learning from it (higher = more anomalous). The values must
    /// be finite.
    fn score_one(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        finite_features(x)?;
        Ok(self.inner.get().score(x))
    }

    /// Threads for the block route of the detectors that can use them
    /// (1 = sequential, 0 = one per core). Not saved with the model.
    fn set_jobs(&mut self, n_jobs: usize) -> PyResult<()> {
        self.inner.get_mut().set_jobs(n_jobs).map_err(to_py_err)
    }

    /// The score of one row, then learning from it.
    fn score_then_learn_one(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let x = x.as_slice()?;
        if x.len() != self.n_features() {
            return Err(PyValueError::new_err(format!("x must have {} values, got {}", self.n_features(), x.len())));
        }
        finite_features(x)?;
        Ok(self.inner.get_mut().score_then_learn(x))
    }

    /// Scores every row and then learns from it (prequential order);
    /// returns the scores.
    #[allow(non_snake_case)]
    fn score_then_learn<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        finite_features(xs)?;
        let m = self.inner.get_mut();
        let out: Vec<f64> = py.detach(|| m.score_then_learn_rows(xs, nf));
        Ok(out.into_pyarray(py))
    }

    /// Learns from every row of `X`, in order.
    #[allow(non_snake_case)]
    fn learn<'py>(&mut self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<()> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        finite_features(xs)?;
        let m = self.inner.get_mut();
        py.detach(|| xs.chunks_exact(nf).for_each(|x| m.learn(x)));
        Ok(())
    }

    /// Scores of every row of `X` (the model is not modified).
    #[allow(non_snake_case)]
    fn score<'py>(&self, py: Python<'py>, X: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let nf = self.n_features();
        let xr = borrow_x(X, nf)?;
        let xs = xr.as_slice()?;
        finite_features(xs)?;
        let m = self.inner.get();
        let out: Vec<f64> = xs.chunks_exact(nf).map(|x| m.score(x)).collect();
        Ok(out.into_pyarray(py))
    }

    /// Forget everything learned (the configuration is kept).
    fn reset(&mut self) {
        self.inner.get_mut().reset()
    }

    /// The whole detector (configuration and learned state) as bytes; `AnomalyDetector.from_bytes`
    /// rebuilds it.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("py_anomaly_detector", &self.inner).map_err(to_py_err)?))
    }

    /// Rebuild a detector from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("py_anomaly_detector", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// Area under the ROC curve of `scores` (float64) against 0/1 `labels`
/// (1 = anomaly); ties count as half. NaN if one class is absent.
#[pyfunction]
fn auc(scores: PyReadonlyArray1<'_, f64>, labels: PyReadonlyArray1<'_, u32>) -> PyResult<f64> {
    let (s, l) = (scores.as_slice()?, labels.as_slice()?);
    if s.len() != l.len() {
        return Err(PyValueError::new_err("scores and labels must have the same length"));
    }
    Ok(rs::anomaly::auc(s, l))
}

// ---------------------------------------------------------------------------
// Two-sample statistics (used by the data-drift detectors)
// ---------------------------------------------------------------------------

/// Two-sample Kolmogorov-Smirnov test, `(statistic, p_value)` as
/// `scipy.stats.ks_2samp(x, y, alternative, method)`.
#[pyfunction]
#[pyo3(signature = (x, y, alternative="two-sided", method="auto"))]
fn stats_ks_2samp(
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    alternative: &str,
    method: &str,
) -> PyResult<(f64, f64)> {
    use rs::stats::{Alternative, KsMethod};
    let alternative = match alternative {
        "two-sided" => Alternative::TwoSided,
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        o => return Err(PyValueError::new_err(format!("Invalid value for alternative: {o}"))),
    };
    let method = match method {
        "auto" => KsMethod::Auto,
        "exact" => KsMethod::Exact,
        "asymp" => KsMethod::Asymptotic,
        o => return Err(PyValueError::new_err(format!("Invalid value for mode: {o}"))),
    };
    rs::stats::ks_2samp(x.as_slice()?, y.as_slice()?, alternative, method).map_err(to_py_err)
}

/// Two-sample Cramér-von Mises test, `(statistic, p_value)` as
/// `scipy.stats.cramervonmises_2samp(x, y, method)`.
#[pyfunction]
#[pyo3(signature = (x, y, method="auto"))]
fn stats_cramervonmises_2samp(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>, method: &str) -> PyResult<(f64, f64)> {
    let exact = match method {
        "auto" => None,
        "exact" => Some(true),
        "asymptotic" => Some(false),
        _ => return Err(PyValueError::new_err("method must be either auto, exact or asymptotic.")),
    };
    rs::stats::cramervonmises_2samp(x.as_slice()?, y.as_slice()?, exact).map_err(to_py_err)
}

/// Two-sample Anderson-Darling test (mid-rank variant), `(statistic,
/// p_value)` as `scipy.stats.anderson_ksamp([x, y], variant="midrank")`.
#[pyfunction]
fn stats_anderson_2samp(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<(f64, f64)> {
    rs::stats::anderson_2samp(x.as_slice()?, y.as_slice()?).map_err(to_py_err)
}

/// Chi-square test on a 2 x k table of counts, `(statistic, p_value)` as
/// `scipy.stats.chi2_contingency`.
#[pyfunction]
fn stats_chi2_two_rows(ref_counts: PyReadonlyArray1<'_, f64>, test_counts: PyReadonlyArray1<'_, f64>) -> PyResult<(f64, f64)> {
    rs::stats::chi2_two_rows(ref_counts.as_slice()?, test_counts.as_slice()?).map_err(to_py_err)
}

/// First Wasserstein distance between two samples.
#[pyfunction]
fn stats_wasserstein_distance(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    rs::stats::wasserstein_distance(x.as_slice()?, y.as_slice()?).map_err(to_py_err)
}

/// Energy distance between two samples.
#[pyfunction]
fn stats_energy_distance(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    rs::stats::energy_distance(x.as_slice()?, y.as_slice()?).map_err(to_py_err)
}

// ---------------------------------------------------------------------------
// Drift detection
// ---------------------------------------------------------------------------

/// Error-rate drift detector: `Detector(kind, **params)` with kind one of
/// "ddm", "eddm", "page_hinkley", "cusum", "hddm_a", "geometric_moving_average",
/// "ewma_chart", "stepd", "hddm_w", "rddm", "seed", "optwin". Parameters not given
/// take MOA's defaults.
#[pyclass(name = "Detector", module = "fugaxml")]
struct PyDetector {
    inner: rs::drift::DetectorSnapshot,
}

impl PyDetector {
    fn with<R>(&mut self, f: impl FnOnce(&mut dyn rs::DriftDetector) -> R) -> R {
        use rs::drift::DetectorSnapshot as S;
        match &mut self.inner {
            S::Adwin(d) => f(d),
            S::AdwinChange(d) => f(d),
            S::Ddm(d) => f(d),
            S::Eddm(d) => f(d),
            S::PageHinkley(d) => f(d),
            S::Cusum(d) => f(d),
            S::HddmA(d) => f(d),
            S::GeometricMovingAverage(d) => f(d),
            S::EwmaChart(d) => f(d),
            S::Stepd(d) => f(d),
            S::HddmW(d) => f(d),
            S::Rddm(d) => f(d),
            S::Seed(d) => f(d),
            S::Optwin(d) => f(d),
        }
    }
}

#[pymethods]
impl PyDetector {
    #[new]
    #[pyo3(signature = (kind, **params))]
    fn new(kind: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        use rs::drift::DetectorSnapshot as S;
        let mut seen = 0usize;
        let mut num = |name: &str, default: f64| -> PyResult<f64> {
            match params.map(|p| p.get_item(name)).transpose()?.flatten() {
                Some(v) => {
                    seen += 1;
                    v.extract::<f64>()
                }
                None => Ok(default),
            }
        };
        let inner = match kind {
            "ddm" => S::Ddm(
                rs::Ddm::new(num("min_instances", 30.0)? as u32, num("warning_level", 2.0)?, num("drift_level", 3.0)?)
                    .map_err(to_py_err)?,
            ),
            "eddm" => S::Eddm(rs::Eddm::new()),
            "page_hinkley" => S::PageHinkley(
                rs::PageHinkley::new(
                    num("min_instances", 30.0)? as u32,
                    num("delta", 0.005)?,
                    num("lambda_", 50.0)?,
                    num("alpha", 0.9999)?,
                )
                .map_err(to_py_err)?,
            ),
            "cusum" => S::Cusum(
                rs::Cusum::new(num("min_instances", 30.0)? as u32, num("delta", 0.005)?, num("lambda_", 50.0)?)
                    .map_err(to_py_err)?,
            ),
            "hddm_a" => S::HddmA(
                rs::HddmA::new(
                    num("drift_confidence", 0.001)?,
                    num("warning_confidence", 0.005)?,
                    num("two_sided", 1.0)? != 0.0,
                )
                .map_err(to_py_err)?,
            ),
            "geometric_moving_average" => S::GeometricMovingAverage(
                rs::GeometricMovingAverage::new(num("min_instances", 30.0)? as u32, num("lambda_", 1.0)?, num("alpha", 0.99)?)
                    .map_err(to_py_err)?,
            ),
            "ewma_chart" => {
                S::EwmaChart(rs::EwmaChart::new(num("min_instances", 30.0)? as u32, num("lambda_", 0.2)?).map_err(to_py_err)?)
            }
            "stepd" => S::Stepd(
                rs::Stepd::new(num("window_size", 30.0)? as usize, num("alpha_drift", 0.003)?, num("alpha_warning", 0.05)?)
                    .map_err(to_py_err)?,
            ),
            "hddm_w" => S::HddmW(
                rs::HddmW::new(
                    num("drift_confidence", 0.001)?,
                    num("warning_confidence", 0.005)?,
                    num("lambda_", 0.05)?,
                    num("two_sided", 1.0)? != 0.0,
                )
                .map_err(to_py_err)?,
            ),
            "rddm" => S::Rddm(
                rs::Rddm::new(
                    num("min_instances", 129.0)? as u32,
                    num("warning_level", 1.773)?,
                    num("drift_level", 2.258)?,
                    num("max_size_concept", 40_000.0)? as u32,
                    num("min_size_concept", 7_000.0)? as usize,
                    num("warning_limit", 1_400.0)? as u32,
                )
                .map_err(to_py_err)?,
            ),
            "seed" => S::Seed(
                rs::Seed::new(
                    num("delta", 0.05)?,
                    num("block_size", 32.0)? as u32,
                    num("epsilon_prime", 0.01)?,
                    num("alpha", 0.8)?,
                    num("compress_term", 75.0)? as u32,
                )
                .map_err(to_py_err)?,
            ),
            "optwin" => {
                let (rigor, drift, warn) = (num("rigor", 0.5)?, num("drift_confidence", 0.999)?, num("warning_confidence", 0.9)?);
                let (w_max, w_min) = (num("w_length_max", 1000.0)? as usize, num("w_length_min", 30.0)? as usize);
                let noise = num("minimum_noise", 1e-6)?;
                S::Optwin(rs::Optwin::new(rigor, drift, warn, w_max, w_min, noise).map_err(to_py_err)?)
            }
            o => return Err(PyValueError::new_err(format!("unknown detector kind '{o}'"))),
        };
        if params.is_some_and(|p| p.len() != seen) {
            return Err(PyTypeError::new_err(format!("unexpected parameter for detector '{kind}'")));
        }
        Ok(Self { inner })
    }

    /// Feed one value; True if a drift is signalled at this step.
    fn update(&mut self, value: f64) -> bool {
        self.with(|d| d.update(value))
    }

    /// Feed a float64 array; returns the indices (int64) of the detections.
    fn update_many<'py>(&mut self, py: Python<'py>, values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let arr = values
            .cast::<PyArray1<f64>>()
            .map_err(|_| PyTypeError::new_err("values must be a 1-D numpy.ndarray with dtype float64"))?;
        if !arr.is_contiguous() {
            return Err(PyValueError::new_err("values must be contiguous"));
        }
        let ro = arr.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let vals = ro.as_slice()?;
        let hits: Vec<i64> =
            self.with(|d| vals.iter().enumerate().filter_map(|(i, &v)| d.update(v).then_some(i as i64)).collect());
        Ok(hits.into_pyarray(py))
    }

    /// Forget all state (the parameters are kept).
    fn reset(&mut self) {
        self.with(|d| d.reset())
    }

    #[getter]
    fn drift_detected(&mut self) -> bool {
        self.with(|d| d.drift_detected())
    }

    #[getter]
    fn warning_detected(&self) -> bool {
        use rs::drift::DetectorSnapshot as S;
        match &self.inner {
            S::Ddm(d) => d.warning_detected(),
            S::Eddm(d) => d.warning_detected(),
            S::HddmA(d) => d.warning_detected(),
            S::EwmaChart(d) => d.warning_detected(),
            S::Stepd(d) => d.warning_detected(),
            S::HddmW(d) => d.warning_detected(),
            S::Rddm(d) => d.warning_detected(),
            S::Optwin(d) => d.warning_detected(),
            _ => false,
        }
    }

    /// True if a warning was raised at the last update. Same as
    /// `warning_detected` except for OPTWIN, whose t-test can raise a
    /// warning in the same step in which its F-test signals a drift or
    /// empties the window.
    #[getter]
    fn warning_raised(&self) -> bool {
        match &self.inner {
            rs::drift::DetectorSnapshot::Optwin(d) => d.warning_raised(),
            _ => self.warning_detected(),
        }
    }

    /// OPTWIN only: the test behind the drift of the last update ("t" or
    /// "f"), or None.
    #[getter]
    fn drift_test(&self) -> Option<&'static str> {
        match &self.inner {
            rs::drift::DetectorSnapshot::Optwin(d) => d.drift_test().map(|t| match t {
                rs::OptwinTest::T => "t",
                rs::OptwinTest::F => "f",
            }),
            _ => None,
        }
    }

    /// OPTWIN only: the pre-computed tables `(opt_cut, opt_phi, t_stats,
    /// t_stats_warning)`, indexed by window length.
    fn optwin_tables(&self) -> PyResult<(Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        match &self.inner {
            rs::drift::DetectorSnapshot::Optwin(d) => {
                let t = d.tables();
                Ok((t.opt_cut.clone(), t.opt_phi.clone(), t.t_stats.clone(), t.t_stats_warning.clone()))
            }
            _ => Err(PyValueError::new_err("only the 'optwin' detector has tables")),
        }
    }

    #[getter]
    fn estimation(&mut self) -> f64 {
        self.with(|d| d.estimation())
    }

    /// The detector (parameters and state) as bytes; `Detector.from_bytes` rebuilds it.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("detector", &self.inner).map_err(to_py_err)?))
    }

    /// Rebuild a detector from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("detector", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// ADWIN change detector (port of MOA's implementation).
#[pyclass(name = "Adwin", module = "fugaxml")]
struct PyAdwin {
    inner: rs::Adwin,
}

#[pymethods]
impl PyAdwin {
    #[new]
    #[pyo3(signature = (delta=0.002, clock=32))]
    fn new(delta: f64, clock: u32) -> PyResult<Self> {
        Ok(Self { inner: rs::Adwin::with_clock(delta, clock).map_err(to_py_err)? })
    }

    /// Add one value; True if the window shrank (change in the mean).
    fn update(&mut self, value: f64) -> bool {
        self.inner.add(value)
    }

    /// Add every value of a float64 array; returns the indices (int64) at
    /// which a change was detected.
    fn update_many<'py>(&mut self, py: Python<'py>, values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let arr = values
            .cast::<PyArray1<f64>>()
            .map_err(|_| PyTypeError::new_err("values must be a 1-D numpy.ndarray with dtype float64"))?;
        if !arr.is_contiguous() {
            return Err(PyValueError::new_err("values must be contiguous"));
        }
        let ro = arr.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let vals = ro.as_slice()?;
        let a = &mut self.inner;
        let hits: Vec<i64> = py.detach(|| {
            vals.iter().enumerate().filter_map(|(i, &v)| a.add(v).then_some(i as i64)).collect()
        });
        Ok(hits.into_pyarray(py))
    }

    /// Forget all state (the parameters are kept).
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// The detector state as bytes (see `Adwin.from_bytes`).
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.inner.to_bytes().map_err(to_py_err)?))
    }

    /// Rebuild a detector from the bytes of `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::Adwin::from_bytes(data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }

    #[getter]
    fn delta(&self) -> f64 {
        self.inner.delta()
    }

    #[getter]
    fn width(&self) -> u64 {
        self.inner.width()
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    #[getter]
    fn total(&self) -> f64 {
        self.inner.total()
    }

    #[getter]
    fn n_detections(&self) -> u64 {
        self.inner.n_detections()
    }

    #[getter]
    fn drift_detected(&self) -> bool {
        self.inner.drift_detected()
    }
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

fn dataset_to_py<'py>(py: Python<'py>, d: rs::data::Dataset) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u32>>, Bound<'py, PyDict>)> {
    let n = d.n_rows();
    let nf = d.schema.n_features();
    let info = PyDict::new(py);
    info.set_item("n_features", nf)?;
    info.set_item("n_classes", d.schema.n_classes())?;
    let cat: Vec<u32> = d
        .schema
        .kinds()
        .iter()
        .map(|k| match k {
            rs::FeatureKind::Numeric => 0,
            rs::FeatureKind::Categorical(c) => *c,
        })
        .collect();
    info.set_item("categorical", cat)?;
    info.set_item("feature_names", d.feature_names)?;
    info.set_item("class_names", d.class_names)?;
    info.set_item("categories", d.categories)?;
    let x = Array2::from_shape_vec((n, nf), d.x).expect("shape matches buffer").into_pyarray(py);
    Ok((x, d.y.into_pyarray(py), info))
}

/// Read a dense ARFF file (class = last attribute). Returns `(X, y, info)`:
/// float64 C-contiguous `X` (categorical values as indices, NaN = missing),
/// uint32 `y`, and a dict with `n_features`, `n_classes`, `categorical`
/// (ready to pass to the model constructors), names and categories.
#[pyfunction]
fn read_arff<'py>(py: Python<'py>, path: &str) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u32>>, Bound<'py, PyDict>)> {
    let d = py.detach(|| rs::data::read_arff(path)).map_err(to_py_err)?;
    dataset_to_py(py, d)
}

/// Every column of a dense or sparse ARFF file, with no class column:
/// `(names, nominal values per column (empty if numeric), matrix)`.
#[pyfunction]
fn read_arff_table<'py>(py: Python<'py>, path: &str) -> PyResult<(Vec<String>, Vec<Vec<String>>, Bound<'py, PyArray2<f64>>)> {
    let t = py.detach(|| rs::data::read_arff_table(path)).map_err(to_py_err)?;
    let columns = t.names.len().max(1);
    let matrix = Array2::from_shape_vec((t.values.len() / columns, t.names.len()), t.values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((t.names, t.nominal, matrix.into_pyarray(py)))
}

/// A CSV file of numbers with a header row: `(names, matrix)`.
#[pyfunction]
fn read_csv_table<'py>(py: Python<'py>, path: &str) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f64>>)> {
    let (names, values) = py.detach(|| rs::data::read_csv_table(path)).map_err(to_py_err)?;
    let matrix = Array2::from_shape_vec((values.len() / names.len().max(1), names.len()), values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((names, matrix.into_pyarray(py)))
}

/// Read a CSV with a header row. Returns `(X, y, info)` like `read_arff`.
///
/// Feature columns whose values all parse as numbers are numeric; the others
/// (and those listed in `nominal`, by column position) are nominal. Class
/// labels are strings; categories and labels are indexed in sorted order.
/// Empty cells, `?`, `NA` and `NaN` are missing values.
#[pyfunction]
#[pyo3(signature = (path, class_index=-1, nominal=None, delimiter=','))]
fn read_csv<'py>(
    py: Python<'py>,
    path: &str,
    class_index: i64,
    nominal: Option<Vec<usize>>,
    delimiter: char,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u32>>, Bound<'py, PyDict>)> {
    let opts = rs::data::CsvOptions { class_index, nominal: nominal.unwrap_or_default(), delimiter };
    let d = py.detach(|| rs::data::read_csv_with(path, &opts)).map_err(to_py_err)?;
    dataset_to_py(py, d)
}

// ---------------------------------------------------------------------------
// Incremental transforms and chunked reading
// ---------------------------------------------------------------------------

/// An incremental transform of the values of an instance
/// (`fugaxml.preprocessing`). `update(x)` is called once per event: it
/// takes `x` into the state and returns its representation. `transform(x)`
/// returns the representation and changes nothing.
#[pyclass(name = "Transform", module = "fugaxml._core")] // the real module, so that pickle finds the class
struct PyTransform {
    inner: rs::transform::Transform,
}

#[pymethods]
impl PyTransform {
    /// `kind`: "imputer", "scaler" or "one_hot"; `cats[c]` is the number of
    /// categories of column `c`, 0 for a numeric one.
    #[staticmethod]
    fn columns(kind: &str, cats: Vec<u32>) -> PyResult<Self> {
        use rs::transform::{Imputer, OneHot, Scaler, Transform};
        let inner = match kind {
            "imputer" => Transform::Imputer(Imputer::new(cats)),
            "scaler" => Transform::Scaler(Scaler::new(cats)),
            "one_hot" => Transform::OneHot(OneHot::new(cats)),
            _ => return Err(PyValueError::new_err(format!("unknown transform '{kind}'"))),
        };
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (dim, values, entity=None, time=None, lags=vec![], differences=vec![], windows=vec![], ewma=vec![], elapsed=false,
                        max_entities=10_000, max_idle=None, late_is_error=false))]
    #[allow(clippy::too_many_arguments)]
    fn entity(
        dim: usize,
        values: Vec<usize>,
        entity: Option<usize>,
        time: Option<usize>,
        lags: Vec<usize>,
        differences: Vec<usize>,
        windows: Vec<usize>,
        ewma: Vec<f64>,
        elapsed: bool,
        max_entities: usize,
        max_idle: Option<f64>,
        late_is_error: bool,
    ) -> PyResult<Self> {
        let cfg = rs::transform::EntityConfig { entity, time, values, lags, differences, windows, ewma, elapsed, max_entities, max_idle, late_is_error };
        Ok(Self { inner: rs::transform::Transform::Entity(rs::transform::EntityFeatures::new(dim, cfg).map_err(to_py_err)?) })
    }

    /// `kind`: "robust" (median and the quantiles `lo`, `hi` of the last `window` values) or
    /// "minmax" (range of the last `window` values, or of all of them without a window).
    #[staticmethod]
    #[pyo3(signature = (kind, cats, window=None, lo=0.25, hi=0.75))]
    fn windowed(kind: &str, cats: Vec<u32>, window: Option<usize>, lo: f64, hi: f64) -> PyResult<Self> {
        use rs::transform::{MinMax, Robust, Transform};
        let inner = match kind {
            "robust" => Transform::Robust(Robust::new(cats, window.unwrap_or(0), lo, hi).map_err(to_py_err)?),
            "minmax" => Transform::MinMax(MinMax::new(cats, window).map_err(to_py_err)?),
            _ => return Err(PyValueError::new_err(format!("unknown transform '{kind}'"))),
        };
        Ok(Self { inner })
    }

    /// Variance and quantiles of the last `window` values of the columns `values`, added after the instance.
    #[staticmethod]
    fn rolling(dim: usize, values: Vec<usize>, window: usize, variance: bool, quantiles: Vec<f64>) -> PyResult<Self> {
        Ok(Self { inner: rs::transform::Transform::Rolling(rs::transform::Rolling::new(dim, values, window, variance, quantiles).map_err(to_py_err)?) })
    }

    /// The hashing trick; `tokens[c]` is `[name]` for a numeric column, `[name=category, ...]` for a nominal one.
    #[staticmethod]
    fn hasher(tokens: Vec<Vec<String>>, nominal: Vec<bool>, n: usize, alternate_sign: bool) -> PyResult<Self> {
        Ok(Self { inner: rs::transform::Transform::Hasher(rs::transform::Hasher::new(&tokens, nominal, n, alternate_sign).map_err(to_py_err)?) })
    }

    /// Feature selection: `kind` "variance" (`value` is the threshold) or "kbest" (`value` is k; `classes` 0 for a numeric target).
    #[staticmethod]
    #[pyo3(signature = (kind, cats, value, classes=0))]
    fn selector(kind: &str, cats: Vec<u32>, value: f64, classes: usize) -> PyResult<Self> {
        use rs::transform::{Selection, Selector, Transform};
        let selection = match kind {
            "variance" => Selection::Variance(value),
            "kbest" => Selection::KBest { k: value as usize, classes },
            _ => return Err(PyValueError::new_err(format!("unknown selection '{kind}'"))),
        };
        Ok(Self { inner: Transform::Selector(Selector::new(cats, selection).map_err(to_py_err)?) })
    }

    /// For a selector: the target of the instance whose values (as the selector received them) are `x`.
    fn learn_target(&mut self, x: PyReadonlyArray1<'_, f64>, y: f64) -> PyResult<()> {
        match &mut self.inner {
            rs::transform::Transform::Selector(t) => t.learn_target(x.as_slice()?, y).map_err(to_py_err),
            _ => Ok(()),
        }
    }

    /// For a selector: the score of every column (NaN where there is none).
    #[getter]
    fn scores(&self) -> Option<Vec<f64>> {
        match &self.inner {
            rs::transform::Transform::Selector(t) => Some(t.scores()),
            _ => None,
        }
    }

    /// For a selector: which columns pass.
    #[getter]
    fn selected(&self) -> Option<Vec<bool>> {
        match &self.inner {
            rs::transform::Transform::Selector(t) => Some(t.selected().to_vec()),
            _ => None,
        }
    }

    fn update<'py>(&mut self, py: Python<'py>, x: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.update(x.as_slice()?).map_err(to_py_err)?.into_pyarray(py))
    }

    fn transform<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.transform(x.as_slice()?).map_err(to_py_err)?.into_pyarray(py))
    }

    /// For entity features: (entities remembered, late readings, entities evicted, entities expired).
    #[getter]
    fn counters(&self) -> Option<(usize, u64, u64, u64)> {
        match &self.inner {
            rs::transform::Transform::Entity(t) => Some((t.entities(), t.late, t.evicted, t.expired)),
            _ => None,
        }
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("transform", &self.inner).map_err(to_py_err)?))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("transform", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// The hashing trick on free tokens: `values[i]` is added, with the sign of the hash of `tokens[i]`, at its
/// column among `n` (`fugaxml.preprocessing.FeatureHasher.transform_record`).
#[pyfunction]
fn hash_tokens<'py>(py: Python<'py>, tokens: Vec<String>, values: Vec<f64>, n: usize, alternate_sign: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if n == 0 || tokens.len() != values.len() {
        return Err(PyValueError::new_err("n must be at least 1, with one value per token"));
    }
    let mut out = vec![0.0; n];
    for (token, value) in tokens.iter().zip(values) {
        let (at, sign) = rs::transform::hash_slot(token, n, alternate_sign);
        out[at] += sign * value;
    }
    Ok(out.into_pyarray(py))
}

/// A CSV file read in chunks with a declared schema (`fugaxml.stream.CSVChunkStream`).
#[pyclass(name = "CsvChunks", module = "fugaxml._core", unsendable)]
struct PyCsvChunks {
    inner: rs::data::CsvChunks,
    width: usize,
}

#[pymethods]
impl PyCsvChunks {
    /// `features`: (name, values of a nominal column or None) in the order of
    /// the schema; `labels`: the class labels, or None for a numeric target.
    #[new]
    #[pyo3(signature = (path, features, target, labels=None, delimiter=',', unknown_is_missing=true))]
    fn new(path: &str, features: Vec<(String, Option<Vec<String>>)>, target: &str, labels: Option<Vec<String>>, delimiter: char, unknown_is_missing: bool) -> PyResult<Self> {
        let width = features.len();
        Ok(Self { inner: rs::data::CsvChunks::open(path, delimiter, &features, (target, labels), unknown_is_missing).map_err(to_py_err)?, width })
    }

    /// The next rows, at most `rows`: `(X, y)`, both empty at the end of the file.
    fn next_chunk<'py>(&mut self, py: Python<'py>, rows: usize) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (x, y) = self.inner.next_chunk(rows).map_err(to_py_err)?;
        let x = Array2::from_shape_vec((y.len(), self.width), x).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((x.into_pyarray(py), y.into_pyarray(py)))
    }
}

// ---------------------------------------------------------------------------
// Probabilistic metrics and prediction intervals
// ---------------------------------------------------------------------------

/// Metrics of predicted probabilities for a binary target
/// (`fugaxml.evaluation.ProbabilisticEvaluator`).
#[pyclass(name = "ProbabilityMetrics", module = "fugaxml._core")]
struct PyProbabilityMetrics {
    inner: rs::eval::ProbabilityMetrics,
}

#[pymethods]
impl PyProbabilityMetrics {
    #[new]
    #[pyo3(signature = (bins=1000, calibration_bins=10, window=None))]
    fn new(bins: usize, calibration_bins: usize, window: Option<usize>) -> PyResult<Self> {
        Ok(Self { inner: rs::eval::ProbabilityMetrics::new(bins, calibration_bins, window).map_err(to_py_err)? })
    }

    fn update(&mut self, p: f64, positive: bool) -> PyResult<()> {
        self.inner.update(p, positive).map_err(to_py_err)
    }

    /// (instances, roc_auc, pr_auc, brier, log_loss, ece)
    #[getter]
    fn values(&self) -> (f64, f64, f64, f64, f64, f64) {
        let m = &self.inner;
        (m.n(), m.roc_auc(), m.pr_auc(), m.brier(), m.log_loss(), m.ece())
    }

    /// Per calibration bin with instances: (mean probability, fraction positive, instances).
    #[getter]
    fn calibration(&self) -> Vec<(f64, f64, f64)> {
        self.inner.calibration()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("probability_metrics", &self.inner).map_err(to_py_err)?))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("probability_metrics", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// One stage between an anomaly score and an alert (`fugaxml.alerts`).
#[pyclass(name = "ScoreStage", module = "fugaxml._core")]
struct PyScoreStage {
    inner: rs::alerts::Stage,
}

#[pymethods]
impl PyScoreStage {
    #[new]
    fn new(kind: &str, params: Vec<f64>) -> PyResult<Self> {
        Ok(Self { inner: rs::alerts::Stage::new(kind, &params).map_err(to_py_err)? })
    }

    fn update(&mut self, score: f64) -> f64 {
        self.inner.update(score)
    }

    fn transform(&self, score: f64) -> f64 {
        self.inner.transform(score)
    }

    fn learn(&mut self, score: f64) {
        self.inner.learn(score)
    }

    fn update_many<'py>(&mut self, py: Python<'py>, scores: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let out: Vec<f64> = scores.as_array().iter().map(|x| self.inner.update(*x)).collect();
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn threshold(&self) -> Option<f64> {
        self.inner.threshold()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("score_stage", &self.inner).map_err(to_py_err)?))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("score_stage", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

/// Shape and scale of a generalised Pareto distribution fitted to positive excesses.
#[pyfunction]
fn gpd_fit(peaks: PyReadonlyArray1<'_, f64>) -> PyResult<(f64, f64)> {
    let peaks = peaks.as_slice()?;
    if peaks.is_empty() || peaks.iter().any(|v| !(*v > 0.0 && v.is_finite())) {
        return Err(PyValueError::new_err("the excesses must be positive and finite, and at least one"));
    }
    Ok(rs::alerts::grimshaw(peaks))
}

/// Alerts against the incidents of a labelled stream (`fugaxml.alerts.incident_metrics`).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn incident_report(
    alerts: PyReadonlyArray1<'_, bool>,
    labels: PyReadonlyArray1<'_, bool>,
    early: usize,
    late: usize,
) -> PyResult<(usize, usize, Vec<i64>, usize, usize, usize, usize)> {
    let r = rs::alerts::incident_report(alerts.as_slice()?, labels.as_slice()?, early, late).map_err(to_py_err)?;
    Ok((r.incidents, r.detected, r.delays, r.alert_instances, r.alert_episodes, r.false_alarm_episodes, r.false_alarm_instances))
}

/// The width of adaptive conformal prediction intervals (`fugaxml.regressor.AdaptiveInterval`).
#[pyclass(name = "Conformal", module = "fugaxml._core")]
struct PyConformal {
    inner: rs::eval::Conformal,
}

#[pymethods]
impl PyConformal {
    #[new]
    fn new(coverage: f64, window: usize, gamma: f64) -> PyResult<Self> {
        Ok(Self { inner: rs::eval::Conformal::new(coverage, window, gamma).map_err(to_py_err)? })
    }

    #[getter]
    fn half_width(&self) -> f64 {
        self.inner.half_width()
    }

    #[getter]
    fn level(&self) -> f64 {
        self.inner.level()
    }

    fn update(&mut self, error: f64, covered: bool) {
        self.inner.update(error, covered)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &rs::persist::encode("conformal", &self.inner).map_err(to_py_err)?))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self { inner: rs::persist::decode("conformal", data).map_err(to_py_err)? })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let f = slf.get_type().getattr("from_bytes")?;
        Ok((f, (slf.borrow().to_bytes(py)?,)))
    }
}

// ---------------------------------------------------------------------------
// Synthetic stream generators
// ---------------------------------------------------------------------------

fn gen_param<'py, T: for<'a> pyo3::conversion::FromPyObjectOwned<'a>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    let v = d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("missing generator parameter '{key}'")))?;
    v.extract::<T>().map_err(|_| PyTypeError::new_err(format!("generator parameter '{key}' has the wrong type")))
}

/// A synthetic stream generator (see `fugaxml.stream.generator`).
/// `Generator(kind, params)`; `take(n)` returns the next `n` rows as
/// `(X float64 (n, d), y float64 (n,))` (class indices as floats for
/// classification streams).
#[pyclass(name = "Generator", module = "fugaxml._core")]
struct PyGenerator {
    inner: Box<dyn rs::generators::Generator>,
}

#[pymethods]
impl PyGenerator {
    #[new]
    fn new(kind: &str, params: &Bound<'_, PyDict>) -> PyResult<Self> {
        use rs::generators as g;
        let p = params;
        let seed = |k: &str| gen_param::<u64>(p, k);
        let inner: Box<dyn g::Generator> = match kind {
            "sea" => Box::new(g::Sea::new(seed("seed")?, gen_param(p, "function")?, gen_param(p, "balance")?, gen_param(p, "noise")?).map_err(to_py_err)?),
            "agrawal" => Box::new(g::Agrawal::new(seed("seed")?, gen_param(p, "function")?, gen_param(p, "perturbation")?, gen_param(p, "balance")?).map_err(to_py_err)?),
            "hyperplane" | "hyperplane_regression" => Box::new(
                g::Hyperplane::new(
                    seed("seed")?,
                    kind == "hyperplane_regression",
                    gen_param(p, "n_attributes")?,
                    gen_param(p, "n_drifting")?,
                    gen_param(p, "magnitude")?,
                    gen_param(p, "noise")?,
                    gen_param(p, "sigma")?,
                )
                .map_err(to_py_err)?,
            ),
            "led" => Box::new(g::Led::new(seed("seed")?, gen_param(p, "noise")?, gen_param(p, "reduce_data")?, gen_param(p, "n_drift")?).map_err(to_py_err)?),
            "waveform" => Box::new(g::Waveform::new(seed("seed")?, gen_param(p, "noise")?, gen_param(p, "n_drift")?).map_err(to_py_err)?),
            "rbf" => {
                let drift: Option<(usize, f64)> = gen_param(p, "drift")?;
                Box::new(
                    g::RandomRbf::new(
                        seed("model_seed")?,
                        seed("seed")?,
                        gen_param(p, "n_classes")?,
                        gen_param(p, "n_attributes")?,
                        gen_param(p, "n_centroids")?,
                        drift,
                    )
                    .map_err(to_py_err)?,
                )
            }
            "random_tree" => Box::new(
                g::RandomTree::new(
                    seed("seed")?,
                    seed("tree_seed")?,
                    gen_param(p, "n_classes")?,
                    gen_param(p, "n_nominal")?,
                    gen_param(p, "n_numeric")?,
                    gen_param(p, "n_values")?,
                    gen_param(p, "max_depth")?,
                    gen_param(p, "first_leaf_level")?,
                    gen_param(p, "leaf_fraction")?,
                )
                .map_err(to_py_err)?,
            ),
            "stagger" => Box::new(g::Stagger::new(seed("seed")?, gen_param(p, "function")?, gen_param(p, "balance")?).map_err(to_py_err)?),
            "sine" => Box::new(g::Sine::new(seed("seed")?, gen_param(p, "function")?, gen_param(p, "suppress_irrelevant")?, gen_param(p, "balance")?).map_err(to_py_err)?),
            "mixed" => Box::new(g::Mixed::new(seed("seed")?, gen_param(p, "function")?, gen_param(p, "balance")?).map_err(to_py_err)?),
            other => return Err(PyValueError::new_err(format!("unknown generator '{other}'"))),
        };
        Ok(Self { inner })
    }

    /// `dict` with `relation`, `feature_names`, `categories` (one list per
    /// feature, empty = numeric), `class_names` (None = regression), `target_name`.
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let h = self.inner.header();
        let d = PyDict::new(py);
        d.set_item("relation", h.relation)?;
        d.set_item("feature_names", h.feature_names)?;
        d.set_item("categories", h.categories)?;
        d.set_item("class_names", h.class_names)?;
        d.set_item("target_name", h.target_name)?;
        Ok(d)
    }

    fn take<'py>(&mut self, py: Python<'py>, n: usize) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let nf = self.inner.n_features();
        let inner = &mut self.inner;
        let (x, y) = py.detach(|| inner.take(n));
        let x = Array2::from_shape_vec((n, nf), x).expect("shape matches buffer").into_pyarray(py);
        Ok((x, y.into_pyarray(py)))
    }

    fn restart(&mut self) {
        self.inner.restart();
    }
}

// ---------------------------------------------------------------------------
// Online AutoML (model selection over classifiers)
// ---------------------------------------------------------------------------

// Nested models (AutoML pools) are stored as their own model files.
impl serde::Serialize for Inner {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let bytes = self.to_bytes().map_err(serde::ser::Error::custom)?;
        s.serialize_bytes(&bytes)
    }
}

impl<'de> serde::Deserialize<'de> for Inner {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let bytes = <Vec<u8> as serde::Deserialize>::deserialize(d)?;
        Inner::from_bytes(&bytes).map_err(serde::de::Error::custom)
    }
}

impl rs::Persist for Inner {
    fn kind() -> String {
        "py_model".into()
    }
}

impl rs::Classifier for Inner {
    fn schema(&self) -> &rs::Schema {
        self.get().schema()
    }
    fn learn(&mut self, x: &[f64], y: usize, w: f64) {
        self.get_mut().learn(x, y, w)
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.get().votes_into(x, out)
    }
    fn predict_proba_into(&self, x: &[f64], out: &mut [f64]) {
        self.get().predict_proba_into(x, out)
    }
    fn test_then_train(&mut self, x: &[f64], y: usize, w: f64, out: &mut [f64]) -> bool {
        self.get_mut().test_then_train(x, y, w, out)
    }
    fn reset(&mut self) {
        self.get_mut().reset()
    }
    fn model_bytes(&self) -> usize {
        self.get().model_bytes()
    }
    fn prequential_block(&mut self, xs: &[f64], ys: &[u32], w: Option<&[f64]>, out: &mut [f64]) {
        self.get_mut().prequential_block(xs, ys, w, out)
    }
}

impl Inner {
    fn duplicate(&self) -> PyResult<Inner> {
        Inner::from_bytes(&self.to_bytes().map_err(to_py_err)?).map_err(to_py_err)
    }
}

/// Copies of the native models in `models` (a sequence of `_core.Classifier`).
fn pool_from(models: &Bound<'_, PyAny>) -> PyResult<Vec<Inner>> {
    let mut out = Vec::new();
    for m in models.try_iter()? {
        let m = m?;
        let c = m.cast::<PyClassifier>().map_err(|_| PyTypeError::new_err("models must be fugaxml native classifiers"))?;
        out.push(c.borrow().inner.duplicate()?);
    }
    Ok(out)
}

/// Builds AutoClass candidates by calling a Python function
/// `factory(algorithm_index, params) -> _core.Classifier`. Not persisted:
/// the Python wrapper attaches it again after loading.
#[derive(Default)]
struct PyFactory {
    callable: Option<Py<PyAny>>,
    error: Option<String>,
}

impl serde::Serialize for PyFactory {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_unit()
    }
}

impl<'de> serde::Deserialize<'de> for PyFactory {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        <() as serde::Deserialize>::deserialize(d)?;
        Ok(PyFactory::default())
    }
}

impl rs::ModelFactory<Inner> for PyFactory {
    fn build(&mut self, algorithm: usize, params: &[f64]) -> Option<Inner> {
        let Some(f) = &self.callable else {
            self.error.get_or_insert_with(|| "AutoClass has no model factory (attach one with set_factory)".into());
            return None;
        };
        let r: PyResult<Inner> = Python::attach(|py| {
            let obj = f.call1(py, (algorithm, params.to_vec()))?;
            let b = obj.bind(py);
            let c = b.cast::<PyClassifier>().map_err(|_| PyTypeError::new_err("the factory must return a native classifier"))?;
            let inner = c.borrow().inner.duplicate()?;
            Ok(inner)
        });
        match r {
            Ok(m) => Some(m),
            Err(e) => {
                self.error.get_or_insert_with(|| e.to_string());
                None
            }
        }
    }
}

macro_rules! automl_inner {
    ($slf:expr, $variant:ident) => {
        match &$slf.as_super().inner {
            Inner::$variant(m) => m,
            _ => unreachable!("wrapper and model kinds always match"),
        }
    };
}

/// Successive halving over copies of `models` (CapyMOA's
/// `SuccessiveHalvingClassifier`). Results do not depend on `n_jobs`.
#[pyclass(extends = PyClassifier, name = "SuccessiveHalving", module = "fugaxml")]
struct PySuccessiveHalving;

#[pymethods]
impl PySuccessiveHalving {
    #[new]
    #[pyo3(signature = (models, *, max_instances=None, budget=None, eta=2.0, min_models=1, n_jobs=1, metric="accuracy"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        models: &Bound<'_, PyAny>,
        max_instances: Option<u64>,
        budget: Option<u64>,
        eta: f64,
        min_models: usize,
        n_jobs: usize,
        metric: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let metric = selection_metric(metric)?;
        let m = rs::SuccessiveHalving::with_metric(pool_from(models)?, max_instances, budget, eta, min_models, n_jobs, metric)
            .map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Sh(m) }).add_subclass(Self))
    }

    /// Copy of model `i` with its current state.
    fn model(slf: PyRef<'_, Self>, py: Python<'_>, i: usize) -> PyResult<Py<PyAny>> {
        let m = automl_inner!(slf, Sh);
        let model = m.models().get(i).ok_or_else(|| PyValueError::new_err("model index out of range"))?;
        model.duplicate()?.into_py(py)
    }

    /// State used by `get_model_info()`.
    fn state<'py>(slf: PyRef<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = automl_inner!(slf, Sh);
        let d = PyDict::new(py);
        d.set_item("n_models", m.models().len())?;
        d.set_item("active_models", m.n_active())?;
        d.set_item("current_rung", m.n_rungs())?;
        d.set_item("budget", m.budget())?;
        d.set_item("budget_used", m.budget_used())?;
        d.set_item("iterations", m.iterations())?;
        d.set_item("instances_per_rung", m.instances_per_rung())?;
        d.set_item("max_instances", m.max_instances())?;
        d.set_item("rankings", m.rankings().to_vec())?;
        d.set_item("accuracies", m.accuracies())?;
        d.set_item("scores", m.scores())?;
        d.set_item("best_index", m.best_index())?;
        Ok(d)
    }
}

fn selection_metric(name: &str) -> PyResult<rs::SelectionMetric> {
    rs::SelectionMetric::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown metric '{name}': use 'accuracy', 'kappa', 'kappa_t', 'kappa_m', 'f1_score', 'precision' or 'recall'"
        ))
    })
}

/// Epsilon-greedy bandit over copies of `models` (CapyMOA's `BanditClassifier`).
#[pyclass(extends = PyClassifier, name = "BanditClassifier", module = "fugaxml")]
struct PyBandit;

#[pymethods]
impl PyBandit {
    #[new]
    #[pyo3(signature = (models, *, epsilon=0.1, burn_in=100, seed=1, metric="accuracy"))]
    fn new(models: &Bound<'_, PyAny>, epsilon: f64, burn_in: u64, seed: u64, metric: &str) -> PyResult<PyClassInitializer<Self>> {
        let metric = selection_metric(metric)?;
        let m = rs::BanditClassifier::with_metric(pool_from(models)?, epsilon, burn_in, seed, metric).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Bandit(m) }).add_subclass(Self))
    }

    /// Copy of candidate model `i`, in the order of `models`. Raises ValueError if `i` is out of range.
    fn model(slf: PyRef<'_, Self>, py: Python<'_>, i: usize) -> PyResult<Py<PyAny>> {
        let m = automl_inner!(slf, Bandit);
        let model = m.models().get(i).ok_or_else(|| PyValueError::new_err("model index out of range"))?;
        model.duplicate()?.into_py(py)
    }

    /// State of the bandit as a dict: per model the "rewards", "counts", "accuracies" and "scores",
    /// plus "n_models", "total_pulls", "rounds", "best_arm" and "best_index".
    fn state<'py>(slf: PyRef<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = automl_inner!(slf, Bandit);
        let d = PyDict::new(py);
        d.set_item("n_models", m.models().len())?;
        d.set_item("rewards", m.rewards().to_vec())?;
        d.set_item("counts", m.counts().to_vec())?;
        d.set_item("total_pulls", m.total_pulls())?;
        d.set_item("rounds", m.rounds())?;
        d.set_item("best_arm", m.best_arm())?;
        d.set_item("best_index", m.best_model_index())?;
        d.set_item("accuracies", m.accuracies())?;
        d.set_item("scores", m.scores())?;
        Ok(d)
    }
}

/// Adaptive model selection over copies of `models` (fugaxml's own
/// selector: every candidate on every instance, drift-aware window, optional
/// weighted vote of the `top_m` best). Results do not depend on `n_jobs`.
#[pyclass(extends = PyClassifier, name = "AdaptiveModelSelection", module = "fugaxml")]
struct PyAdaptiveSelection;

#[pymethods]
impl PyAdaptiveSelection {
    #[new]
    #[pyo3(signature = (models, *, window_size=vec![250, 500, 1000, 2000], top_m=vec![1, 3, 5], metric="accuracy", drift_delta=Some(0.002), min_window=50, reset_worst=0, n_jobs=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        models: &Bound<'_, PyAny>,
        window_size: Vec<usize>,
        top_m: Vec<usize>,
        metric: &str,
        drift_delta: Option<f64>,
        min_window: usize,
        reset_worst: usize,
        n_jobs: usize,
    ) -> PyResult<PyClassInitializer<Self>> {
        let cfg = rs::AdaptiveSelectionConfig { window_sizes: window_size, top_ms: top_m, metric: selection_metric(metric)?, drift_delta, min_window, reset_worst };
        let m = rs::AdaptiveModelSelection::new(pool_from(models)?, cfg, n_jobs).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::Ams(m) }).add_subclass(Self))
    }

    /// Copy of candidate model `i`, in the order of `models`. Raises ValueError if `i` is out of range.
    fn model(slf: PyRef<'_, Self>, py: Python<'_>, i: usize) -> PyResult<Py<PyAny>> {
        let m = automl_inner!(slf, Ams);
        let model = m.models().get(i).ok_or_else(|| PyValueError::new_err("model index out of range"))?;
        model.duplicate()?.into_py(py)
    }

    /// State of the selector as a dict: "n_models" and "seen", per model the "scores" and "accuracies",
    /// the "ranking" and "best_index", the drift counters ("n_drifts", "n_resets", "drift_points") and
    /// the window policies ("horizon", "policies", "policy_scores", "chosen_policy").
    fn state<'py>(slf: PyRef<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = automl_inner!(slf, Ams);
        let d = PyDict::new(py);
        d.set_item("n_models", m.models().len())?;
        d.set_item("scores", m.scores())?;
        d.set_item("accuracies", m.accuracies())?;
        d.set_item("ranking", m.ranking())?;
        d.set_item("best_index", m.best_index())?;
        d.set_item("horizon", m.horizon())?;
        d.set_item("n_drifts", m.n_drifts())?;
        d.set_item("n_resets", m.n_resets())?;
        d.set_item("drift_points", m.drift_points().to_vec())?;
        d.set_item("seen", m.seen())?;
        d.set_item("accuracy", m.accuracy())?;
        d.set_item("policies", m.policies())?;
        d.set_item("policy_scores", m.policy_scores())?;
        d.set_item("chosen_policy", m.chosen_policy())?;
        Ok(d)
    }
}

/// AutoClass (Bahri & Georgantas 2023). `algorithms`: one list per
/// algorithm of `(kind, value, lo, hi)` tuples, kind in "integer", "float",
/// "fixed"; `factory(algorithm_index, params)` returns a native classifier.
#[pyclass(extends = PyClassifier, name = "AutoClass", module = "fugaxml")]
struct PyAutoClass;

#[pymethods]
impl PyAutoClass {
    #[new]
    #[pyo3(signature = (algorithms, factory, *, window_size=1000, ensemble_size=10, new_configurations=10,
        keep_current_model=true, lambda_=0.05, prevent_algorithm_death=true, keep_global_incumbent=true,
        keep_algorithm_incumbents=true, keep_initial_configurations=true, use_test_ensemble=true,
        reset_probability=0.01, active_classifiers=1, weight_classifiers=false, seed=0, n_jobs=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        algorithms: Vec<Vec<(String, f64, f64, f64)>>,
        factory: Py<PyAny>,
        window_size: usize,
        ensemble_size: usize,
        new_configurations: usize,
        keep_current_model: bool,
        lambda_: f64,
        prevent_algorithm_death: bool,
        keep_global_incumbent: bool,
        keep_algorithm_incumbents: bool,
        keep_initial_configurations: bool,
        use_test_ensemble: bool,
        reset_probability: f64,
        active_classifiers: usize,
        weight_classifiers: bool,
        seed: u64,
        n_jobs: usize,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mut specs = Vec::new();
        for a in algorithms {
            let mut params = Vec::new();
            for (kind, default, lo, hi) in a {
                let kind = match kind.as_str() {
                    "integer" => rs::ParamKind::Integer,
                    "float" => rs::ParamKind::Float,
                    "fixed" => rs::ParamKind::Fixed,
                    o => return Err(PyValueError::new_err(format!("unknown parameter kind '{o}'"))),
                };
                params.push(rs::ParamSpec { kind, default, lo, hi });
            }
            specs.push(rs::AlgorithmSpec { params });
        }
        let cfg = rs::AutoClassConfig {
            window_size,
            ensemble_size,
            new_configurations,
            keep_current_model,
            lambda: lambda_,
            prevent_algorithm_death,
            keep_global_incumbent,
            keep_algorithm_incumbents,
            keep_initial_configurations,
            use_test_ensemble,
            reset_probability,
            active_classifiers,
            weight_classifiers,
            seed,
            n_jobs,
        };
        let mut f = PyFactory { callable: Some(factory), error: None };
        let r = rs::AutoClass::new(specs, cfg, std::mem::take(&mut f));
        let m = match r {
            Ok(m) => m,
            Err(e) => {
                return Err(match f.error {
                    Some(msg) => PyValueError::new_err(msg),
                    None => to_py_err(e),
                })
            }
        };
        let mut m = m;
        if let Some(msg) = m.factory_mut().error.take() {
            return Err(PyValueError::new_err(msg));
        }
        Ok(PyClassInitializer::from(PyClassifier { inner: Inner::AutoClass(m) }).add_subclass(Self))
    }

    /// Attach the model factory (needed after loading a saved model).
    fn set_factory(mut slf: PyRefMut<'_, Self>, factory: Py<PyAny>) {
        if let Inner::AutoClass(m) = &mut slf.as_super().inner {
            m.factory_mut().callable = Some(factory);
        }
    }

    /// First error raised by the factory since the last call (and clear it).
    fn take_factory_error(mut slf: PyRefMut<'_, Self>) -> Option<String> {
        match &mut slf.as_super().inner {
            Inner::AutoClass(m) => m.factory_mut().error.take(),
            _ => None,
        }
    }

    /// Copy of ensemble member `i` (`candidate=True`: of the test ensemble).
    #[pyo3(signature = (i, candidate=false))]
    fn model(slf: PyRef<'_, Self>, py: Python<'_>, i: usize, candidate: bool) -> PyResult<Py<PyAny>> {
        let m = automl_inner!(slf, AutoClass);
        let list = if candidate { m.candidates() } else { m.ensemble() };
        let member = list.get(i).ok_or_else(|| PyValueError::new_err("member index out of range"))?;
        member.model().duplicate()?.into_py(py)
    }

    /// State as a dict: "ensemble" and "candidates" (one dict per member with its "algorithm",
    /// "params", "performance", "window_correct" and "is_default"), "incumbent", "active_members",
    /// "instances_seen" and "windows".
    fn state<'py>(slf: PyRef<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = automl_inner!(slf, AutoClass);
        let members = |list: &[rs::automl::Member<Inner>]| -> PyResult<Bound<'py, PyList>> {
            let out = PyList::empty(py);
            for mb in list {
                let d = PyDict::new(py);
                d.set_item("algorithm", mb.algorithm())?;
                d.set_item("params", mb.params().to_vec())?;
                d.set_item("performance", mb.performance())?;
                d.set_item("window_correct", mb.window_correct())?;
                d.set_item("is_default", mb.is_default())?;
                out.append(d)?;
            }
            Ok(out)
        };
        let d = PyDict::new(py);
        d.set_item("ensemble", members(m.ensemble())?)?;
        d.set_item("candidates", members(m.candidates())?)?;
        d.set_item("incumbent", m.incumbent())?;
        d.set_item("active_members", m.active_members())?;
        d.set_item("instances_seen", m.instances_seen())?;
        d.set_item("windows", m.windows())?;
        Ok(d)
    }
}

/// Rebuild a classifier from `model.to_bytes()`.
#[pyfunction]
fn from_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    Inner::from_bytes(data).map_err(to_py_err)?.into_py(py)
}

/// Load a classifier saved with `model.save(path)`.
#[pyfunction]
fn load(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Py<PyAny>> {
    let data = std::fs::read(path).map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))?;
    Inner::from_bytes(&data).map_err(to_py_err)?.into_py(py)
}

#[pymodule]
#[pyo3(name = "_core")]
fn init_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    #[cfg(feature = "foundation")]
    {
        m.add_class::<foundation::PyFoundationModel>()?;
        m.add_function(wrap_pyfunction!(foundation::foundation_missing_files, m)?)?;
    }
    m.add_class::<PyClassifier>()?;
    m.add_class::<PyNaiveBayes>()?;
    m.add_class::<PyHoeffdingTree>()?;
    m.add_class::<PyOzaBag>()?;
    m.add_class::<PyArf>()?;
    m.add_class::<PyPrequentialEvaluator>()?;
    m.add_class::<PyAdwin>()?;
    m.add_class::<PyDetector>()?;
    m.add_class::<PyMajorityClass>()?;
    m.add_class::<PyNoChange>()?;
    m.add_class::<PyKnn>()?;
    m.add_class::<PyWeightedKnn>()?;
    m.add_class::<PySamKnn>()?;
    m.add_class::<PyCsmote>()?;
    m.add_class::<PyAdwinBagging>()?;
    m.add_class::<PyOzaBoost>()?;
    m.add_class::<PyDwm>()?;
    m.add_class::<PyTransform>()?;
    m.add_class::<PyProbabilityMetrics>()?;
    m.add_class::<PyConformal>()?;
    m.add_class::<PyScoreStage>()?;
    m.add_function(wrap_pyfunction!(gpd_fit, m)?)?;
    m.add_function(wrap_pyfunction!(incident_report, m)?)?;
    m.add_class::<PyCsvChunks>()?;
    m.add_class::<PySmoothBoost>()?;
    m.add_class::<PyLinear>()?;
    m.add_class::<PyEfdt>()?;
    m.add_class::<PyHat>()?;
    m.add_class::<PySuccessiveHalving>()?;
    m.add_class::<PyBandit>()?;
    m.add_class::<PyAutoClass>()?;
    m.add_class::<PyAdaptiveSelection>()?;
    m.add_class::<PySgt>()?;
    m.add_class::<PySgbt>()?;
    m.add_class::<PyRegressor>()?;
    m.add_class::<PyClusterer>()?;
    m.add_class::<PyHalfSpaceTrees>()?;
    m.add_class::<PyAnomalyDetector>()?;
    m.add_class::<PyGenerator>()?;
    m.add_function(wrap_pyfunction!(auc, m)?)?;
    m.add_function(wrap_pyfunction!(stats_ks_2samp, m)?)?;
    m.add_function(wrap_pyfunction!(stats_cramervonmises_2samp, m)?)?;
    m.add_function(wrap_pyfunction!(stats_anderson_2samp, m)?)?;
    m.add_function(wrap_pyfunction!(stats_chi2_two_rows, m)?)?;
    m.add_function(wrap_pyfunction!(stats_wasserstein_distance, m)?)?;
    m.add_function(wrap_pyfunction!(stats_energy_distance, m)?)?;
    m.add_class::<PyMetrics>()?;
    m.add_class::<PySlidingMetrics>()?;
    m.add_class::<PyLabelChain>()?;
    m.add_class::<PyChainEnsemble>()?;
    m.add_class::<PyMultiLabelCounts>()?;
    m.add_class::<PyRegressionSums>()?;
    m.add_class::<PyLabelThresholds>()?;
    m.add_function(wrap_pyfunction!(from_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(read_arff, m)?)?;
    m.add_function(wrap_pyfunction!(read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(read_arff_table, m)?)?;
    m.add_function(wrap_pyfunction!(read_csv_table, m)?)?;
    m.add_function(wrap_pyfunction!(hash_tokens, m)?)?;
    Ok(())
}

// -- Multi-label ------------------------------------------------------------------------

/// One binary classifier per label, visited in `order`. With `chain`, the
/// classifier at each position also reads the labels before it as 0/1
/// features: the true ones when learning, its own answers when predicting.
/// The loop over the labels runs here; the classifiers stay shared with
/// Python (`fugaxml.multilabel`).
#[pyclass(name = "LabelChain", module = "fugaxml")]
struct PyLabelChain {
    learners: Vec<Py<PyClassifier>>,
    order: Vec<usize>,
    chain: bool,
    n_features: usize,
}

#[pymethods]
impl PyLabelChain {
    #[new]
    fn new(py: Python<'_>, learners: Vec<Py<PyClassifier>>, order: Vec<usize>, chain: bool, n_features: usize) -> PyResult<Self> {
        let n = learners.len();
        let mut seen = vec![false; n];
        if order.len() != n || order.iter().any(|&k| k >= n || std::mem::replace(&mut seen[k], true)) {
            return Err(PyValueError::new_err("order must be a permutation of the label positions"));
        }
        for (position, learner) in learners.iter().enumerate() {
            let expected = n_features + if chain { position } else { 0 };
            if learner.bind(py).borrow().dims() != (expected, 2) {
                return Err(PyValueError::new_err(format!("the classifier at position {position} must read {expected} features and 2 classes")));
            }
        }
        Ok(Self { learners, order, chain, n_features })
    }

    /// The probability of each label, in the order of the schema (0 where a classifier has no vote yet).
    fn predict_proba<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = borrow_row(x, self.n_features)?;
        Ok(self.proba(py, x.as_slice()?)?.into_pyarray(py))
    }

    /// Update every classifier with one instance; `y` is its 0/1 vector of labels.
    fn learn(&self, py: Python<'_>, x: &Bound<'_, PyAny>, y: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let x = borrow_row(x, self.n_features)?;
        self.learn_row(py, x.as_slice()?, y.as_slice()?)
    }
}

impl PyLabelChain {
    fn proba(&self, py: Python<'_>, x: &[f64]) -> PyResult<Vec<f64>> {
        let mut xs = x.to_vec();
        let mut out = vec![0.0; self.order.len()];
        for (learner, &label) in self.learners.iter().zip(&self.order) {
            let learner = learner.bind(py).borrow();
            let model = learner.inner.get();
            model.schema().validate_features(&xs).map_err(to_py_err)?;
            let mut votes = [0.0; 2];
            if model.votes_into(&xs, &mut votes) && votes[0] + votes[1] > 0.0 {
                out[label] = votes[1] / (votes[0] + votes[1]);
            }
            if self.chain {
                xs.push(if out[label] >= 0.5 { 1.0 } else { 0.0 });
            }
        }
        Ok(out)
    }

    fn learn_row(&self, py: Python<'_>, x: &[f64], y: &[i64]) -> PyResult<()> {
        let mut xs = x.to_vec();
        if y.len() != self.order.len() || y.iter().any(|&v| v != 0 && v != 1) {
            return Err(PyValueError::new_err(format!("y must be a 0/1 vector of {} labels", self.order.len())));
        }
        for (learner, &label) in self.learners.iter().zip(&self.order) {
            let mut learner = learner.bind(py).borrow_mut();
            let target = y[label] as usize;
            learner.inner.get().schema().validate_instance(&xs, target).map_err(to_py_err)?;
            learner.inner.get_mut().learn(&xs, target, 1.0);
            if self.chain {
                xs.push(target as f64);
            }
        }
        Ok(())
    }
}

/// Several label chains voting (`EnsembleOfChains`): the loops over the chains run here.
#[pyclass(name = "ChainEnsemble", module = "fugaxml")]
struct PyChainEnsemble {
    chains: Vec<Py<PyLabelChain>>,
}

#[pymethods]
impl PyChainEnsemble {
    #[new]
    fn new(chains: Vec<Py<PyLabelChain>>) -> PyResult<Self> {
        if chains.is_empty() {
            return Err(PyValueError::new_err("an ensemble needs at least one chain"));
        }
        Ok(Self { chains })
    }

    /// For each label, the share of the chains that predict it.
    fn predict_proba<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let first = self.chains[0].bind(py).borrow();
        let x = borrow_row(x, first.n_features)?;
        let mut votes = vec![0.0; first.order.len()];
        for chain in &self.chains {
            for (v, p) in votes.iter_mut().zip(chain.bind(py).borrow().proba(py, x.as_slice()?)?) {
                *v += (p >= 0.5) as u8 as f64;
            }
        }
        let n = self.chains.len() as f64;
        Ok(votes.into_iter().map(|v| v / n).collect::<Vec<_>>().into_pyarray(py))
    }

    /// Chain `i` learns the instance `times[i]` times (online bagging).
    fn learn(&self, py: Python<'_>, x: &Bound<'_, PyAny>, y: PyReadonlyArray1<'_, i64>, times: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let times = times.as_slice()?;
        if times.len() != self.chains.len() {
            return Err(PyValueError::new_err(format!("{} counts for {} chains", times.len(), self.chains.len())));
        }
        for (chain, &k) in self.chains.iter().zip(times) {
            let chain = chain.bind(py).borrow();
            let row = borrow_row(x, chain.n_features)?;
            for _ in 0..k {
                chain.learn_row(py, row.as_slice()?, y.as_slice()?)?;
            }
        }
        Ok(())
    }
}

/// The counts behind the multi-label metrics (`MultiLabelEvaluator`).
#[pyclass(name = "MultiLabelCounts", module = "fugaxml._core")] // the real module, so that pickle finds the class
#[derive(Default)]
struct PyMultiLabelCounts {
    tp: Vec<i64>,
    fp: Vec<i64>,
    fn_: Vec<i64>,
    wrong: f64,
    exact: f64,
    n: i64,
}

#[pymethods]
impl PyMultiLabelCounts {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Add (`sign` 1) or take back (`sign` -1) one instance: its true and predicted 0/1 vectors.
    #[pyo3(signature = (y, p, sign=1))]
    fn add(&mut self, y: PyReadonlyArray1<'_, i64>, p: PyReadonlyArray1<'_, i64>, sign: i64) -> PyResult<()> {
        let (y, p) = (y.as_array(), p.as_array());
        // -1 in `y` is a label whose value is not known: that position is not counted
        if y.len() != p.len() || y.iter().any(|&v| !(-1..=1).contains(&v)) || p.iter().any(|&v| v != 0 && v != 1) {
            return Err(PyValueError::new_err("y_true and y_pred must be 0/1 vectors of the same length"));
        }
        if self.tp.is_empty() {
            (self.tp, self.fp, self.fn_) = (vec![0; y.len()], vec![0; y.len()], vec![0; y.len()]);
        }
        if self.tp.len() != y.len() {
            return Err(PyValueError::new_err(format!("{} labels, after instances with {}", y.len(), self.tp.len())));
        }
        let (mut wrong, mut known) = (0usize, 0usize);
        for (k, (&t, &q)) in y.iter().zip(p.iter()).enumerate() {
            if t < 0 {
                continue;
            }
            self.tp[k] += sign * (t & q);
            self.fp[k] += sign * ((1 - t) & q);
            self.fn_[k] += sign * (t & (1 - q));
            wrong += (t != q) as usize;
            known += 1;
        }
        if known > 0 {
            // per instance, over the labels that are known
            self.wrong += sign as f64 * (wrong as f64 / known as f64);
            self.exact += sign as f64 * ((wrong == 0) as u8 as f64);
            self.n += sign;
        }
        Ok(())
    }

    #[getter]
    fn tp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.tp.clone().into_pyarray(py)
    }

    #[getter]
    fn fp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.fp.clone().into_pyarray(py)
    }

    #[getter(r#fn)]
    fn fn_<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.fn_.clone().into_pyarray(py)
    }

    #[getter]
    fn wrong(&self) -> f64 {
        self.wrong
    }

    #[getter]
    fn exact(&self) -> f64 {
        self.exact
    }

    #[getter]
    fn n(&self) -> i64 {
        self.n
    }

    /// Pickle support.
    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (), (Vec<i64>, Vec<i64>, Vec<i64>, f64, f64, i64))> {
        let me = slf.borrow();
        let class = slf.py().import(NATIVE_MODULE)?.getattr("MultiLabelCounts")?;
        Ok((class, (), (me.tp.clone(), me.fp.clone(), me.fn_.clone(), me.wrong, me.exact, me.n)))
    }

    fn __setstate__(&mut self, state: (Vec<i64>, Vec<i64>, Vec<i64>, f64, f64, i64)) {
        (self.tp, self.fp, self.fn_, self.wrong, self.exact, self.n) = state;
    }
}

/// The sums behind the regression metrics of the Python evaluators
/// (`RegressionEvaluator`, and `RegressionWindowedEvaluator` when `window`
/// is given: then they are the sums of the last `window` instances). The
/// arithmetic and its order are those of the Python loop this replaces.
#[pyclass(name = "RegressionSums", module = "fugaxml._core")] // the real module, so that pickle finds the class
struct PyRegressionSums {
    abs: f64,
    sq: f64,
    abs_t: f64,
    sq_t: f64,
    sum: f64,
    n: i64,
    window: Option<usize>,
    buffer: std::collections::VecDeque<(f64, f64, f64)>,
}

impl PyRegressionSums {
    fn add(&mut self, y: f64, p: f64, mean: f64, sign: f64) {
        self.abs += sign * (y - p).abs();
        self.sq += sign * ((y - p) * (y - p));
        self.abs_t += sign * (mean - y).abs();
        self.sq_t += sign * ((mean - y) * (mean - y));
        self.sum += sign * y;
        self.n += sign as i64;
    }

    fn one(&mut self, y: f64, p: f64) {
        match self.window {
            None => {
                let mean = if self.n != 0 { self.sum / self.n as f64 } else { 0.0 };
                self.add(y, p, mean, 1.0);
            }
            Some(w) => {
                // MOA's windowed evaluator counts the incoming instance in the denominator until the window is full
                let mean = self.sum / (self.buffer.len() + 1).min(w) as f64;
                if self.buffer.len() == w {
                    let (y0, p0, m0) = self.buffer.pop_front().unwrap();
                    self.add(y0, p0, m0, -1.0);
                }
                self.buffer.push_back((y, p, mean));
                self.add(y, p, mean, 1.0);
            }
        }
    }
}

#[pymethods]
impl PyRegressionSums {
    #[new]
    #[pyo3(signature = (window=None))]
    fn new(window: Option<usize>) -> Self {
        Self { abs: 0.0, sq: 0.0, abs_t: 0.0, sq_t: 0.0, sum: 0.0, n: 0, window, buffer: Default::default() }
    }

    /// Add one instance: its target and its prediction.
    fn update(&mut self, y: f64, p: f64) {
        self.one(y, p)
    }

    /// Add instances in order.
    fn update_many(&mut self, y: PyReadonlyArray1<'_, f64>, p: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let (y, p) = (y.as_array(), p.as_array());
        if y.len() != p.len() {
            return Err(PyValueError::new_err("as many predictions as targets"));
        }
        if let Some(bad) = y.iter().find(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(format!("Invalid ground-truth y = {bad}")));
        }
        for (&y, &p) in y.iter().zip(p.iter()) {
            self.one(y, p);
        }
        Ok(())
    }

    /// `(abs, sq, abs_t, sq_t, sum, n, instances in the window)`.
    #[getter]
    fn state(&self) -> (f64, f64, f64, f64, f64, i64, usize) {
        (self.abs, self.sq, self.abs_t, self.sq_t, self.sum, self.n, self.buffer.len())
    }

    /// Pickle support.
    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Option<usize>,), ((f64, f64, f64, f64, f64, i64), Vec<(f64, f64, f64)>))> {
        let me = slf.borrow();
        let class = slf.py().import(NATIVE_MODULE)?.getattr("RegressionSums")?;
        Ok((class, (me.window,), ((me.abs, me.sq, me.abs_t, me.sq_t, me.sum, me.n), me.buffer.iter().copied().collect())))
    }

    #[allow(clippy::type_complexity)]
    fn __setstate__(&mut self, state: ((f64, f64, f64, f64, f64, i64), Vec<(f64, f64, f64)>)) {
        ((self.abs, self.sq, self.abs_t, self.sq_t, self.sum, self.n), self.buffer) = (state.0, state.1.into());
    }
}

/// One decision threshold per label, learned on the stream (`OnlineThresholds`).
///
/// For each label it keeps two histograms of the probabilities the learner
/// gave, one for the instances that had the label and one for those that did
/// not, and uses the threshold with the best F1 on them. Until a label has
/// been seen `min_positives` times its threshold is 0.5.
#[pyclass(name = "LabelThresholds", module = "fugaxml._core")]
struct PyLabelThresholds {
    pos: Vec<f64>,
    neg: Vec<f64>,
    labels: usize,
    bins: usize,
    decay: f64,
    min_positives: f64,
}

impl PyLabelThresholds {
    fn threshold(&self, label: usize) -> f64 {
        let (pos, neg) = (&self.pos[label * self.bins..][..self.bins], &self.neg[label * self.bins..][..self.bins]);
        let positives: f64 = pos.iter().sum();
        if positives < self.min_positives {
            return 0.5;
        }
        // a label is predicted when its probability falls in bin b or above
        let (mut tp, mut fp, mut best, mut best_f1) = (0.0, 0.0, 0.5, 0.0);
        // bin 0 is not a candidate: it would predict the label for every instance, whatever the learner says
        for b in (1..self.bins).rev() {
            tp += pos[b];
            fp += neg[b];
            let f1 = 2.0 * tp / (tp + fp + positives);
            let t = b as f64 / self.bins as f64;
            if f1 > best_f1 || (f1 == best_f1 && f1 > 0.0 && (t - 0.5).abs() < (best - 0.5f64).abs()) {
                (best, best_f1) = (t, f1);
            }
        }
        best
    }

    fn checked<'a>(&self, proba: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
        let p = proba.as_slice()?;
        if p.len() != self.labels || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(PyValueError::new_err(format!("{} probabilities between 0 and 1 are expected", self.labels)));
        }
        Ok(p)
    }
}

#[pymethods]
impl PyLabelThresholds {
    #[new]
    #[pyo3(signature = (n_labels, bins=100, decay=1.0, min_positives=5.0))]
    fn new(n_labels: usize, bins: usize, decay: f64, min_positives: f64) -> PyResult<Self> {
        if n_labels == 0 || bins < 2 || !(decay > 0.0 && decay <= 1.0) || min_positives.is_nan() {
            return Err(PyValueError::new_err("n_labels >= 1, bins >= 2 and 0 < decay <= 1 are required"));
        }
        Ok(Self { pos: vec![0.0; n_labels * bins], neg: vec![0.0; n_labels * bins], labels: n_labels, bins, decay, min_positives })
    }

    /// Count one instance: the probabilities given for it and its 0/1 labels.
    fn update(&mut self, proba: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let p = self.checked(&proba)?;
        let y = y.as_slice()?;
        if y.len() != self.labels || y.iter().any(|&v| !(-1..=1).contains(&v)) {
            return Err(PyValueError::new_err(format!("y must be a 0/1 vector of {} labels", self.labels)));
        }
        if self.decay < 1.0 {
            self.pos.iter_mut().chain(self.neg.iter_mut()).for_each(|v| *v *= self.decay);
        }
        for (label, (&p, &y)) in p.iter().zip(y).enumerate() {
            if y < 0 {
                continue; // not known: nothing to count for this label
            }
            let bin = ((p * self.bins as f64) as usize).min(self.bins - 1);
            let counts = if y == 1 { &mut self.pos } else { &mut self.neg };
            counts[label * self.bins + bin] += 1.0;
        }
        Ok(())
    }

    /// The current threshold of each label.
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        (0..self.labels).map(|l| self.threshold(l)).collect::<Vec<_>>().into_pyarray(py)
    }

    /// The 0/1 vector for these probabilities: label i is 1 when its probability reaches its threshold.
    fn predict<'py>(&self, py: Python<'py>, proba: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let p = self.checked(&proba)?;
        Ok(p.iter().enumerate().map(|(l, &p)| (p >= self.threshold(l)) as i64).collect::<Vec<_>>().into_pyarray(py))
    }

    /// Pickle support.
    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (usize, usize, f64, f64), (Vec<f64>, Vec<f64>))> {
        let me = slf.borrow();
        let class = slf.py().import(NATIVE_MODULE)?.getattr("LabelThresholds")?;
        Ok((class, (me.labels, me.bins, me.decay, me.min_positives), (me.pos.clone(), me.neg.clone())))
    }

    fn __setstate__(&mut self, state: (Vec<f64>, Vec<f64>)) {
        (self.pos, self.neg) = state;
    }
}
