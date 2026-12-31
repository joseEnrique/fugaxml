# `fugaxml.drift.data_drift`

Data-drift detectors with CapyMOA's interface.

## `AndersonDarling`

```python
AndersonDarling(window_size: int, alpha: float = 0.05, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Two-sample Anderson-Darling test (mid-rank variant) per feature
(`capymoa.drift.detectors.AndersonDarling`). As in SciPy, the p-value is
interpolated and limited to [0.001, 0.25].

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `BNDM`

```python
BNDM(window_size: int, const: float = 1.0, threshold: float = 0.5, max_depth: int = 3, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Bayesian non-parametric detection (Pólya tree two-sample test) per
feature (`capymoa.drift.detectors.BNDM`). The statistic is the posterior
probability that both samples share a distribution; drift when it falls
below `threshold`.

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `BaseDataDriftDetector`

```python
BaseDataDriftDetector(window_size: int, alpha: float = 0.05, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Base of the data-drift detectors (`capymoa.drift.detectors.BaseDataDriftDetector`).

Handles the reference sample, the sliding test window, the per-feature
loop of univariate tests (with Bonferroni correction of the p-values by
default) and the detection history. Subclasses implement `_fit`, `_test`
and `get_params`.

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. Subclasses implement it. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `ChiSquare`

```python
ChiSquare(window_size: int, alpha: float = 0.05, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Chi-square test of the category frequencies of each (categorical)
feature (`capymoa.drift.detectors.ChiSquare`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `CramerVonMises`

```python
CramerVonMises(window_size: int, alpha: float = 0.05, correction: str = 'bonferroni', auto_fit_samples: int | None = None, method: str = 'auto')
```

Two-sample Cramér-von Mises test per feature
(`capymoa.drift.detectors.CramerVonMises`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `D3`

```python
D3(window_size: int, threshold: float = 0.7, n_splits: int = 2, seed: int | None = None, auto_fit_samples: int | None = None)
```

Discriminative Drift Detector (`capymoa.drift.detectors.D3`): AUC of
a logistic regression trained to tell the reference from the window.

Needs scikit-learn (as CapyMOA's does), which is not a dependency of
fugaxml: it is imported when the detector is created.

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `DataDriftResult`

```python
DataDriftResult(is_drift: bool, statistic: float, p_value: float | None = None, distance: float | None = None, feature_statistics: dict[Hashable, float] | None = None, feature_p_values: dict[Hashable, float] | None = None, feature_is_drift: dict[Hashable, bool] | None = None) -> None
```

Result of one comparison (`capymoa.drift.detectors.DataDriftResult`).

For univariate tests on several features, `statistic` is the maximum and
`p_value` the minimum over the features, and the `feature_*` dicts hold
the per-feature values (keys: feature names if given, else indices).

## `EnergyDistance`

```python
EnergyDistance(window_size: int, threshold: float = 0.5, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Energy distance per feature (`capymoa.drift.detectors.EnergyDistance`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `Hellinger`

```python
Hellinger(window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Hellinger distance between histograms (`capymoa.drift.detectors.Hellinger`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `JensenShannon`

```python
JensenShannon(window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Jensen-Shannon distance between histograms
(`capymoa.drift.detectors.JensenShannon`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `KLDivergence`

```python
KLDivergence(window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Kullback-Leibler divergence of the window from the reference, on
histograms (`capymoa.drift.detectors.KLDivergence`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `KolmogorovSmirnov`

```python
KolmogorovSmirnov(window_size: int, alpha: float = 0.05, correction: str = 'bonferroni', auto_fit_samples: int | None = None, alternative: str = 'two-sided', method: str = 'auto')
```

Two-sample Kolmogorov-Smirnov test per feature
(`capymoa.drift.detectors.KolmogorovSmirnov`). The p-value is exact, as
SciPy's `method="auto"` up to 10 000 observations per sample.

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `MMD`

```python
MMD(window_size: int, alpha: float = 0.05, sigma: float = 1.0, kernel: Callable | None = None, n_permutations: int = 100, auto_fit_samples: int | None = None, seed: int | None = None)
```

Maximum Mean Discrepancy with a permutation test
(`capymoa.drift.detectors.MMD`), on all the features jointly.

The statistic is deterministic; the p-value comes from
`n_permutations` random permutations and therefore varies from call to
call, as in CapyMOA (which does not seed them). `seed` (not in CapyMOA)
makes it reproducible.

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict. |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `PSI`

```python
PSI(window_size: int, num_bins: int = 10, threshold: float = 0.2, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

Population Stability Index per feature (`capymoa.drift.detectors.PSI`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |

## `Wasserstein`

```python
Wasserstein(window_size: int, threshold: float = 0.5, correction: str = 'bonferroni', auto_fit_samples: int | None = None)
```

First Wasserstein (earth mover's) distance per feature
(`capymoa.drift.detectors.Wasserstein`).

| Method | What it does |
|---|---|
| `add_element(element: Any) -> None` | Adds one observation (a scalar or a 1-D array); once the window is full, compares it with the reference at every call. |
| `compare(X_test: Any) -> DataDriftResult` | One-shot comparison of a batch with the reference; does not touch the window or the detection history. |
| `detected_change() -> bool` | True if the last comparison of the window with the reference found drift. |
| `detected_warning() -> bool` | Always False: these detectors have no warning level. |
| `fit(X: Any, feature_names: Sequence[str] \| None = None) -> None` | Sets the reference sample: shape `(n,)` or `(n, n_features)`, or a pandas DataFrame (its column names become the feature names). |
| `get_params() -> dict[str, Any]` | The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it). |
| `reset(clean_history: bool = False) -> None` | Clears the window and the current result; with `clean_history` also the reference and the detection history. |
