"""Data-drift detectors with CapyMOA's interface.

They compare a sliding window of recent observations with a fixed reference
sample (`fit(X)`, or the first `auto_fit_samples` observations) and, unlike
the detectors fed with a stream of errors, need no labels.

Port of CapyMOA's own Python code (`capymoa/drift/detectors/data_drift/`,
BSD-3-Clause): same classes, constructor signatures, defaults and results.
CapyMOA computes the statistics with SciPy; here, with no SciPy:

* `KolmogorovSmirnov`, `CramerVonMises`, `AndersonDarling`, `ChiSquare`,
  `Wasserstein` and `EnergyDistance` call the Rust core
  (`fugaxml::stats`), which reproduces the statistic and the p-value
  SciPy returns;
* `PSI`, `KLDivergence`, `JensenShannon`, `Hellinger`, `MMD` and `BNDM` are
  NumPy only (their statistics are a few array operations on histograms or
  kernel matrices);
* `D3` trains a scikit-learn logistic regression, exactly as CapyMOA does,
  and therefore needs scikit-learn (imported when the detector is used).

Not supported: `KolmogorovSmirnov(method="asymp")` with the two-sided
alternative, and `method="auto"` with more than 10 000 observations in a
sample (SciPy's asymptotic distribution of the two-sided statistic is not
implemented).
"""
from __future__ import annotations

import collections
import math
import statistics
import sys
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _core


def _column(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


def _bin_probabilities(x_ref: np.ndarray, x_test: np.ndarray, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities of `num_bins` equal-width bins over the range of both
    samples; empty bins get the smallest positive float."""
    combined = np.concatenate([x_ref, x_test])
    edges = np.linspace(combined.min(), combined.max(), num_bins + 1)
    ref_counts = np.histogram(x_ref, bins=edges)[0].astype(float)
    test_counts = np.histogram(x_test, bins=edges)[0].astype(float)
    ref_counts[ref_counts == 0] = sys.float_info.min
    test_counts[test_counts == 0] = sys.float_info.min
    return ref_counts / ref_counts.sum(), test_counts / test_counts.sum()


def _rel_entr(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Elementwise `p log(p / q)` for strictly positive arrays. Where the
    quotient under- or overflows (an empty bin holds the smallest positive
    float) the logarithms are subtracted instead, as SciPy's `rel_entr` does."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = p / q
        direct = p * np.log(ratio)
        safe = p * (np.log(p) - np.log(q))
    return np.where((ratio > 0) & np.isfinite(ratio), direct, safe)


@dataclass
class DataDriftResult:
    """Result of one comparison (`capymoa.drift.detectors.DataDriftResult`).

    For univariate tests on several features, `statistic` is the maximum and
    `p_value` the minimum over the features, and the `feature_*` dicts hold
    the per-feature values (keys: feature names if given, else indices).
    """

    is_drift: bool
    statistic: float
    p_value: float | None = None
    distance: float | None = None
    feature_statistics: dict[Hashable, float] | None = None
    feature_p_values: dict[Hashable, float] | None = None
    feature_is_drift: dict[Hashable, bool] | None = None


class BaseDataDriftDetector:
    """Base of the data-drift detectors (`capymoa.drift.detectors.BaseDataDriftDetector`).

    Handles the reference sample, the sliding test window, the per-feature
    loop of univariate tests (with Bonferroni correction of the p-values by
    default) and the detection history. Subclasses implement `_fit`, `_test`
    and `get_params`.
    """

    REQUIRES_FIT: bool = True
    IS_UNIVARIATE: bool = True

    def __init__(self, window_size: int, alpha: float = 0.05, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if correction not in ("bonferroni", "none"):
            raise ValueError("correction must be 'bonferroni' or 'none'")
        if auto_fit_samples is not None and (not isinstance(auto_fit_samples, int) or auto_fit_samples <= 0):
            raise ValueError("auto_fit_samples must be a positive integer")
        self.in_concept_change: bool | None = None
        self.in_warning_zone = False
        self.detection_index: list[int] = []
        self.warning_index: list[int] = []
        self.data: list = []
        self.idx = 0
        self._X_ref: np.ndarray | None = None
        self._n_features: int | None = None
        self._feature_names: list[str] | None = None
        self._window_size = window_size
        self._window: deque = deque(maxlen=window_size)
        self._result: DataDriftResult | None = None
        self._alpha = alpha
        self._correction = correction
        self._auto_fit_samples = auto_fit_samples
        self._ref_buffer: list[np.ndarray] | None = [] if auto_fit_samples is not None else None

    X_ref = property(lambda self: self._X_ref, doc="The reference sample set with `fit`.")
    n_features = property(lambda self: self._n_features, doc="Number of features of the reference, or None.")
    feature_names = property(lambda self: self._feature_names, doc="Feature names passed to `fit`, or None.")
    window_size = property(lambda self: self._window_size, doc="Size of the sliding test window.")
    alpha = property(lambda self: self._alpha, doc="Significance level.")
    correction = property(lambda self: self._correction, doc="Multiple-testing correction across features.")
    auto_fit_samples = property(lambda self: self._auto_fit_samples, doc="Samples used by auto-fit, or None.")
    is_fitted = property(lambda self: self._X_ref is not None, doc="Whether the reference has been set.")
    result = property(lambda self: self._result, doc="Most recent comparison result, or None during warm-up.")

    def fit(self, X: Any, feature_names: Sequence[str] | None = None) -> None:
        """Sets the reference sample: shape `(n,)` or `(n, n_features)`, or
        a pandas DataFrame (its column names become the feature names)."""
        if feature_names is None and hasattr(X, "columns"):
            feature_names = list(X.columns)
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[0] == 0:
            raise ValueError("Reference data must not be empty")
        n_features = X.shape[1]
        if feature_names is not None:
            if len(feature_names) != n_features:
                raise ValueError(f"feature_names has {len(feature_names)} entries but X has {n_features} features")
            self._feature_names = list(feature_names)
        else:
            self._feature_names = None
        self._n_features = n_features
        self._ref_buffer = None
        self._fit(X)

    def add_element(self, element: Any) -> None:
        """Adds one observation (a scalar or a 1-D array); once the window
        is full, compares it with the reference at every call."""
        element = np.asarray(element).ravel()
        if self._ref_buffer is not None:
            self._ref_buffer.append(element)
            self.idx += 1
            if len(self._ref_buffer) >= self._auto_fit_samples:
                self.fit(np.vstack(self._ref_buffer))
            return
        if self._X_ref is None:
            raise RuntimeError(
                "This detector requires reference data. Call fit(X) first, or construct with auto_fit_samples "
                "so add_element() can collect the reference."
            )
        if element.size != self._n_features:
            raise ValueError(f"Expected {self._n_features} feature(s), got {element.size}")
        self._window.append(element)
        self.idx += 1
        if len(self._window) >= self._window_size:
            self._result = self._run_comparison(self._X_ref, np.vstack(self._window))
            self.in_concept_change = self._result.is_drift
        else:
            self.in_concept_change = False
            self._result = None
        if self.in_concept_change:
            self.detection_index.append(self.idx)

    def compare(self, X_test: Any) -> DataDriftResult:
        """One-shot comparison of a batch with the reference; does not touch
        the window or the detection history."""
        if self._X_ref is None:
            raise RuntimeError(
                "This detector requires reference data. Call fit(X) before compare(). auto_fit_samples only "
                "applies to add_element()."
            )
        X_test = np.asarray(X_test)
        if X_test.ndim == 1:
            X_test = X_test.reshape(-1, 1)
        if X_test.shape[1] != self._n_features:
            raise ValueError(f"Expected {self._n_features} feature(s), got {X_test.shape[1]}")
        return self._run_comparison(self._X_ref, X_test)

    def detected_change(self) -> bool:
        """True if the last comparison of the window with the reference found drift."""
        return self.in_concept_change

    def detected_warning(self) -> bool:
        """Always False: these detectors have no warning level."""
        return self.in_warning_zone

    def reset(self, clean_history: bool = False) -> None:
        """Clears the window and the current result; with `clean_history`
        also the reference and the detection history."""
        self.in_concept_change = False
        self.in_warning_zone = False
        if clean_history:
            self.detection_index = []
            self.warning_index = []
            self.data = []
            self.idx = 0
        self._window.clear()
        self._result = None
        if clean_history:
            self._X_ref = None
            self._n_features = None
            self._feature_names = None
            if self._auto_fit_samples is not None:
                self._ref_buffer = []

    def _run_comparison(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        if self.IS_UNIVARIATE:
            return self._run_univariate(X_ref, X_test)
        return self._test(X_ref, X_test)

    def _run_univariate(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        n_features = X_ref.shape[1]
        names = self._feature_names
        feature_statistics: dict[Hashable, float] = {}
        feature_p_values: dict[Hashable, float] = {}
        feature_is_drift_raw: dict[Hashable, bool] = {}
        has_p_values = True
        for i in range(n_features):
            key: Hashable = names[i] if names is not None else i
            r = self._test(X_ref[:, i], X_test[:, i])
            feature_statistics[key] = r.statistic
            feature_is_drift_raw[key] = r.is_drift
            if r.p_value is not None:
                feature_p_values[key] = r.p_value
            else:
                has_p_values = False
        if has_p_values:
            threshold = self._alpha / n_features if self._correction == "bonferroni" else self._alpha
            feature_p_values_out: dict[Hashable, float] | None = feature_p_values
            feature_is_drift = {k: p < threshold for k, p in feature_p_values.items()}
        else:
            feature_p_values_out = None
            feature_is_drift = feature_is_drift_raw
        return DataDriftResult(
            is_drift=any(feature_is_drift.values()),
            statistic=max(feature_statistics.values()),
            p_value=min(feature_p_values_out.values()) if feature_p_values_out is not None else None,
            feature_statistics=feature_statistics,
            feature_p_values=feature_p_values_out,
            feature_is_drift=feature_is_drift,
        )

    def _fit(self, X: np.ndarray) -> None:
        self._X_ref = X

    def _test(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict. Subclasses implement it."""
        raise NotImplementedError

    def _base_params(self) -> dict[str, Any]:
        return {"window_size": self._window_size, "alpha": self._alpha, "correction": self._correction,
                "auto_fit_samples": self._auto_fit_samples}

    def __str__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v}' for k, v in self.get_params().items())})"


class KolmogorovSmirnov(BaseDataDriftDetector):
    """Two-sample Kolmogorov-Smirnov test per feature
    (`capymoa.drift.detectors.KolmogorovSmirnov`). The p-value is exact, as
    SciPy's `method="auto"` up to 10 000 observations per sample."""

    def __init__(self, window_size: int, alpha: float = 0.05, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None, alternative: str = "two-sided", method: str = "auto"):
        super().__init__(window_size, alpha, correction, auto_fit_samples)
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError(f"Invalid value for alternative: {alternative}")
        if method not in ("auto", "exact", "asymp"):
            raise ValueError(f"Invalid value for mode: {method}")
        if method == "asymp" and alternative == "two-sided":
            raise NotImplementedError("the asymptotic two-sided Kolmogorov-Smirnov p-value is not implemented")
        self._alternative = alternative
        self._method = method

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        if self._method == "auto" and self._alternative == "two-sided" and max(len(x_ref), len(x_test)) > 10_000:
            raise NotImplementedError(
                "samples of more than 10000 observations need the asymptotic two-sided p-value, which is not "
                "implemented; use method='exact'"
            )
        stat, p = _core.stats_ks_2samp(_column(x_ref), _column(x_test), self._alternative, self._method)
        return DataDriftResult(is_drift=False, statistic=stat, p_value=p)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return {**self._base_params(), "alternative": self._alternative, "method": self._method}


class CramerVonMises(BaseDataDriftDetector):
    """Two-sample Cramér-von Mises test per feature
    (`capymoa.drift.detectors.CramerVonMises`)."""

    def __init__(self, window_size: int, alpha: float = 0.05, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None, method: str = "auto"):
        super().__init__(window_size, alpha, correction, auto_fit_samples)
        if method not in ("auto", "exact", "asymptotic"):
            raise ValueError("method must be either auto, exact or asymptotic.")
        self._method = method

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        stat, p = _core.stats_cramervonmises_2samp(_column(x_ref), _column(x_test), self._method)
        return DataDriftResult(is_drift=False, statistic=stat, p_value=p)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return {**self._base_params(), "method": self._method}


_AD_PVALUE_FLOOR = 0.001


class AndersonDarling(BaseDataDriftDetector):
    """Two-sample Anderson-Darling test (mid-rank variant) per feature
    (`capymoa.drift.detectors.AndersonDarling`). As in SciPy, the p-value is
    interpolated and limited to [0.001, 0.25]."""

    def __init__(self, window_size: int, alpha: float = 0.05, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        super().__init__(window_size, alpha, correction, auto_fit_samples)

    def _fit(self, X: np.ndarray) -> None:
        if self._correction == "bonferroni":
            effective_alpha = self._alpha / X.shape[1]
            if effective_alpha <= _AD_PVALUE_FLOOR:
                raise ValueError(
                    f"alpha / n_features = {effective_alpha} is at or below the p-value floor of the "
                    f"Anderson-Darling test ({_AD_PVALUE_FLOOR}); drift could never be detected with this "
                    "configuration. Use correction='none', increase alpha, or reduce the number of features."
                )
        self._X_ref = X

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        stat, p = _core.stats_anderson_2samp(_column(x_ref), _column(x_test))
        return DataDriftResult(is_drift=False, statistic=stat, p_value=p)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return self._base_params()


class ChiSquare(BaseDataDriftDetector):
    """Chi-square test of the category frequencies of each (categorical)
    feature (`capymoa.drift.detectors.ChiSquare`)."""

    def __init__(self, window_size: int, alpha: float = 0.05, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        super().__init__(window_size, alpha, correction, auto_fit_samples)

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        ref_counts = collections.Counter(x_ref.tolist())
        test_counts = collections.Counter(x_test.tolist())
        categories = sorted(set(ref_counts) | set(test_counts))
        f_ref = np.array([ref_counts.get(c, 0) for c in categories], dtype=np.float64)
        f_test = np.array([test_counts.get(c, 0) for c in categories], dtype=np.float64)
        stat, p = _core.stats_chi2_two_rows(f_ref, f_test)
        return DataDriftResult(is_drift=False, statistic=stat, p_value=p)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return self._base_params()


class _Thresholded(BaseDataDriftDetector):
    """Detectors that compare a distance with a fixed threshold (no p-value)."""

    _binned = True

    def _init(self, window_size, num_bins, threshold, correction, auto_fit_samples, bounded: bool) -> None:
        if num_bins is not None and num_bins < 1:
            raise ValueError("num_bins must be at least 1")
        if bounded and not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if not bounded and threshold <= 0:
            raise ValueError("threshold must be positive")
        BaseDataDriftDetector.__init__(self, window_size, alpha=0.05, correction=correction,
                                       auto_fit_samples=auto_fit_samples)
        self._num_bins = num_bins
        self._threshold = threshold

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        raise NotImplementedError

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        value = self._distance(x_ref, x_test)
        return DataDriftResult(is_drift=value > self._threshold, statistic=value, distance=value)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict (`num_bins` only for the detectors that have it)."""
        params: dict[str, Any] = {"window_size": self._window_size}
        if self._num_bins is not None:
            params["num_bins"] = self._num_bins
        params.update(threshold=self._threshold, correction=self._correction, auto_fit_samples=self._auto_fit_samples)
        return params


class PSI(_Thresholded):
    """Population Stability Index per feature (`capymoa.drift.detectors.PSI`)."""

    def __init__(self, window_size: int, num_bins: int = 10, threshold: float = 0.2, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, num_bins, threshold, correction, auto_fit_samples, bounded=False)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        combined = np.concatenate([x_ref, x_test])
        edges = np.linspace(combined.min(), combined.max(), self._num_bins + 1)
        ref_counts, _ = np.histogram(x_ref, bins=edges)
        test_counts, _ = np.histogram(x_test, bins=edges)
        ref_pct = (ref_counts + 1).astype(float) / (ref_counts.sum() + self._num_bins)
        test_pct = (test_counts + 1).astype(float) / (test_counts.sum() + self._num_bins)
        return float(np.sum((test_pct - ref_pct) * np.log(test_pct / ref_pct)))


class KLDivergence(_Thresholded):
    """Kullback-Leibler divergence of the window from the reference, on
    histograms (`capymoa.drift.detectors.KLDivergence`)."""

    def __init__(self, window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, num_bins, threshold, correction, auto_fit_samples, bounded=False)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        ref_probs, test_probs = _bin_probabilities(x_ref, x_test, self._num_bins)
        return float(np.sum(_rel_entr(test_probs, ref_probs)))


class JensenShannon(_Thresholded):
    """Jensen-Shannon distance between histograms
    (`capymoa.drift.detectors.JensenShannon`)."""

    def __init__(self, window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, num_bins, threshold, correction, auto_fit_samples, bounded=True)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        p, q = _bin_probabilities(x_ref, x_test, self._num_bins)
        p, q = p / np.sum(p), q / np.sum(q)
        m = (p + q) / 2.0
        js = np.sum(_rel_entr(p, m)) + np.sum(_rel_entr(q, m))
        return float(np.sqrt(js / 2.0))


class Hellinger(_Thresholded):
    """Hellinger distance between histograms (`capymoa.drift.detectors.Hellinger`)."""

    def __init__(self, window_size: int, num_bins: int = 10, threshold: float = 0.1, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, num_bins, threshold, correction, auto_fit_samples, bounded=True)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        combined = np.concatenate([x_ref, x_test])
        edges = np.linspace(combined.min(), combined.max(), self._num_bins + 1)
        ref_counts, _ = np.histogram(x_ref, bins=edges)
        test_counts, _ = np.histogram(x_test, bins=edges)
        ref_pct = ref_counts.astype(float) / max(ref_counts.sum(), 1)
        test_pct = test_counts.astype(float) / max(test_counts.sum(), 1)
        ref_pct[ref_pct == 0] = sys.float_info.min
        test_pct[test_pct == 0] = sys.float_info.min
        return float(np.sqrt(np.sum((np.sqrt(ref_pct) - np.sqrt(test_pct)) ** 2)) / np.sqrt(2.0))


class Wasserstein(_Thresholded):
    """First Wasserstein (earth mover's) distance per feature
    (`capymoa.drift.detectors.Wasserstein`)."""

    def __init__(self, window_size: int, threshold: float = 0.5, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, None, threshold, correction, auto_fit_samples, bounded=False)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        return _core.stats_wasserstein_distance(_column(x_ref), _column(x_test))


class EnergyDistance(_Thresholded):
    """Energy distance per feature (`capymoa.drift.detectors.EnergyDistance`)."""

    def __init__(self, window_size: int, threshold: float = 0.5, correction: str = "bonferroni",
                 auto_fit_samples: int | None = None):
        self._init(window_size, None, threshold, correction, auto_fit_samples, bounded=False)

    def _distance(self, x_ref: np.ndarray, x_test: np.ndarray) -> float:
        return _core.stats_energy_distance(_column(x_ref), _column(x_test))


def rbf_kernel(X: np.ndarray, Y: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian kernel matrix `exp(-||x - y||^2 / (2 sigma^2))`."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    sq = np.zeros((X.shape[0], Y.shape[0]))
    for j in range(X.shape[1]):  # one feature at a time: no (n, m, d) temporary
        sq += (X[:, j, None] - Y[None, :, j]) ** 2
    return np.exp(-sq / (2.0 * sigma**2))


def _mmd2_from_matrices(K_XX: np.ndarray, K_YY: np.ndarray, K_XY: np.ndarray) -> float:
    """Unbiased estimate of the squared MMD."""
    n, m = K_XX.shape[0], K_YY.shape[0]
    k_xx = (K_XX.sum() - np.trace(K_XX)) / (n * (n - 1))
    k_yy = (K_YY.sum() - np.trace(K_YY)) / (m * (m - 1))
    k_xy = K_XY.sum() / (n * m)
    return float(k_xx + k_yy - 2.0 * k_xy)


class MMD(BaseDataDriftDetector):
    """Maximum Mean Discrepancy with a permutation test
    (`capymoa.drift.detectors.MMD`), on all the features jointly.

    The statistic is deterministic; the p-value comes from
    `n_permutations` random permutations and therefore varies from call to
    call, as in CapyMOA (which does not seed them). `seed` (not in CapyMOA)
    makes it reproducible.
    """

    IS_UNIVARIATE = False

    def __init__(self, window_size: int, alpha: float = 0.05, sigma: float = 1.0, kernel: Callable | None = None,
                 n_permutations: int = 100, auto_fit_samples: int | None = None, seed: int | None = None):
        if n_permutations < 1:
            raise ValueError("n_permutations must be at least 1")
        if window_size < 2:
            raise ValueError(
                "window_size must be at least 2: the unbiased MMD^2 estimator is undefined for windows of size 1"
            )
        super().__init__(window_size, alpha=alpha, correction="none", auto_fit_samples=auto_fit_samples)
        self._sigma = sigma
        self._kernel = kernel if kernel is not None else (lambda X, Y: rbf_kernel(X, Y, sigma=sigma))
        self._n_permutations = n_permutations
        self._K_ref: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)

    def _fit(self, X: np.ndarray) -> None:
        if X.shape[0] < 2:
            raise ValueError(
                "Reference data must have at least 2 samples: the unbiased MMD^2 estimator is undefined for a "
                "single sample"
            )
        self._X_ref = X
        self._K_ref = self._kernel(X, X)

    def _test(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        if X_test.shape[0] < 2:
            raise ValueError(
                "Test window must have at least 2 samples: the unbiased MMD^2 estimator is undefined for a "
                "single sample"
            )
        K_XX = self._K_ref if self._K_ref is not None else self._kernel(X_ref, X_ref)
        K_YY = self._kernel(X_test, X_test)
        K_XY = self._kernel(X_ref, X_test)
        observed = _mmd2_from_matrices(K_XX, K_YY, K_XY)
        n = X_ref.shape[0]
        K_full = np.block([[K_XX, K_XY], [K_XY.T, K_YY]])
        total = K_full.shape[0]
        count = 0
        for _ in range(self._n_permutations):
            perm = self._rng.permutation(total)
            idx_a, idx_b = perm[:n], perm[n:]
            mmd2_perm = _mmd2_from_matrices(K_full[np.ix_(idx_a, idx_a)], K_full[np.ix_(idx_b, idx_b)],
                                            K_full[np.ix_(idx_a, idx_b)])
            if mmd2_perm >= observed:
                count += 1
        p_value = (count + 1) / (self._n_permutations + 1)
        return DataDriftResult(is_drift=p_value < self._alpha, statistic=observed, p_value=p_value, distance=observed)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return {"window_size": self._window_size, "alpha": self._alpha, "sigma": self._sigma,
                "n_permutations": self._n_permutations, "auto_fit_samples": self._auto_fit_samples}


_STD_NORMAL = statistics.NormalDist()


def _normal_quantile(q: float) -> float:
    if q <= 0.0:
        return -math.inf
    if q >= 1.0:
        return math.inf
    return _STD_NORMAL.inv_cdf(q)


def _betaln(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _polya_tree_test(sample_one: np.ndarray, sample_two: np.ndarray, const: float, max_depth: int) -> float:
    """Log posterior odds of "same distribution" of the Pólya tree test."""

    def counts(level: int, idx: int) -> tuple[int, int]:
        lo, hi = _normal_quantile(idx / 2**level), _normal_quantile((idx + 1) / 2**level)
        return (int(np.sum((sample_one > lo) & (sample_one <= hi))),
                int(np.sum((sample_two > lo) & (sample_two <= hi))))

    def recurse(level: int, idx: int) -> float:
        # (level, idx) is the interval whose two halves are compared.
        if level > max_depth:
            return 0.0
        n1_l, n2_l = counts(level + 1, 2 * idx)
        n1_r, n2_r = counts(level + 1, 2 * idx + 1)
        if n1_l + n1_r == 0 or n2_l + n2_r == 0:
            return 0.0
        alpha = const * (level + 1) ** 2
        num = -_betaln(alpha, alpha) + _betaln(alpha + n1_l + n2_l, alpha + n1_r + n2_r)
        den = (-2.0 * _betaln(alpha, alpha) + _betaln(alpha + n1_l, alpha + n1_r)
               + _betaln(alpha + n2_l, alpha + n2_r))
        return num - den + recurse(level + 1, 2 * idx) + recurse(level + 1, 2 * idx + 1)

    return recurse(0, 0)


class BNDM(_Thresholded):
    """Bayesian non-parametric detection (Pólya tree two-sample test) per
    feature (`capymoa.drift.detectors.BNDM`). The statistic is the posterior
    probability that both samples share a distribution; drift when it falls
    below `threshold`."""

    def __init__(self, window_size: int, const: float = 1.0, threshold: float = 0.5, max_depth: int = 3,
                 correction: str = "bonferroni", auto_fit_samples: int | None = None):
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        BaseDataDriftDetector.__init__(self, window_size, alpha=0.05, correction=correction,
                                       auto_fit_samples=auto_fit_samples)
        self._const = const
        self._threshold = threshold
        self._max_depth = max_depth

    def _test(self, x_ref: np.ndarray, x_test: np.ndarray) -> DataDriftResult:
        combined = np.concatenate([x_ref, x_test]).astype(float)
        normalized = combined - np.mean(combined)
        q75, q25 = np.percentile(combined, [75, 25])
        iqr = q75 - q25
        if iqr != 0:
            normalized = normalized / iqr
        log_odds = _polya_tree_test(normalized[: len(x_ref)], normalized[len(x_ref):], self._const, self._max_depth)
        similarity = float(1.0 / (1.0 + np.exp(-log_odds)))
        return DataDriftResult(is_drift=similarity < self._threshold, statistic=similarity)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return {"window_size": self._window_size, "const": self._const, "threshold": self._threshold,
                "max_depth": self._max_depth, "correction": self._correction,
                "auto_fit_samples": self._auto_fit_samples}


class D3(BaseDataDriftDetector):
    """Discriminative Drift Detector (`capymoa.drift.detectors.D3`): AUC of
    a logistic regression trained to tell the reference from the window.

    Needs scikit-learn (as CapyMOA's does), which is not a dependency of
    fugaxml: it is imported when the detector is created.
    """

    IS_UNIVARIATE = False

    def __init__(self, window_size: int, threshold: float = 0.7, n_splits: int = 2, seed: int | None = None,
                 auto_fit_samples: int | None = None):
        if not 0.5 < threshold <= 1.0:
            raise ValueError("threshold must be in (0.5, 1]")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        try:
            import sklearn  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("D3 needs scikit-learn (pip install scikit-learn)") from e
        super().__init__(window_size, alpha=0.05, correction="none", auto_fit_samples=auto_fit_samples)
        self._threshold = threshold
        self._n_splits = n_splits
        self._seed = seed

    def _test(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold

        n_ref, n_test = len(X_ref), len(X_test)
        X = np.vstack([X_ref, X_test])
        labels = np.concatenate([np.zeros(n_ref), np.ones(n_test)])
        kfold = StratifiedKFold(n_splits=self._n_splits, shuffle=True, random_state=self._seed)
        clf = LogisticRegression(solver="liblinear", max_iter=1000, random_state=self._seed)
        predictions = np.zeros(len(X))
        for train_idx, test_idx in kfold.split(X, labels):
            clf.fit(X[train_idx], labels[train_idx])
            predictions[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
        auc = float(roc_auc_score(labels, predictions))
        return DataDriftResult(is_drift=auc > self._threshold, statistic=auc, distance=auc)

    def get_params(self) -> dict[str, Any]:
        """The parameters the detector was built with, as a dict."""
        return {"window_size": self._window_size, "threshold": self._threshold, "n_splits": self._n_splits,
                "seed": self._seed, "auto_fit_samples": self._auto_fit_samples}


__all__ = ["BaseDataDriftDetector", "DataDriftResult", "KolmogorovSmirnov", "CramerVonMises", "AndersonDarling",
           "ChiSquare", "PSI", "KLDivergence", "JensenShannon", "Hellinger", "Wasserstein", "EnergyDistance", "MMD",
           "BNDM", "D3"]
