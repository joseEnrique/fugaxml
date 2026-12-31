"""Evaluation with CapyMOA's interface: evaluators, `prequential_evaluation`
and its results object.

Metric values follow MOA's `BasicClassificationPerformanceEvaluator`
(percentages, same names and order as `capymoa.evaluation`).
"""
from __future__ import annotations

import csv
import math
import numbers
import os
import time
import warnings
from array import array
from collections import deque
from itertools import islice

import numpy as np

from .. import _checkpoint, _context, _core
from ..anomaly import AnomalyDetector
from ..classifier import Classifier
from ..regressor import Regressor
from ..core import MultiLabelInstance
from ..stream import LabeledInstance, RegressionInstance, Schema, Stream


def _values(m: _core.Metrics, instances: int, roc_auc: float) -> list[float]:
    k = m.n_classes
    acc = m.accuracy() * 100.0
    out = [float(instances), acc, m.kappa() * 100.0, m.kappa_t() * 100.0, m.kappa_m() * 100.0]
    out += [acc, m.macro_f1_all_classes() * 100.0] + [m.f1(c) * 100.0 for c in range(k)]
    out += [acc, m.macro_precision() * 100.0] + [m.precision(c) * 100.0 for c in range(k)]
    out += [acc, m.macro_recall() * 100.0] + [m.recall(c) * 100.0 for c in range(k)]
    out.append(roc_auc)
    return out


def _header(k: int) -> list[str]:
    out = ["instances", "accuracy", "kappa", "kappa_t", "kappa_m"]
    out += ["f1_score", "F1 Score macro (percent)"] + [f"f1_score_{c}" for c in range(k)]
    out += ["precision", "Precision macro (percent)"] + [f"precision_{c}" for c in range(k)]
    out += ["recall", "Recall macro (percent)"] + [f"recall_{c}" for c in range(k)]
    out.append("roc_auc")
    return out


def _data_frame(rows: list[list[float]], columns: list[str]):
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover
        raise ImportError("metrics_per_window() needs pandas: pip install pandas") from e
    return pd.DataFrame(rows, columns=columns)


class ClassificationEvaluator:
    """Cumulative classification metrics (`capymoa.evaluation.ClassificationEvaluator`).

    With `window_size`, a copy of the cumulative metrics is recorded every
    `window_size` instances (`metrics_per_window()`).
    """

    def __init__(self, schema: Schema = None, window_size=None, allow_abstaining=True, moa_evaluator=None):
        if moa_evaluator is not None:
            raise NotImplementedError("MOA evaluators are not supported")
        if schema is None:
            raise ValueError("Schema is None, please define a proper Schema.")
        self.schema = schema
        self.window_size = window_size
        self.allow_abstaining = allow_abstaining
        self.instances_seen = 0
        self.result_windows: list[list[float]] = []
        self._k = schema.get_num_classes()
        self._metrics = _core.Metrics(self._k)

    # -- updates ------------------------------------------------------------
    def _check(self, y_target_index, y_pred_index):
        if not isinstance(y_target_index, (np.integer, int)):
            raise TypeError(f"y_target_index must be an integer, not {type(y_target_index)}")
        if not (y_pred_index is None or isinstance(y_pred_index, (np.integer, int))):
            raise TypeError(f"y_pred_index must be an integer, not {type(y_pred_index)}")
        if y_pred_index is not None and not self.schema.is_y_index_in_range(y_pred_index):
            if self.allow_abstaining:
                y_pred_index = None
            else:
                raise ValueError(f"Invalid prediction y_pred_index = {y_pred_index}")
        # An abstention is scored as a prediction of class 0, as in CapyMOA.
        return int(y_target_index), 0 if y_pred_index is None else int(y_pred_index)

    def update(self, y_target_index: int, y_pred_index: int | None):
        """Score one prediction: the index of the true class and the index predicted. None, and with
        `allow_abstaining` an index that is not a class, is an abstention, scored as a prediction of class 0.
        TypeError if an index is not an integer; ValueError for an invalid prediction when abstaining is not allowed."""
        y, p = self._check(y_target_index, y_pred_index)
        self._metrics.update(y, p)
        self.instances_seen += 1
        if self.window_size is not None and self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    # -- reading ------------------------------------------------------------
    def get_instances_seen(self):
        """Number of predictions scored so far."""
        return self.instances_seen

    def metrics_header(self):
        """Names of the values of `metrics()`, in order; the per-class columns end in the class index."""
        return _header(self._k)

    def metrics(self):
        """The current metrics as a list in the order of `metrics_header()`. All but `instances` and `roc_auc`
        are percentages."""
        return _values(self._metrics, self.instances_seen, self._metrics.roc_auc_hard())

    def metrics_dict(self):
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def metrics_per_window(self):
        """The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas)."""
        return _data_frame(self.result_windows, self.metrics_header())

    def confusion_matrix(self) -> np.ndarray:
        """`[truth, predicted]` counts (fugaxml extra)."""
        return self._metrics.confusion_matrix

    def __getitem__(self, key):
        try:
            return getattr(self, key)()
        except AttributeError:
            raise KeyError(key) from None

    def __getattr__(self, metric):
        # Only called for names that are not real attributes: per-class and
        # long-named metrics such as `recall_0` or `F1 Score macro (percent)`.
        if metric.startswith("_"):
            raise AttributeError(metric)
        header = _header(self.__dict__.get("_k", 0))
        if metric in header:
            index = header.index(metric)
            return lambda: float(self.metrics()[index])
        raise AttributeError(metric)

    def accuracy(self):
        """Percentage of instances predicted correctly."""
        return self.metrics()[1]

    def kappa(self):
        """Cohen's kappa as a percentage: accuracy corrected for the agreement expected by chance."""
        return self.metrics()[2]

    def kappa_t(self):
        """Temporal kappa as a percentage: accuracy compared with always predicting the previous label."""
        return self.metrics()[3]

    def kappa_m(self):
        """Kappa M as a percentage: accuracy compared with always predicting the majority class."""
        return self.metrics()[4]

    def f1_score(self):
        """The `f1_score` column: the micro-averaged F1 as a percentage, which with one class per instance
        is the accuracy. The mean over the classes is the column `F1 Score macro (percent)`, and `f1_score_<i>`
        is that of class i."""
        return self.metrics()[5]

    def precision(self):
        """The `precision` column: the micro-averaged precision as a percentage, which with one class per
        instance is the accuracy. The mean over the classes is `Precision macro (percent)`, and `precision_<i>`
        is that of class i."""
        return self.metrics()[_header(self._k).index("precision")]

    def recall(self):
        """The `recall` column: the micro-averaged recall as a percentage, which with one class per instance
        is the accuracy. The mean over the classes is `Recall macro (percent)`, and `recall_<i>` is that of class i."""
        return self.metrics()[_header(self._k).index("recall")]

    def roc_auc(self):
        """ROC AUC of the classes predicted, for a binary problem: (sensitivity + specificity) / 2, between
        0 and 1. NaN unless there are exactly two classes and both have occurred."""
        return self.metrics()[-1]

    def __repr__(self):
        return str(self)

    def __str__(self):
        return str(self.metrics_dict())


class ClassificationWindowedEvaluator(ClassificationEvaluator):
    """Metrics over the last `window_size` instances, recorded every
    `window_size` instances (`capymoa.evaluation.ClassificationWindowedEvaluator`).

    As in CapyMOA, `accuracy()`, `kappa()`... return one value per recorded
    window, `metrics()` describes the current window, and the `instances`
    column counts all instances seen so far.
    """

    def __init__(self, schema=None, window_size=1000):
        super().__init__(schema=schema, window_size=window_size)
        self._sliding = _core.SlidingMetrics(self._k, int(window_size))
        self._frozen = None  # window metrics handed over by the native evaluator

    def update(self, y_target_index: int, y_pred_index: int | None):
        """Score one prediction (see `ClassificationEvaluator.update`); every `window_size` instances the
        metrics of the window are recorded. RuntimeError if this evaluator is the result of a finished evaluation."""
        if self._frozen is not None:
            raise RuntimeError("this evaluator was produced by a finished evaluation and cannot be updated")
        y, p = self._check(y_target_index, y_pred_index)
        self._metrics.update(y, p)
        self._sliding.update(y, p)
        self.instances_seen += 1
        if self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def metrics(self):
        """The metrics of the current window, in the order of `metrics_header()`; `instances` counts all the
        instances seen and `roc_auc` is that of the whole stream."""
        # MOA's windowed evaluator keeps a cumulative AUC estimator.
        window = self._frozen if self._frozen is not None else self._sliding.snapshot()
        return _values(window, self.instances_seen, self._metrics.roc_auc_hard())

    def __getattr__(self, metric):
        if metric.startswith("_"):
            raise AttributeError(metric)
        if metric in _header(self.__dict__.get("_k", 0)):
            return lambda: self._column(metric)
        raise AttributeError(metric)

    def _column(self, name):
        i = _header(self._k).index(name)
        return [row[i] for row in self.result_windows]

    def accuracy(self):
        """Accuracy (percentage) of each recorded window, as a list."""
        return self._column("accuracy")

    def kappa(self):
        """Cohen's kappa (percentage) of each recorded window, as a list."""
        return self._column("kappa")

    def kappa_t(self):
        """Temporal kappa (percentage) of each recorded window, as a list."""
        return self._column("kappa_t")

    def kappa_m(self):
        """Kappa M (percentage) of each recorded window, as a list."""
        return self._column("kappa_m")

    def f1_score(self):
        """The `f1_score` column of each recorded window, as a list (see `ClassificationEvaluator.f1_score`)."""
        return self._column("f1_score")

    def precision(self):
        """The `precision` column of each recorded window, as a list (see `ClassificationEvaluator.precision`)."""
        return self._column("precision")

    def recall(self):
        """The `recall` column of each recorded window, as a list (see `ClassificationEvaluator.recall`)."""
        return self._column("recall")

    def roc_auc(self):
        """The `roc_auc` recorded with each window, as a list: that of the stream up to the end of the window."""
        return self._column("roc_auc")


class PrequentialResults:
    """Outcome of `prequential_evaluation` (`capymoa.evaluation.results.PrequentialResults`)."""

    def __init__(
        self,
        learner: str | None = None,
        stream: Stream = None,
        wallclock: float | None = None,
        cpu_time: float | None = None,
        max_instances: int | None = None,
        cumulative_evaluator=None,
        windowed_evaluator=None,
        ground_truth_y: np.ndarray | None = None,
        predictions: np.ndarray | None = None,
        other_metrics: dict | None = None,
        protocol: str = "instance",
    ):
        # "instance": each instance was predicted, then learned. "blocks of N":
        # N instances were predicted before any of their labels was learned.
        self.protocol = protocol
        self.learner = learner
        self.stream = stream
        self._wallclock = wallclock
        self._cpu_time = cpu_time
        self._max_instances = max_instances
        self.cumulative = cumulative_evaluator
        self.windowed = windowed_evaluator
        self._ground_truth_y = ground_truth_y
        self._predictions = predictions
        self._other_metrics = other_metrics

    def __getitem__(self, key):
        if key in ("learner", "stream", "cumulative", "windowed"):
            return getattr(self, key)
        if key in ("wallclock", "cpu_time", "max_instances", "ground_truth_y", "predictions", "other_metrics", "metrics_per_window"):
            return getattr(self, key)()
        attr = getattr(self.cumulative, key, None)
        if callable(attr):
            return attr()
        raise KeyError(f"Key {key} not found")

    def __getattr__(self, attribute):
        # Forward unknown names (accuracy, kappa, ...) to the cumulative evaluator.
        if attribute.startswith("_") or attribute in ("cumulative", "windowed"):
            raise AttributeError(attribute)
        try:
            return getattr(self.cumulative, attribute)
        except AttributeError:
            raise AttributeError(f"Attribute {attribute} not found") from None

    def wallclock(self):
        """Elapsed time of the evaluation, in seconds."""
        return self._wallclock

    def cpu_time(self):
        """CPU time of the process during the evaluation, in seconds."""
        return self._cpu_time

    def max_instances(self):
        """The `max_instances` the evaluation was asked for (None: the whole stream)."""
        return self._max_instances

    def ground_truth_y(self) -> np.ndarray | None:
        """The targets of the instances evaluated, in order, or None if they were not stored."""
        return self._ground_truth_y

    def predictions(self) -> np.ndarray | None:
        """The predictions (the scores, for anomaly detection) in order, or None if they were not stored."""
        return self._predictions

    def other_metrics(self):
        """The `other_metrics` given at construction (None unless the caller passed some)."""
        return self._other_metrics

    def metrics_per_window(self):
        """The `metrics_per_window()` of the windowed evaluator: one row per window, as a pandas DataFrame."""
        return self.windowed.metrics_per_window()

    def write_to_file(self, path: str = "./", directory_name: str | None = None):
        """Write `cumulative_results.csv`, `windowed_results.csv` and, when
        stored, `ground_truth_y_and_predictions.csv` into a new directory."""
        if directory_name is None:
            directory_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{self.learner}"
        write_results_to_files(path=path, results=self, directory_name=directory_name)


def write_results_to_files(path: str | None = None, results=None, file_name: str | None = None, directory_name: str | None = None):
    """Write evaluation results as CSV under `path` (default "./"). A `ClassificationEvaluator` gives
    `cumulative_results.csv` and a `ClassificationWindowedEvaluator` `windowed_results.csv` (`file_name`
    changes the name); a `PrequentialResults` gives a new directory `directory_name` (default
    "prequential_results") with both and, when stored, `ground_truth_y_and_predictions.csv`. ValueError if
    `results` is None or the directory exists; TypeError for any other kind of results."""
    if results is None:
        raise ValueError("The results object is None")
    path = "./" if path is None else path
    if isinstance(results, ClassificationWindowedEvaluator):
        results.metrics_per_window().to_csv(os.path.join(path, file_name or "windowed_results.csv"), index=False)
    elif isinstance(results, ClassificationEvaluator):
        data = results.metrics_dict()
        with open(os.path.join(path, file_name or "cumulative_results.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(data.keys())
            writer.writerow(data.values())
    elif isinstance(results, PrequentialResults):
        target = os.path.join(path, directory_name or "prequential_results")
        if os.path.exists(target):
            raise ValueError(f"Directory {directory_name} already exists, please use another name")
        os.makedirs(target)
        write_results_to_files(path=target, results=results.cumulative)
        if results.windowed is not None:
            write_results_to_files(path=target, results=results.windowed)
        if results.ground_truth_y() is not None and results.predictions() is not None:
            with open(os.path.join(target, "ground_truth_y_and_predictions.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["ground_truth_y", "predictions"])
                writer.writerows(zip(results.ground_truth_y().tolist(), results.predictions().tolist()))
    else:
        raise TypeError(f"cannot write results of type {type(results).__name__}")


def _from_native(schema: Schema, window_size: int | None, ev: _core.PrequentialEvaluator):
    """Builds the two CapyMOA-style evaluators from a native evaluation."""
    n = ev.instances
    cumulative = ClassificationEvaluator(schema=schema, window_size=window_size)
    cumulative._metrics = ev.cumulative_metrics
    cumulative.instances_seen = n
    windowed = None
    if window_size is not None:
        snaps = ev.cumulative_snapshots
        cumulative.result_windows = [
            _values(m, (i + 1) * window_size, m.roc_auc_hard()) for i, m in enumerate(snaps)
        ]
        windowed = ClassificationWindowedEvaluator(schema=schema, window_size=window_size)
        windowed._metrics = ev.cumulative_metrics
        windowed.instances_seen = n
        windowed.result_windows = [
            _values(s, (i + 1) * window_size, c.roc_auc_hard())
            for i, (s, c) in enumerate(zip(ev.sliding_snapshots, snaps))
        ]
        windowed._frozen = ev.sliding_now
        if n % window_size != 0:
            windowed.result_windows.append(windowed.metrics())
    return cumulative, windowed


class AnomalyDetectionEvaluator:
    """AUC of anomaly scores (`capymoa.evaluation.AnomalyDetectionEvaluator`).

    `update(y_target_index, score)` takes the true label index (1 = anomaly)
    and the detector's score. Only `instances` and `auc` are computed (the
    same AUC value as CapyMOA's, ties counted as half); CapyMOA's other
    columns (s_auc, Accuracy, Kappa, G-Mean, ...) are not implemented.

    Memory: the AUC of the whole stream is exact, so every label and score
    is kept, 9 bytes per instance (a 64-bit score and a one-byte label).
    Use `AnomalyDetectionWindowedEvaluator` for a bounded evaluator. Every
    `window_size` instances a row of metrics is added to `result_windows`;
    `max_windows` keeps only the last that many rows (default: all, two
    numbers per row)."""

    def __init__(self, schema: Schema = None, window_size=None, max_windows: int | None = None):
        if schema is None:
            raise ValueError("Schema is None, please define a proper Schema.")
        if max_windows is not None and max_windows < 1:
            raise ValueError("max_windows must be at least 1, or None to keep every row")
        self.schema = schema
        self.window_size = window_size
        self.instances_seen = 0
        self.result_windows = [] if max_windows is None else deque(maxlen=max_windows)
        self._scores, self._labels = self._storage()

    def _storage(self):
        return array("d"), array("b")

    def update(self, y_target_index: int, score: float) -> None:
        """Add the true class index of one instance (1 = anomaly) and the score the detector gave it.
        ValueError if the index is not a class of the schema. With `window_size`, a row of metrics is added to `result_windows` every that many instances."""
        if not isinstance(y_target_index, (int, np.integer)) or not self.schema.is_y_index_in_range(int(y_target_index)):
            raise ValueError(f"Invalid ground-truth y_target_index = {y_target_index}")
        self._labels.append(int(y_target_index))
        self._scores.append(float(score))
        self.instances_seen += 1
        if self.window_size is not None and self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def get_instances_seen(self) -> int:
        """Number of scores added so far."""
        return self.instances_seen

    def metrics_header(self) -> list[str]:
        """Names of the values of `metrics()`: "instances" and "auc"."""
        return ["instances", "auc"]

    def _window(self):
        return self._scores, self._labels

    def metrics(self) -> list[float]:
        """`[instances, auc]`: the instances seen and the area under the ROC curve of the scores kept (NaN
        before the first one, or while one of the two classes is absent)."""
        scores, labels = self._window()
        if not len(scores):
            return [float(self.instances_seen), float("nan")]
        a = _core.auc(np.fromiter(scores, dtype=np.float64, count=len(scores)), np.fromiter(labels, dtype=np.uint32, count=len(labels)))
        return [float(self.instances_seen), a]

    def metrics_dict(self) -> dict:
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def metrics_per_window(self):
        """The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas)."""
        return _data_frame(self.result_windows, self.metrics_header())

    def auc(self):
        """Area under the ROC curve of the scores against the labels, between 0 and 1 (ties count as half)."""
        return self.metrics()[1]

    def __str__(self) -> str:
        return str(self.metrics_dict())


class AnomalyDetectionWindowedEvaluator(AnomalyDetectionEvaluator):
    """AUC over the last `window_size` instances, recorded every `window_size`.

    Memory is bounded: only the last `window_size` labels and scores are
    kept. `result_windows` grows by one row per window unless `max_windows`
    limits it."""

    def __init__(self, schema: Schema = None, window_size=1000, max_windows: int | None = None):
        if window_size is None or window_size < 1:
            raise ValueError("window_size must be at least 1")
        super().__init__(schema, int(window_size), max_windows)

    def _storage(self):
        return deque(maxlen=self.window_size), deque(maxlen=self.window_size)

    def auc(self):
        """The AUC of each recorded window, as a list."""
        return [row[1] for row in self.result_windows]


def prequential_evaluation_anomaly(
    stream: Stream,
    learner,
    max_instances: int | None = None,
    window_size: int | None = 1000,
    optimise: bool = True,
    store_predictions: bool = False,
    store_y: bool = False,
    progress_bar: bool = False,
) -> "PrequentialResults":
    """Score each instance, then train on it (`capymoa.evaluation.prequential_evaluation_anomaly`).
    The stream's class (index 1 = anomaly) is used only for the AUC."""
    if window_size is not None and window_size <= 0:
        raise ValueError("window_size must be positive or None")
    stream.restart()
    schema = stream.get_schema()
    cumulative = AnomalyDetectionEvaluator(schema=schema, window_size=window_size)
    windowed = AnomalyDetectionWindowedEvaluator(schema=schema, window_size=window_size) if window_size is not None else None
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    native = getattr(learner, "native", None)
    own = _native_loop(learner, AnomalyDetector, ("train", "score_instance"))
    if optimise and own and hasattr(native, "score_then_learn") and hasattr(stream, "_take"):
        X, y = stream._take(max_instances)
        scores = native.score_then_learn(X).tolist() if len(y) else []
        labels = y.astype(np.int64).tolist()
    else:
        scores, labels = [], []
        for instance in islice(stream, max_instances):
            scores.append(float(learner.score_instance(instance)))
            learner.train(instance)
            labels.append(instance.y_index)
    wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
    for yi, si in zip(labels, scores):
        cumulative.update(yi, si)
        if windowed is not None:
            windowed.update(yi, si)
    return PrequentialResults(
        learner=str(learner), stream=stream, wallclock=wall, cpu_time=cpu, max_instances=max_instances,
        cumulative_evaluator=cumulative, windowed_evaluator=windowed,
        ground_truth_y=np.array(labels) if store_y and labels else None,
        predictions=np.array(scores) if store_predictions and scores else None,
    )


_REGRESSION_HEADER = ["instances", "mae", "rmse", "rmae", "rrmse", "r2", "adjusted_r2"]


class RegressionEvaluator:
    """Cumulative regression metrics (`capymoa.evaluation.RegressionEvaluator`).

    Definitions are MOA's: `rmae`, `rrmse` and `r2` compare the model with
    the mean of the targets seen before each instance, and `adjusted_r2`
    counts the target among the attributes."""

    _WINDOWED = False

    def __init__(self, schema: Schema = None, window_size=None, max_windows: int | None = None):
        self.schema = schema
        self.window_size = window_size
        self.result_windows = _rows(max_windows)  # one row every `window_size` instances; the last `max_windows` if given
        self._sums = _core.RegressionSums(window_size if self._WINDOWED else None)  # the sums are kept in the Rust core
        self._total = 0

    _abs, _sq, _abs_t, _sq_t, _sum, instances_seen = (property(lambda self, i=i: self._sums.state[i]) for i in range(6))

    def update(self, y: float, y_pred: float | None) -> None:
        """Add one target and its prediction (None counts as a prediction of 0.0). ValueError if the target
        is not finite. With `window_size`, a row of metrics is added to `result_windows` every that many instances."""
        y = float(y)
        if not np.isfinite(y):
            raise ValueError(f"Invalid ground-truth y = {y}")
        self._sums.update(y, 0.0 if y_pred is None else float(y_pred))
        self._total += 1
        if self.window_size is not None and self._total % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def update_many(self, y, y_pred) -> None:
        """`update` for arrays of targets and predictions, in order."""
        y, p = np.ascontiguousarray(y, dtype=np.float64), np.ascontiguousarray(y_pred, dtype=np.float64)
        step, start = self.window_size or max(len(y), 1), 0
        while start < len(y):
            end = min(len(y), start + step - self._total % step)  # up to the next row of result_windows
            self._sums.update_many(y[start:end], p[start:end])
            self._total += end - start
            if self.window_size is not None and self._total % self.window_size == 0:
                self.result_windows.append(self.metrics())
            start = end

    def get_instances_seen(self) -> int:
        """Number of predictions added so far."""
        return self._total

    def metrics_header(self) -> list[str]:
        """Names of the values of `metrics()`, in order."""
        return list(_REGRESSION_HEADER)

    def metrics(self) -> list[float]:
        """The current metrics as a list: `[instances, mae, rmse, rmae, rrmse, r2, adjusted_r2]`."""
        n = float(self.instances_seen)  # in the windowed evaluator, the instances in the window
        with np.errstate(divide="ignore", invalid="ignore"):
            mae = float(np.float64(self._abs) / n) if n else 0.0
            rmse = float(np.sqrt(np.float64(self._sq) / n)) if n else 0.0
            rmae = float(np.float64(self._abs) / self._abs_t)
            rrmse = float(np.sqrt(np.float64(self._sq) / self._sq_t))
            r2 = float(1.0 - np.float64(self._sq) / self._sq_t)
            p = self.schema.get_num_attributes() + 1 if self.schema is not None else 1
            total = float(self.get_instances_seen())  # also for the windowed evaluator, as in MOA
            adj = float(1.0 - (1.0 - r2) * np.float64(total - 1.0) / (total - 1.0 - p))
        return [float(self._total), mae, rmse, rmae, rrmse, r2, adj]

    def metrics_dict(self) -> dict:
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def metrics_per_window(self):
        """The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas)."""
        return _data_frame(self.result_windows, self.metrics_header())

    def __getitem__(self, key):
        return self.metrics_dict()[key]

    def mae(self):
        """Mean absolute error, in the units of the target."""
        return self.metrics()[1]

    def rmse(self):
        """Root of the mean squared error, in the units of the target."""
        return self.metrics()[2]

    def rmae(self):
        """Relative MAE: the sum of absolute errors divided by that of predicting the mean of the targets
        seen before each instance. Below 1 the model is better than that mean."""
        return self.metrics()[3]

    def rrmse(self):
        """Relative RMSE: the root of the sum of squared errors divided by that of predicting the mean of the
        targets seen before each instance."""
        return self.metrics()[4]

    def r2(self):
        """Coefficient of determination: 1 minus the sum of squared errors divided by that of predicting the
        mean of the targets seen before each instance."""
        return self.metrics()[5]

    def adjusted_r2(self):
        """`r2` adjusted for the number of attributes, the target counted among them (1 if there is no schema)."""
        return self.metrics()[6]

    def __str__(self) -> str:
        return str(self.metrics_dict())


class RegressionWindowedEvaluator(RegressionEvaluator):
    """Regression metrics over a sliding window of the last `window_size`
    instances (`capymoa.evaluation.RegressionWindowedEvaluator`); one row is
    recorded every `window_size` instances."""

    _WINDOWED = True

    def __init__(self, schema: Schema = None, window_size=1000, max_windows: int | None = None):
        super().__init__(schema, window_size, max_windows)

    def _column(self, name):
        i = self.metrics_header().index(name)
        return [row[i] for row in self.result_windows]

    def mae(self):
        """The `mae` of each recorded window, as a list."""
        return self._column("mae")

    def rmse(self):
        """The `rmse` of each recorded window, as a list."""
        return self._column("rmse")

    def rmae(self):
        """The `rmae` of each recorded window, as a list."""
        return self._column("rmae")

    def rrmse(self):
        """The `rrmse` of each recorded window, as a list."""
        return self._column("rrmse")

    def r2(self):
        """The `r2` of each recorded window, as a list."""
        return self._column("r2")

    def adjusted_r2(self):
        """The `adjusted_r2` of each recorded window, as a list."""
        return self._column("adjusted_r2")


class MultiLabelEvaluator:
    """Cumulative metrics for multi-label classification, as percentages:

    - `macro_f1`: the F1 of each label, averaged over the labels;
    - `micro_f1`: one F1 over every (instance, label) decision;
    - `hamming_loss`: the share of (instance, label) decisions that are wrong;
    - `exact_match`: the share of instances with every label right.

    A label that has had no positive, true or predicted, has no F1 (0/0): it
    is left out of `macro_f1` instead of counting as 0 or as 100. When no
    label has one, and for `micro_f1` when there has been no positive at
    all, the metric is NaN. `per_label_f1()` gives each label's value (NaN
    where undefined).

    `update(y_true, y_pred)` takes two 0/1 vectors; a missing prediction
    (None) counts as all zeros."""

    HEADER = ["instances", "macro_f1", "micro_f1", "hamming_loss", "exact_match"]

    def __init__(self, schema: Schema = None, window_size=None):
        self.schema, self.window_size = schema, window_size
        self.instances_seen = 0
        self.result_windows: list[list[float]] = []
        self._counts = _core.MultiLabelCounts()  # the counting runs in the Rust core

    _tp, _fp, _fn = (property(lambda self, name=name: getattr(self._counts, name) if self._counts.n or len(self._counts.tp) else None)
                     for name in ("tp", "fp", "fn"))
    _wrong, _exact, _n = (property(lambda self, name=name: getattr(self._counts, name)) for name in ("wrong", "exact", "n"))

    @staticmethod
    def _integers(v):
        v = np.asarray(v)
        if v.dtype == np.int64:
            return v
        whole = v.astype(np.int64)
        if v.ndim != 1 or (whole != v).any():
            raise ValueError("y_true and y_pred must be 0/1 vectors of the same length")
        return whole

    def _vectors(self, y, y_pred):
        y = self._integers(y)
        return y, (np.zeros_like(y) if y_pred is None else self._integers(y_pred))

    def _add(self, y, p, sign: int = 1) -> None:
        if y.ndim != 1 or p.ndim != 1:
            raise ValueError("y_true and y_pred must be 0/1 vectors of the same length")
        self._counts.add(y, p, sign)

    def update(self, y, y_pred) -> None:
        """Add the 0/1 vector of true labels of one instance and the 0/1 vector predicted (None counts as all
        zeros). ValueError if they are not vectors of whole numbers. With `window_size`, a row of metrics is added to `result_windows` every that many instances."""
        self._add(*self._vectors(y, y_pred))
        self.instances_seen += 1
        if self.window_size is not None and self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def get_instances_seen(self) -> int:
        """Number of instances added so far."""
        return self.instances_seen

    def per_label_f1(self) -> np.ndarray:
        """The F1 of each label as a percentage (NaN for a label with no positive, true or predicted); an
        empty array before the first instance."""
        if self._tp is None:
            return np.array([])
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * 2 * self._tp / (2 * self._tp + self._fp + self._fn)

    def metrics_header(self) -> list[str]:
        """Names of the values of `metrics()`, in order."""
        return list(self.HEADER)

    def metrics(self) -> list[float]:
        """The current metrics as a list: `[instances, macro_f1, micro_f1, hamming_loss, exact_match]`, the
        last four as percentages (NaN before the first instance)."""
        nan = float("nan")
        if not self._n:
            return [float(self.instances_seen), nan, nan, nan, nan]
        f1 = self.per_label_f1()
        defined = ~np.isnan(f1)
        total = 2 * self._tp.sum() + self._fp.sum() + self._fn.sum()
        return [float(self.instances_seen), float(f1[defined].mean()) if defined.any() else nan,
                float(100.0 * 2 * self._tp.sum() / total) if total else nan, 100.0 * self._wrong / self._n, 100.0 * self._exact / self._n]

    def metrics_dict(self) -> dict:
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def metrics_per_window(self):
        """The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas)."""
        return _data_frame(self.result_windows, self.metrics_header())

    def __getitem__(self, key):
        return self.metrics_dict()[key]

    def macro_f1(self):
        """Mean of the F1 of the labels that have one, as a percentage."""
        return self.metrics()[1]

    def micro_f1(self):
        """One F1 over every (instance, label) decision, as a percentage."""
        return self.metrics()[2]

    def hamming_loss(self):
        """Percentage of (instance, label) decisions that are wrong."""
        return self.metrics()[3]

    def exact_match(self):
        """Percentage of instances with every label right."""
        return self.metrics()[4]

    def __str__(self) -> str:
        return str(self.metrics_dict())


class MultiLabelWindowedEvaluator(MultiLabelEvaluator):
    """The same metrics over the last `window_size` instances; one row is
    recorded every `window_size` instances and the methods return the column."""

    def __init__(self, schema: Schema = None, window_size=1000):
        super().__init__(schema, window_size)
        self._buffer: list = []

    def update(self, y, y_pred) -> None:
        """Add the true and the predicted 0/1 vectors of one instance (None counts as all zeros); the
        instance that leaves the window stops counting. Every `window_size` instances a row is recorded."""
        pair = self._vectors(y, y_pred)
        if len(self._buffer) == self.window_size:
            self._add(*self._buffer.pop(0), sign=-1)
        self._buffer.append(pair)
        self._add(*pair)
        self.instances_seen += 1
        if self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def _column(self, i):
        return [row[i] for row in self.result_windows]

    def macro_f1(self):
        """The `macro_f1` of each recorded window, as a list."""
        return self._column(1)

    def micro_f1(self):
        """The `micro_f1` of each recorded window, as a list."""
        return self._column(2)

    def hamming_loss(self):
        """The `hamming_loss` of each recorded window, as a list."""
        return self._column(3)

    def exact_match(self):
        """The `exact_match` of each recorded window, as a list."""
        return self._column(4)


def _prequential_multilabel(stream, learner, max_instances, window_size, store_predictions, store_y, batch_size, on_window=None, max_windows=None):
    schema = stream.get_schema()
    cumulative = MultiLabelEvaluator(schema=schema, window_size=window_size)
    windowed = MultiLabelWindowedEvaluator(schema=schema, window_size=window_size) if window_size is not None else None
    _retain(max_windows, cumulative, windowed)
    emit = _emitter(on_window, windowed, window_size)
    preds, truth = [], []
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    train = _train(learner)
    for block in _blocks(stream, max_instances, batch_size):
        for instance, (y_pred, context) in zip(block, _predict_block(learner, block)):
            train(instance, y_pred, context)
            cumulative.update(instance.y_labels, y_pred)
            if windowed is not None:
                windowed.update(instance.y_labels, y_pred)
                emit(windowed.get_instances_seen())
            if store_predictions:
                preds.append(np.zeros_like(instance.y_labels) if y_pred is None else np.asarray(y_pred))
            if store_y:
                truth.append(instance.y_labels)
    wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
    if windowed is not None and windowed.get_instances_seen() % window_size != 0:
        windowed.result_windows.append(windowed.metrics())
        emit(windowed.get_instances_seen(), last=True)
    return PrequentialResults(
        learner=str(learner), stream=stream, wallclock=wall, cpu_time=cpu, max_instances=max_instances,
        cumulative_evaluator=cumulative, windowed_evaluator=windowed,
        ground_truth_y=np.stack(truth) if truth else None, predictions=np.stack(preds) if preds else None,
        protocol=_protocol(batch_size),
    )


def _rows(max_windows):
    """Where an evaluator keeps its rows of metrics: all of them, or the last `max_windows`."""
    if max_windows is None:
        return []
    if max_windows < 1:
        raise ValueError("max_windows must be at least 1, or None to keep every row")
    return deque(maxlen=max_windows)


def _retain(max_windows, *evaluators) -> None:
    for evaluator in evaluators:
        if evaluator is not None and max_windows is not None:
            evaluator.result_windows = deque(evaluator.result_windows, maxlen=_rows(max_windows).maxlen)


def _emitter(on_window, windowed, window_size):
    """`emit(seen)`: hands the row of metrics just recorded to `on_window`, when `seen` instances close a window."""
    if on_window is None:
        return lambda seen, last=False: None
    header = windowed.metrics_header()

    def emit(seen, last=False):
        if (seen % window_size == 0) != last:  # `last`: the shorter window at the end of the stream
            on_window(dict(zip(header, windowed.result_windows[-1])))
    return emit


def _native_loop(learner, base, methods, batch_size: int = 1) -> bool:
    """Whether the loop in the Rust core gives what calling the learner's Python
    methods would: the learner is one of the library's and none of `methods`
    has been redefined outside the library, in a subclass or on the object.
    Such a method is Python code that the core knows nothing about. (The
    library's own classes that redefine one, `AutoClass` for example, only
    add reporting around the same native call.)"""
    if not isinstance(learner, base) or getattr(learner, "native", None) is None:
        return False
    for name in methods:
        module = getattr(getattr(type(learner), name, None), "__module__", None) or ""
        if name in vars(learner) or not (module == "fugaxml" or module.startswith("fugaxml.")):
            return False
    return batch_size == 1 or not hasattr(learner, "predict_batch")


def _blocks(stream, max_instances, batch_size):
    """The instances of the stream in lists of `batch_size` (the last may be shorter)."""
    block = []
    for instance in islice(stream, max_instances):
        block.append(instance)
        if len(block) == batch_size:
            yield block
            block = []
    if block:
        yield block


def _predict_block(learner, block):
    """`(prediction, context)` for every instance of the block, before any is
    learned. The context is what the learner wants back with the label
    (`fugaxml._context`); None for most learners."""
    if hasattr(learner, "predict_with_context"):
        return [learner.predict_with_context(instance) for instance in block]
    if len(block) > 1 and hasattr(learner, "predict_batch"):
        return [(prediction, None) for prediction in learner.predict_batch(np.stack([instance.x for instance in block]))]
    return [(learner.predict(instance), None) for instance in block]


def _train(learner):
    """`train(instance, prediction, context)`: `learner.train`, handing over the
    prediction made for that instance and its context to learners that take
    them (a drift signal then uses the prediction instead of predicting again)."""
    takes = _context.accepts(learner)
    if not takes:
        return lambda instance, y_pred, context: learner.train(instance)
    return lambda instance, y_pred, context: _context.train(learner, takes, instance, y_pred, context)


def _protocol(batch_size: int) -> str:
    return "instance" if batch_size == 1 else f"blocks of {batch_size}"


def _prequential_regression(stream, learner, max_instances, window_size, store_predictions, store_y, optimise, batch_size=1,
                            on_window=None, max_windows=None):
    schema = stream.get_schema()
    cumulative = RegressionEvaluator(schema=schema, window_size=window_size, max_windows=max_windows)
    windowed = RegressionWindowedEvaluator(schema=schema, window_size=window_size, max_windows=max_windows) if window_size is not None else None
    emit = _emitter(on_window, windowed, window_size)
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    own = _native_loop(learner, Regressor, ("train", "predict"), batch_size)
    if optimise and own and hasattr(stream, "_take"):  # the whole loop runs in the Rust core
        if not schema.is_compatible_with(learner.schema):
            raise ValueError("the learner's schema is not compatible with the stream's schema")
        X, y = stream._take(max_instances)
        preds = learner.native.prequential(X, y, store_predictions=True, block=batch_size)["predictions"] if len(y) else np.zeros(0)
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        truth = y
        cumulative.update_many(truth, preds)
        if windowed is not None:
            windowed.update_many(truth, preds)
        if on_window is not None:  # an in-memory stream evaluated in one call to the core: the rows are handed over afterwards
            header = windowed.metrics_header()
            for row in windowed.result_windows:
                on_window(dict(zip(header, row)))
        seen = len(truth)
    else:
        # Nothing is accumulated unless asked for: the stream may have no end.
        pl, tl, seen = ([] if store_predictions else None), ([] if store_y else None), 0
        train = _train(learner)
        for block in _blocks(stream, max_instances, batch_size):
            for instance, (y_pred, context) in zip(block, _predict_block(learner, block)):
                train(instance, y_pred, context)
                value = 0.0 if y_pred is None else float(y_pred)
                cumulative.update(instance.y_value, value)
                seen += 1
                if windowed is not None:
                    windowed.update(instance.y_value, value)
                    emit(seen)
                if pl is not None:
                    pl.append(value)
                if tl is not None:
                    tl.append(instance.y_value)
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        preds, truth = np.array(pl or [], dtype=np.float64), np.array(tl or [], dtype=np.float64)
    if windowed is not None and seen % window_size != 0:
        windowed.result_windows.append(windowed.metrics())
        emit(seen, last=True)
    return PrequentialResults(
        learner=str(learner), stream=stream, wallclock=wall, cpu_time=cpu, max_instances=max_instances,
        cumulative_evaluator=cumulative, windowed_evaluator=windowed,
        ground_truth_y=np.array(truth) if store_y and len(truth) else None,
        predictions=np.array(preds) if store_predictions and len(preds) else None,
        protocol=_protocol(batch_size),
    )


def prequential_evaluation(
    stream: Stream,
    learner,
    max_instances: int | None = None,
    window_size: int | None = 1000,
    store_predictions: bool = False,
    store_y: bool = False,
    optimise: bool = True,
    restart_stream: bool = True,
    progress_bar: bool = False,
    batch_size: int = 1,
    on_window=None,
    max_windows: int | None = None,
) -> PrequentialResults:
    """Test-then-train evaluation with cumulative and windowed metrics
    (same signature as `capymoa.evaluation.prequential_evaluation`).

    With `optimise=True`, a fugaxml learner and an in-memory stream, the
    whole loop runs in Rust; otherwise instances are processed one by one in
    Python (any object with `predict(instance)` and `train(instance)` works).
    Both paths give the same metrics. In the fast path a model that casts no
    vote is recorded as predicting class 0 (the slow path stores `None`);
    both are scored identically. `progress_bar` is accepted for compatibility
    and ignored.

    `batch_size` chooses the protocol, recorded in `results.protocol`:

    - 1 (default), "instance": each instance is predicted and then learned,
      so a prediction uses every label before it.
    - N > 1, "blocks of N": N instances are predicted before any of their
      labels is learned (with `learner.predict_batch(X)` in one call when the
      learner has it), then the N are learned in order. A prediction uses
      the labels up to the start of its block, so results are not comparable
      with the instance protocol: it is the right measure when labels arrive
      in batches or the model is too slow to be called per instance.

    For streams without an end: `on_window(metrics)` is called with the
    windowed metrics (a dict) every `window_size` instances, as they are
    computed, and `max_windows` keeps only the last that many rows in the
    evaluators. Predictions and targets are kept only with
    `store_predictions` and `store_y`. (In the fast path the stream is in
    memory and evaluated in one call: `on_window` then receives the rows
    when it returns.)
    """
    if window_size is not None and window_size <= 0:
        raise ValueError("window_size must be positive or None")
    if on_window is not None and window_size is None:
        raise ValueError("on_window needs a window_size")
    _rows(max_windows)  # validates it
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if restart_stream:
        stream.restart()
    schema = stream.get_schema()
    if schema.is_multilabel():
        return _prequential_multilabel(stream, learner, max_instances, window_size, store_predictions, store_y, batch_size, on_window, max_windows)
    if schema.is_regression():
        return _prequential_regression(stream, learner, max_instances, window_size, store_predictions, store_y, optimise, batch_size,
                                       on_window, max_windows)
    # the whole loop runs in the Rust core for the library's own classifiers, instance by instance or in blocks
    own = _native_loop(learner, Classifier, ("train", "predict"), batch_size)
    fast = optimise and own and hasattr(stream, "_take")
    if fast and not schema.is_compatible_with(learner.schema):
        raise ValueError("the learner's schema is not compatible with the stream's schema")

    start_wall, start_cpu = time.perf_counter(), time.process_time()
    if fast:
        X, y = stream._take(max_instances)
        ev = _core.PrequentialEvaluator(
            schema.get_num_classes(), store_predictions=store_predictions, snapshot_every=window_size or 0, block=batch_size
        )
        if len(y):
            ev.process(learner.native, X, y)
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        cumulative, windowed = _from_native(schema, window_size, ev)
        if on_window is not None:  # an in-memory stream evaluated in one call to the core: the rows are handed over afterwards
            for row in windowed.result_windows:
                on_window(dict(zip(windowed.metrics_header(), row)))
        _retain(max_windows, cumulative, windowed)
        predictions = ev.predictions.astype(np.int64) if store_predictions and len(y) else None
        ground_truth = y.astype(np.int64) if store_y and len(y) else None
    else:
        cumulative = ClassificationEvaluator(schema=schema, window_size=window_size)
        windowed = ClassificationWindowedEvaluator(schema=schema, window_size=window_size) if window_size is not None else None
        _retain(max_windows, cumulative, windowed)
        emit = _emitter(on_window, windowed, window_size)
        preds, truth = ([] if store_predictions else None), ([] if store_y else None)
        train = _train(learner)
        for block in _blocks(stream, max_instances, batch_size):
            for instance, (y_pred, context) in zip(block, _predict_block(learner, block)):
                train(instance, y_pred, context)
                cumulative.update(instance.y_index, y_pred)
                if windowed is not None:
                    windowed.update(instance.y_index, y_pred)
                    emit(windowed.get_instances_seen())
                if preds is not None:
                    preds.append(y_pred)
                if truth is not None:
                    truth.append(instance.y_index)
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        if windowed is not None and windowed.get_instances_seen() % window_size != 0:
            windowed.result_windows.append(windowed.metrics())
            emit(windowed.get_instances_seen(), last=True)
        predictions = np.array(preds) if preds else None
        ground_truth = np.array(truth) if truth else None

    return PrequentialResults(
        learner=str(learner),
        stream=stream,
        wallclock=wall,
        cpu_time=cpu,
        max_instances=max_instances,
        cumulative_evaluator=cumulative,
        windowed_evaluator=windowed,
        ground_truth_y=ground_truth,
        predictions=predictions,
        protocol=_protocol(batch_size),
    )


def prequential_evaluation_multiple_learners(
    stream: Stream,
    learners: dict,
    max_instances: int | None = None,
    window_size: int | None = 1000,
    store_predictions: bool = False,
    store_y: bool = False,
    batch_size: int = 1,
) -> dict[str, PrequentialResults]:
    """Evaluate several learners on the same stream, all with the same
    protocol (see `prequential_evaluation`); returns `{name: results}`."""
    return {
        name: prequential_evaluation(
            stream, learner, max_instances=max_instances, window_size=window_size,
            store_predictions=store_predictions, store_y=store_y, restart_stream=True, batch_size=batch_size,
        )
        for name, learner in learners.items()
    }


class DelayedLabels:
    """Evaluation and learning when labels arrive after the predictions,
    possibly out of order, or never.

        session = DelayedLabels(learner, schema, max_pending=10_000)
        prediction = session.predict("order-17", instance)     # now
        ...
        session.label("order-17", y)                           # whenever it is known

    `predict(key, instance)` asks the learner and remembers the instance and
    the prediction under `key` (any hashable value that identifies the
    observation; two observations with the same attribute values are
    different observations with different keys). `label(key, y)` scores that
    original prediction, not a new one, and then lets the learner learn
    from the instance. Learners that track drift receive the original
    prediction too (`train(instance, prediction=...)`), so their error signal
    is the error that was really made.

    Memory is bounded: at most `max_pending` observations wait for a label,
    and with `max_age` an observation is dropped after that many later
    predictions. A dropped observation is counted in `expired`. Its label,
    if it arrives, is ignored: `label` returns False and counts it in
    `unknown`, as it does for a key never seen or already labelled. Nothing
    is scored or learned twice.

    A label is checked before anything else happens: a class index must be
    a whole number within the classes of the schema, a regression target a
    finite number, a multi-label target a 0/1 vector with one position per
    label. An invalid one raises `ValueError` and changes nothing: the
    observation keeps waiting and can be labelled again. If the learner's
    `train` raises, the error is passed on; the observation was already
    scored, is not put back (training it again on a learner left half
    trained would count it twice) and is counted in `train_errors`.

    A learner with `predict_with_context` (see `fugaxml._context`) has its
    context kept with the observation and handed back to `train`:
    `OnlineThresholds` then counts the probabilities it gave at the time,
    and `FoundationAutoML` scores what each candidate predicted then. Each
    waiting observation costs its attribute values (8 bytes each), its
    prediction and that context.

    With timestamps (`predict(key, instance, timestamp=t)` and
    `label(key, y, timestamp=t)`; numbers or datetimes) delays are measured
    in time: `max_delay` drops an observation whose label has not arrived
    that long after its prediction, and a label that arrives later than
    that is ignored like any other expired one. `mean_delay` is the average
    time the labelled observations waited.

    `evaluator` holds the metrics (a `ClassificationEvaluator` or a
    `RegressionEvaluator`, by the schema); `pending` is how many
    observations are waiting.

    Messages delivered more than once, and labels that come first:

    - `deduplicate=N` remembers the keys and predictions of the last `N`
      labelled observations. A `predict` for a key that is waiting or
      remembered returns the prediction made the first time and asks the
      learner nothing (counted in `duplicates`); a label for a remembered
      key is ignored and counted in `duplicate_labels`. Without it, a
      `predict` for a waiting key raises and one for a labelled key is a
      new observation.
    - `hold_labels=N` keeps up to `N` labels whose observation has not been
      predicted yet (readings and labels often travel separately). When
      the `predict` for that key comes, the label is applied right after
      the prediction. `held` says how many are kept; beyond `N` the oldest
      is dropped and counted in `unknown`. A second label for a key that is
      held replaces the first and is counted in `duplicate_labels`.

    Multi-label targets may arrive label by label (one kind of failure is
    confirmed in an hour, another in a week): give `label(key, y)` a
    vector with -1 for the labels that are not known yet. The known ones
    are scored and learned at once, each once, and the observation keeps
    waiting for the others; a later call brings them. `label` returns True
    when the last one arrives. An observation that expires before that
    has had its known labels used. The learner must learn from partial
    targets (`BinaryRelevance` does, alone, inside `OnlineThresholds` or
    behind a `Pipeline`); with another learner a partial label raises.

    `save_checkpoint(directory)` writes the whole session (learner, waiting
    observations, metrics, counters, clock) and `from_checkpoint(directory)`
    continues it, in this process or another. The session can also be
    pickled when its learner can.

    `on_metric(name, value)` is called as things happen, to feed a
    monitoring system (`python/examples/prometheus_metrics.py`). Times are
    in seconds; the rest are numbers of events since the previous call:

    - `predict_seconds`, `train_seconds`: the time the learner took (not
      reported for a call that raised);
    - `label_delay`: what a labelled observation waited (with timestamps);
    - `predictions`, `labelled`, `expired`, `unknown_labels`, `duplicates`,
      `duplicate_labels`, `partial_labels`, `train_errors`;
    - `drifts`, `model_changes`: what the learner reports (the `drifts`
      and `switches` of its `telemetry`, or the `n_drifts` of a native
      ensemble; also when it is the last step of a `Pipeline`);
    - `checkpoint_seconds`, `checkpoint_bytes`, `restore_seconds`.

    No name or value carries a key: keys identify events and would make a
    monitoring system keep one series per event. `gauges()` gives the
    levels to read when wanted (waiting observations, their memory, label
    coverage). The callback is not saved with the session: pass it again
    to `from_checkpoint`. An error it raises does not reach the caller nor
    stop the session, which would lose the observation in hand: it is
    counted in `metric_errors`, and the first one is shown as a warning.
    """

    CHECKPOINT_FORMAT = 2  # 2: a Pipeline keeps three things per waiting observation; 1 is still read
    recovered = None       # after from_checkpoint: what was wrong with the checkpoint that gave way to the previous one
    partial_labels = 0  # a checkpoint written before partial labels existed has no such counter
    on_metric = None    # nor a callback
    metric_errors = 0   # nor a count of the errors it raised
    _COUNTERS = {"labelled": "labelled", "expired": "expired", "unknown": "unknown_labels", "duplicates": "duplicates",
                 "duplicate_labels": "duplicate_labels", "partial_labels": "partial_labels", "train_errors": "train_errors"}

    def __init__(self, learner, schema: Schema, max_pending: int = 10_000, max_age: int | None = None, window_size: int | None = None,
                 max_delay=None, deduplicate: int = 0, hold_labels: int = 0, on_metric=None):
        if max_pending < 1 or (max_age is not None and max_age < 1):
            raise ValueError("max_pending and max_age must be at least 1")
        if deduplicate < 0 or hold_labels < 0:
            raise ValueError("deduplicate and hold_labels are numbers of keys to remember, 0 or more")
        from collections import OrderedDict

        self.learner, self.schema, self.max_pending, self.max_age = learner, schema, max_pending, max_age
        kind = MultiLabelEvaluator if schema.is_multilabel() else RegressionEvaluator if schema.is_regression() else ClassificationEvaluator
        self.evaluator = kind(schema=schema, window_size=window_size)
        self._waiting = OrderedDict()  # key -> (x, prediction, clock, timestamp, context); oldest first
        self._clock, self.max_delay, self._now, self._delay, self._timed = 0, max_delay, None, None, 0
        self._takes = _context.accepts(learner)
        self.expired, self.unknown, self.labelled, self.train_errors = 0, 0, 0, 0
        self.deduplicate, self.hold_labels, self.duplicates, self.duplicate_labels = deduplicate, hold_labels, 0, 0
        self.partial_labels = 0  # deliveries that left some labels of their observation still unknown
        self._done = OrderedDict()  # key -> prediction, of the last `deduplicate` labelled observations
        self._held = OrderedDict()  # key -> (label, timestamp), labels that came before their observation
        self.position = None  # where the source was at the last checkpoint, if the caller said
        self.on_metric = on_metric

    # -- monitoring ------------------------------------------------------------
    def __getstate__(self):
        return {name: value for name, value in self.__dict__.items() if name not in ("on_metric", "_reported", "metric_errors", "recovered")}

    def _counts(self) -> dict:
        """The counters of the session and of its learner, by the name they are reported with."""
        counts = {name: getattr(self, attribute) for attribute, name in self._COUNTERS.items()}
        counts["predictions"] = self._clock
        learner = self.learner
        learner = getattr(learner, "learner", learner)  # the last step of a Pipeline
        telemetry = getattr(learner, "telemetry", None) or {}
        drifts = telemetry.get("drifts", getattr(getattr(learner, "native", None), "n_drifts", None))
        if isinstance(drifts, numbers.Real):
            counts["drifts"] = drifts
        if "switches" in telemetry:
            counts["model_changes"] = telemetry["switches"]
        return counts

    def _emit(self, name, value) -> None:
        """Calls `on_metric`; an error in it is counted, not raised (the observation in hand would be lost half way)."""
        try:
            self.on_metric(name, value)
        except Exception as error:  # KeyboardInterrupt and SystemExit go on up
            self.metric_errors += 1
            if self.metric_errors == 1:
                warnings.warn(f"on_metric({name!r}, ...) raised {type(error).__name__}: {error}; the session goes on and counts "
                              "these errors in metric_errors", RuntimeWarning, stacklevel=3)

    def _report(self) -> None:
        """Calls `on_metric` with what each counter has grown since the last report."""
        counts = self._counts()
        before = self.__dict__.get("_reported") or dict.fromkeys(counts, 0)
        self._reported = counts
        for name, value in counts.items():
            if value > before.get(name, 0):
                self._emit(name, value - before.get(name, 0))

    def gauges(self) -> dict:
        """Levels to read when a monitoring system asks: `pending` and
        `held` (observations and labels waiting), `pending_bytes` (the
        attribute values of the waiting observations; it visits them all),
        `label_coverage` (the share of the predictions made that have been
        labelled; None before the first), `mean_delay_seconds` (None
        without timestamps) and `model_bytes` when the learner says its
        size."""
        delay = self.mean_delay
        gauges = {
            "pending": self.pending, "held": self.held,
            "pending_bytes": sum(entry[0].nbytes for entry in self._waiting.values()),
            "label_coverage": self.labelled / self._clock if self._clock else None,
            "mean_delay_seconds": getattr(delay, "total_seconds", lambda: delay)(),
        }
        learner = getattr(self.learner, "learner", self.learner)  # the last step of a Pipeline
        size = getattr(getattr(learner, "native", None), "model_bytes", None)
        if isinstance(size, numbers.Real):
            gauges["model_bytes"] = size
        return gauges

    @property
    def held(self) -> int:
        return len(self._held)

    @property
    def watermark(self):
        """The latest timestamp seen in `predict` or `label`: what the session takes as now."""
        return self._now

    @property
    def pending(self) -> int:
        return len(self._waiting)

    def _expire(self) -> None:
        while self._waiting:
            entry = next(iter(self._waiting.values()))
            born, at = entry[2], entry[3]
            if len(self._waiting) <= self.max_pending and (self.max_age is None or self._clock - born <= self.max_age) and not self._late(at):
                return
            self._waiting.popitem(last=False)
            self.expired += 1

    def _late(self, at) -> bool:
        return self.max_delay is not None and self._now - at > self.max_delay

    def _tick(self, timestamp) -> None:
        if timestamp is None and self.max_delay is not None:
            raise ValueError("max_delay needs a timestamp in every predict and label")
        if timestamp is not None and (self._now is None or timestamp > self._now):
            self._now = timestamp

    @property
    def mean_delay(self):
        """Average time between prediction and label, over the labelled
        observations that had both timestamps; None if there are none."""
        return self._delay / self._timed if self._timed else None

    def predict(self, key, instance, timestamp=None):
        """The learner's prediction for `instance`, remembered under `key`."""
        if self.on_metric is None:
            return self._predict(key, instance, timestamp)
        try:
            return self._predict(key, instance, timestamp)
        finally:
            self._report()

    def _predict(self, key, instance, timestamp):
        if key in self._waiting:
            if not self.deduplicate:
                raise ValueError(f"an observation with key {key!r} is already waiting for its label")
            self.duplicates += 1
            return self._waiting[key][1]
        if key in self._done:
            self.duplicates += 1
            return self._done[key]
        self._tick(timestamp)
        self._clock += 1
        start = None if self.on_metric is None else time.perf_counter()
        if hasattr(self.learner, "observe"):  # `observe` also updates the drift signals that need no label
            prediction, context = self.learner.observe(instance), None
        else:
            prediction, context = _context.predict(self.learner, instance)
        if start is not None:
            self._emit("predict_seconds", time.perf_counter() - start)
        self._waiting[key] = (np.array(instance.x, copy=True), prediction, self._clock, timestamp, context)
        self._expire()
        if key in self._held:  # its label came first
            self._label(key, *self._held.pop(key))
        return prediction

    def _checked(self, y):
        """The label in the form the schema expects; raises `ValueError` for one it cannot be."""
        if self.schema.is_multilabel():
            y = self.schema.check_labels(y, allow_unknown=True)
            if (y < 0).any() and not getattr(self.learner, "accepts_unknown_labels", False):
                raise ValueError("this learner needs every label of an observation at once; partial labels (-1) are learned by BinaryRelevance")
            return y
        if self.schema.is_regression():
            if isinstance(y, (bool, np.bool_)) or not isinstance(y, numbers.Real) or not math.isfinite(y):
                raise ValueError(f"a regression target is a finite number, not {y!r}")
            return float(y)
        whole = isinstance(y, numbers.Integral) or (isinstance(y, numbers.Real) and math.isfinite(y) and float(y).is_integer())
        if isinstance(y, (bool, np.bool_)) or not whole or not self.schema.is_y_index_in_range(int(y)):
            raise ValueError(f"a label is a class index from 0 to {self.schema.get_num_classes() - 1}, not {y!r}")
        return int(y)

    def label(self, key, y, timestamp=None) -> bool:
        """The label of the observation `key`: a class index, a number for
        regression or a 0/1 vector for a multi-label schema. False if that observation is not waiting (expired, never
        predicted, or already labelled). An invalid label raises `ValueError`
        before anything changes."""
        if self.on_metric is None:
            return self._label(key, y, timestamp)
        try:
            return self._label(key, y, timestamp)
        finally:
            self._report()

    def _label(self, key, y, timestamp=None) -> bool:
        y = self._checked(y)
        self._tick(timestamp)
        self._expire()
        entry = self._waiting.get(key)
        if entry is not None and self.max_delay is not None and timestamp - entry[3] > self.max_delay:
            del self._waiting[key]
            self.expired += 1  # labelled out of time order: later ones were seen first
            self.unknown += 1
            return False
        if entry is None:
            if key in self._done:
                self.duplicate_labels += 1
            elif self.hold_labels:
                if key in self._held and self.schema.is_multilabel():  # another part of the same target
                    old = self._held[key][0]
                    merged = np.where(y >= 0, y, old)
                    self.duplicate_labels += bool((merged == old).all())
                    y = merged
                else:
                    self.duplicate_labels += key in self._held  # delivered again while held: the newest is kept
                self._held[key] = (y, timestamp)
                self._held.move_to_end(key)
                if len(self._held) > self.hold_labels:
                    self._held.popitem(last=False)
                    self.unknown += 1
            else:
                self.unknown += 1
            return False
        x, prediction, born, at, context = entry[:5]
        complete = True
        if self.schema.is_multilabel():
            given = entry[5] if len(entry) > 5 else np.zeros(len(y), dtype=bool)
            y = np.where(given, -1, y)  # a label already given is not counted again
            given = given | (y >= 0)
            complete = bool(given.all())
            if not complete:  # it keeps its place in the queue and waits for the rest
                self._waiting[key] = (x, prediction, born, at, context, given)
            if not (y >= 0).any():
                self.duplicate_labels += 1  # nothing new in this delivery
                return False
        if complete:
            del self._waiting[key]
        if timestamp is not None and at is not None:
            self._delay, self._timed = timestamp - at if self._delay is None else self._delay + (timestamp - at), self._timed + 1
            if self.on_metric is not None:
                waited = timestamp - at
                self._emit("label_delay", getattr(waited, "total_seconds", lambda: waited)())
        if self.schema.is_multilabel():
            instance = MultiLabelInstance(self.schema, x, y)
            self.evaluator.update(instance.y_labels, prediction)
        elif self.schema.is_regression():
            instance = RegressionInstance(self.schema, x, y)
            self.evaluator.update(y, 0.0 if prediction is None else float(prediction))
        else:
            instance = LabeledInstance(self.schema, x, y)
            self.evaluator.update(y, prediction)
        if complete:
            self.labelled += 1  # scored: the prediction was made and its label is known, whatever training does
            if self.deduplicate:
                self._done[key] = prediction
                if len(self._done) > self.deduplicate:
                    self._done.popitem(last=False)
        else:
            self.partial_labels += 1
        extra = {"observed": True} if "observed" in self._takes and hasattr(self.learner, "observe") else {}
        start = None if self.on_metric is None else time.perf_counter()
        try:
            _context.train(self.learner, self._takes, instance, prediction, context, **extra)
        except Exception:
            self.train_errors += 1
            raise
        if start is not None:
            self._emit("train_seconds", time.perf_counter() - start)
        return complete

    def save_checkpoint(self, directory, position=None, owner=None, keep_previous: bool = True) -> None:
        """Writes the session into `directory`: the learner (with its own
        `save_checkpoint(path)` or `save(path)` if it has one, else pickled),
        the waiting observations with their predictions and contexts, the
        held labels, the metrics, the counters and the clock.

        `position` is yours: where your source was when you called (a row
        number, the offsets of a consumer). It comes back as
        `session.position`, to continue reading from there.

        The checkpoint is written apart, flushed to disk, and takes the
        place of the one in `directory` in one step; a manifest holds the
        hash of every file. The checkpoint it replaces is kept as
        `<directory>.old` and restored if this one is ever found damaged
        (`keep_previous=False` removes it: half the disk, no way back).

        `owner` is the number `fugaxml.checkpoints.claim(directory)` gave
        this worker: if another worker has claimed the directory since,
        nothing is written and `StaleOwner` is raised. Use it when several
        workers can reach the directory.

        The files hold pickled objects: load only checkpoints you trust."""
        start = time.perf_counter()
        with _checkpoint.replacing(directory, owner, keep_previous) as folder:
            saved = _checkpoint.save_learner(self.learner, os.path.join(folder, "learner.ckpt"))
            state = {name: value for name, value in self.__getstate__().items() if name != "learner"}
            _checkpoint.write_state(folder, "session", "DelayedLabels", self.CHECKPOINT_FORMAT,
                                    {"schema": self.schema, "learner": saved, "state": {**state, "position": position}})
        if self.on_metric is not None:
            self._emit("checkpoint_seconds", time.perf_counter() - start)
            self._emit("checkpoint_bytes", sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(directory) for name in names))

    @classmethod
    def from_checkpoint(cls, directory, learner=None, on_metric=None):
        """The session saved by `save_checkpoint`, ready to continue.

        The learner is restored as it was saved. One that needs more than
        its file (a foundation learner needs its model) is restored by you
        and passed as `learner`; its file is `directory/learner.ckpt`.
        A checkpoint written by a newer format, or that is not a session,
        raises before anything is restored. One whose files do not match
        their manifest gives way to the previous one, with a warning;
        `session.recovered` then says what was wrong (None otherwise), and
        `session.position` is that of the checkpoint restored. If neither
        can be used, `CheckpointDamaged` (a `ValueError`) is raised. `on_metric` is the callback of
        the new session; it is told `restore_seconds` and only what happens
        from now on."""
        start = time.perf_counter()
        saved = _checkpoint.read_state(directory, "session", "DelayedLabels", cls.CHECKPOINT_FORMAT)
        session = cls.__new__(cls)
        session.__dict__.update(saved["state"])
        session.recovered = saved["recovered"]
        learner = learner if learner is not None else _checkpoint.load_learner(saved["learner"], os.path.join(saved["directory"], "learner.ckpt"))
        _checkpoint.check_schema(learner, session.schema)
        session.learner = learner
        if on_metric is not None:
            session.on_metric, session._reported = on_metric, session._counts()  # what happened before the checkpoint was reported then
            session._emit("restore_seconds", time.perf_counter() - start)
        return session


class ClusteringEvaluator:
    """Stores the clusterer's macro- and micro-clustering results every
    `update_interval` instances (`capymoa.evaluation.ClusteringEvaluator`,
    ported from CapyMOA, BSD-3-Clause). Like CapyMOA's, it computes no
    quality metric. Call `update(clusterer)` once per trained instance."""

    def __init__(self, update_interval=1000):
        self.instances_seen = 0
        self.update_interval = update_interval
        self.measurements = {name: [] for name in self.metrics_header()}
        self.clusterer_name = None

    def __str__(self):
        return str(self.measurements)

    def get_instances_seen(self):
        """Number of calls to `update` so far."""
        return self.instances_seen

    def get_update_interval(self):
        """The `update_interval` given at construction."""
        return self.update_interval

    def get_clusterer_name(self):
        """`str()` of the clusterer of the first `update`; None before it."""
        return self.clusterer_name

    def update(self, clusterer):
        """Count one instance; every `update_interval` calls, store the macro- and micro-clustering results
        that `clusterer` implements and that are not empty."""
        if self.clusterer_name is None:
            self.clusterer_name = str(clusterer)
        self.instances_seen += 1
        if self.instances_seen % self.update_interval == 0:
            self._update_measurements(clusterer)

    def _update_measurements(self, clusterer):
        if clusterer.implements_macro_clusters():
            macro = clusterer.get_clustering_result()
            if len(macro.get_centers()) > 0:
                self.measurements["macro"].append(macro)
        if clusterer.implements_micro_clusters():
            micro = clusterer.get_micro_clustering_result()
            if len(micro.get_centers()) > 0:
                self.measurements["micro"].append(micro)

    def metrics_header(self):
        """The keys of the measurements: "macro" and "micro"."""
        return ["macro", "micro"]

    def metrics(self):
        """The stored clustering results as two lists, in the order of `metrics_header()`."""
        return [self.measurements[key] for key in self.metrics_header()]

    def get_measurements(self):
        """The stored clustering results: a dict with the lists "macro" and "micro"."""
        return self.measurements


class ProbabilisticEvaluator:
    """Metrics of the probabilities a classifier gives, for a binary target.

        evaluator = ProbabilisticEvaluator()
        evaluator.update(instance.y_index, learner.predict_proba(instance))
        evaluator.metrics_dict()   # roc_auc, pr_auc, brier, log_loss, ece

    `update(y, proba)` takes the true class and either the probability of
    the positive class or the vector of class probabilities (normalised if
    it does not add to 1). The positive class is `positive` (1 by default);
    with more classes the metrics are those of `positive` against the rest.
    A learner that had no answer (`None`, or all zeros) counts as 0.5 and in
    `unanswered`.

    - `roc_auc`: how often a positive instance gets a higher probability
      than a negative one. The `roc_auc` of `ClassificationEvaluator` is
      another quantity: that of the classes predicted, (sensitivity +
      specificity) / 2, which is what the ranking gives at one threshold.
    - `pr_auc`: average precision; the one to read when positives are rare.
    - `brier` and `log_loss`: lower is better; both punish confident errors.
    - `ece`: the mean distance between the probability given and the
      frequency observed, over `calibration_bins` intervals;
      `calibration()` has the table behind it.

    Memory is fixed: probabilities are counted on a grid of `bins`
    intervals, so `roc_auc` and `pr_auc` are those of the probabilities
    rounded to 1/`bins` (the other metrics are exact). Everything is
    cumulative; `window_size` adds a row to `result_windows` every that
    many instances. `ProbabilisticWindowedEvaluator` gives the same
    metrics, exact, over the last `window_size` instances.
    """

    HEADER = ["instances", "roc_auc", "pr_auc", "brier", "log_loss", "ece"]
    _WINDOWED = False

    def __init__(self, schema: Schema = None, window_size: int | None = None, positive: int = 1, bins: int = 1000,
                 calibration_bins: int = 10, max_windows: int | None = None):
        if self._WINDOWED and window_size is None:
            raise ValueError("a windowed evaluator needs window_size")
        self.schema, self.window_size, self.positive = schema, window_size, positive
        self.instances_seen, self.unanswered = 0, 0
        self.result_windows = _rows(max_windows)
        self._metrics = _core.ProbabilityMetrics(bins, calibration_bins, window_size if self._WINDOWED else None)

    def _probability(self, proba) -> float:
        if proba is not None and np.ndim(proba) == 0:
            return float(proba)
        total = 0.0 if proba is None else float(np.sum(proba))
        if total <= 0.0 or len(proba) <= self.positive:
            self.unanswered += total <= 0.0
            return 0.5 if total <= 0.0 else 0.0  # a class the vector does not reach has had no probability
        return float(proba[self.positive]) / total

    def update(self, y, proba) -> None:
        """Add the true class of one instance and the probability given: that of the positive class, or
        the vector of class probabilities (None or all zeros: no answer, counted as 0.5). With `window_size`, a row of metrics is added to `result_windows` every that many instances."""
        self._metrics.update(self._probability(proba), int(y) == self.positive)
        self.instances_seen += 1
        if self.window_size is not None and self.instances_seen % self.window_size == 0:
            self.result_windows.append(self.metrics())

    def get_instances_seen(self) -> int:
        """Number of instances added so far."""
        return self.instances_seen

    def metrics_header(self) -> list[str]:
        """Names of the values of `metrics()`, in order."""
        return list(self.HEADER)

    def metrics(self) -> list[float]:
        """The current metrics as a list: `[instances, roc_auc, pr_auc, brier, log_loss, ece]`."""
        return [float(self.instances_seen), *self._metrics.values[1:]]

    def metrics_dict(self) -> dict:
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def metrics_per_window(self):
        """The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas)."""
        return _data_frame(self.result_windows, self.metrics_header())

    def calibration(self):
        """One row per interval of probability that had instances: the mean
        probability given, the fraction that were positive, and how many."""
        return _data_frame([list(row) for row in self._metrics.calibration], ["mean_probability", "fraction_positive", "instances"])

    def __getitem__(self, key):
        return self.metrics_dict()[key]

    def roc_auc(self):
        """Area under the ROC curve of the probabilities: how often a positive instance gets a higher
        probability than a negative one."""
        return self.metrics()[1]

    def pr_auc(self):
        """Area under the precision-recall curve (average precision)."""
        return self.metrics()[2]

    def brier(self):
        """Brier score: the mean squared difference between the probability and the outcome (lower is better)."""
        return self.metrics()[3]

    def log_loss(self):
        """Mean negative log-likelihood of the outcomes (lower is better)."""
        return self.metrics()[4]

    def ece(self):
        """Expected calibration error: the mean distance between the probability given and the frequency
        observed, over `calibration_bins` intervals."""
        return self.metrics()[5]

    def __str__(self) -> str:
        return str(self.metrics_dict())


class ProbabilisticWindowedEvaluator(ProbabilisticEvaluator):
    """`ProbabilisticEvaluator` over the last `window_size` instances, exact."""

    _WINDOWED = True


class MultiLabelProbabilisticEvaluator:
    """Metrics of the probabilities a multi-label learner gives: those of
    `ProbabilisticEvaluator`, label by label, and their mean over the labels.

        evaluator = MultiLabelProbabilisticEvaluator()
        evaluator.update(instance.y_labels, learner.predict_proba(instance))
        evaluator.metrics_dict()   # macro_roc_auc, macro_pr_auc, macro_brier, macro_log_loss, macro_ece
        evaluator.per_label()      # one row per label

    `update(y, proba)` takes the 0/1 vector of true labels and the vector of
    probabilities, one per label. A label that is not known (below 0 in
    `y`) is left out of that label's counts; a missing answer (None) counts
    as 0.5 for every label.

    Each macro metric is the mean of the labels where it is defined: a
    label that has had no positive, or no negative, has no `roc_auc` or
    `pr_auc` (NaN in `per_label()`); with no label defined the mean is NaN.
    Memory is fixed, as in `ProbabilisticEvaluator`, whose `bins` and
    `calibration_bins` these are."""

    HEADER = ["instances", "macro_roc_auc", "macro_pr_auc", "macro_brier", "macro_log_loss", "macro_ece"]

    def __init__(self, schema: Schema = None, bins: int = 1000, calibration_bins: int = 10):
        self.schema, self.instances_seen = schema, 0
        self._options, self._labels = (bins, calibration_bins), []

    def update(self, y, proba) -> None:
        """Add the 0/1 vector of true labels of one instance and the vector of probabilities, one per label
        (None counts as 0.5 for every label). A label below 0 in `y` is unknown and is left out. ValueError if
        the two do not have the same shape or the number of labels changes."""
        y = np.asarray(y)
        proba = np.full(len(y), 0.5) if proba is None else np.asarray(proba, dtype=np.float64)
        if y.ndim != 1 or proba.shape != y.shape:
            raise ValueError("y and proba must be vectors with one value per label")
        if not self._labels:
            self._labels = [ProbabilisticEvaluator(bins=self._options[0], calibration_bins=self._options[1]) for _ in y]
        if len(y) != len(self._labels):
            raise ValueError(f"expected {len(self._labels)} labels, got {len(y)}")
        for evaluator, truth, p in zip(self._labels, y, proba):
            if truth >= 0:
                evaluator.update(int(truth), float(p))
        self.instances_seen += 1

    def get_instances_seen(self) -> int:
        """Number of instances added so far."""
        return self.instances_seen

    def per_label(self):
        """One row per label: how many times it was known, and its metrics."""
        return _data_frame([e.metrics() for e in self._labels], ProbabilisticEvaluator.HEADER)

    def metrics_header(self) -> list[str]:
        """Names of the values of `metrics()`, in order."""
        return list(self.HEADER)

    def metrics(self) -> list[float]:
        """`[instances, macro_roc_auc, macro_pr_auc, macro_brier, macro_log_loss, macro_ece]`: each metric is
        the mean over the labels where it is defined (NaN if there is none)."""
        rows = np.array([e.metrics()[1:] for e in self._labels], dtype=np.float64).reshape(len(self._labels), 5)
        defined = ~np.isnan(rows)
        with np.errstate(invalid="ignore"):
            means = np.where(defined, rows, 0.0).sum(axis=0) / defined.sum(axis=0)
        return [float(self.instances_seen), *means.tolist()]

    def metrics_dict(self) -> dict:
        """The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`."""
        return dict(zip(self.metrics_header(), self.metrics()))

    def __getitem__(self, key):
        return self.metrics_dict()[key]

    def __str__(self) -> str:
        return str(self.metrics_dict())


def continual_metrics(accuracy, baseline=None, reference=None) -> dict:
    """Forgetting and plasticity of a learner trained on a sequence of
    tasks, from the matrix `accuracy[i][j]`: its score on the test set of
    task `j` after training on tasks `0..i` (any score where higher is
    better; one row per task learned, one column per task).

    - `average_accuracy`: the mean of the last row (ACC of Lopez-Paz and
      Ranzato, 2017, "Gradient Episodic Memory for Continual Learning").
    - `backward_transfer`: the mean over the tasks but the last of
      `accuracy[last][j] - accuracy[j][j]` (BWT, same paper): what later
      learning did to earlier tasks; negative is forgetting.
    - `forgetting`: the mean over the tasks but the last of the best score
      an earlier row had on task `j` minus the final one (Chaudhry et al.,
      2018, "Riemannian Walk for Incremental Learning").
    - `learning_accuracy`: the mean of the diagonal, the score on each task
      right after learning it (the learning accuracy of Riemer et al.,
      2019, "Learning to Learn without Forgetting by Maximizing Transfer
      and Minimizing Interference"); a measure of plasticity.
    - `forward_transfer`, if `baseline` is given (the score on each task of
      the model before any training): the mean over the tasks but the
      first of `accuracy[j-1][j] - baseline[j]` (FWT, Lopez-Paz and Ranzato).
    - `intransigence`, if `reference` is given (the score on each task `j`
      of a model trained on tasks `0..j` together): the mean of
      `reference[j] - accuracy[j][j]` (Chaudhry et al.); the inability to
      learn new tasks, so lower is more plastic.

    No single formula is called plasticity in these papers:
    `learning_accuracy` needs nothing but the matrix; `intransigence` is the
    one that compares with what could have been learned.
    """
    a = np.asarray(accuracy, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or len(a) < 2 or np.isnan(a).any():
        raise ValueError("accuracy must be a square matrix of at least two tasks, without NaN")
    t, diagonal = len(a), np.diag(a)
    out = {
        "average_accuracy": float(a[-1].mean()),
        "backward_transfer": float((a[-1, :-1] - diagonal[:-1]).mean()),
        "forgetting": float((a[:-1, :-1].max(axis=0) - a[-1, :-1]).mean()),
        "learning_accuracy": float(diagonal.mean()),
    }
    for name, given in (("forward_transfer", baseline), ("intransigence", reference)):
        if given is not None:
            given = np.asarray(given, dtype=np.float64)
            if given.shape != (t,):
                raise ValueError(f"{'baseline' if name == 'forward_transfer' else 'reference'} must have one value per task")
            out[name] = float((a[np.arange(t - 1), np.arange(1, t)] - given[1:]).mean() if name == "forward_transfer" else (given - diagonal).mean())
    return out


__all__ = [
    "MultiLabelProbabilisticEvaluator",
    "continual_metrics",
    "ProbabilisticEvaluator",
    "ProbabilisticWindowedEvaluator",
    "ClassificationEvaluator",
    "ClassificationWindowedEvaluator",
    "RegressionEvaluator",
    "RegressionWindowedEvaluator",
    "AnomalyDetectionEvaluator",
    "ClusteringEvaluator",
    "AnomalyDetectionWindowedEvaluator",
    "prequential_evaluation_anomaly",
    "MultiLabelEvaluator",
    "MultiLabelWindowedEvaluator",
    "DelayedLabels",
    "PrequentialResults",
    "prequential_evaluation",
    "prequential_evaluation_multiple_learners",
    "write_results_to_files",
]
