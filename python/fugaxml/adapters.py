"""Models of other libraries behind FugaxML's interface.

Each adapter wraps a model you already have, so that it runs in FugaxML's
streams, pipelines, evaluation loops and alert stages next to FugaxML's own
learners, and can be replaced by one of them later:

- `RiverClassifier`, `RiverRegressor`, `RiverAnomalyDetector`: a River
  estimator (`learn_one`, `predict_one`, `score_one`);
- `SKLearnClassifier`, `SKLearnRegressor`: a scikit-learn estimator with
  `partial_fit`;
- `PySADDetector`: a PySAD model (`fit_partial`, `score_partial`);
- `PyODDetector`: a PyOD detector, which learns from a batch, refitted on
  a window of recent instances.

The adapters import none of those libraries: they call the methods of the
object they are given. The model keeps its own speed and its own limits
(most of them do not take missing values: put an `Imputer` in front, in a
`Pipeline`). They are saved with `pickle` when the model can be.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .anomaly import AnomalyDetector
from .stream import Schema

__all__ = ["RiverClassifier", "RiverRegressor", "RiverAnomalyDetector", "SKLearnClassifier", "SKLearnRegressor", "PySADDetector",
           "PyODDetector"]


def _needs(model, *methods: str) -> None:
    missing = [m for m in methods if not callable(getattr(model, m, None))]
    if missing:
        raise TypeError(f"{type(model).__name__} has no {' or '.join(missing)}: it is not a model this adapter can wrap")


class _Wrapped:
    def __str__(self) -> str:
        return f"{type(self).__name__}({type(self.model).__name__})"


class _River(_Wrapped):
    """River reads an instance as a dict from feature names to values: numbers for numeric features, the
    category as a string for nominal ones. A missing value is left out of the dict."""

    def _dict(self, schema: Schema):
        self._names = schema.feature_names
        nominal = schema.get_nominal_attributes()
        self._values = [nominal.get(name) for name in self._names]

    def _record(self, x) -> dict:
        record = {}
        for name, values, v in zip(self._names, self._values, x):
            if v == v:  # not NaN
                record[name] = float(v) if values is None else values[int(v)] if 0 <= v < len(values) else None
        return {name: v for name, v in record.items() if v is not None}  # an undeclared category is missing too


class RiverClassifier(_River):
    """A River classifier as a FugaxML learner. River is given the class
    index as the target (0, 1, ...), which every River classifier accepts.
    `predict` is None until the model has an answer."""

    def __init__(self, schema: Schema, model):
        if not schema.is_classification():
            raise ValueError("RiverClassifier needs a classification schema")
        _needs(model, "learn_one", "predict_one")
        self.schema, self.model = schema, model
        self._dict(schema)

    def predict(self, instance):
        """The class index River's `predict_one` gives for the instance, or None while the model has no answer."""
        answer = self.model.predict_one(self._record(instance.x))
        return None if answer is None else int(answer)

    def predict_proba(self, instance) -> np.ndarray:
        """One probability per class of the schema (zeros for the classes the model has not seen)."""
        out = np.zeros(self.schema.get_num_classes())
        for label, p in self.model.predict_proba_one(self._record(instance.x)).items():
            if 0 <= int(label) < len(out):
                out[int(label)] = p
        return out

    def train(self, instance) -> None:
        """Call the model's `learn_one` with the instance as a dict and its class index as the target."""
        self.model.learn_one(self._record(instance.x), int(instance.y_index))


class RiverRegressor(_River):
    """A River regressor as a FugaxML learner."""

    def __init__(self, schema: Schema, model):
        if not schema.is_regression():
            raise ValueError("RiverRegressor needs a regression schema")
        _needs(model, "learn_one", "predict_one")
        self.schema, self.model = schema, model
        self._dict(schema)

    def predict(self, instance):
        """The value River's `predict_one` gives for the instance, as a float, or None while it has no answer."""
        answer = self.model.predict_one(self._record(instance.x))
        return None if answer is None else float(answer)

    def train(self, instance) -> None:
        """Call the model's `learn_one` with the instance as a dict and its target value."""
        self.model.learn_one(self._record(instance.x), float(instance.y_value))


class _Detector(_Wrapped, AnomalyDetector):
    """An anomaly detector of another library: it composes with `|` and is evaluated like FugaxML's own.
    Scores are the model's, on its own scale (a calibrator of `fugaxml.alerts` puts them between 0 and 1)."""

    def score_then_train(self, instance) -> float:
        """Score the instance, then learn from it; returns the score."""
        score = self.score_instance(instance)
        self.train(instance)
        return score


class RiverAnomalyDetector(_Detector, _River):
    """A River anomaly detector (`score_one`, `learn_one`)."""

    def __init__(self, schema: Schema, model):
        _needs(model, "learn_one", "score_one")
        AnomalyDetector.__init__(self, schema)
        self.model = model
        self._dict(schema)

    def score_instance(self, instance) -> float:
        """The model's `score_one` for the instance (as a dict), on the model's own scale."""
        return float(self.model.score_one(self._record(instance.x)))

    def train(self, instance) -> None:
        """Call the model's `learn_one` with the instance as a dict."""
        self.model.learn_one(self._record(instance.x))


class _SKLearn(_Wrapped):
    def __init__(self, schema: Schema, estimator, batch_size: int = 1):
        _needs(estimator, "partial_fit", "predict")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.schema, self.model, self.batch_size = schema, estimator, int(batch_size)
        self._pending, self._fitted = [], False

    def train(self, instance) -> None:
        """Stores the instance; every `batch_size` instances calls `partial_fit` on them."""
        self._pending.append((np.array(instance.x, dtype=np.float64), self._target(instance)))
        if len(self._pending) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        """Learns now from the instances that are waiting."""
        if self._pending:
            X, y = np.stack([x for x, _ in self._pending]), np.array([y for _, y in self._pending])
            self._fit(X, y)
            self._pending, self._fitted = [], True

    def predict_batch(self, X):
        """`predict` for the rows of `X` in one call to the estimator; None for each before the first fit."""
        X = np.asarray(X, dtype=np.float64)
        if not self._fitted or not len(X):
            return [None] * len(X)
        return self.model.predict(X)

    def predict(self, instance):
        """The estimator's prediction for the instance; None before the first `partial_fit` (the first
        `batch_size` instances, unless `flush` was called)."""
        if not self._fitted:
            return None
        return self._answer(self.model.predict(np.asarray(instance.x, dtype=np.float64)[None, :])[0])


class SKLearnClassifier(_SKLearn):
    """A scikit-learn classifier with `partial_fit` (`SGDClassifier`,
    `PassiveAggressiveClassifier`, `MultinomialNB`, `MLPClassifier`, ...) as
    a FugaxML learner. The estimator is told every class of the schema at
    its first fit, and is given class indices as targets. `predict` is None
    until the first fit; `batch_size` instances are learned per call to
    `partial_fit` (1: one call per instance)."""

    def __init__(self, schema: Schema, estimator, batch_size: int = 1):
        if not schema.is_classification():
            raise ValueError("SKLearnClassifier needs a classification schema")
        super().__init__(schema, estimator, batch_size)
        self._classes = np.arange(schema.get_num_classes())

    def _target(self, instance):
        return int(instance.y_index)

    def _answer(self, value):
        return int(value)

    def _fit(self, X, y) -> None:
        self.model.partial_fit(X, y, classes=self._classes)

    def predict_proba(self, instance) -> np.ndarray:
        """One probability per class of the schema; zeros before the first fit."""
        if not self._fitted:
            return np.zeros(len(self._classes))
        return np.asarray(self.model.predict_proba(np.asarray(instance.x, dtype=np.float64)[None, :])[0], dtype=np.float64)


class SKLearnRegressor(_SKLearn):
    """A scikit-learn regressor with `partial_fit` (`SGDRegressor`,
    `PassiveAggressiveRegressor`, `MLPRegressor`, ...) as a FugaxML learner.
    `predict` is None until the first fit."""

    def __init__(self, schema: Schema, estimator, batch_size: int = 1):
        if not schema.is_regression():
            raise ValueError("SKLearnRegressor needs a regression schema")
        super().__init__(schema, estimator, batch_size)

    def _target(self, instance):
        return float(instance.y_value)

    def _answer(self, value):
        return float(value)

    def _fit(self, X, y) -> None:
        self.model.partial_fit(X, y)


class PySADDetector(_Detector):
    """A PySAD model (`fit_partial`, `score_partial`) as a FugaxML anomaly
    detector. `score_then_train` scores first and learns afterwards."""

    def __init__(self, schema: Schema, model):
        _needs(model, "fit_partial", "score_partial")
        AnomalyDetector.__init__(self, schema)
        self.model = model

    def score_instance(self, instance) -> float:
        """The model's `score_partial` for the features of the instance, on the model's own scale."""
        return float(self.model.score_partial(np.asarray(instance.x, dtype=np.float64)))

    def train(self, instance) -> None:
        """Call the model's `fit_partial` with the features of the instance."""
        self.model.fit_partial(np.asarray(instance.x, dtype=np.float64))


class PyODDetector(_Detector):
    """A PyOD detector as a FugaxML anomaly detector. PyOD models learn
    from a batch, so the adapter keeps the last `window_size` instances and
    fits the model again on them every `refit_every` instances; in between
    it scores with the last fit (`decision_function`). The score is 0 until
    the first fit, after `refit_every` instances.

    The cost is that of fitting the model on `window_size` rows, paid every
    `refit_every` instances. Memory: the window."""

    def __init__(self, schema: Schema, model, window_size: int = 1000, refit_every: int = 250):
        _needs(model, "fit", "decision_function")
        if window_size < 2 or refit_every < 2:
            raise ValueError("window_size and refit_every must be at least 2")
        AnomalyDetector.__init__(self, schema)
        self.model, self.refit_every = model, int(refit_every)
        self._window, self._seen, self._fitted = deque(maxlen=int(window_size)), 0, False

    def score_instance(self, instance) -> float:
        """The `decision_function` of the last fit for the instance; 0.0 before the first fit."""
        if not self._fitted:
            return 0.0
        return float(self.model.decision_function(np.asarray(instance.x, dtype=np.float64)[None, :])[0])

    def train(self, instance) -> None:
        """Add the instance to the window; every `refit_every` instances, fit the model again on the window."""
        self._window.append(np.array(instance.x, dtype=np.float64))
        self._seen += 1
        if self._seen % self.refit_every == 0:
            self.model.fit(np.stack(self._window))
            self._fitted = True
