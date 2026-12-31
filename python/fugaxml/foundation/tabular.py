"""Online in-context learning with tabular foundation models (TabPFN, TabICL).

These models are not trained on the stream. They read a set of labelled rows,
the context, together with the rows to predict, in one forward pass. Learning
online is therefore deciding which labelled rows are in the context."""

from __future__ import annotations

import pickle
import time
from collections import deque

import numpy as np

from .replay import FIFOReplay
from .._checkpoint import writing

__all__ = ["OnlineInContextLearner"]

CHECKPOINT_FORMAT = 1


class OnlineInContextLearner:
    """Keeps a bounded context of labelled instances and predicts with a
    model that learns from it in context.

        from tabicl import TabICLClassifier
        learner = OnlineInContextLearner(schema, TabICLClassifier(), context_size=1000)

    `estimator` is any object with `fit(X, y)` and `predict_proba(X)` (with
    `classes_`), or `predict(X)` for a regression schema: `TabPFNClassifier`,
    `TabICLClassifier`, their regressors, or a scikit-learn estimator.

    `train` stores the instance in the context; nothing else is learned.
    `context` chooses what the context keeps when it is full: by default the
    newest `context_size` instances (`FIFOReplay`); `ReservoirReplay` keeps a
    uniform sample of the whole stream, `ClassBalancedReplay` the same number
    per class.

    The model is given the context again (`fit`) at a prediction after
    `refit_every` new instances, and more often while the context is smaller
    than that or when a class appears that it has not seen, so predictions
    use labels that are at most `refit_every` instances old. A lower value follows the stream more closely and costs a
    `fit` more often.

    With a `detector` (a FugaxML drift detector, classification only) each
    trained instance feeds it the prediction error, and a detection empties
    the context except for the newest `keep_on_drift` instances.

    `telemetry` counts fits, predictions, detections and their seconds;
    `events` lists the detections.

    `save_checkpoint(path)` saves the context and everything else the
    learner holds except the model; `from_checkpoint(path, estimator)` takes
    a new estimator of the same kind and gives it the same rows again.
    """

    def __init__(self, schema, estimator, context_size: int = 1000, context=None, refit_every: int = 32,
                 detector=None, keep_on_drift: int = 64, seed: int = 1):
        if refit_every < 1 or keep_on_drift < 1:
            raise ValueError("refit_every and keep_on_drift must be at least 1")
        self._init = dict(context_size=context_size, refit_every=refit_every, keep_on_drift=keep_on_drift, seed=seed)
        self._fit_data = None                 # the rows of the last fit, to rebuild the model from a checkpoint
        self._regression = schema.is_regression()
        if not hasattr(estimator, "fit") or not hasattr(estimator, "predict" if self._regression else "predict_proba"):
            raise ValueError("estimator needs fit(X, y) and " + ("predict(X)" if self._regression else "predict_proba(X)"))
        self.schema, self.estimator, self.refit_every, self.detector = schema, estimator, refit_every, detector
        self.context = context if context is not None else FIFOReplay(context_size, seed)
        self._classes = 0 if self._regression else schema.get_num_classes()
        self._recent = deque(maxlen=keep_on_drift)
        self._new, self._seen = 0, 0          # instances added since the last fit; instances trained
        self._constant, self._fitted = None, False  # a context with one class (or one row) needs no model
        self._known = set()                   # classes in the context at the last fit
        self._predicted = {}                  # row bytes -> prediction, for the detector
        self._y_n, self._y_mean, self._y_m2 = 0, 0.0, 0.0  # running scale of the regression target
        self.events = []
        self.telemetry = {"fits": 0, "fit_seconds": 0.0, "predictions": 0, "predict_seconds": 0.0, "drifts": 0, "context": 0}

    # -- the context -----------------------------------------------------------
    def _refit(self) -> None:
        size = len(self.context)
        if not self._new or self._new < min(self.refit_every, size):
            return
        start = time.perf_counter()
        items = self.context.sample(size)  # every item
        X, y = np.stack([x for x, _ in items]), np.array([y for _, y in items])
        self._constant, self._fitted = None, False
        if self._regression and size < 2:
            self._constant = float(y[0])
        elif not self._regression and len(np.unique(y)) < 2:
            self._constant = int(y[0])
        else:
            self.estimator.fit(X, y)
            self._fitted, self._fit_data = True, (X, y)
            self.telemetry["fits"] += 1
        self._new, self._known = 0, set(y.tolist())
        self.telemetry["fit_seconds"] += time.perf_counter() - start
        self.telemetry["context"] = size

    def train(self, instance, prediction=None, observed: bool = False) -> None:
        """Stores a labelled instance in the context. `prediction` is what
        the learner predicted for it earlier; the detector then uses it
        (otherwise the prediction remembered for these values, or one made
        now). `observed` is accepted for `DelayedLabels` and has no effect:
        the detector here only reads errors.

        For regression the detector reads the absolute error divided by the
        standard deviation of the targets seen before this one, so the scale
        never uses the present or the future; until two different targets
        have been seen there is no scale and the detector is given nothing."""
        y = instance.y_value if self._regression else instance.y_index
        x = np.array(instance.x, dtype=np.float64)
        if self.detector is not None:
            # Test-then-train has just predicted this instance: reuse that output.
            predicted = self._predicted.pop(x.tobytes(), None) if prediction is None else prediction
            if predicted is None:
                predicted = self.predict_batch(x[None, :])[0]
            if self._regression:
                std = (self._y_m2 / (self._y_n - 1)) ** 0.5 if self._y_n > 1 else 0.0
                if std:  # an unscaled error would dominate the detector's statistics for good
                    self.detector.add_element(abs(float(predicted) - y) / std)
            else:
                self.detector.add_element(float(int(predicted) != y))
        if self._regression:  # Welford, after the error was scaled
            self._y_n += 1
            delta = y - self._y_mean
            self._y_mean += delta / self._y_n
            self._y_m2 += delta * (y - self._y_mean)
        self.context.add(x, y)
        self._recent.append((x, y))
        self._new = self._new + 1 if self._regression or y in self._known else max(self._new + 1, self.refit_every)
        self._seen += 1
        if self.detector is not None and self.detector.detected_change():
            self.context.clear()
            for kept in self._recent:
                self.context.add(*kept)
            self._new = max(self._new, self.refit_every)  # the next prediction fits again
            self.telemetry["drifts"] += 1
            self.events.append({"instance": self._seen, "event": "drift", "kept": len(self.context)})

    # -- prediction ------------------------------------------------------------
    def predict_proba_batch(self, X) -> np.ndarray:
        """Class probabilities for the rows of `X`, one row per instance and
        one column per class of the schema, in one call to the model."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        X = np.asarray(X, dtype=np.float64)
        self._refit()
        start = time.perf_counter()
        out = np.zeros((len(X), self._classes))
        if self._fitted:
            # The model only knows the classes present in the context.
            out[:, np.asarray(self.estimator.classes_, dtype=int)] = self.estimator.predict_proba(X)
        elif self._constant is not None:
            out[:, self._constant] = 1.0
        else:
            out[:] = 1.0 / self._classes
        self.telemetry["predictions"] += len(X)
        self.telemetry["predict_seconds"] += time.perf_counter() - start
        self._remember(X, out.argmax(axis=1))
        return out

    def predict_batch(self, X) -> np.ndarray:
        """Class indices, or values for a regression schema, for the rows of `X`."""
        if not self._regression:
            return self.predict_proba_batch(X).argmax(axis=1)
        X = np.asarray(X, dtype=np.float64)
        self._refit()
        start = time.perf_counter()
        if self._fitted:
            out = np.asarray(self.estimator.predict(X), dtype=np.float64)
        else:
            out = np.full(len(X), self._constant or 0.0)
        self.telemetry["predictions"] += len(X)
        self.telemetry["predict_seconds"] += time.perf_counter() - start
        self._remember(X, out)
        return out

    def _remember(self, X, predictions) -> None:
        if self.detector is not None:
            if len(self._predicted) > 4096:  # predictions that were never followed by their label
                self._predicted.clear()
            self._predicted.update(zip((x.tobytes() for x in X), predictions.tolist()))

    def predict_proba(self, instance):
        """The class probabilities for one instance (`predict_proba_batch` on one row)."""
        return self.predict_proba_batch(np.asarray(instance.x)[None, :])[0]

    def predict(self, instance):
        """The predicted class index, or the value for a regression schema, for one instance."""
        if self._regression:
            return float(self.predict_batch(np.asarray(instance.x)[None, :])[0])
        return int(np.argmax(self.predict_proba(instance)))

    # -- checkpoints -----------------------------------------------------------
    _STATE = ("context", "detector", "_recent", "_new", "_seen", "_constant", "_fitted", "_known", "_predicted", "_fit_data", "_y_n", "_y_mean", "_y_m2", "events", "telemetry")

    def save_checkpoint(self, path) -> None:
        """Saves the context, the detector, the counters and the rows the
        model was last given; not the model itself (pretrained weights).
        The file is a pickle: load only checkpoints you trust."""
        state = {"format": CHECKPOINT_FORMAT, "learner": type(self).__name__, "estimator": type(self.estimator).__name__,
                 "schema": self.schema, "init": self._init, "state": {name: getattr(self, name) for name in self._STATE}}
        with writing(path) as f:
            pickle.dump(state, f)

    @classmethod
    def from_checkpoint(cls, path, estimator):
        """The learner saved by `save_checkpoint`. `estimator` is a new model
        created as the saved one was (same class and options); it is fitted
        on the rows the saved model had, so predictions continue as they
        were, to the extent that the model's `fit` is deterministic."""
        with open(path, "rb") as f:
            saved = pickle.load(f)
        if not isinstance(saved, dict) or saved.get("learner") != cls.__name__:
            raise ValueError("not an OnlineInContextLearner checkpoint")
        if saved["format"] > CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint format {saved['format']} is newer than this version of fugaxml reads ({CHECKPOINT_FORMAT})")
        if type(estimator).__name__ != saved["estimator"]:
            raise ValueError(f"the checkpoint was made with a {saved['estimator']}, not a {type(estimator).__name__}")
        state = saved["state"]
        learner = cls(saved["schema"], estimator, context=state["context"], detector=state["detector"], **saved["init"])
        for name, value in state.items():
            setattr(learner, name, value)
        if learner._fitted:
            estimator.fit(*learner._fit_data)
        return learner

    def __str__(self) -> str:
        return f"OnlineInContextLearner({type(self.estimator).__name__}, context={self.context.capacity if hasattr(self.context, 'capacity') else len(self.context)})"
