# `fugaxml.adapters`

Models of other libraries behind FugaxML's interface.

## `PyODDetector`

```python
PyODDetector(schema: Schema, model, window_size: int = 1000, refit_every: int = 250)
```

A PyOD detector as a FugaxML anomaly detector. PyOD models learn
from a batch, so the adapter keeps the last `window_size` instances and
fits the model again on them every `refit_every` instances; in between
it scores with the last fit (`decision_function`). The score is 0 until
the first fit, after `refit_every` instances.

The cost is that of fitting the model on `window_size` rows, paid every
`refit_every` instances. Memory: the window.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 (anomaly) when the score exceeds 0.5, else 0. |
| `score_instance(instance) -> float` | The `decision_function` of the last fit for the instance; 0.0 before the first fit. |
| `score_then_train(instance) -> float` | Score the instance, then learn from it; returns the score. |
| `train(instance) -> None` | Add the instance to the window; every `refit_every` instances, fit the model again on the window. |

## `PySADDetector`

```python
PySADDetector(schema: Schema, model)
```

A PySAD model (`fit_partial`, `score_partial`) as a FugaxML anomaly
detector. `score_then_train` scores first and learns afterwards.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 (anomaly) when the score exceeds 0.5, else 0. |
| `score_instance(instance) -> float` | The model's `score_partial` for the features of the instance, on the model's own scale. |
| `score_then_train(instance) -> float` | Score the instance, then learn from it; returns the score. |
| `train(instance) -> None` | Call the model's `fit_partial` with the features of the instance. |

## `RiverAnomalyDetector`

```python
RiverAnomalyDetector(schema: Schema, model)
```

A River anomaly detector (`score_one`, `learn_one`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 (anomaly) when the score exceeds 0.5, else 0. |
| `score_instance(instance) -> float` | The model's `score_one` for the instance (as a dict), on the model's own scale. |
| `score_then_train(instance) -> float` | Score the instance, then learn from it; returns the score. |
| `train(instance) -> None` | Call the model's `learn_one` with the instance as a dict. |

## `RiverClassifier`

```python
RiverClassifier(schema: Schema, model)
```

A River classifier as a FugaxML learner. River is given the class
index as the target (0, 1, ...), which every River classifier accepts.
`predict` is None until the model has an answer.

| Method | What it does |
|---|---|
| `predict(instance)` | The class index River's `predict_one` gives for the instance, or None while the model has no answer. |
| `predict_proba(instance) -> np.ndarray` | One probability per class of the schema (zeros for the classes the model has not seen). |
| `train(instance) -> None` | Call the model's `learn_one` with the instance as a dict and its class index as the target. |

## `RiverRegressor`

```python
RiverRegressor(schema: Schema, model)
```

A River regressor as a FugaxML learner.

| Method | What it does |
|---|---|
| `predict(instance)` | The value River's `predict_one` gives for the instance, as a float, or None while it has no answer. |
| `train(instance) -> None` | Call the model's `learn_one` with the instance as a dict and its target value. |

## `SKLearnClassifier`

```python
SKLearnClassifier(schema: Schema, estimator, batch_size: int = 1)
```

A scikit-learn classifier with `partial_fit` (`SGDClassifier`,
`PassiveAggressiveClassifier`, `MultinomialNB`, `MLPClassifier`, ...) as
a FugaxML learner. The estimator is told every class of the schema at
its first fit, and is given class indices as targets. `predict` is None
until the first fit; `batch_size` instances are learned per call to
`partial_fit` (1: one call per instance).

| Method | What it does |
|---|---|
| `flush() -> None` | Learns now from the instances that are waiting. |
| `predict(instance)` | The estimator's prediction for the instance; None before the first `partial_fit` (the first `batch_size` instances, unless `flush` was called). |
| `predict_batch(X)` | `predict` for the rows of `X` in one call to the estimator; None for each before the first fit. |
| `predict_proba(instance) -> np.ndarray` | One probability per class of the schema; zeros before the first fit. |
| `train(instance) -> None` | Stores the instance; every `batch_size` instances calls `partial_fit` on them. |

## `SKLearnRegressor`

```python
SKLearnRegressor(schema: Schema, estimator, batch_size: int = 1)
```

A scikit-learn regressor with `partial_fit` (`SGDRegressor`,
`PassiveAggressiveRegressor`, `MLPRegressor`, ...) as a FugaxML learner.
`predict` is None until the first fit.

| Method | What it does |
|---|---|
| `flush() -> None` | Learns now from the instances that are waiting. |
| `predict(instance)` | The estimator's prediction for the instance; None before the first `partial_fit` (the first `batch_size` instances, unless `flush` was called). |
| `predict_batch(X)` | `predict` for the rows of `X` in one call to the estimator; None for each before the first fit. |
| `train(instance) -> None` | Stores the instance; every `batch_size` instances calls `partial_fit` on them. |
